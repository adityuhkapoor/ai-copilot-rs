use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::analysis_store::{
    AnalysisStore, TrackAnalysis, BRIDGE_DIR, STEM_CACHE_DIR, STEM_DIR,
};
use crate::audio;
use crate::dsp::{self, BassSwapInput, RenderedBridge, VocalOverInput};
use crate::gate::{self, GatePlan, GateVerdict};
use crate::gpu_worker::GpuWorker;
use crate::index::{
    bridge_cache_key, build_source_beat_list, choose_blend_bars, downbeat_bars_after,
    downbeat_bars_before, evaluate_pair_compatibility, pick_a_section_anchor,
    pick_a_section_candidates, pick_b_drop_anchor, resolve_path, MusicIndex, Suggestion,
};
use crate::rubberband::{self, build_glide_grid};

#[derive(Debug, Clone, Deserialize)]
pub struct PrepareRequest {
    pub a_path: String,
    pub b_path: String,
    #[serde(default)]
    pub a_t0: Option<f64>,
    #[serde(default)]
    pub b_t0: Option<f64>,
    #[serde(default)]
    pub current_pos_sec: Option<f64>,
    // Intentionally accepted for backward JSON compatibility, NEVER trusted or used to bypass!
    #[serde(default)]
    pub force_style: Option<String>,
    #[serde(default)]
    pub a_bpm: Option<f64>,
    #[serde(default)]
    pub b_bpm: Option<f64>,
    #[serde(default)]
    pub background: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeMeta {
    pub ready: bool,
    pub gate_passed: bool,
    pub key: String,
    pub stage: u8,
    pub upgrading: bool,
    pub progress: f32,
    pub status_text: String,
    pub bridge_path: String,
    pub wav_sha256: String,
    pub transition_type: String,
    pub leadin_bars: usize,
    pub tail_bars: usize,
    pub decoder_offset_frames: i32,
    pub a_path: String,
    pub b_path: String,
    pub a_t_enter: f64,
    pub a_t0: f64,
    pub bridge_handoff_sec: f64,
    pub b_t_post: f64,
    pub a_dur: f64,
    pub b_dur: f64,
    pub bridge_dur: f64,
    pub a_true_bpm: f64,
    pub b_true_bpm: f64,
    pub a_camelot: String,
    pub b_camelot: String,
    pub style: String,
    pub regime: String,
    pub cocola: f64,
    pub shift_st: i32,
    pub a_vocal_shift_st: i32,
    pub build_sec: f64,
    pub build_ms: u64,
    pub gate_summary: String,
    pub plan_path: String,
    pub verdict_path: String,
}

#[derive(Clone)]
struct PrewarmJob {
    gen: u64,
    a_path: String,
    b_path: String,
    a_t0: Option<f64>,
    b_t0: Option<f64>,
}

struct BStems {
    vocals: Vec<[f32; 2]>,
    drums: Vec<[f32; 2]>,
    bass: Vec<[f32; 2]>,
    other: Vec<[f32; 2]>,
}

const MAX_RAM_STEM_TRACKS: usize = 24;

pub struct CopilotEngine {
    pub index: MusicIndex,
    pub store: AnalysisStore,
    pub gpu: GpuWorker,
    active_gen: AtomicU64,
    prewarm_queue: Mutex<VecDeque<PrewarmJob>>,
    prewarm_cv: Condvar,
    statuses: RwLock<HashMap<String, BridgeMeta>>,
    /// In-memory stem caches (avoid re-reading 16MB+ .f32 files from disk on retries / Track A reuse!)
    a_voc_ram: RwLock<HashMap<String, Vec<(f64, f64, Arc<Vec<[f32; 2]>>)>>>,
    b_stems_ram: RwLock<HashMap<String, Vec<(f64, f64, Arc<BStems>)>>>,
    /// Per-key inflight mutexes so concurrent prewarm/live threads never duplicate GPU work for the same stem.
    stem_inflight: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

impl CopilotEngine {
    pub fn new(port: u16) -> Arc<Self> {
        let _ = fs::create_dir_all(BRIDGE_DIR.as_str());
        let _ = fs::create_dir_all(STEM_DIR.as_str());
        let _ = fs::create_dir_all(STEM_CACHE_DIR.as_str());
        let index = MusicIndex::load();
        let store = AnalysisStore::open().expect("failed to open analysis.sqlite");
        let gen_file = PathBuf::from(STEM_DIR.as_str()).join(format!(".gen_{port}"));
        let gpu = GpuWorker::new(gen_file);
        gpu.write_gen_token(0);

        let engine = Arc::new(Self {
            index,
            store,
            gpu,
            active_gen: AtomicU64::new(0),
            prewarm_queue: Mutex::new(VecDeque::new()),
            prewarm_cv: Condvar::new(),
            statuses: RwLock::new(HashMap::new()),
            a_voc_ram: RwLock::new(HashMap::new()),
            b_stems_ram: RwLock::new(HashMap::new()),
            stem_inflight: Mutex::new(HashMap::new()),
        });

        // Warm up GPU worker & run 2 parallel background pre-warm workers (overlapping GPU + CPU RubberBand/gate!)
        for wid in 0..2 {
            let eng_bg = Arc::clone(&engine);
            std::thread::Builder::new()
                .name(format!("bg-prewarm-worker-{wid}"))
                .spawn(move || eng_bg.prewarm_worker_loop(wid == 0))
                .expect("spawn prewarm worker");
        }

        engine
    }

    #[inline]
    fn is_cancelled(&self, gen: u64, is_prewarm: bool) -> bool {
        is_prewarm && self.current_generation() != gen
    }

    fn inflight_lock(&self, key: &str) -> Arc<Mutex<()>> {
        let mut map = self.stem_inflight.lock().unwrap();
        if map.len() > 256 {
            map.retain(|_, v| Arc::strong_count(v) > 1);
        }
        Arc::clone(
            map.entry(key.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    pub fn current_generation(&self) -> u64 {
        self.active_gen.load(Ordering::SeqCst)
    }

    pub fn cancel_inflight(&self) -> u64 {
        let new_gen = self.active_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.gpu.write_gen_token(new_gen);
        if let Ok(mut q) = self.prewarm_queue.lock() {
            q.clear();
        }
        new_gen
    }

    pub fn queue_depth(&self) -> (bool, usize) {
        self.prewarm_queue
            .lock()
            .map(|q| (false, q.len()))
            .unwrap_or((false, 0))
    }

    pub fn get_bridge_status(&self, key: &str) -> Option<BridgeMeta> {
        if let Ok(st) = self.statuses.read() {
            if let Some(m) = st.get(key) {
                return Some(m.clone());
            }
        }
        let meta_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.json"));
        let wav_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.wav"));
        if meta_path.exists() && wav_path.exists() {
            if let Ok(raw) = fs::read_to_string(&meta_path) {
                if let Ok(m) = serde_json::from_str::<BridgeMeta>(&raw) {
                    if m.gate_passed {
                        return Some(m);
                    }
                }
            }
        }
        None
    }

    fn update_status(&self, meta: BridgeMeta) {
        if let Ok(mut st) = self.statuses.write() {
            st.insert(meta.key.clone(), meta);
        }
    }

    /// Ensure track has verified Beat This! analysis in `analysis.sqlite`.
    /// If not indexed yet, runs `Beat This! + tempo validation + Camelot + 8-bar sections` (~0.7s on MPS)
    /// and persists permanently! NEVER guesses BPM!
    pub fn ensure_analyzed(&self, raw_path: &str) -> Result<TrackAnalysis, String> {
        let rp = resolve_path(raw_path);
        if rp.is_empty() || !Path::new(&rp).exists() {
            return Err(format!("Track not found: {raw_path}"));
        }
        if let Some(a) = self.store.get_by_path_or_hash(&rp) {
            if a.bpm > 40.0 && !a.downbeats.is_empty() {
                return Ok(a);
            }
        }
        let analyzed = self.gpu.analyze_track(Path::new(&rp))?;
        self.store.upsert(analyzed.clone())?;
        Ok(analyzed)
    }

    /// Smart verified suggestions for Track A (auto-analyzes Track A first if unindexed!).
    pub fn suggest_for_track(
        &self,
        a_path: &str,
        artist: &str,
        no_prewarm: bool,
        min_rating_10: f64,
    ) -> Result<(TrackAnalysis, Vec<Suggestion>), String> {
        let a = self.ensure_analyzed(a_path)?;
        let mut sugs = self.index.get_suggestions_verified(&a, artist, &self.store, 10, min_rating_10);

        // Honest technique reflection: check RAM statuses FIRST, then exact current-version
        // bridges on disk (`v13gated`) so downgraded washes/echo-outs stay honest even across rollouts!
        let mut disk_hits: Vec<BridgeMeta> = Vec::new();
        for s in &mut sugs {
            let mut actual: Option<BridgeMeta> = self.statuses.read().ok().and_then(|statuses| {
                statuses
                    .values()
                    .find(|m| m.ready && m.gate_passed && m.a_path == a.canonical_path && m.b_path == s.b_path)
                    .cloned()
            });
            if actual.is_none() {
                if let (Some(at0), Some(btp), Some(b_tr)) = (s.a_t0, s.b_t0, self.store.get_by_path_or_hash(&s.b_path)) {
                    let probe_keys = [
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "vocal_over", 8),
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "vocal_over", 4),
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "bass_swap_blend", 8),
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "bass_swap_blend", 4),
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "filter_wash", 4),
                        bridge_cache_key(&a.content_hash, &b_tr.content_hash, at0, btp, "echo_out", 0),
                    ];
                    for ck in &probe_keys {
                        let mp = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.json"));
                        let wp = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.wav"));
                        if mp.exists() && wp.exists() {
                            if let Ok(raw) = fs::read_to_string(&mp) {
                                if let Ok(meta) = serde_json::from_str::<BridgeMeta>(&raw) {
                                    if meta.gate_passed {
                                        disk_hits.push(meta.clone());
                                        actual = Some(meta);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(meta) = actual {
                s.cached = true;
                if meta.transition_type != s.transition_type {
                    let was_blend = s.transition_type == "vocal_over" || s.transition_type == "bass_swap_blend";
                    s.transition_type = meta.transition_type.clone();
                    s.style = meta.transition_type.clone();
                    s.badge = match meta.transition_type.as_str() {
                        "vocal_over" => "Vocal-Over".to_string(),
                        "bass_swap_blend" => "Bass-Swap".to_string(),
                        "filter_wash" => "Filter-Wash".to_string(),
                        _ => "Echo-Out".to_string(),
                    };
                    if was_blend && meta.transition_type == "filter_wash" {
                        s.score = (s.score - 6.0).min(79.5).max(10.0);
                    } else if was_blend && meta.transition_type == "echo_out" {
                        s.score = (s.score - 12.0).min(65.0).max(10.0);
                    }
                    s.rating_10 = s.score.round() / 10.0;
                }
            }
        }
        for hit in disk_hits {
            self.update_status(hit);
        }
        sugs.sort_by(|x, y| {
            let tier_rank = |t: &str| match t {
                "vocal_over" => 3,
                "bass_swap_blend" => 2,
                "filter_wash" => 1,
                _ => 0,
            };
            let rx = tier_rank(&x.transition_type);
            let ry = tier_rank(&y.transition_type);
            ry.cmp(&rx).then_with(|| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal))
        });
        sugs.truncate(6);

        if !no_prewarm && !sugs.is_empty() {
            self.enqueue_background_prewarm(&a.canonical_path, &sugs);
        }
        Ok((a, sugs))
    }

    /// Aggressive parallel background pre-warm for top 6 uncached suggestions (all gated through ai-audio-gate!).
    /// Passes the exact `a_t0` / `b_t0` suggested to Mixxx so clicking ANY card is an instant <2ms cache hit!
    pub fn enqueue_background_prewarm(&self, a_path: &str, suggestions: &[Suggestion]) {
        let gen = self.current_generation();
        let mut jobs = Vec::new();
        for s in suggestions.iter().take(6) {
            if s.cached {
                continue;
            }
            jobs.push(PrewarmJob {
                gen,
                a_path: a_path.to_string(),
                b_path: s.b_path.clone(),
                a_t0: s.a_t0,
                b_t0: s.b_t0,
            });
        }
        if jobs.is_empty() {
            return;
        }
        if let Ok(mut q) = self.prewarm_queue.lock() {
            q.clear();
            for j in jobs {
                q.push_back(j);
            }
            self.prewarm_cv.notify_all();
        }
    }

    fn prewarm_worker_loop(&self, warm_gpu: bool) {
        if warm_gpu {
            if let Err(e) = self.gpu.ensure_started() {
                eprintln!("[ai-copilot-rs] Warning: initial GPU worker warm-up failed: {e}");
            }
        }
        loop {
            let job = {
                let mut q = match self.prewarm_queue.lock() {
                    Ok(g) => g,
                    Err(_) => return,
                };
                loop {
                    if let Some(pw) = q.pop_front() {
                        break pw;
                    }
                    q = match self.prewarm_cv.wait(q) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
            };
            if job.gen != self.current_generation() {
                continue;
            }
            let req = PrepareRequest {
                a_path: job.a_path,
                b_path: job.b_path,
                a_t0: job.a_t0,
                b_t0: job.b_t0,
                current_pos_sec: None,
                force_style: None,
                a_bpm: None,
                b_bpm: None,
                background: true,
            };
            match self.prepare_bridge(&req, true) {
                Ok(m) => {
                    eprintln!(
                        "[ai-copilot-rs] (PREWARM) gated {} ({}) ready in {}ms",
                        m.key, m.transition_type, m.build_ms
                    );
                }
                Err(e) => {
                    if !e.contains("cancelled") {
                        eprintln!("[ai-copilot-rs] (PREWARM) skipped: {e}");
                    }
                }
            }
        }
    }

    /// Build a GatePlan, write rendered WAV + optional placed vocal stems to disk,
    /// and verify with `gate::verify_bridge_wav` (independent re-decode of WAV + source masters!).
    fn write_and_gate(
        &self,
        key: &str,
        rendered: &RenderedBridge,
        a: &TrackAnalysis,
        b: &TrackAnalysis,
    ) -> Result<(PathBuf, PathBuf, PathBuf, GateVerdict), String> {
        let wav_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.wav"));
        let plan_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.plan.json"));
        let verdict_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.verdict.json"));

        // Write WAV + optional placed vocal stems in parallel across threads
        let mut tmp_files: Vec<PathBuf> = Vec::new();
        let av_path_opt = rendered
            .placed_a_vocals
            .as_ref()
            .map(|_| PathBuf::from(STEM_DIR.as_str()).join(format!("_gate_av_{key}.f32")));
        let bv_path_opt = rendered
            .placed_b_vocals
            .as_ref()
            .map(|_| PathBuf::from(STEM_DIR.as_str()).join(format!("_gate_bv_{key}.f32")));

        let (wav_res, av_res, bv_res) = std::thread::scope(|s| {
            let h_wav = s.spawn(|| audio::write_wav_pcm16_atomic(&wav_path, &rendered.samples));
            let h_av = s.spawn(|| -> Result<(), String> {
                if let (Some(ref p), Some(ref av)) = (&av_path_opt, &rendered.placed_a_vocals) {
                    audio::write_f32_atomic(p, av)?;
                }
                Ok(())
            });
            let h_bv = s.spawn(|| -> Result<(), String> {
                if let (Some(ref p), Some(ref bv)) = (&bv_path_opt, &rendered.placed_b_vocals) {
                    audio::write_f32_atomic(p, bv)?;
                }
                Ok(())
            });
            (
                h_wav.join().unwrap_or_else(|_| Err("wav writer panicked".to_string())),
                h_av.join().unwrap_or_else(|_| Err("av writer panicked".to_string())),
                h_bv.join().unwrap_or_else(|_| Err("bv writer panicked".to_string())),
            )
        });
        wav_res?;
        av_res?;
        bv_res?;

        let a_voc_path = av_path_opt.map(|p| {
            tmp_files.push(p.clone());
            p.to_string_lossy().to_string()
        });
        let b_voc_path = bv_path_opt.map(|p| {
            tmp_files.push(p.clone());
            p.to_string_lossy().to_string()
        });

        let plan = GatePlan {
            a_path: a.canonical_path.clone(),
            b_path: b.canonical_path.clone(),
            a_t_enter: rendered.a_t_enter,
            a_t0: Some(rendered.a_t0),
            bridge_handoff_sec: rendered.bridge_handoff_sec,
            b_t_post: rendered.b_t_post,
            a_dur: a.duration,
            b_dur: b.duration,
            bridge_dur: Some(rendered.bridge_dur),
            style: rendered.transition_type.clone(),
            transition_type: Some(rendered.transition_type.clone()),
            shift_st: rendered.b_harmonic_shift_st,
            a_vocal_shift_st: Some(0), // NEVER pitch-shift Track A vocal!
            entry_stretch_ratio: Some(1.0),
            tempo_glide_pct_per_bar: Some(rendered.tempo_glide_pct_per_bar),
            a_bpm: Some(a.bpm),
            b_bpm: Some(b.bpm),
            planned_a_t0: Some(rendered.a_t0),
            planned_b_t_post: Some(rendered.b_t_post),
            a_downbeats: Some(a.downbeats.clone()),
            b_downbeats: Some(b.downbeats.clone()),
            drop_window: rendered.drop_window,
            t_exit: rendered.t_exit,
            t_b_voc_in: rendered.t_b_voc_in,
            a_vocals_path: a_voc_path,
            a_voc_origin_sec: Some(0.0),
            b_vocals_path: b_voc_path,
            b_voc_origin_sec: Some(0.0),
        };

        let plan_json = serde_json::to_string_pretty(&plan).unwrap_or_default();
        fs::write(&plan_path, &plan_json).map_err(|e| format!("write plan failed: {e}"))?;

        let verdict = gate::verify_bridge_wav(&wav_path, &plan)?;
        let verdict_json = serde_json::to_string_pretty(&verdict).unwrap_or_default();
        let _ = fs::write(&verdict_path, &verdict_json);

        // Keep stem files if passed so standalone CLI re-checks can verify vocal_over too,
        // or clean up failed temporary files!
        if !verdict.passed {
            for tf in tmp_files {
                let _ = fs::remove_file(tf);
            }
            let _ = fs::remove_file(&wav_path);
        }

        Ok((wav_path, plan_path, verdict_path, verdict))
    }

    /// Parse `voc2_{hash}_{s0_ds}_{s1_ds}.f32` or legacy `voc_{hash}_{s0_s}_{s1_s}.f32` filenames
    /// to reuse any cached stem window that completely covers `[want0 .. want1]`.
    fn find_covering_a_vocal_on_disk(hash_short: &str, want0: f64, want1: f64) -> Option<(PathBuf, f64, f64)> {
        let mut best: Option<(PathBuf, f64, f64, f64)> = None;
        for (dir, prefix, scale) in [
            (STEM_CACHE_DIR.as_str(), format!("voc2_{hash_short}_"), 0.1_f64),
            (STEM_DIR.as_str(), format!("voc_{hash_short}_"), 1.0_f64),
        ] {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for ent in rd.flatten() {
                let fname = ent.file_name().to_string_lossy().to_string();
                if !fname.starts_with(&prefix) || !fname.ends_with(".f32") {
                    continue;
                }
                let stem = &fname[prefix.len()..fname.len() - 4];
                let Some((a_s, b_s)) = stem.split_once('_') else { continue };
                let (Ok(v0), Ok(v1)) = (a_s.parse::<u64>(), b_s.parse::<u64>()) else { continue };
                let s0 = (v0 as f64) * scale;
                let s1 = (v1 as f64) * scale;
                if s0 <= want0 + 0.02 && s1 >= want1 - 0.02 {
                    let span = s1 - s0;
                    if best.as_ref().map(|b| span < b.3).unwrap_or(true) {
                        best = Some((ent.path(), s0, s1, span));
                    }
                }
            }
        }
        best.map(|(p, s0, s1, _)| (p, s0, s1))
    }

    fn find_covering_b_stems_on_disk(hash_short: &str, want0: f64, want1: f64) -> Option<(PathBuf, f64, f64)> {
        let mut best: Option<(PathBuf, f64, f64, f64)> = None;
        for (dir, prefix, scale) in [
            (STEM_CACHE_DIR.as_str(), format!("b2_{hash_short}_"), 0.1_f64),
            (STEM_DIR.as_str(), format!("b_{hash_short}_"), 1.0_f64),
        ] {
            let Ok(rd) = fs::read_dir(dir) else { continue };
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_dir() {
                    continue;
                }
                let fname = ent.file_name().to_string_lossy().to_string();
                if !fname.starts_with(&prefix) {
                    continue;
                }
                let stem = &fname[prefix.len()..];
                let Some((a_s, b_s)) = stem.split_once('_') else { continue };
                let (Ok(v0), Ok(v1)) = (a_s.parse::<u64>(), b_s.parse::<u64>()) else { continue };
                let s0 = (v0 as f64) * scale;
                let s1 = (v1 as f64) * scale;
                if s0 <= want0 + 0.02 && s1 >= want1 - 0.02 {
                    let complete = ["vocals.f32", "drums.f32", "bass.f32", "other.f32"]
                        .iter()
                        .all(|f| p.join(f).exists());
                    if complete {
                        let span = s1 - s0;
                        if best.as_ref().map(|b| span < b.3).unwrap_or(true) {
                            best = Some((p, s0, s1, span));
                        }
                    }
                }
            }
        }
        best.map(|(p, s0, s1, _)| (p, s0, s1))
    }

    fn lookup_cached_a_vocals_fast(
        &self,
        hash_short: &str,
        want0: f64,
        want1: f64,
    ) -> Option<(Arc<Vec<[f32; 2]>>, f64)> {
        if let Ok(map) = self.a_voc_ram.read() {
            if let Some(segs) = map.get(hash_short) {
                for (s0, s1, buf) in segs {
                    if *s0 <= want0 + 0.02 && *s1 >= want1 - 0.02 {
                        return Some((Arc::clone(buf), *s0));
                    }
                }
            }
        }
        if let Some((path, s0, s1)) = Self::find_covering_a_vocal_on_disk(hash_short, want0, want1) {
            if let Ok(v) = audio::read_f32(&path) {
                let arc = Arc::new(v);
                self.cache_a_voc_ram(hash_short, s0, s1, Arc::clone(&arc));
                return Some((arc, s0));
            }
        }
        None
    }

    fn lookup_cached_b_stems_fast(
        &self,
        hash_short: &str,
        want0: f64,
        want1: f64,
    ) -> Option<(Arc<BStems>, f64)> {
        if let Ok(map) = self.b_stems_ram.read() {
            if let Some(segs) = map.get(hash_short) {
                for (s0, s1, stems) in segs {
                    if *s0 <= want0 + 0.02 && *s1 >= want1 - 0.02 {
                        return Some((Arc::clone(stems), *s0));
                    }
                }
            }
        }
        if let Some((dir, s0, s1)) = Self::find_covering_b_stems_on_disk(hash_short, want0, want1) {
            let (voc, drm, bas, oth) = std::thread::scope(|s| {
                let hv = s.spawn(|| audio::read_f32(&dir.join("vocals.f32")));
                let hd = s.spawn(|| audio::read_f32(&dir.join("drums.f32")));
                let hb = s.spawn(|| audio::read_f32(&dir.join("bass.f32")));
                let ho = s.spawn(|| audio::read_f32(&dir.join("other.f32")));
                (
                    hv.join().ok().and_then(|r| r.ok()),
                    hd.join().ok().and_then(|r| r.ok()),
                    hb.join().ok().and_then(|r| r.ok()),
                    ho.join().ok().and_then(|r| r.ok()),
                )
            });
            if let (Some(vocals), Some(drums), Some(bass), Some(other)) = (voc, drm, bas, oth) {
                let arc = Arc::new(BStems {
                    vocals,
                    drums,
                    bass,
                    other,
                });
                self.cache_b_stems_ram(hash_short, s0, s1, Arc::clone(&arc));
                return Some((arc, s0));
            }
        }
        None
    }

    fn cache_a_voc_ram(&self, hash_short: &str, s0: f64, s1: f64, data: Arc<Vec<[f32; 2]>>) {
        if let Ok(mut map) = self.a_voc_ram.write() {
            if map.len() >= MAX_RAM_STEM_TRACKS && !map.contains_key(hash_short) {
                if let Some(k) = map.keys().next().cloned() {
                    map.remove(&k);
                }
            }
            let entry = map.entry(hash_short.to_string()).or_default();
            entry.retain(|(es0, es1, _)| !(*es0 >= s0 - 0.02 && *es1 <= s1 + 0.02));
            entry.push((s0, s1, data));
        }
    }

    fn cache_b_stems_ram(&self, hash_short: &str, s0: f64, s1: f64, data: Arc<BStems>) {
        if let Ok(mut map) = self.b_stems_ram.write() {
            if map.len() >= MAX_RAM_STEM_TRACKS && !map.contains_key(hash_short) {
                if let Some(k) = map.keys().next().cloned() {
                    map.remove(&k);
                }
            }
            let entry = map.entry(hash_short.to_string()).or_default();
            entry.retain(|(es0, es1, _)| !(*es0 >= s0 - 0.02 && *es1 <= s1 + 0.02));
            entry.push((s0, s1, data));
        }
    }

    /// Returns `(a_vocals_arc, actual_sep0_sec)` using RAM cache -> persistent `stems_cache/`/`stems/`
    /// overlapping window reuse -> BS-RoFormer-1296 GPU separation (deduplicated across concurrent threads!).
    fn ensure_a_vocals(
        &self,
        a: &TrackAnalysis,
        a_sep0: f64,
        a_sep1: f64,
        gen: u64,
        is_prewarm: bool,
    ) -> Result<(Arc<Vec<[f32; 2]>>, f64), String> {
        let hash_a_short = &a.content_hash[..16.min(a.content_hash.len())];
        if let Some(hit) = self.lookup_cached_a_vocals_fast(hash_a_short, a_sep0, a_sep1) {
            return Ok(hit);
        }
        if self.is_cancelled(gen, is_prewarm) {
            return Err("cancelled during Track A vocal separation".to_string());
        }

        let s0_ds = (a_sep0 * 10.0).round() as u64;
        let s1_ds = (a_sep1 * 10.0).round() as u64;
        let lock_key = format!("a_{hash_a_short}_{s0_ds}_{s1_ds}");
        let mtx = self.inflight_lock(&lock_key);
        let _guard = mtx.lock().map_err(|e| e.to_string())?;

        // Re-check cache after acquiring inflight lock (another worker may have just finished it!)
        if let Some(hit) = self.lookup_cached_a_vocals_fast(hash_a_short, a_sep0, a_sep1) {
            return Ok(hit);
        }
        if self.is_cancelled(gen, is_prewarm) {
            return Err("cancelled during Track A vocal separation".to_string());
        }

        let a_voc_cache = PathBuf::from(STEM_CACHE_DIR.as_str()).join(format!(
            "voc2_{hash_a_short}_{s0_ds}_{s1_ds}.f32"
        ));
        let a_sep_win = audio::decode_window(Path::new(&a.canonical_path), a_sep0, a_sep1)?;
        let actual_s0 = a_sep_win.start_sec;
        let tmp_in = PathBuf::from(STEM_DIR.as_str()).join(format!(
            "_in_a_{hash_a_short}_{gen}_{}.f32",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        audio::write_f32_atomic(&tmp_in, &a_sep_win.samples)?;
        let prio = if is_prewarm { 1 } else { 0 };
        let ok = self
            .gpu
            .separate_vocals_only_prio(&tmp_in, &a_voc_cache, a_sep_win.samples.len(), gen, prio);
        let _ = fs::remove_file(&tmp_in);
        if !ok? {
            return Err("cancelled during Track A vocal separation".to_string());
        }
        let v = Arc::new(audio::read_f32(&a_voc_cache)?);
        self.cache_a_voc_ram(hash_a_short, actual_s0, a_sep1, Arc::clone(&v));
        Ok((v, actual_s0))
    }

    /// Returns `(b_stems_arc, actual_sep0_sec)` using RAM cache -> persistent `stems_cache/`/`stems/`
    /// overlapping window reuse -> BS-RoFormer-1296 + 3-model batched htdemucs_ft on GPU!
    fn ensure_b_stems(
        &self,
        b: &TrackAnalysis,
        b_sep0: f64,
        b_sep1: f64,
        gen: u64,
        is_prewarm: bool,
    ) -> Result<(Arc<BStems>, f64), String> {
        let hash_b_short = &b.content_hash[..16.min(b.content_hash.len())];
        if let Some(hit) = self.lookup_cached_b_stems_fast(hash_b_short, b_sep0, b_sep1) {
            return Ok(hit);
        }
        if self.is_cancelled(gen, is_prewarm) {
            return Err("cancelled during Track B stem separation".to_string());
        }

        let s0_ds = (b_sep0 * 10.0).round() as u64;
        let s1_ds = (b_sep1 * 10.0).round() as u64;
        let lock_key = format!("b_{hash_b_short}_{s0_ds}_{s1_ds}");
        let mtx = self.inflight_lock(&lock_key);
        let _guard = mtx.lock().map_err(|e| e.to_string())?;

        if let Some(hit) = self.lookup_cached_b_stems_fast(hash_b_short, b_sep0, b_sep1) {
            return Ok(hit);
        }
        if self.is_cancelled(gen, is_prewarm) {
            return Err("cancelled during Track B stem separation".to_string());
        }

        let b_stem_dir = PathBuf::from(STEM_CACHE_DIR.as_str()).join(format!(
            "b2_{hash_b_short}_{s0_ds}_{s1_ds}"
        ));
        let b_sep_win = audio::decode_window(Path::new(&b.canonical_path), b_sep0, b_sep1)?;
        let actual_s0 = b_sep_win.start_sec;
        let tmp_in = PathBuf::from(STEM_DIR.as_str()).join(format!(
            "_in_b_{hash_b_short}_{gen}_{}.f32",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        audio::write_f32_atomic(&tmp_in, &b_sep_win.samples)?;
        let prio = if is_prewarm { 1 } else { 0 };
        let ok = self
            .gpu
            .separate_track_b_stems_prio(&tmp_in, &b_stem_dir, b_sep_win.samples.len(), gen, prio);
        let _ = fs::remove_file(&tmp_in);
        if !ok? {
            return Err("cancelled during Track B stem separation".to_string());
        }
        let (voc, drm, bas, oth) = std::thread::scope(|s| {
            let hv = s.spawn(|| audio::read_f32(&b_stem_dir.join("vocals.f32")));
            let hd = s.spawn(|| audio::read_f32(&b_stem_dir.join("drums.f32")));
            let hb = s.spawn(|| audio::read_f32(&b_stem_dir.join("bass.f32")));
            let ho = s.spawn(|| audio::read_f32(&b_stem_dir.join("other.f32")));
            (
                hv.join().unwrap_or_else(|_| Err("read b vocals panicked".to_string())),
                hd.join().unwrap_or_else(|_| Err("read b drums panicked".to_string())),
                hb.join().unwrap_or_else(|_| Err("read b bass panicked".to_string())),
                ho.join().unwrap_or_else(|_| Err("read b other panicked".to_string())),
            )
        });
        let stems = Arc::new(BStems {
            vocals: voc?,
            drums: drm?,
            bass: bas?,
            other: oth?,
        });
        self.cache_b_stems_ram(hash_b_short, actual_s0, b_sep1, Arc::clone(&stems));
        Ok((stems, actual_s0))
    }

    /// Exact mirror of `dsp::slice_from` so pre-stretch cache keys match `dsp::render_*` bit-for-bit!
    #[inline]
    fn slice_from_exact(win: &[[f32; 2]], win_start: f64, t_start: f64, dur: f64) -> Vec<[f32; 2]> {
        let len = (dur * audio::SR_F64).round().max(64.0) as usize;
        dsp::place_buf(win, win_start - t_start, len)
    }

    /// Exact lossless pre-check of Track A's vocal exit gap & vocal presence for `(a_t0, bars)`.
    /// Stretches ONLY `a_v_clip` (which populates `rubberband.rs`'s bit-exact LRU cache for
    /// `dsp::render_vocal_over`!) and rejects candidates that `render_vocal_over` would reject
    /// BEFORE separating Track B stems or stretching 6-7 other stems!
    #[allow(clippy::too_many_arguments)]
    fn precheck_a_vocal_exit(
        a: &TrackAnalysis,
        b_bpm: f64,
        a_t0: f64,
        b_bpm_eff: f64,
        blend_bars: usize,
        a_vocals: &[[f32; 2]],
        a_voc_start: f64,
    ) -> Result<(), String> {
        let grid = build_glide_grid(a.bpm, b_bpm_eff, blend_bars);
        let a_src_beats = build_source_beat_list(&a.beats, a_t0, grid.total_beats, a.bpm, 1.0);
        let bar_a = 240.0 / a.bpm.max(50.0);
        let bar_b = 240.0 / b_bpm.max(50.0);
        let leadin_bars = if bar_a >= 1.60 { 1 } else { 2 };
        let tail_bars = if bar_b >= 1.80 { 1 } else { 2 };
        let leadin_dur = (leadin_bars as f64) * bar_a;
        let tail_dur = ((tail_bars as f64) * bar_b).max(2.00);
        let a_t_enter = (a_t0 - leadin_dur).max(0.0);
        let t0 = a_t0 - a_t_enter;
        let blend_dur = grid.blend_dur;
        let t_handoff = t0 + blend_dur;
        let total_dur = t_handoff + tail_dur;
        let n = (total_dur * audio::SR_F64).round() as usize;
        let s_t0 = ((t0 * audio::SR_F64).round() as usize).min(n);

        // Matches `render_vocal_over` line 1326: a_master_start = (a_t0 - leadin_dur - 0.1).max(0.0)
        let a_master_start = (a_t0 - leadin_dur - 0.1).max(0.0);
        let pre_pad = (a_t0 - a_master_start)
            .min(a_t0 - a_voc_start)
            .clamp(0.0, 0.50);
        let a_span_src = (a_src_beats.last().copied().unwrap_or(a_t0 + blend_dur) - a_t0)
            .max(blend_dur * 0.85)
            + 1.0;
        let a_v_clip = Self::slice_from_exact(a_vocals, a_voc_start, a_t0 - pre_pad, pre_pad + a_span_src);

        let a_max_beat_drift = a_src_beats
            .iter()
            .zip(grid.beat_times.iter())
            .map(|(&sb, &tb)| ((sb - a_t0) - tb).abs())
            .fold(0.0f64, f64::max);
        let a_bypass_rb = grid.glide_pct_per_bar < 0.05 && a_max_beat_drift < 0.020;

        let a_voc_str = if a_bypass_rb {
            a_v_clip
        } else {
            rubberband::rb_map_to_glide_grid(
                &a_v_clip,
                a_t0 - pre_pad,
                &a_src_beats,
                &grid.beat_times,
                pre_pad,
                1.0,
                0.0,
                true,
                true,
            )
        };
        let a_v_raw = dsp::place_buf(&a_voc_str, t0 - pre_pad, n);
        let t_min_exit = (t0 + 1.5 * bar_a).min(t_handoff - 0.70);
        let t_max_exit = (t_handoff - 0.14).max(t_min_exit + 0.10);
        let (t_exit, _) = dsp::find_verified_vocal_exit(&a_v_raw, t0, t_min_exit, t_max_exit)?;
        let s_exit = ((t_exit * audio::SR_F64).round() as usize).min(n);
        let a_voc_phrase_rms = dsp::rms_stereo(&a_v_raw[s_t0..s_exit.max(s_t0 + 1)]);
        let a_voc_phrase_db = 20.0 * (a_voc_phrase_rms + 1e-12).log10();
        if a_voc_phrase_db < -32.0 {
            return Err(format!(
                "Track A vocal too quiet in blend window ({:.1} dBFS)",
                a_voc_phrase_db
            ));
        }

        // Exact mirror of gate::verify_bridge_wav Check 10 (`onset_pocket_lock`):
        // Depends ONLY on `a_v_raw`, `t0`, `t_exit`, `t_handoff`, `b_bpm` — ZERO dependence on Track B!
        // Rejecting guaranteed onset_pocket_lock failures here avoids separating/stretching Track B!
        let gate_rms = |sl: &[[f32; 2]]| -> f64 {
            if sl.is_empty() {
                return 0.0;
            }
            let mut sum = 0.0f64;
            for &[l, r] in sl {
                sum += (l as f64) * (l as f64) + (r as f64) * (r as f64);
            }
            (sum / (2.0 * sl.len() as f64)).sqrt()
        };
        let span_dur = (t_exit - t0).max(0.0);
        let hop_cov = 0.100_f64;
        let win_cov = (hop_cov * audio::SR_F64) as usize;
        let mut active_cnt = 0usize;
        let mut total_cnt = 0usize;
        let mut cur_gap = 0.0f64;
        let mut max_gap = 0.0f64;
        let mut t = t0;
        let t_cov_end = (t_exit - 0.15).max(t0);
        while t + hop_cov <= t_cov_end {
            let i0 = (t * audio::SR_F64).round() as isize;
            let db = if i0 >= 0 && (i0 as usize) + win_cov <= a_v_raw.len() {
                20.0 * (gate_rms(&a_v_raw[i0 as usize..(i0 as usize) + win_cov]) + 1e-12).log10()
            } else {
                -90.0
            };
            if db > -32.0 {
                active_cnt += 1;
                cur_gap = 0.0;
            } else {
                cur_gap += hop_cov;
                if cur_gap > max_gap {
                    max_gap = cur_gap;
                }
            }
            total_cnt += 1;
            t += hop_cov;
        }
        let cov_frac = if total_cnt > 0 {
            active_cnt as f64 / total_cnt as f64
        } else {
            1.0
        };
        let blend_span = (t_handoff - t0).max(0.5);
        let trailing_empty_sec = (t_handoff - t_exit).max(0.0);
        let eff_bpm = b_bpm.clamp(65.0, 175.0);
        let bar_sec = 240.0 / eff_bpm;
        if span_dur >= 1.5 && cov_frac < 0.45 {
            return Err(format!(
                "onset_pocket_lock precheck: sparse vocal coverage {:.0}% < 45%",
                cov_frac * 100.0
            ));
        }
        if max_gap > (1.35 * bar_sec).max(2.3) {
            return Err(format!(
                "onset_pocket_lock precheck: empty vocal hole {:.2}s > {:.2}s",
                max_gap,
                (1.35 * bar_sec).max(2.3)
            ));
        }
        if blend_span > 5.0 && trailing_empty_sec > (2.15 * bar_sec).max(4.2) {
            return Err(format!(
                "onset_pocket_lock precheck: too many empty bars after vocal exit ({:.2}s > {:.2}s)",
                trailing_empty_sec,
                (2.15 * bar_sec).max(4.2)
            ));
        }

        let hop_ons = 0.010_f64;
        let win_ons = (0.025 * audio::SR_F64) as usize;
        let mut env_vals: Vec<f64> = Vec::new();
        let mut tt = t0;
        while tt + 0.025 <= t_exit {
            let i0 = (tt * audio::SR_F64).round() as isize;
            let r = if i0 >= 0 && (i0 as usize) + win_ons <= a_v_raw.len() {
                gate_rms(&a_v_raw[i0 as usize..(i0 as usize) + win_ons])
            } else {
                0.0
            };
            env_vals.push((r + 1e-6).ln());
            tt += hop_ons;
        }
        let mut flux: Vec<f64> = Vec::with_capacity(env_vals.len());
        for i in 0..env_vals.len() {
            let d = if i > 0 {
                (env_vals[i] - env_vals[i - 1]).max(0.0)
            } else {
                0.0
            };
            flux.push(d);
        }
        let mut onset_times: Vec<f64> = Vec::new();
        if flux.len() >= 10 {
            let mean = flux.iter().sum::<f64>() / flux.len() as f64;
            let var = flux.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / flux.len() as f64;
            let thresh = mean + 1.15 * var.sqrt();
            let mut last_pk = -1.0f64;
            for i in 2..(flux.len() - 2) {
                if flux[i] > thresh && flux[i] >= flux[i - 1] && flux[i] >= flux[i + 1] {
                    let t_pk = t0 + (i as f64) * hop_ons;
                    if t_pk - last_pk >= 0.11 {
                        onset_times.push(t_pk);
                        last_pk = t_pk;
                    }
                }
            }
        }
        let beat_s = 60.0 / eff_bpm;
        let sub_step = if eff_bpm < 95.0 { beat_s * 0.25 } else { beat_s * 0.50 };
        let mut phase_errs_ms: Vec<f64> = onset_times
            .iter()
            .map(|&to| {
                let rel = (to - t0).max(0.0);
                let rem = rel % sub_step;
                let dist = rem.min(sub_step - rem);
                dist * 1000.0
            })
            .collect();
        phase_errs_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med_err_ms = if phase_errs_ms.is_empty() {
            0.0
        } else {
            phase_errs_ms[phase_errs_ms.len() / 2]
        };
        let max_allowed_ms = (0.082 * beat_s * 1000.0).clamp(42.0, 60.0);
        if phase_errs_ms.len() >= 8 && med_err_ms > max_allowed_ms {
            return Err(format!(
                "onset_pocket_lock precheck: vocal off-pocket median {:.1}ms > {:.1}ms ({} onsets)",
                med_err_ms,
                max_allowed_ms,
                phase_errs_ms.len()
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn try_vocal_over_with_stems(
        &self,
        a: &TrackAnalysis,
        b: &TrackAnalysis,
        a_t0: f64,
        b_t_post: f64,
        b_t0: f64,
        b_bpm_eff: f64,
        oct_mult: f64,
        blend_bars: usize,
        b_shift_st: i32,
        use_b_harmonics: bool,
        a_vocals: &[[f32; 2]],
        a_sep0: f64,
        b_stems: &(&[[f32; 2]], &[[f32; 2]], &[[f32; 2]], &[[f32; 2]], f64),
    ) -> Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String> {
        let key = bridge_cache_key(&a.content_hash, &b.content_hash, a_t0, b_t_post, "vocal_over", blend_bars);
        let grid = build_glide_grid(a.bpm, b_bpm_eff, blend_bars);
        let a_src_beats = build_source_beat_list(&a.beats, a_t0, grid.total_beats, a.bpm, 1.0);
        let b_src_beats = build_source_beat_list(&b.beats, b_t0, grid.total_beats, b.bpm, oct_mult);

        let bar_a = 240.0 / a.bpm.max(50.0);
        let bar_b = 240.0 / b.bpm.max(50.0);
        let leadin_dur = if bar_a >= 1.60 { bar_a } else { 2.0 * bar_a };
        let tail_dur = (if bar_b >= 1.80 { bar_b } else { 2.0 * bar_b }).max(2.00);
        let a_span_end = a_src_beats.last().copied().unwrap_or(a_t0 + grid.blend_dur) + 1.5;

        // Decode Track A and Track B master windows concurrently (usually <0.1ms RAM cache hits!)
        let (a_m_res, b_m_res) = std::thread::scope(|s| {
            let ha = s.spawn(|| {
                audio::decode_window(
                    Path::new(&a.canonical_path),
                    (a_t0 - leadin_dur - 0.1).max(0.0),
                    a_span_end.min(a.duration),
                )
            });
            let hb = s.spawn(|| {
                audio::decode_window(
                    Path::new(&b.canonical_path),
                    (b_t_post - 0.1).max(0.0),
                    (b_t_post + tail_dur + 0.2).min(b.duration),
                )
            });
            (
                ha.join().unwrap_or_else(|_| Err("decode A panicked".to_string())),
                hb.join().unwrap_or_else(|_| Err("decode B panicked".to_string())),
            )
        });
        let a_m_win = a_m_res?;
        let b_m_win = b_m_res?;

        let (b_voc, b_drm, b_bas, b_oth, b_sep0) = *b_stems;

        // Pre-warm all 6-8 RubberBand R3 stem stretches IN PARALLEL across CPU cores!
        // Populates `rubberband.rs`'s bit-exact LRU cache so `dsp::render_vocal_over`'s
        // sequential calls all hit RAM in <0.2ms (6x-8x speedup, 100% bit-identical output!).
        let blend_dur = grid.blend_dur;
        let pre_pad = (a_t0 - a_m_win.start_sec)
            .min(a_t0 - a_sep0)
            .clamp(0.0, 0.50);
        let a_span_src = (a_src_beats.last().copied().unwrap_or(a_t0 + blend_dur) - a_t0)
            .max(blend_dur * 0.85)
            + 1.0;
        let a_m_clip = Self::slice_from_exact(&a_m_win.samples, a_m_win.start_sec, a_t0 - pre_pad, pre_pad + a_span_src);
        let a_v_clip = Self::slice_from_exact(a_vocals, a_sep0, a_t0 - pre_pad, pre_pad + a_span_src);
        let mut a_i_clip = Vec::with_capacity(a_m_clip.len());
        for i in 0..a_m_clip.len() {
            let v = a_v_clip.get(i).copied().unwrap_or([0.0, 0.0]);
            a_i_clip.push([a_m_clip[i][0] - v[0], a_m_clip[i][1] - v[1]]);
        }
        let a_max_beat_drift = a_src_beats
            .iter()
            .zip(grid.beat_times.iter())
            .map(|(&sb, &tb)| ((sb - a_t0) - tb).abs())
            .fold(0.0f64, f64::max);
        let a_bypass_rb = grid.glide_pct_per_bar < 0.05 && a_max_beat_drift < 0.020;

        let b_span_src = (b_t_post - b_t0).max(blend_dur * 0.85) + 1.0;
        let b_v_clip = Self::slice_from_exact(b_voc, b_sep0, b_t0, b_span_src);
        let b_d_clip = Self::slice_from_exact(b_drm, b_sep0, b_t0, b_span_src);
        let b_b_clip = Self::slice_from_exact(b_bas, b_sep0, b_t0, b_span_src);
        let b_o_clip = Self::slice_from_exact(b_oth, b_sep0, b_t0, b_span_src);
        let b_shift = if use_b_harmonics {
            b_shift_st.clamp(-2, 2)
        } else {
            0
        };

        std::thread::scope(|s| {
            if !a_bypass_rb {
                s.spawn(|| {
                    let _ = rubberband::rb_map_to_glide_grid(
                        &a_v_clip,
                        a_t0 - pre_pad,
                        &a_src_beats,
                        &grid.beat_times,
                        pre_pad,
                        1.0,
                        0.0,
                        true,
                        true,
                    );
                });
                s.spawn(|| {
                    let _ = rubberband::rb_map_to_glide_grid(
                        &a_i_clip,
                        a_t0 - pre_pad,
                        &a_src_beats,
                        &grid.beat_times,
                        pre_pad,
                        1.0,
                        0.0,
                        false,
                        true,
                    );
                });
            }
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &b_v_clip,
                    b_t0,
                    &b_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    true,
                    false,
                );
            });
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &b_d_clip,
                    b_t0,
                    &b_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            });
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &b_b_clip,
                    b_t0,
                    &b_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            });
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &b_o_clip,
                    b_t0,
                    &b_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            });
            if b_shift != 0 {
                s.spawn(|| {
                    let _ = rubberband::rb_map_to_glide_grid(
                        &b_b_clip,
                        b_t0,
                        &b_src_beats,
                        &grid.beat_times,
                        0.0,
                        1.0,
                        b_shift as f64,
                        false,
                        true,
                    );
                });
                s.spawn(|| {
                    let _ = rubberband::rb_map_to_glide_grid(
                        &b_o_clip,
                        b_t0,
                        &b_src_beats,
                        &grid.beat_times,
                        0.0,
                        1.0,
                        b_shift as f64,
                        false,
                        true,
                    );
                });
            }
        });

        let rendered = dsp::render_vocal_over(&VocalOverInput {
            a_master: &a_m_win.samples,
            a_master_start: a_m_win.start_sec,
            a_vocals,
            a_voc_start: a_sep0,
            b_master: &b_m_win.samples,
            b_master_start: b_m_win.start_sec,
            b_vocals: b_voc,
            b_drums: b_drm,
            b_bass: b_bas,
            b_other: b_oth,
            b_stems_start: b_sep0,
            a_t0,
            b_t0,
            b_t_post,
            a_bpm: a.bpm,
            b_bpm: b.bpm,
            b_harmonic_shift_st: b_shift_st,
            use_b_harmonics,
            a_src_beats: &a_src_beats,
            b_src_beats: &b_src_beats,
            grid: &grid,
        })?;

        let (wav_p, plan_p, verd_p, verdict) = self.write_and_gate(&key, &rendered, a, b)?;
        if verdict.passed {
            Ok((key, rendered, wav_p, plan_p, verd_p, verdict))
        } else {
            Err(format!("gate failed: {}", verdict.failures.join(" | ")))
        }
    }

    fn try_bass_swap(
        &self,
        a: &TrackAnalysis,
        b: &TrackAnalysis,
        a_t0: f64,
        b_t_post: f64,
        b_t0: f64,
        b_bpm_eff: f64,
        oct_mult: f64,
        blend_bars: usize,
    ) -> Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String> {
        let key = bridge_cache_key(
            &a.content_hash,
            &b.content_hash,
            a_t0,
            b_t_post,
            "bass_swap_blend",
            blend_bars,
        );
        let grid = build_glide_grid(a.bpm, b_bpm_eff, blend_bars);
        let a_src_beats = build_source_beat_list(&a.beats, a_t0, grid.total_beats, a.bpm, 1.0);
        let b_src_beats = build_source_beat_list(&b.beats, b_t0, grid.total_beats, b.bpm, oct_mult);

        // Enforce Fable 5.2 rule: Bass-Swap Blend requires AT MOST ONE active vocal during the blend!
        // Uses fast in-memory / persistent stem cache instead of re-reading .f32 files from disk!
        let hash_a_short = &a.content_hash[..16.min(a.content_hash.len())];
        let hash_b_short = &b.content_hash[..16.min(b.content_hash.len())];
        let a_span_end = a_src_beats.last().copied().unwrap_or(a_t0 + grid.blend_dur) + 0.5;
        let a_hit = self.lookup_cached_a_vocals_fast(hash_a_short, a_t0, a_span_end.min(a.duration));
        let b_hit = self.lookup_cached_b_stems_fast(hash_b_short, b_t0, b_t_post.min(b.duration));

        if let (Some((av, a_sep0)), Some((bst, b_sep0))) = (a_hit, b_hit) {
            let active_frac = |buf: &[[f32; 2]], start_off: f64, t_start: f64, dur: f64| -> f64 {
                let step = (0.10 * audio::SR_F64) as usize;
                let mut active = 0usize;
                let mut total = 0usize;
                let mut t = t_start;
                while t < t_start + dur {
                    let i0 = ((t - start_off) * audio::SR_F64).round() as isize;
                    if i0 >= 0 && (i0 as usize) + step <= buf.len() {
                        let seg = &buf[i0 as usize..(i0 as usize) + step];
                        let mut s2 = 0.0f64;
                        for f in seg {
                            let m = 0.5 * (f[0] + f[1]) as f64;
                            s2 += m * m;
                        }
                        let db = 20.0 * ((s2 / step as f64).sqrt() + 1e-12).log10();
                        if db > -30.0 {
                            active += 1;
                        }
                        total += 1;
                    }
                    t += 0.10;
                }
                if total == 0 { 0.0 } else { active as f64 / total as f64 }
            };
            let af = active_frac(&av, a_sep0, a_t0, grid.blend_dur);
            let bf = active_frac(&bst.vocals, b_sep0, b_t0, (b_t_post - b_t0).max(1.0));
            if af > 0.25 && bf > 0.25 {
                return Err(format!(
                    "dual-vocal clash blocked in bass_swap_blend (A vocal={:.0}%, B vocal={:.0}%)",
                    af * 100.0,
                    bf * 100.0
                ));
            }
        } else {
            // Section-level vocal ratio check when stems aren't cached
            let sec_voc = |tr: &TrackAnalysis, t: f64| -> f64 {
                tr.sections
                    .iter()
                    .min_by(|x, y| (x.t - t).abs().partial_cmp(&(y.t - t).abs()).unwrap())
                    .map(|s| s.vocal_ratio)
                    .unwrap_or(0.0)
            };
            let av = sec_voc(a, a_t0);
            let bv = sec_voc(b, b_t0);
            if av > 0.30 && bv > 0.30 {
                return Err(format!(
                    "dual-vocal clash blocked in bass_swap_blend (section vocal_ratio A={:.2}, B={:.2})",
                    av, bv
                ));
            }
        }

        let bar_a = 240.0 / a.bpm.max(50.0);
        let bar_b = 240.0 / b.bpm.max(50.0);
        let leadin_dur = if bar_a >= 1.60 { bar_a } else { 2.0 * bar_a };
        let tail_dur = (if bar_b >= 1.80 { bar_b } else { 2.0 * bar_b }).max(2.00);
        let a_end = (a_src_beats.last().copied().unwrap_or(a_t0 + grid.blend_dur) + 1.5).min(a.duration);
        let b_end = (b_t_post + tail_dur + 0.5).min(b.duration);

        let (a_res, b_res) = std::thread::scope(|s| {
            let ha = s.spawn(|| {
                audio::decode_window(
                    Path::new(&a.canonical_path),
                    (a_t0 - leadin_dur - 0.1).max(0.0),
                    a_end,
                )
            });
            let hb = s.spawn(|| {
                audio::decode_window(
                    Path::new(&b.canonical_path),
                    (b_t0 - 0.2).max(0.0),
                    b_end,
                )
            });
            (
                ha.join().unwrap_or_else(|_| Err("decode A panicked".to_string())),
                hb.join().unwrap_or_else(|_| Err("decode B panicked".to_string())),
            )
        });
        let a_win = a_res?;
        let b_win = b_res?;

        // Pre-warm both A and B RubberBand stretches in parallel!
        let blend_dur = grid.blend_dur;
        let a_span_src = (a_src_beats.last().copied().unwrap_or(a_t0 + blend_dur) - a_t0)
            .max(blend_dur * 0.85)
            + 1.0;
        let b_span_src = (b_t_post - b_t0).max(blend_dur * 0.85) + 1.0;
        let a_clip = Self::slice_from_exact(&a_win.samples, a_win.start_sec, a_t0, a_span_src);
        let b_clip = Self::slice_from_exact(&b_win.samples, b_win.start_sec, b_t0, b_span_src);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &a_clip,
                    a_t0,
                    &a_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            });
            s.spawn(|| {
                let _ = rubberband::rb_map_to_glide_grid(
                    &b_clip,
                    b_t0,
                    &b_src_beats,
                    &grid.beat_times,
                    0.0,
                    1.0,
                    0.0,
                    false,
                    true,
                );
            });
        });

        let rendered = dsp::render_bass_swap_blend(&BassSwapInput {
            a_win: &a_win.samples,
            a_win_start: a_win.start_sec,
            b_win: &b_win.samples,
            b_win_start: b_win.start_sec,
            a_t0,
            b_t0,
            b_t_post,
            a_bpm: a.bpm,
            b_bpm: b.bpm,
            a_src_beats: &a_src_beats,
            b_src_beats: &b_src_beats,
            grid: &grid,
        });

        let (wav_p, plan_p, verd_p, verdict) = self.write_and_gate(&key, &rendered, a, b)?;
        if verdict.passed {
            Ok((key, rendered, wav_p, plan_p, verd_p, verdict))
        } else {
            Err(format!("gate failed: {}", verdict.failures.join(" | ")))
        }
    }

    fn try_filter_wash(
        &self,
        a: &TrackAnalysis,
        b: &TrackAnalysis,
        a_t0: f64,
        b_t_drop: f64,
        b_t_post: f64,
    ) -> Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String> {
        let key = bridge_cache_key(&a.content_hash, &b.content_hash, a_t0, b_t_post, "filter_wash", 4);
        let bar_a = 240.0 / a.bpm.max(50.0);
        let bar_b = 240.0 / b.bpm.max(50.0);
        let leadin_dur = if bar_a >= 1.60 { bar_a } else { 2.0 * bar_a };
        let tail_dur = (if bar_b >= 1.80 { bar_b } else { 2.0 * bar_b }).max(2.00);
        let wash_bars = if bar_a <= 2.35 { 2 } else { 1 };
        let wash_dur = (wash_bars as f64) * bar_a;

        if a_t0 + wash_dur > a.duration - 0.5 {
            return Err("Track A too close to end for 2-bar filter_wash".to_string());
        }

        let a_win = audio::decode_window(
            Path::new(&a.canonical_path),
            (a_t0 - leadin_dur - 0.1).max(0.0),
            (a_t0 + wash_dur + 0.5).min(a.duration),
        )?;
        let b_win = audio::decode_window(
            Path::new(&b.canonical_path),
            (b_t_drop - wash_dur - 0.1).max(0.0),
            (b_t_post + tail_dur + 0.3).min(b.duration),
        )?;

        let rendered = dsp::render_filter_wash(
            &a_win.samples,
            a_win.start_sec,
            &b_win.samples,
            b_win.start_sec,
            a_t0,
            b_t_drop,
            b_t_post,
            a.bpm,
            b.bpm,
        );

        let (wav_p, plan_p, verd_p, verdict) = self.write_and_gate(&key, &rendered, a, b)?;
        if verdict.passed {
            Ok((key, rendered, wav_p, plan_p, verd_p, verdict))
        } else {
            Err(format!("gate failed: {}", verdict.failures.join(" | ")))
        }
    }

    fn try_echo_out(
        &self,
        a: &TrackAnalysis,
        b: &TrackAnalysis,
        a_t0: f64,
        b_t_drop: f64,
        b_t_post: f64,
    ) -> Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String> {
        let key = bridge_cache_key(&a.content_hash, &b.content_hash, a_t0, b_t_post, "echo_out", 0);
        let bar_a = 240.0 / a.bpm.max(50.0);
        let bar_b = 240.0 / b.bpm.max(50.0);
        let leadin_dur = if bar_a >= 1.60 { bar_a } else { 2.0 * bar_a };
        let tail_dur = (if bar_b >= 1.80 { bar_b } else { 2.0 * bar_b }).max(2.00);

        let a_win = audio::decode_window(
            Path::new(&a.canonical_path),
            (a_t0 - leadin_dur - 0.1).max(0.0),
            (a_t0 + 0.5).min(a.duration),
        )?;
        let b_win = audio::decode_window(
            Path::new(&b.canonical_path),
            (b_t_drop - 0.1).max(0.0),
            (b_t_post + tail_dur + 0.3).min(b.duration),
        )?;

        let rendered = dsp::render_echo_out(
            &a_win.samples,
            a_win.start_sec,
            &b_win.samples,
            b_win.start_sec,
            a_t0,
            b_t_drop,
            b_t_post,
            a.bpm,
            b.bpm,
        );

        let (wav_p, plan_p, verd_p, verdict) = self.write_and_gate(&key, &rendered, a, b)?;
        if verdict.passed {
            Ok((key, rendered, wav_p, plan_p, verd_p, verdict))
        } else {
            Err(format!("gate failed: {}", verdict.failures.join(" | ")))
        }
    }

    /// Rank candidate Track A verified downbeats for `echo_out` by cleanest natural bar-end breath/dip
    /// so we NEVER chop Track A mid-word! Evaluates candidates in parallel across CPU threads.
    fn rank_echo_a_candidates(&self, a: &TrackAnalysis, cands: &[f64]) -> Vec<f64> {
        if cands.len() <= 1 {
            return cands.to_vec();
        }
        let bar_a = 240.0 / a.bpm.max(50.0);
        let mut scored: Vec<(f64, f64)> = std::thread::scope(|s| {
            let handles: Vec<_> = cands
                .iter()
                .map(|&t| {
                    s.spawn(move || {
                        let s0 = (t - bar_a - 0.1).max(0.0);
                        let s1 = (t + 0.05).min(a.duration);
                        let dip_db = audio::decode_window(Path::new(&a.canonical_path), s0, s1)
                            .map(|w| dsp::score_bar_end_dip(&w.samples, w.start_sec, t, bar_a))
                            .unwrap_or(0.0);
                        (t, dip_db)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or((0.0, 0.0)))
                .collect()
        });
        scored.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().map(|(t, _)| t).collect()
    }

    /// Clean Deadline-Aware Gated Cascade (`POST /api/prepare`):
    ///   1. Verify Track A & Track B in `analysis.sqlite` (auto-analyzes with Beat This! if missing).
    ///   2. Try Tier 1 (`vocal_over`) when eligible -> verify with `ai-audio-gate`.
    ///   3. Cascade to Tier 2 (`bass_swap_blend`) when eligible -> verify with `ai-audio-gate`.
    ///   4. Cascade to Tier 3 (`echo_out`, universal always-valid fallback) -> verify with `ai-audio-gate`.
    ///   NEVER returns an unverified or failed bridge!
    pub fn prepare_bridge(&self, req: &PrepareRequest, is_prewarm: bool) -> Result<BridgeMeta, String> {
        let t_start = Instant::now();
        let gen = if is_prewarm {
            self.current_generation()
        } else {
            // User prepare preempts any background prewarm!
            let g = self.active_gen.fetch_add(1, Ordering::SeqCst) + 1;
            self.gpu.write_gen_token(g);
            if let Ok(mut q) = self.prewarm_queue.lock() {
                q.clear();
            }
            g
        };

        let a = self.ensure_analyzed(&req.a_path)?;
        let b = self.ensure_analyzed(&req.b_path)?;

        let edge_cocola = self
            .index
            .find_edge(&a.canonical_path, &b.canonical_path)
            .map(|e| e.cocola_both)
            .unwrap_or(0.0);

        let bar_a = 240.0 / a.bpm.max(50.0);
        let leadin_dur = if bar_a >= 1.60 { bar_a } else { 2.0 * bar_a };
        let prelim_compat = evaluate_pair_compatibility(&a, &b, req.a_t0, req.b_t0, edge_cocola);
        let tempo_gap = prelim_compat.tempo_gap;
        let b_bpm_eff = prelim_compat.b_bpm_eff;
        let oct_mult = prelim_compat.oct_mult;
        let default_blend_bars = choose_blend_bars(a.bpm, b_bpm_eff, a.duration, b.duration);
        let tempo_pct = ((b_bpm_eff - a.bpm).abs() / a.bpm.max(40.0)) * 100.0;
        let min_bars_for_glide = (tempo_pct / 0.95).ceil() as usize;

        // Candidate blend lengths: try default (usually 8 bars), plus 4 bars when glide <= 1%/bar
        let mut blend_bars_cands: Vec<usize> = vec![default_blend_bars];
        if default_blend_bars != 4 && min_bars_for_glide <= 4 {
            blend_bars_cands.push(4);
        } else if default_blend_bars == 4 && a.duration > 35.0 && b.duration > 60.0 {
            blend_bars_cands.push(8);
        }
        let max_blend_bars = *blend_bars_cands.iter().max().unwrap_or(&default_blend_bars);
        let approx_blend_a = (max_blend_bars as f64) * bar_a;

        // Build up to 3 verified Track A section downbeat candidates for blend/vocal_over
        let explicit_a_blend = req
            .a_t0
            .filter(|&t| {
                t >= leadin_dur + 0.05
                    && t <= a.duration - approx_blend_a - 1.5
                    && a.downbeats.iter().any(|&db| (db - t).abs() <= 0.025)
            })
            .map(|t| {
                *a.downbeats
                    .iter()
                    .min_by(|x, y| (**x - t).abs().partial_cmp(&(**y - t).abs()).unwrap())
                    .unwrap()
            });

        // Always keep explicit suggested a_t0 FIRST, plus 1 backup verified section anchor
        // (capped at 2 total so cold uncached clicks never run 4 separate GPU stem separations!)
        let a_t0_blend_cands: Vec<f64> = {
            let mut cands = Vec::with_capacity(2);
            if let Some(exp_t) = explicit_a_blend {
                cands.push(exp_t);
            }
            for t in pick_a_section_candidates(&a, req.current_pos_sec, leadin_dur, approx_blend_a + 1.5, 3) {
                if cands.len() < 2 && cands.iter().all(|&prev| (prev - t).abs() >= 2.0) {
                    cands.push(t);
                }
            }
            cands
        };

        // Build verified Track A candidates for wash/echo_out (scored for natural bar-end breath when auto!)
        let explicit_a_echo = req
            .a_t0
            .filter(|&t| {
                t >= leadin_dur + 0.05
                    && t <= a.duration - 2.0
                    && a.downbeats.iter().any(|&db| (db - t).abs() <= 0.025)
            })
            .map(|t| {
                *a.downbeats
                    .iter()
                    .min_by(|x, y| (**x - t).abs().partial_cmp(&(**y - t).abs()).unwrap())
                    .unwrap()
            });

        let a_t0_echo_cands: Vec<f64> = if let Some(exp_t) = explicit_a_echo {
            vec![exp_t]
        } else {
            let raw = pick_a_section_candidates(&a, req.current_pos_sec, leadin_dur, 2.0, 4);
            if raw.is_empty() {
                vec![pick_a_section_anchor(&a, req.current_pos_sec, leadin_dur, 2.0)?]
            } else {
                raw
            }
        };

        // Pick verified Track B Bar-1 drop/chorus downbeat for blend, filter_wash & echo_out
        let bar_b_eff = 240.0 / b_bpm_eff.max(50.0);
        let min_b_post_blend = (max_blend_bars as f64) * bar_b_eff + 0.5;
        let b_t_post_blend = pick_b_drop_anchor(&b, min_b_post_blend)
            .or_else(|_| pick_b_drop_anchor(&b, 4.0 * bar_b_eff + 0.5))
            .ok();
        let b_t_drop_echo = pick_b_drop_anchor(&b, 4.0)?;
        let b_t_post_echo = downbeat_bars_after(&b.downbeats, b_t_drop_echo, 1, b.bpm)
            .filter(|&tp| b.duration < 90.0 || b.duration - tp >= 50.5)
            .unwrap_or(b_t_drop_echo);
        let b_t_post_wash = downbeat_bars_after(&b.downbeats, b_t_drop_echo, 2, b.bpm)
            .filter(|&tp| b.duration < 90.0 || b.duration - tp >= 50.5)
            .unwrap_or(b_t_post_echo);

        // Evaluate full 7-factor compatibility at the actual anchor windows!
        let compat = evaluate_pair_compatibility(
            &a,
            &b,
            a_t0_blend_cands.first().copied().or_else(|| a_t0_echo_cands.first().copied()),
            b_t_post_blend.or(Some(b_t_drop_echo)),
            edge_cocola,
        );
        let b_shift_st = compat.b_shift_st.clamp(-1, 1);
        let clash_st = compat.local_clash_st;

        // Tightened 7-factor eligibility:
        //   - Blends require tempo_gap <= 5% AND compatible vibe/groove/energy
        //   - Vocal-Over strictly capped at <= ±1st (NEVER ±2st synth warble!)
        let blend_eligible = tempo_gap <= 0.05
            && a.bpm_confidence >= 0.45
            && b.bpm_confidence >= 0.45
            && a.beats.len() >= 16
            && b.beats.len() >= 16
            && (compat.vocal_over_ready
                || compat.bass_swap_ready
                || (compat.factors.vibe >= 0.46
                    && compat.factors.groove >= 0.46
                    && compat.factors.energy >= 0.44
                    && compat.factors.lufs_diff_db <= 5.5));

        let vocal_over_eligible = blend_eligible
            && a.bpm_confidence >= 0.55
            && b.bpm_confidence >= 0.55
            && (clash_st <= 1 || compat.vocal_over_ready)
            && compat.factors.harmonic >= 0.54;

        let filter_wash_eligible = compat.filter_wash_ready
            || (compat.factors.vibe >= 0.42 && compat.factors.energy >= 0.40 && tempo_gap <= 0.14);

        let candidate_cache_keys: Vec<String> = {
            let mut ks = Vec::new();
            if blend_eligible {
                if let Some(btp) = b_t_post_blend {
                    if vocal_over_eligible {
                        for &at0 in &a_t0_blend_cands {
                            for &bars in &blend_bars_cands {
                                ks.push(bridge_cache_key(&a.content_hash, &b.content_hash, at0, btp, "vocal_over", bars));
                            }
                        }
                    }
                    for &at0 in &a_t0_blend_cands {
                        ks.push(bridge_cache_key(&a.content_hash, &b.content_hash, at0, btp, "bass_swap_blend", default_blend_bars));
                    }
                }
            }
            if filter_wash_eligible {
                for &at0 in &a_t0_echo_cands {
                    ks.push(bridge_cache_key(&a.content_hash, &b.content_hash, at0, b_t_post_wash, "filter_wash", 4));
                }
            }
            for &at0 in &a_t0_echo_cands {
                ks.push(bridge_cache_key(&a.content_hash, &b.content_hash, at0, b_t_post_echo, "echo_out", 0));
            }
            ks
        };

        // Fast RAM cache check first, then disk fallback (verifies WAV still exists on disk!)
        if let Ok(st) = self.statuses.read() {
            for ck in &candidate_cache_keys {
                if let Some(m) = st.get(ck) {
                    if m.gate_passed && Path::new(&m.bridge_path).exists() {
                        let mut meta = m.clone();
                        meta.build_ms = t_start.elapsed().as_millis() as u64;
                        meta.build_sec = round3(t_start.elapsed().as_secs_f64());
                        return Ok(meta);
                    }
                }
            }
        }
        for ck in &candidate_cache_keys {
            let mp = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.json"));
            let wp = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.wav"));
            if mp.exists() && wp.exists() {
                if let Ok(raw) = fs::read_to_string(&mp) {
                    if let Ok(mut meta) = serde_json::from_str::<BridgeMeta>(&raw) {
                        if meta.gate_passed {
                            meta.build_ms = t_start.elapsed().as_millis() as u64;
                            meta.build_sec = round3(t_start.elapsed().as_secs_f64());
                            self.update_status(meta.clone());
                            return Ok(meta);
                        }
                    }
                }
            }
        }

        if self.is_cancelled(gen, is_prewarm) {
            return Err("cancelled before cascade".to_string());
        }

        // Run the clean 4-Tier Gated Cascade (Vocal-Over -> Bass-Swap -> Filter-Wash -> Echo-Out)!
        let mut cascade_notes: Vec<String> = Vec::new();
        let mut winning: Option<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict)> = None;

        if blend_eligible && !a_t0_blend_cands.is_empty() {
            if let Some(btp) = b_t_post_blend {
                // TIER 1: Vocal-Over Stems across up to 3 Track A section downbeats × {8, 4} bars!
                // Lossless order optimization:
                //   1. Separate Track A vocals FIRST (tight 0.5s quantized window -> 2 chunks instead of 3!)
                //   2. Pre-check Track A's exact vocal exit gap across `blend_bars_cands` IN PARALLEL
                //      (populates RubberBand cache for `a_voc` while skipping impossible candidates!)
                //   3. Lazily separate Track B stems ONCE only when at least one `(at0, bars)` has a valid exit gap!
                //   4. Parallel pre-stretch all 6-8 stems across CPU cores before `dsp::render_vocal_over`!
                if vocal_over_eligible {
                    let use_b_harm = clash_st <= 2;
                    let max_bars_b_native = ((max_blend_bars as f64) / oct_mult).round().max(2.0) as usize;
                    let b_t0_max_opt = downbeat_bars_before(&b.downbeats, btp, max_bars_b_native, b.bpm)
                        .or_else(|| {
                            let min_bars_b = ((4.0) / oct_mult).round().max(2.0) as usize;
                            downbeat_bars_before(&b.downbeats, btp, min_bars_b, b.bpm)
                        });

                    if let Some(b_t0_max) = b_t0_max_opt {
                        // Tightened 0.5s quantized Track B stem window (fits 125-155 BPM 8-bar blends in 2 GPU chunks!)
                        let b_sep0 = (((b_t0_max - 0.10).max(0.0) * 2.0).floor() / 2.0).max(0.0);
                        let b_sep1 = ((((btp + 0.55) * 2.0).ceil()) / 2.0).min(b.duration);
                        let mut b_stems_loaded: Option<(Arc<BStems>, f64)> = None;

                        'voc_outer: for &at0 in &a_t0_blend_cands {
                            if self.is_cancelled(gen, is_prewarm) {
                                return Err("cancelled during vocal_over cascade".to_string());
                            }
                            // Tightened 0.5s quantized Track A vocal window (guarantees pre_pad >= 0.50s + 0.45s R3 tail,
                            // fitting 128-155 BPM 8-bar blends inside 2 BS-RoFormer chunks = ~440ms!)
                            let grid_max = build_glide_grid(a.bpm, b_bpm_eff, max_blend_bars);
                            let a_beats_max = build_source_beat_list(&a.beats, at0, grid_max.total_beats, a.bpm, 1.0);
                            let a_span_end = a_beats_max.last().copied().unwrap_or(at0 + grid_max.blend_dur) + 0.45;
                            let a_sep0 = (((at0 - 0.55).max(0.0) * 2.0).floor() / 2.0).max(0.0);
                            let a_sep1 = ((((a_span_end) * 2.0).ceil()) / 2.0).min(a.duration);

                            let (a_vocals_arc, a_voc_actual_s0) = match self.ensure_a_vocals(&a, a_sep0, a_sep1, gen, is_prewarm) {
                                Ok(v) => v,
                                Err(e) => {
                                    if e.contains("cancelled") {
                                        return Err(e);
                                    }
                                    eprintln!("[ai-copilot-rs] Cascade: vocal_over A stem failed at a_t0={:.2}s ({e})", at0);
                                    cascade_notes.push(format!("vocal_over@{at0:.1}s: {e}"));
                                    continue 'voc_outer;
                                }
                            };

                            // Pre-check exact vocal exit gap across all `blend_bars_cands` IN PARALLEL!
                            let precheck_results: Vec<(usize, Option<f64>, Result<(), String>)> = std::thread::scope(|s| {
                                let handles: Vec<_> = blend_bars_cands
                                    .iter()
                                    .map(|&bars| {
                                        let a_ref = &a;
                                        let b_ref = &b;
                                        let a_voc_slice = &a_vocals_arc[..];
                                        s.spawn(move || {
                                            let bars_in_b = ((bars as f64) / oct_mult).round().max(2.0) as usize;
                                            let b_t0_opt = downbeat_bars_before(&b_ref.downbeats, btp, bars_in_b, b_ref.bpm)
                                                .filter(|&bt| bt >= b_sep0);
                                            if b_t0_opt.is_none() {
                                                return (bars, None, Err("b_t0 out of stem range".to_string()));
                                            }
                                            let res = Self::precheck_a_vocal_exit(
                                                a_ref,
                                                b_ref.bpm,
                                                at0,
                                                b_bpm_eff,
                                                bars,
                                                a_voc_slice,
                                                a_voc_actual_s0,
                                            );
                                            (bars, b_t0_opt, res)
                                        })
                                    })
                                    .collect();
                                handles
                                    .into_iter()
                                    .map(|h| h.join().unwrap_or((0, None, Err("precheck panicked".to_string()))))
                                    .collect()
                            });

                            // Collect surviving `(bars, b_t0)` candidates that passed exact vocal precheck
                            let mut viable: Vec<(usize, f64)> = Vec::new();
                            for (bars, b_t0_opt, pre_res) in precheck_results {
                                if self.is_cancelled(gen, is_prewarm) {
                                    return Err("cancelled during vocal_over cascade".to_string());
                                }
                                let Some(b_t0) = b_t0_opt else {
                                    continue;
                                };
                                match pre_res {
                                    Ok(()) => viable.push((bars, b_t0)),
                                    Err(e) => {
                                        eprintln!(
                                            "[ai-copilot-rs] Cascade: vocal_over rejected @a_t0={:.2}s/{}bars ({e})",
                                            at0, bars
                                        );
                                        cascade_notes.push(format!("vocal_over@{at0:.1}s/{bars}b: {e}"));
                                    }
                                }
                            }
                            if viable.is_empty() {
                                continue 'voc_outer;
                            }

                            // Lazily separate Track B stems ONCE only when a viable Track A vocal candidate exists!
                            if b_stems_loaded.is_none() {
                                match self.ensure_b_stems(&b, b_sep0, b_sep1, gen, is_prewarm) {
                                    Ok(loaded) => b_stems_loaded = Some(loaded),
                                    Err(e) => {
                                        if e.contains("cancelled") {
                                            return Err(e);
                                        }
                                        eprintln!("[ai-copilot-rs] Cascade: vocal_over B stems failed ({e}) -> trying bass_swap_blend");
                                        cascade_notes.push(format!("vocal_over_b_stems: {e}"));
                                        break 'voc_outer;
                                    }
                                }
                            }
                            let (ref b_arc, b_actual_s0) = b_stems_loaded.as_ref().unwrap();
                            let b_stems_ref = (
                                &b_arc.vocals[..],
                                &b_arc.drums[..],
                                &b_arc.bass[..],
                                &b_arc.other[..],
                                *b_actual_s0,
                            );

                            // Evaluate surviving `bars` candidates in parallel when >1, selecting lowest-index winner!
                            let bar_outcomes: Vec<(usize, Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String>)> =
                                if viable.len() > 1 {
                                    std::thread::scope(|s| {
                                        let handles: Vec<_> = viable
                                            .iter()
                                            .map(|&(bars, b_t0)| {
                                                let a_ref = &a;
                                                let b_ref = &b;
                                                let av_ref = &a_vocals_arc[..];
                                                let bs_ref = &b_stems_ref;
                                                s.spawn(move || {
                                                    (
                                                        bars,
                                                        self.try_vocal_over_with_stems(
                                                            a_ref,
                                                            b_ref,
                                                            at0,
                                                            btp,
                                                            b_t0,
                                                            b_bpm_eff,
                                                            oct_mult,
                                                            bars,
                                                            b_shift_st,
                                                            use_b_harm,
                                                            av_ref,
                                                            a_voc_actual_s0,
                                                            bs_ref,
                                                        ),
                                                    )
                                                })
                                            })
                                            .collect();
                                        handles
                                            .into_iter()
                                            .map(|h| h.join().unwrap_or((0, Err("vocal_over worker panicked".to_string()))))
                                            .collect()
                                    })
                                } else {
                                    let (bars, b_t0) = viable[0];
                                    vec![(
                                        bars,
                                        self.try_vocal_over_with_stems(
                                            &a,
                                            &b,
                                            at0,
                                            btp,
                                            b_t0,
                                            b_bpm_eff,
                                            oct_mult,
                                            bars,
                                            b_shift_st,
                                            use_b_harm,
                                            &a_vocals_arc,
                                            a_voc_actual_s0,
                                            &b_stems_ref,
                                        ),
                                    )]
                                };

                            let mut picked = false;
                            for (bars, res) in bar_outcomes {
                                match res {
                                    Ok(win) => {
                                        if !picked {
                                            winning = Some(win);
                                            picked = true;
                                        } else {
                                            // Clean up unused lower-priority parallel winner files
                                            let _ = fs::remove_file(&win.2);
                                            let _ = fs::remove_file(&win.3);
                                            let _ = fs::remove_file(&win.4);
                                        }
                                    }
                                    Err(e) => {
                                        if !picked {
                                            eprintln!(
                                                "[ai-copilot-rs] Cascade: vocal_over rejected @a_t0={:.2}s/{}bars ({e})",
                                                at0, bars
                                            );
                                            cascade_notes.push(format!("vocal_over@{at0:.1}s/{bars}b: {e}"));
                                        }
                                    }
                                }
                            }
                            if picked {
                                break 'voc_outer;
                            }
                        }
                    }
                }

                // TIER 2: Bass-Swap Blend across candidate Track A section downbeats
                if winning.is_none() {
                    if self.is_cancelled(gen, is_prewarm) {
                        return Err("cancelled before bass_swap".to_string());
                    }
                    let bars_in_b_native = ((default_blend_bars as f64) / oct_mult).round().max(2.0) as usize;
                    if let Some(b_t0) = downbeat_bars_before(&b.downbeats, btp, bars_in_b_native, b.bpm) {
                        for &at0 in &a_t0_blend_cands {
                            if self.is_cancelled(gen, is_prewarm) {
                                return Err("cancelled during bass_swap".to_string());
                            }
                            match self.try_bass_swap(&a, &b, at0, btp, b_t0, b_bpm_eff, oct_mult, default_blend_bars) {
                                Ok(win) => {
                                    winning = Some(win);
                                    break;
                                }
                                Err(e) => {
                                    eprintln!("[ai-copilot-rs] Cascade: bass_swap_blend rejected @a_t0={:.2}s ({e})", at0);
                                    cascade_notes.push(format!("bass_swap@{at0:.1}s: {e}"));
                                }
                            }
                        }
                    }
                }
            }
        }

        // TIER 2.5: Smooth 2+2 Bar Filter + Reverb Wash (for melodic / vibe-matched transitions!)
        // Evaluate candidates in parallel across CPU cores, always picking the lowest-index winner!
        if winning.is_none() && filter_wash_eligible {
            if self.is_cancelled(gen, is_prewarm) {
                return Err("cancelled before filter_wash".to_string());
            }
            let wash_cands = if explicit_a_echo.is_some() {
                a_t0_echo_cands.clone()
            } else {
                self.rank_echo_a_candidates(&a, &a_t0_echo_cands)
            };
            let wash_outcomes: Vec<(f64, Result<(String, RenderedBridge, PathBuf, PathBuf, PathBuf, GateVerdict), String>)> =
                if wash_cands.len() > 1 {
                    std::thread::scope(|s| {
                        let handles: Vec<_> = wash_cands
                            .iter()
                            .map(|&at0| {
                                let a_ref = &a;
                                let b_ref = &b;
                                s.spawn(move || (at0, self.try_filter_wash(a_ref, b_ref, at0, b_t_drop_echo, b_t_post_wash)))
                            })
                            .collect();
                        handles
                            .into_iter()
                            .map(|h| h.join().unwrap_or((0.0, Err("filter_wash worker panicked".to_string()))))
                            .collect()
                    })
                } else if let Some(&at0) = wash_cands.first() {
                    vec![(at0, self.try_filter_wash(&a, &b, at0, b_t_drop_echo, b_t_post_wash))]
                } else {
                    Vec::new()
                };

            let mut picked = false;
            for (at0, res) in wash_outcomes {
                match res {
                    Ok(win) => {
                        if !picked {
                            winning = Some(win);
                            picked = true;
                        } else {
                            let _ = fs::remove_file(&win.2);
                            let _ = fs::remove_file(&win.3);
                            let _ = fs::remove_file(&win.4);
                        }
                    }
                    Err(e) => {
                        if !picked {
                            eprintln!("[ai-copilot-rs] Cascade: filter_wash rejected @a_t0={:.2}s ({e})", at0);
                            cascade_notes.push(format!("filter_wash@{at0:.1}s: {e}"));
                        }
                    }
                }
            }
        }

        // TIER 3: Universal DJM-900 Echo-Out (always-valid fallback, natural bar-end selection!)
        if winning.is_none() {
            if self.is_cancelled(gen, is_prewarm) {
                return Err("cancelled before echo_out".to_string());
            }
            let ranked_a = if explicit_a_echo.is_some() {
                a_t0_echo_cands.clone()
            } else {
                self.rank_echo_a_candidates(&a, &a_t0_echo_cands)
            };
            let mut last_err = String::new();
            for &at0 in &ranked_a {
                match self.try_echo_out(&a, &b, at0, b_t_drop_echo, b_t_post_echo) {
                    Ok(win) => {
                        winning = Some(win);
                        break;
                    }
                    Err(e) => {
                        eprintln!("[ai-copilot-rs] Cascade: echo_out failed @a_t0={:.2}s ({e})", at0);
                        last_err = e;
                    }
                }
            }
            if winning.is_none() {
                // Try any remaining verified section downbeat in Track A
                for sec in &a.sections {
                    if sec.t >= leadin_dur + 0.05
                        && sec.t <= a.duration - 2.5
                        && sec.lufs > -22.0
                        && ranked_a.iter().all(|&p| (p - sec.t).abs() > 2.0)
                    {
                        if let Ok(win) = self.try_echo_out(&a, &b, sec.t, b_t_drop_echo, b_t_post_echo) {
                            winning = Some(win);
                            break;
                        }
                    }
                }
                if winning.is_none() {
                    return Err(format!(
                        "All transition tiers failed ai-audio-gate (echo_out: {last_err}; prior: {})",
                        cascade_notes.join("; ")
                    ));
                }
            }
        }

        let (key, rendered, wav_path, plan_path, verdict_path, verdict) = winning.unwrap();
        let elapsed = t_start.elapsed();
        let (style_label, regime_label, status_text) = match rendered.transition_type.as_str() {
            "vocal_over" => (
                format!("Vocal-Over Stems ({:.1} → {:.1} BPM)", a.bpm, b.bpm),
                "Tier 1 · Vocal-Over".to_string(),
                "Gated Vocal-Over Stems Ready".to_string(),
            ),
            "bass_swap_blend" => (
                format!("Bass-Swap Blend ({:.1} → {:.1} BPM)", a.bpm, b.bpm),
                "Tier 2 · Bass-Swap".to_string(),
                "Gated Bass-Swap Blend Ready".to_string(),
            ),
            "filter_wash" => (
                format!("Filter-Wash Blend ({:.1} → {:.1} BPM)", a.bpm, b.bpm),
                "Tier 2 · Filter-Wash".to_string(),
                "Gated Filter-Wash Ready".to_string(),
            ),
            _ => (
                format!("Echo-Out Drop ({:.1} → {:.1} BPM)", a.bpm, b.bpm),
                "Tier 3 · Echo-Out".to_string(),
                "Gated Echo-Out Ready".to_string(),
            ),
        };

        let gate_summary = format!(
            "PASS ({}/{} checks, type={}, lag={}f)",
            verdict.checks.iter().filter(|c| c.passed).count(),
            verdict.checks.len(),
            verdict.transition_type,
            verdict.decoder_offset_frames
        );

        let meta = BridgeMeta {
            ready: true,
            gate_passed: true,
            key: key.clone(),
            stage: 2,
            upgrading: false,
            progress: 1.0,
            status_text,
            bridge_path: wav_path.to_string_lossy().to_string(),
            wav_sha256: verdict.wav_sha256,
            transition_type: rendered.transition_type,
            leadin_bars: rendered.leadin_bars,
            tail_bars: rendered.tail_bars,
            decoder_offset_frames: verdict.decoder_offset_frames,
            a_path: a.canonical_path.clone(),
            b_path: b.canonical_path.clone(),
            a_t_enter: round4(rendered.a_t_enter),
            a_t0: round4(rendered.a_t0),
            bridge_handoff_sec: round4(rendered.bridge_handoff_sec),
            b_t_post: round4(rendered.b_t_post),
            a_dur: round3(a.duration),
            b_dur: round3(b.duration),
            bridge_dur: round3(rendered.bridge_dur),
            a_true_bpm: round2(a.bpm),
            b_true_bpm: round2(b.bpm),
            a_camelot: a.camelot.clone(),
            b_camelot: b.camelot.clone(),
            style: style_label,
            regime: regime_label,
            cocola: (edge_cocola * 10.0).round() / 10.0,
            shift_st: rendered.b_harmonic_shift_st,
            a_vocal_shift_st: 0,
            build_sec: round3(elapsed.as_secs_f64()),
            build_ms: elapsed.as_millis() as u64,
            gate_summary,
            plan_path: plan_path.to_string_lossy().to_string(),
            verdict_path: verdict_path.to_string_lossy().to_string(),
        };

        let meta_path = PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{key}.json"));
        let _ = fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap_or_default());
        self.update_status(meta.clone());

        eprintln!(
            "[ai-copilot-rs] GATED PASS {} [{}] in {}ms (a_bpm={:.1}->{:.1}, b_t_post={:.2}s, rem={:.1}s)",
            meta.key,
            meta.transition_type,
            meta.build_ms,
            meta.a_true_bpm,
            meta.b_true_bpm,
            meta.b_t_post,
            meta.b_dur - meta.b_t_post,
        );

        Ok(meta)
    }
}
