//! Host-agnostic `TransitionPlan v1` generator (Option A — Rust engine side).
//!
//! Pipeline:
//!   1. **Structure-aware anchors** — every section of the fixed 8-bar analysis grid is turned into a
//!      track-relative [`SectionView`] (position, loudness vs. the track median, instrumental-ness,
//!      percussion, breath dip, energy jump). Exits for Track A are scored as real outros/breakdowns
//!      (late, instrumental, falling energy); entries for Track B as real intros/builds/drops (early,
//!      instrumental, percussive, followed by an energy jump) — NOT "loudest chorus into loudest drop".
//!   2. **Competitive scorer** — all four techniques are scored independently (eligibility folded into
//!      each score) and the arg-max wins. There is no first-to-pass ladder.
//!   3. **Honest verdict** — below [`DIRECT_MIX_THRESHOLD_10`] the plan says `direct_mix_recommended:
//!      false` and [`find_bridge_tracks`] proposes 1-hop stepping-stone tracks.
//!
//! Timing conventions (shared with the Mixxx Live Plan Executor — see `tools/option_a_planner_wiring.md`):
//!   * Deck `src_deck` (A) never changes tempo. `sync_bpm == a_bpm` is the bar clock for every `bar` value.
//!   * `b_bpm` is B's grid BPM expressed in A's octave (native x 0.5 / 1 / 2), so the executor's
//!     Deck B rate `sync_bpm / b_bpm` and ride-back rate `bpm / b_bpm` are physically correct even for
//!     half/double-time pairs. For non-folded pairs it equals B's native BPM.
//!   * Bar 0 is the instant Deck A reaches `a_exit_start_sec`; Deck B is started at bar 0 from
//!     `b_entry_start_sec` (both are real file positions on verified downbeats), beat-synced at `sync_bpm`.
//!   * `tempo_ride_back` (when enabled) eases Deck B from `from_bpm == sync_bpm` back to
//!     `to_bpm == b_bpm` over `[start_bar, start_bar + duration_bars]`.
//!   * At bar `total_bars`, Deck A is at `a_exit_end_sec` (unless looping) and Deck B is at `b_drop_sec`.
//!   * Curve `interp` is emitted so that both endpoints of every non-constant segment carry the same
//!     interp, so "interp applies to the segment leaving a point" and "...arriving at a point" agree.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};

use crate::analysis_store::{cosine_sim, parse_camelot, AnalysisStore, TrackAnalysis};

pub const PLAN_SCHEMA_VERSION: u32 = 1;
/// Below this best direct score (0..10) we recommend NOT mixing A -> B directly.
pub const DIRECT_MIX_THRESHOLD_10: f64 = 7.5;
/// Hard cap applied to a technique whose eligibility rules fail (keeps it reported but never chosen
/// over an eligible technique).
const INELIGIBLE_CAP_10: f64 = 3.0;

// ---------------------------------------------------------------------------------------------
// TransitionPlan v1 contract types (field order == contract order)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Technique {
    BassSwapLive,
    IntroOverOutro,
    OutroLoopExtend,
    PhraseFilterEchoExit,
}

impl Technique {
    pub const ALL: [Technique; 4] = [
        Technique::BassSwapLive,
        Technique::IntroOverOutro,
        Technique::OutroLoopExtend,
        Technique::PhraseFilterEchoExit,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Technique::BassSwapLive => "bass_swap_live",
            Technique::IntroOverOutro => "intro_over_outro",
            Technique::OutroLoopExtend => "outro_loop_extend",
            Technique::PhraseFilterEchoExit => "phrase_filter_echo_exit",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveParam {
    Volume,
    EqLow,
    EqMid,
    EqHigh,
    Filter,
    FxWet,
}

impl CurveParam {
    /// Mixxx-native `(min, max)` value range.
    pub fn range(self) -> (f64, f64) {
        match self {
            CurveParam::Volume | CurveParam::Filter | CurveParam::FxWet => (0.0, 1.0),
            CurveParam::EqLow | CurveParam::EqMid | CurveParam::EqHigh => (0.0, 4.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    Linear,
    Cos,
    Step,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub bar: f64,
    pub value: f64,
    pub interp: Interp,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Curve {
    pub deck: u8,
    pub param: CurveParam,
    pub points: Vec<CurvePoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopExtend {
    pub enabled: bool,
    pub deck: u8,
    pub loop_start_sec: f64,
    pub loop_bars: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempoRideBack {
    pub enabled: bool,
    pub deck: u8,
    pub start_bar: f64,
    pub duration_bars: f64,
    pub from_bpm: f64,
    pub to_bpm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TechniqueScores {
    pub bass_swap_live: f64,
    pub intro_over_outro: f64,
    pub outro_loop_extend: f64,
    pub phrase_filter_echo_exit: f64,
}

impl TechniqueScores {
    pub fn get(&self, t: Technique) -> f64 {
        match t {
            Technique::BassSwapLive => self.bass_swap_live,
            Technique::IntroOverOutro => self.intro_over_outro,
            Technique::OutroLoopExtend => self.outro_loop_extend,
            Technique::PhraseFilterEchoExit => self.phrase_filter_echo_exit,
        }
    }
}

/// One 1-hop stepping-stone track C for A -> C -> B (element shape of `bridge_track_suggestions`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BridgeSuggestion {
    pub path: String,
    pub content_hash: String,
    pub bpm: f64,
    pub camelot: String,
    /// `min(a_to_c_score_10, c_to_b_score_10)`.
    pub bridge_score_10: f64,
    pub a_to_c_score_10: f64,
    pub c_to_b_score_10: f64,
    pub a_to_c_technique: Technique,
    pub c_to_b_technique: Technique,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionPlan {
    pub schema_version: u32,
    pub plan_id: String,
    pub technique: Technique,
    pub src_deck: u8,
    pub dst_deck: u8,
    pub a_path: String,
    pub b_path: String,
    pub a_bpm: f64,
    pub b_bpm: f64,
    pub sync_bpm: f64,
    pub a_exit_start_sec: f64,
    pub a_exit_end_sec: f64,
    pub b_entry_start_sec: f64,
    pub b_drop_sec: f64,
    pub total_bars: u32,
    pub loop_extend: LoopExtend,
    pub tempo_ride_back: TempoRideBack,
    pub curves: Vec<Curve>,
    pub confidence_10: f64,
    pub technique_scores: TechniqueScores,
    pub direct_mix_recommended: bool,
    pub bridge_track_suggestions: Vec<BridgeSuggestion>,
}

// ---------------------------------------------------------------------------------------------
// Planner API
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanOptions {
    #[serde(default = "default_src_deck")]
    pub src_deck: u8,
    #[serde(default = "default_dst_deck")]
    pub dst_deck: u8,
    /// Current Deck A play position; exits earlier than `pos + 2 bars` are discarded.
    #[serde(default)]
    pub a_current_pos_sec: Option<f64>,
    /// Search the library for bridge tracks when the direct mix is not recommended.
    #[serde(default = "default_true")]
    pub bridge_search: bool,
    #[serde(default = "default_max_bridges")]
    pub max_bridges: usize,
}

/// Body of `POST /api/plan`: `{"a_path", "b_path", ...PlanOptions}` (options are flattened, all optional).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanRequest {
    pub a_path: String,
    pub b_path: String,
    #[serde(flatten)]
    pub options: PlanOptions,
}

fn default_src_deck() -> u8 {
    1
}
fn default_dst_deck() -> u8 {
    2
}
fn default_true() -> bool {
    true
}
fn default_max_bridges() -> usize {
    3
}

impl Default for PlanOptions {
    fn default() -> Self {
        Self {
            src_deck: 1,
            dst_deck: 2,
            a_current_pos_sec: None,
            bridge_search: true,
            max_bridges: 3,
        }
    }
}

/// Anchors and per-technique reasoning (NOT part of the executor contract).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TechniqueDebug {
    pub technique: Technique,
    pub score_10: f64,
    pub eligible: bool,
    pub reason: String,
    pub a_exit_start_sec: Option<f64>,
    pub b_entry_start_sec: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanDebug {
    pub tempo_gap_pct: f64,
    pub octave_mult: f64,
    pub a_clean_tail_bars: u32,
    pub techniques: Vec<TechniqueDebug>,
}

/// Envelope returned by the planner: the executor contract plus a flat feature map (logged by
/// `ratings::RatingStore` for the weight learner) and debug anchors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanResult {
    pub plan: TransitionPlan,
    pub features: BTreeMap<String, f64>,
    pub debug: PlanDebug,
}

/// Plan A -> B without a library (no bridge search).
pub fn plan_transition(
    a: &TrackAnalysis,
    b: &TrackAnalysis,
    opts: &PlanOptions,
) -> Result<PlanResult, String> {
    let ctx = PairContext::new(a, b)?;
    let mut cands: Vec<TechCandidate> = Technique::ALL
        .iter()
        .map(|&t| ctx.best_candidate(t, opts.a_current_pos_sec))
        .collect();
    let best_idx = select_best(&cands).unwrap_or(0);
    let best = cands.swap_remove(best_idx);
    cands.push(best.clone());
    cands.sort_by_key(|c| c.technique);

    let Some(timing) = best.timing.clone() else {
        return Err(format!(
            "No on-grid anchors for any technique (A: {} downbeats, B: {} downbeats)",
            a.downbeats.len(),
            b.downbeats.len()
        ));
    };

    let scores = TechniqueScores {
        bass_swap_live: r1(cands[0].score),
        intro_over_outro: r1(cands[1].score),
        outro_loop_extend: r1(cands[2].score),
        phrase_filter_echo_exit: r1(cands[3].score),
    };
    let confidence = r1(best.score);
    let plan = ctx.build_plan(best.technique, &timing, opts, scores, confidence);

    let mut features = ctx.pair.feature_map();
    features.insert("a_exit_quality".into(), r4(best.a_q));
    features.insert("b_entry_quality".into(), r4(best.b_q));
    features.insert("tech_fit".into(), r4(best.fit));
    features.insert("local_harmonic".into(), r4(best.local_harm));
    features.insert("total_bars".into(), plan.total_bars as f64);
    features.insert("a_clean_tail_bars".into(), ctx.a_tail.bars as f64);
    features.insert(
        "grid_mismatch_max".into(),
        r4(grid_mismatch(a).max(grid_mismatch(b))),
    );
    for t in Technique::ALL {
        features.insert(
            format!("tech_is_{}", t.as_str()),
            if t == best.technique { 1.0 } else { 0.0 },
        );
        features.insert(format!("score_{}", t.as_str()), plan.technique_scores.get(t));
    }

    let debug = PlanDebug {
        tempo_gap_pct: r4(ctx.pair.gap * 100.0),
        octave_mult: ctx.pair.oct_mult,
        a_clean_tail_bars: ctx.a_tail.bars,
        techniques: cands
            .iter()
            .map(|c| TechniqueDebug {
                technique: c.technique,
                score_10: r1(c.score),
                eligible: c.eligible,
                reason: c.reason.clone(),
                a_exit_start_sec: c.timing.as_ref().map(|t| r3(t.a_exit_start)),
                b_entry_start_sec: c.timing.as_ref().map(|t| r3(t.b_entry_start)),
            })
            .collect(),
    };
    Ok(PlanResult {
        plan,
        features,
        debug,
    })
}

/// Plan A -> B and, when the direct mix scores below the threshold, attach the top bridge tracks.
pub fn plan_with_bridges(
    a: &TrackAnalysis,
    b: &TrackAnalysis,
    library: &[TrackAnalysis],
    opts: &PlanOptions,
) -> Result<PlanResult, String> {
    let mut res = plan_transition(a, b, opts)?;
    if !res.plan.direct_mix_recommended && opts.bridge_search {
        res.plan.bridge_track_suggestions =
            find_bridge_tracks(a, b, library, res.plan.confidence_10, opts.max_bridges);
    }
    Ok(res)
}

/// Store-backed convenience used by `POST /api/plan`.
pub fn plan_from_store(
    store: &AnalysisStore,
    a_path: &str,
    b_path: &str,
    opts: &PlanOptions,
) -> Result<PlanResult, String> {
    let a = store
        .get_by_path_or_hash(a_path)
        .ok_or_else(|| format!("Track A not analyzed: {a_path}"))?;
    let b = store
        .get_by_path_or_hash(b_path)
        .ok_or_else(|| format!("Track B not analyzed: {b_path}"))?;
    let mut res = plan_transition(&a, &b, opts)?;
    if !res.plan.direct_mix_recommended && opts.bridge_search {
        let lib = store.all_analyses();
        res.plan.bridge_track_suggestions =
            find_bridge_tracks(&a, &b, &lib, res.plan.confidence_10, opts.max_bridges);
    }
    Ok(res)
}

/// Best direct technique score (0..10) for A -> B, or `None` if no technique can be anchored.
pub fn direct_score(a: &TrackAnalysis, b: &TrackAnalysis) -> Option<(f64, Technique)> {
    let ctx = PairContext::new(a, b).ok()?;
    let cands: Vec<TechCandidate> = Technique::ALL
        .iter()
        .map(|&t| ctx.best_candidate(t, None))
        .collect();
    select_best(&cands).map(|i| (cands[i].score, cands[i].technique))
}

/// Competitive arg-max over ALL techniques: anchored candidates only, eligible before ineligible,
/// then highest score, then enum order for determinism.
fn select_best(cands: &[TechCandidate]) -> Option<usize> {
    (0..cands.len())
        .filter(|&i| cands[i].timing.is_some())
        .max_by(|&i, &j| {
            let (x, y) = (&cands[i], &cands[j]);
            x.eligible
                .cmp(&y.eligible)
                .then_with(|| cmp_f64(x.score, y.score))
                .then_with(|| y.technique.cmp(&x.technique))
        })
}

/// Search `library` for the top `max_results` 1-hop bridge tracks C maximizing
/// `min(score(A, C), score(C, B))`. Only bridges that strictly beat `direct_best_10` are returned.
pub fn find_bridge_tracks(
    a: &TrackAnalysis,
    b: &TrackAnalysis,
    library: &[TrackAnalysis],
    direct_best_10: f64,
    max_results: usize,
) -> Vec<BridgeSuggestion> {
    if max_results == 0 {
        return Vec::new();
    }
    // Cheap pre-filter: tempo reachable from both sides (<= 14% folded) and pair-core shortlist.
    let mut shortlist: Vec<(f64, &TrackAnalysis)> = library
        .iter()
        .filter(|c| {
            c.content_hash != a.content_hash
                && c.content_hash != b.content_hash
                && c.canonical_path != a.canonical_path
                && c.canonical_path != b.canonical_path
                && c.bpm > 0.0
                && !c.downbeats.is_empty()
        })
        .filter_map(|c| {
            let ac = PairFactors::compute(a, c);
            let cb = PairFactors::compute(c, b);
            if ac.gap > 0.14 || cb.gap > 0.14 {
                return None;
            }
            Some((ac.core().min(cb.core()), c))
        })
        .collect();
    shortlist.sort_by(|x, y| cmp_f64(y.0, x.0).then_with(|| x.1.canonical_path.cmp(&y.1.canonical_path)));
    shortlist.truncate(48);

    let mut out: Vec<BridgeSuggestion> = shortlist
        .into_iter()
        .filter_map(|(_, c)| {
            let (s_ac, t_ac) = direct_score(a, c)?;
            let (s_cb, t_cb) = direct_score(c, b)?;
            let bridge = s_ac.min(s_cb);
            if bridge <= direct_best_10 + 1e-9 {
                return None;
            }
            Some(BridgeSuggestion {
                path: c.canonical_path.clone(),
                content_hash: c.content_hash.clone(),
                bpm: r3(c.bpm),
                camelot: c.camelot.clone(),
                bridge_score_10: r1(bridge),
                a_to_c_score_10: r1(s_ac),
                c_to_b_score_10: r1(s_cb),
                a_to_c_technique: t_ac,
                c_to_b_technique: t_cb,
            })
        })
        .collect();
    out.sort_by(|x, y| {
        cmp_f64(y.bridge_score_10, x.bridge_score_10)
            .then_with(|| {
                cmp_f64(
                    y.a_to_c_score_10 + y.c_to_b_score_10,
                    x.a_to_c_score_10 + x.c_to_b_score_10,
                )
            })
            .then_with(|| x.path.cmp(&y.path))
    });
    out.truncate(max_results);
    out
}

/// Store-backed bridge search.
pub fn find_bridge_tracks_in_store(
    store: &AnalysisStore,
    a: &TrackAnalysis,
    b: &TrackAnalysis,
    direct_best_10: f64,
    max_results: usize,
) -> Vec<BridgeSuggestion> {
    find_bridge_tracks(a, b, &store.all_analyses(), direct_best_10, max_results)
}

// ---------------------------------------------------------------------------------------------
// Numeric helpers
// ---------------------------------------------------------------------------------------------

fn cmp_f64(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}
fn round_to(x: f64, scale: f64) -> f64 {
    let r = (x * scale).round() / scale;
    if r == 0.0 {
        0.0 // normalize -0.0
    } else {
        r
    }
}
fn r1(x: f64) -> f64 {
    round_to(x, 10.0)
}
fn r3(x: f64) -> f64 {
    round_to(x, 1000.0)
}
fn r4(x: f64) -> f64 {
    round_to(x, 10000.0)
}
fn clamp01(x: f64) -> f64 {
    if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| cmp_f64(*a, *b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}
fn bar_sec(bpm: f64) -> f64 {
    240.0 / bpm.max(40.0)
}
/// `(gap, b_bpm_eff, oct_mult)` with octave folding (x0.5 / x1 / x2), mirroring `index::best_folded_tempo`.
fn folded_tempo(a_bpm: f64, b_bpm: f64) -> (f64, f64, f64) {
    let a = a_bpm.max(40.0);
    let b = b_bpm.max(40.0);
    let mut best = (f64::MAX, b, 1.0);
    for m in [1.0, 0.5, 2.0] {
        let g = (b * m / a - 1.0).abs();
        if g < best.0 {
            best = (g, b * m, m);
        }
    }
    best
}
/// Native (no pitch-shift) Camelot wheel compatibility 0..1. Unlike `analysis_store::camelot_compatibility`
/// this gives NO credit for shifting B by a semitone, because the Mixxx executor never pitch-shifts.
pub fn camelot_wheel_compat(cam_a: &str, cam_b: &str) -> f64 {
    let (Some((na, ma)), Some((nb, mb))) = (parse_camelot(cam_a), parse_camelot(cam_b)) else {
        return 0.60; // unknown key: neutral
    };
    let d = (nb - na).rem_euclid(12);
    let dist = d.min(12 - d);
    match (dist, ma == mb) {
        (0, true) => 1.0,
        (0, false) => 0.92, // relative major/minor
        (1, true) => 0.88,
        (1, false) => 0.72, // diagonal move
        (2, true) => 0.58,  // +2 "energy boost"
        (2, false) => 0.45,
        (dist, _) => (0.38 - 0.05 * (dist as f64 - 3.0)).max(0.20),
    }
}

/// 1.0 when `gap <= ideal`, linear to 0.0 at `max`.
fn tempo_fit(gap: f64, ideal: f64, max: f64) -> f64 {
    if gap <= ideal {
        1.0
    } else {
        clamp01(1.0 - (gap - ideal) / (max - ideal))
    }
}

/// Index of the downbeat within `tol` seconds of `t`.
fn downbeat_idx_near(dbs: &[f64], t: f64, tol: f64) -> Option<usize> {
    dbs.iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| cmp_f64((*x - t).abs(), (*y - t).abs()))
        .filter(|(_, x)| (*x - t).abs() <= tol)
        .map(|(i, _)| i)
}
/// True if `dbs[i..=i+n]` is a plausible run of `n` bars of `bar_s` seconds (span within 0.80..1.25x).
fn run_ok(dbs: &[f64], i: usize, n: usize, bar_s: f64) -> bool {
    if n == 0 || i + n >= dbs.len() {
        return false;
    }
    let span = dbs[i + n] - dbs[i];
    let exp = n as f64 * bar_s;
    span > 0.80 * exp && span < 1.25 * exp
}

/// Median verified downbeat interval (the grid's own bar length), falling back to `240 / bpm`.
fn grid_bar_sec(tr: &TrackAnalysis) -> f64 {
    let mut d: Vec<f64> = tr
        .downbeats
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|x| x.is_finite() && *x > 0.2)
        .collect();
    if d.len() < 2 {
        return bar_sec(tr.bpm);
    }
    median(&mut d)
}

/// Relative disagreement between the downbeat grid and the `bpm` field (0 == consistent).
fn grid_mismatch(tr: &TrackAnalysis) -> f64 {
    (grid_bar_sec(tr) / bar_sec(tr.bpm) - 1.0).abs()
}

/// Grid vs BPM disagreement above this makes the executor's bar clock unreliable for the track.
const GRID_MISMATCH_TOL: f64 = 0.08;

// ---------------------------------------------------------------------------------------------
// Structure-aware section views
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SectionView {
    t: f64,
    end_t: f64,
    pos: f64,
    lufs_rel: f64,
    instr: f64,
    perc: f64,
    breath_s: f64,
    energy_jump: f64,
    sub_jump: f64,
    is_drop: bool,
    camelot: String,
    key_strength: f64,
}

#[derive(Debug, Clone)]
struct TrackView {
    secs: Vec<SectionView>,
}

impl TrackView {
    fn new(tr: &TrackAnalysis) -> Self {
        let dur = tr.duration.max(1.0);
        let mut lufs: Vec<f64> = tr.sections.iter().map(|s| s.lufs).collect();
        let mut voc: Vec<f64> = tr.sections.iter().map(|s| s.vocal_ratio).collect();
        let med_lufs = median(&mut lufs);
        let med_voc = median(&mut voc);
        // Track-relative instrumental threshold (library mean vocal_ratio is ~0.53, so absolute
        // thresholds misfire): fully instrumental at <= hi - 0.30, fully vocal at >= hi.
        let hi = med_voc.max(0.40) + 0.05;
        let track_perc = tr.features.as_ref().map(|f| f.perc_ratio).unwrap_or(0.15);
        let n = tr.sections.len();
        let secs = tr
            .sections
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let end_t = if i + 1 < n { tr.sections[i + 1].t } else { dur };
                let sf = tr.section_feature_near(s.t);
                let perc = sf.map(|f| f.perc_ratio).unwrap_or(track_perc);
                let breath = sf.map(|f| f.breath_dip_db).unwrap_or(-6.0).clamp(-30.0, 0.0);
                let (camelot, key_strength) = match sf {
                    Some(f) if !f.local_camelot.is_empty() => (f.local_camelot.clone(), f.key_strength),
                    _ => (tr.camelot.clone(), 0.0),
                };
                let sub_jump = if i > 0 {
                    s.sub150_db - tr.sections[i - 1].sub150_db
                } else {
                    0.0
                };
                SectionView {
                    t: s.t,
                    end_t,
                    pos: s.t / dur,
                    lufs_rel: s.lufs - med_lufs,
                    instr: clamp01((hi - s.vocal_ratio) / 0.30),
                    perc,
                    breath_s: clamp01((-breath - 2.0) / 10.0),
                    energy_jump: if s.energy_jump.is_finite() {
                        s.energy_jump
                    } else {
                        0.0
                    },
                    sub_jump: if sub_jump.is_finite() { sub_jump } else { 0.0 },
                    is_drop: s.is_drop,
                    camelot,
                    key_strength,
                }
            })
            .collect();
        Self { secs }
    }

    /// Sections overlapping `[t0, t1)`.
    fn window(&self, t0: f64, t1: f64) -> impl Iterator<Item = &SectionView> {
        self.secs
            .iter()
            .filter(move |s| s.t < t1 - 0.25 && s.end_t > t0 + 0.25)
    }
    fn window_mean(&self, t0: f64, t1: f64, f: impl Fn(&SectionView) -> f64) -> Option<f64> {
        let v: Vec<f64> = self.window(t0, t1).map(f).collect();
        if v.is_empty() {
            None
        } else {
            Some(v.iter().sum::<f64>() / v.len() as f64)
        }
    }
    fn section_at(&self, t: f64) -> Option<&SectionView> {
        self.secs
            .iter()
            .rev()
            .find(|s| s.t <= t + 0.25)
            .or_else(|| self.secs.first())
    }
}

/// Instrumental tail of Track A measured backwards from the last verified downbeat.
#[derive(Debug, Clone, Copy)]
struct CleanTail {
    bars: u32,
    /// Downbeat index where the clean tail starts.
    start_idx: usize,
}

fn clean_tail(tr: &TrackAnalysis, view: &TrackView) -> CleanTail {
    let dbs = &tr.downbeats;
    if dbs.is_empty() {
        return CleanTail {
            bars: 0,
            start_idx: 0,
        };
    }
    let last = dbs.len() - 1;
    let mut start_t = dbs[last];
    for s in view.secs.iter().rev() {
        if s.t >= dbs[last] - 0.25 {
            continue; // section starting at/after the final downbeat contributes no full bar
        }
        if s.instr >= 0.6 && s.lufs_rel > -14.0 {
            start_t = s.t;
        } else {
            break;
        }
    }
    let start_idx = downbeat_idx_near(dbs, start_t, 0.6).unwrap_or(last);
    CleanTail {
        bars: (last - start_idx) as u32,
        start_idx,
    }
}

// ---------------------------------------------------------------------------------------------
// Pair factors (self-contained; independent of index.rs)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct PairFactors {
    gap: f64,
    b_bpm_eff: f64,
    oct_mult: f64,
    vibe: f64,
    energy: f64,
    groove: f64,
    harmonic: f64,
    bpm_conf: f64,
    lufs_diff: f64,
    octave_feel_ok: bool,
}

impl PairFactors {
    fn compute(a: &TrackAnalysis, b: &TrackAnalysis) -> Self {
        let (gap, b_bpm_eff, oct_mult) = folded_tempo(a.bpm, b.bpm);
        let folded = (oct_mult - 1.0).abs() > 0.05;
        let (vibe, energy, groove, lufs_diff, feel_ok) = match (&a.features, &b.features) {
            (Some(fa), Some(fb)) => {
                let vibe = if fa.vibe_vec.len() == fb.vibe_vec.len() && !fa.vibe_vec.is_empty() {
                    clamp01((cosine_sim(&fa.vibe_vec, &fb.vibe_vec) + 0.35) / 1.25)
                } else {
                    0.55
                };
                let lufs_diff = (fa.energy_lufs - fb.energy_lufs).abs();
                let lufs_s = clamp01(1.0 - (lufs_diff - 1.5).max(0.0) / 6.5);
                let perc_s = clamp01(1.0 - ((fa.perc_ratio - fb.perc_ratio).abs() - 0.06).max(0.0) / 0.25);
                let energy = 0.65 * lufs_s + 0.35 * perc_s;
                let gh = if fa.groove_hist.len() == fb.groove_hist.len() && !fa.groove_hist.is_empty() {
                    clamp01((cosine_sim(&fa.groove_hist, &fb.groove_hist) - 0.60) / 0.38)
                } else {
                    0.6
                };
                let dens_ratio = (fa.onset_density.min(fb.onset_density) + 0.30)
                    / (fa.onset_density.max(fb.onset_density) + 0.30);
                let ht = clamp01(1.0 - (fa.half_time_score - fb.half_time_score).abs() * 1.15);
                let mut groove = 0.44 * gh + 0.30 * clamp01(dens_ratio) + 0.26 * ht;
                let mut ok = true;
                if folded {
                    // An octave fold only feels natural if drum density and percussiveness match.
                    if dens_ratio < 0.52 || (fa.perc_ratio - fb.perc_ratio).abs() > 0.20 {
                        groove *= 0.62;
                        ok = false;
                    } else {
                        groove *= 0.88;
                    }
                }
                (vibe, energy, clamp01(groove), lufs_diff, ok)
            }
            _ => {
                let mut la: Vec<f64> = a.sections.iter().map(|s| s.lufs).collect();
                let mut lb: Vec<f64> = b.sections.iter().map(|s| s.lufs).collect();
                let d = (median(&mut la) - median(&mut lb)).abs();
                let e = clamp01(1.0 - (d - 1.5).max(0.0) / 6.5);
                (0.55, e, if folded { 0.55 } else { 0.68 }, d, !folded)
            }
        };
        let harmonic = camelot_wheel_compat(&a.camelot, &b.camelot);
        Self {
            gap,
            b_bpm_eff,
            oct_mult,
            vibe,
            energy,
            groove,
            harmonic,
            bpm_conf: clamp01(a.bpm_confidence.min(b.bpm_confidence)),
            lufs_diff,
            octave_feel_ok: feel_ok,
        }
    }

    /// Technique-agnostic musical core (0..1) using track-level harmony.
    fn core(&self) -> f64 {
        self.core_with(self.harmonic, 0.22)
    }

    fn core_with(&self, harm: f64, harm_w: f64) -> f64 {
        let rest = 1.0 - harm_w;
        // Remaining weight split vibe:energy:groove:conf = 0.30:0.30:0.25:0.15
        clamp01(
            harm_w * harm
                + rest * (0.30 * self.vibe + 0.30 * self.energy + 0.25 * self.groove + 0.15 * self.bpm_conf),
        )
    }

    /// Penalty points (0..10 scale) for hard musical incompatibilities.
    fn penalty(&self) -> f64 {
        let mut p = 0.0;
        if !self.octave_feel_ok {
            p += 2.0;
        }
        if self.lufs_diff > 4.5 {
            p += (self.lufs_diff - 4.5) * 0.4;
        }
        if self.vibe < 0.40 {
            p += (0.40 - self.vibe) * 8.0;
        }
        if self.energy < 0.45 {
            p += (0.45 - self.energy) * 8.0;
        }
        p
    }

    fn feature_map(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        m.insert("tempo_gap_pct".into(), r4(self.gap * 100.0));
        m.insert(
            "octave_folded".into(),
            if (self.oct_mult - 1.0).abs() > 0.05 {
                1.0
            } else {
                0.0
            },
        );
        m.insert(
            "octave_feel_ok".into(),
            if self.octave_feel_ok { 1.0 } else { 0.0 },
        );
        m.insert("vibe".into(), r4(self.vibe));
        m.insert("energy".into(), r4(self.energy));
        m.insert("groove".into(), r4(self.groove));
        m.insert("harmonic".into(), r4(self.harmonic));
        m.insert("bpm_conf".into(), r4(self.bpm_conf));
        m.insert("lufs_diff_db".into(), r4(self.lufs_diff));
        m
    }
}

// ---------------------------------------------------------------------------------------------
// Per-technique candidate search
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Timing {
    a_exit_start: f64,
    a_exit_end: f64,
    b_entry_start: f64,
    b_drop: f64,
    total_bars: u32,
    /// `(loop_start_sec, loop_bars)` for `outro_loop_extend`.
    loop_region: Option<(f64, u32)>,
}

#[derive(Debug, Clone)]
struct TechCandidate {
    technique: Technique,
    score: f64,
    eligible: bool,
    reason: String,
    timing: Option<Timing>,
    a_q: f64,
    b_q: f64,
    fit: f64,
    local_harm: f64,
}

impl TechCandidate {
    fn none(technique: Technique, reason: impl Into<String>) -> Self {
        Self {
            technique,
            score: 0.0,
            eligible: false,
            reason: reason.into(),
            timing: None,
            a_q: 0.0,
            b_q: 0.0,
            fit: 0.0,
            local_harm: 0.0,
        }
    }
}

struct PairContext<'a> {
    a: &'a TrackAnalysis,
    b: &'a TrackAnalysis,
    av: TrackView,
    bv: TrackView,
    pair: PairFactors,
    a_tail: CleanTail,
    /// Grid bar lengths (median downbeat interval) used for on-grid run checks.
    a_bar: f64,
    b_bar: f64,
    /// Penalty points when either grid disagrees with its BPM (unreliable bar clock).
    grid_pen: f64,
}

/// Maximum folded tempo gap per technique (`ideal`, `max`).
fn tempo_limits(t: Technique) -> (f64, f64) {
    match t {
        Technique::BassSwapLive => (0.035, 0.07),
        Technique::IntroOverOutro => (0.03, 0.08),
        Technique::OutroLoopExtend => (0.03, 0.08),
        Technique::PhraseFilterEchoExit => (0.06, 0.14),
    }
}

impl<'a> PairContext<'a> {
    fn new(a: &'a TrackAnalysis, b: &'a TrackAnalysis) -> Result<Self, String> {
        if a.bpm <= 0.0 || b.bpm <= 0.0 {
            return Err("Both tracks need a verified BPM".into());
        }
        if a.downbeats.len() < 3 || b.downbeats.len() < 3 {
            return Err("Both tracks need verified downbeats".into());
        }
        let av = TrackView::new(a);
        let bv = TrackView::new(b);
        let a_tail = clean_tail(a, &av);
        let mismatch = grid_mismatch(a).max(grid_mismatch(b));
        let grid_pen = if mismatch > GRID_MISMATCH_TOL { 3.0 } else { 0.0 };
        Ok(Self {
            a,
            b,
            pair: PairFactors::compute(a, b),
            av,
            bv,
            a_tail,
            a_bar: grid_bar_sec(a),
            b_bar: grid_bar_sec(b),
            grid_pen,
        })
    }

    /// Number of B-grid bars Deck B covers during `n` A-bars. Deck B runs at `sync_bpm / b_bpm_eff`,
    /// so a half/double-time pair covers `n / oct_mult` of B's own bars. `None` if not an integer.
    fn b_bars(&self, n: usize) -> Option<usize> {
        let x = n as f64 / self.pair.oct_mult;
        (x >= 1.0 && (x - x.round()).abs() < 1e-9).then(|| x.round() as usize)
    }

    fn local_harmonic(&self, a_t: f64, b_t: f64) -> f64 {
        let sa = self.av.section_at(a_t);
        let sb = self.bv.section_at(b_t);
        let ca = match sa {
            Some(s) if s.key_strength >= 0.22 => s.camelot.as_str(),
            _ => self.a.camelot.as_str(),
        };
        let cb = match sb {
            Some(s) if s.key_strength >= 0.22 => s.camelot.as_str(),
            _ => self.b.camelot.as_str(),
        };
        0.5 * self.pair.harmonic + 0.5 * camelot_wheel_compat(ca, cb)
    }

    fn min_exit_t(&self, cur: Option<f64>) -> f64 {
        match cur {
            Some(c) if c.is_finite() && c >= 0.0 => c + 2.0 * self.a_bar,
            _ => 0.0,
        }
    }

    /// Candidate B entry downbeat indices: section starts (+ first downbeat) in the first 55%.
    fn b_entry_idxs(&self) -> Vec<usize> {
        let dbs = &self.b.downbeats;
        let mut v: Vec<usize> = vec![0];
        for s in &self.bv.secs {
            if s.pos <= 0.55 {
                if let Some(i) = downbeat_idx_near(dbs, s.t, 0.35) {
                    v.push(i);
                }
            }
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// A exit-start downbeat indices: section starts in the back 70% (+ current-position filter).
    fn a_exit_idxs(&self, cur: Option<f64>) -> Vec<usize> {
        let dbs = &self.a.downbeats;
        let min_t = self.min_exit_t(cur);
        let mut v: Vec<usize> = self
            .av
            .secs
            .iter()
            .filter(|s| s.pos >= 0.30 && s.t >= min_t)
            .filter_map(|s| downbeat_idx_near(dbs, s.t, 0.35))
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    fn late_s(&self, t: f64) -> f64 {
        clamp01((t / self.a.duration.max(1.0) - 0.45) / 0.35)
    }
    fn early_s(&self, t: f64) -> f64 {
        clamp01(1.0 - (t / self.b.duration.max(1.0)) / 0.50)
    }
    fn perc_s(p: f64) -> f64 {
        clamp01((p - 0.06) / 0.20)
    }
    /// Energy arrival at `t` in B (build -> drop): energy jump, sub jump, drop flag.
    fn b_arrival_s(&self, t: f64) -> f64 {
        match self.bv.secs.iter().find(|s| (s.t - t).abs() <= 0.6) {
            Some(s) => clamp01(
                0.45 * clamp01(s.energy_jump / 4.0)
                    + 0.30 * clamp01(s.sub_jump / 8.0)
                    + 0.25
                        * if s.is_drop && s.energy_jump > 0.5 {
                            1.0
                        } else {
                            0.0
                        },
            ),
            None => 0.15,
        }
    }

    /// Final 0..10 score from core/fit/penalties.
    fn finish(&self, core: f64, fit: f64, extra_pen: f64) -> f64 {
        let s = 2.0 + 8.0 * (0.55 * core + 0.45 * fit) - self.pair.penalty() - self.grid_pen - extra_pen;
        s.clamp(0.0, 10.0)
    }

    fn best_candidate(&self, t: Technique, cur: Option<f64>) -> TechCandidate {
        let (ideal, max) = tempo_limits(t);
        let tf = tempo_fit(self.pair.gap, ideal, max);
        let mut c = match t {
            Technique::BassSwapLive => self.cand_bass_swap(cur, tf),
            Technique::IntroOverOutro => self.cand_intro_over_outro(cur, tf),
            Technique::OutroLoopExtend => self.cand_loop_extend(cur, tf),
            Technique::PhraseFilterEchoExit => self.cand_echo_exit(cur, tf),
        };
        if self.pair.gap > max {
            c.eligible = false;
            c.reason = format!(
                "tempo gap {:.1}% > {:.0}% max for {}",
                self.pair.gap * 100.0,
                max * 100.0,
                t.as_str()
            );
        }
        if !c.eligible {
            c.score = c.score.min(INELIGIBLE_CAP_10);
        }
        c
    }

    /// Blend-window search shared by bass swap / intro-over-outro: every (A exit, B entry) pair
    /// with an exact `n`-bar run on A's grid and the matching `b_bars(n)` run on B's grid.
    fn blend_pairs(&self, cur: Option<f64>, n: usize) -> Vec<(usize, usize)> {
        let (adb, bdb) = (&self.a.downbeats, &self.b.downbeats);
        let mut out = Vec::new();
        let Some(nb) = self.b_bars(n) else {
            return out;
        };
        for ai in self.a_exit_idxs(cur) {
            if !run_ok(adb, ai, n, self.a_bar) {
                continue;
            }
            for &bi in &self.b_entry_idxs() {
                if !run_ok(bdb, bi, nb, self.b_bar) {
                    continue;
                }
                // Leave B >= 30s after the mix (or 25% of a short track).
                if self.b.duration - bdb[bi + nb] < (30.0f64).min(0.25 * self.b.duration) {
                    continue;
                }
                out.push((ai, bi));
            }
        }
        out
    }

    fn cand_bass_swap(&self, cur: Option<f64>, tf: f64) -> TechCandidate {
        let t = Technique::BassSwapLive;
        let n = 8usize;
        let (adb, bdb) = (&self.a.downbeats, &self.b.downbeats);
        let mut best: Option<TechCandidate> = None;
        for (ai, bi) in self.blend_pairs(cur, n) {
            let nb = self.b_bars(n).unwrap_or(n);
            let (a0, a1, b0, b1) = (adb[ai], adb[ai + n], bdb[bi], bdb[bi + nb]);
            let a_instr = self.av.window_mean(a0, a1, |s| s.instr).unwrap_or(0.4);
            let a_perc = self.av.window_mean(a0, a1, |s| s.perc).unwrap_or(0.15);
            let a_lufs = self.av.window_mean(a0, a1, |s| s.lufs_rel).unwrap_or(0.0);
            let b_instr = self.bv.window_mean(b0, b1, |s| s.instr).unwrap_or(0.4);
            let b_perc = self.bv.window_mean(b0, b1, |s| s.perc).unwrap_or(0.15);
            // Exit the groove late, off the chorus peak (not "loudest chorus into loudest drop").
            let not_peak = clamp01(1.0 - (a_lufs - 0.5).max(0.0) / 3.0);
            let a_q = 0.35 * self.late_s(a0) + 0.25 * Self::perc_s(a_perc) + 0.20 * a_instr + 0.20 * not_peak;
            let b_q = 0.25 * self.early_s(b0)
                + 0.30 * Self::perc_s(b_perc)
                + 0.15 * b_instr
                + 0.30 * self.b_arrival_s(b1);
            let dual_vocal = (1.0 - a_instr) * (1.0 - b_instr); // 1.0 == both full vocals
            let fit = 0.35 * tf + 0.30 * a_q + 0.35 * b_q - 0.35 * dual_vocal;
            let harm = self.local_harmonic(a0, b0);
            let clash_pen = if harm < 0.5 { 1.5 * (0.5 - harm) / 0.5 } else { 0.0 };
            let score = self.finish(self.pair.core_with(harm, 0.22), clamp01(fit), clash_pen);
            let eligible = b_perc >= 0.10 && dual_vocal < 0.55;
            let cand = TechCandidate {
                technique: t,
                score,
                eligible,
                reason: if eligible {
                    "8-bar club blend with 1-beat low swap at bar 4".into()
                } else {
                    "B entry lacks drums or both decks vocal-heavy".into()
                },
                timing: Some(Timing {
                    a_exit_start: a0,
                    a_exit_end: a1,
                    b_entry_start: b0,
                    b_drop: b1,
                    total_bars: n as u32,
                    loop_region: None,
                }),
                a_q,
                b_q,
                fit: clamp01(fit),
                local_harm: harm,
            };
            best = pick_better(best, cand);
        }
        best.unwrap_or_else(|| TechCandidate::none(t, "no 8-bar on-grid window on both decks"))
    }

    fn cand_intro_over_outro(&self, cur: Option<f64>, tf: f64) -> TechCandidate {
        let t = Technique::IntroOverOutro;
        let (adb, bdb) = (&self.a.downbeats, &self.b.downbeats);
        let mut best: Option<TechCandidate> = None;
        for n in [16usize, 8] {
            for (ai, bi) in self.blend_pairs(cur, n) {
                let nb = self.b_bars(n).unwrap_or(n);
                let (a0, a1, b0, b1) = (adb[ai], adb[ai + n], bdb[bi], bdb[bi + nb]);
                let a_instr = self.av.window_mean(a0, a1, |s| s.instr).unwrap_or(0.0);
                let a_min_instr = self.av.window(a0, a1).map(|s| s.instr).fold(1.0, f64::min);
                let a_lufs = self.av.window_mean(a0, a1, |s| s.lufs_rel).unwrap_or(0.0);
                let a_perc = self.av.window_mean(a0, a1, |s| s.perc).unwrap_or(0.15);
                let b_instr = self.bv.window_mean(b0, b1, |s| s.instr).unwrap_or(0.0);
                let b_min_instr = self.bv.window(b0, b1).map(|s| s.instr).fold(1.0, f64::min);
                let b_perc = self.bv.window_mean(b0, b1, |s| s.perc).unwrap_or(0.15);
                let quiet = clamp01(-a_lufs / 4.0 + 0.5);
                let a_q =
                    0.30 * self.late_s(a0) + 0.40 * a_instr + 0.15 * quiet + 0.15 * Self::perc_s(a_perc);
                let b_q = 0.35 * self.early_s(b0) + 0.40 * b_instr + 0.25 * Self::perc_s(b_perc);
                let harm = self.local_harmonic(a0, b0);
                // Long overlaps expose key clashes -> harmony weighs more in both core and fit.
                let fit = 0.20 * tf + 0.30 * a_q + 0.30 * b_q + 0.20 * harm;
                let clash_pen = if harm < 0.6 { 2.5 * (0.6 - harm) / 0.6 } else { 0.0 };
                // Long blends are only worth it when both windows really are instrumental.
                let len_bonus = if n == 16 { 0.25 } else { 0.0 };
                let score = self.finish(self.pair.core_with(harm, 0.32), clamp01(fit), clash_pen) + len_bonus;
                let eligible = a_min_instr >= 0.5 && b_min_instr >= 0.5 && (n == 8 || harm >= 0.75);
                let cand = TechCandidate {
                    technique: t,
                    score: score.min(10.0),
                    eligible,
                    reason: if eligible {
                        format!("{n}-bar instrumental outro/intro overlap")
                    } else {
                        "outro or intro window not instrumental enough".into()
                    },
                    timing: Some(Timing {
                        a_exit_start: a0,
                        a_exit_end: a1,
                        b_entry_start: b0,
                        b_drop: b1,
                        total_bars: n as u32,
                        loop_region: None,
                    }),
                    a_q,
                    b_q,
                    fit: clamp01(fit),
                    local_harm: harm,
                };
                best = pick_better(best, cand);
            }
        }
        best.unwrap_or_else(|| TechCandidate::none(t, "no 8/16-bar on-grid window on both decks"))
    }

    fn cand_loop_extend(&self, cur: Option<f64>, tf: f64) -> TechCandidate {
        let t = Technique::OutroLoopExtend;
        let n = 8usize;
        let adb = &self.a.downbeats;
        let bdb = &self.b.downbeats;
        let tail = self.a_tail;
        let loop_bars: u32 = if tail.bars >= 4 {
            4
        } else if tail.bars >= 2 {
            2
        } else {
            1
        };
        // Loop region must be a full on-grid run inside the file.
        let li = tail.start_idx;
        if !run_ok(adb, li, loop_bars as usize, self.a_bar) {
            return TechCandidate::none(t, "no on-grid loop region at A's tail");
        }
        let loop_start = adb[li];
        if loop_start < self.min_exit_t(cur) {
            return TechCandidate::none(t, "A's playhead is already past the loop region");
        }
        let Some(nb) = self.b_bars(n) else {
            return TechCandidate::none(t, "octave fold leaves no whole-bar B window");
        };
        let loop_end = adb[li + loop_bars as usize];
        let tail_end = adb[adb.len() - 1];
        let loop_instr = self
            .av
            .window_mean(loop_start, loop_end, |s| s.instr)
            .unwrap_or(0.0);
        let loop_perc = self
            .av
            .window_mean(loop_start, loop_end, |s| s.perc)
            .unwrap_or(0.15);
        let mut best: Option<TechCandidate> = None;
        for &bi in &self.b_entry_idxs() {
            if !run_ok(bdb, bi, nb, self.b_bar) {
                continue;
            }
            let (b0, b1) = (bdb[bi], bdb[bi + nb]);
            if self.b.duration - b1 < (30.0f64).min(0.25 * self.b.duration) {
                continue;
            }
            let b_instr = self.bv.window_mean(b0, b1, |s| s.instr).unwrap_or(0.0);
            let b_perc = self.bv.window_mean(b0, b1, |s| s.perc).unwrap_or(0.15);
            let a_q = 0.55 * loop_instr + 0.30 * Self::perc_s(loop_perc) + 0.15 * (loop_bars as f64 / 4.0);
            let b_q = 0.35 * self.early_s(b0) + 0.35 * b_instr + 0.30 * Self::perc_s(b_perc);
            let harm = self.local_harmonic(loop_start, b0);
            let fit = 0.35 * tf + 0.25 * a_q + 0.25 * b_q + 0.15 * harm;
            let clash_pen = if harm < 0.55 {
                2.0 * (0.55 - harm) / 0.55
            } else {
                0.0
            };
            // Only the right tool when the clean tail is SHORT (1..<8 bars). A long tail means a
            // straight intro-over-outro is better; no tail means we'd loop vocals.
            let eligible = (1..8).contains(&tail.bars) && loop_instr >= 0.5;
            let score = self.finish(self.pair.core_with(harm, 0.26), clamp01(fit), clash_pen);
            let cand = TechCandidate {
                technique: t,
                score,
                eligible,
                reason: if eligible {
                    format!(
                        "A's clean tail is only {} bars: loop {loop_bars} bars on deck A",
                        tail.bars
                    )
                } else if tail.bars >= 8 {
                    format!("A has a {}-bar clean outro; no loop needed", tail.bars)
                } else {
                    "A ends on vocals; looping would repeat vocals".into()
                },
                timing: Some(Timing {
                    a_exit_start: loop_start,
                    a_exit_end: loop_end.min(tail_end),
                    b_entry_start: b0,
                    b_drop: b1,
                    total_bars: n as u32,
                    loop_region: Some((loop_start, loop_bars)),
                }),
                a_q,
                b_q,
                fit: clamp01(fit),
                local_harm: harm,
            };
            best = pick_better(best, cand);
        }
        best.unwrap_or_else(|| TechCandidate::none(t, "no 8-bar on-grid entry window in B"))
    }

    fn cand_echo_exit(&self, cur: Option<f64>, tf: f64) -> TechCandidate {
        let t = Technique::PhraseFilterEchoExit;
        let adb = &self.a.downbeats;
        let bdb = &self.b.downbeats;
        let min_t = self.min_exit_t(cur);
        let mut best: Option<TechCandidate> = None;
        // Phrase ends = A section boundaries (start of the next 8-bar phrase) in the back 70%.
        for s in self.av.secs.iter().filter(|s| s.pos >= 0.30) {
            let Some(end_i) = downbeat_idx_near(adb, s.t, 0.35) else {
                continue;
            };
            // Exact integer bars: try 2, fall back to 1 — never a fractional window.
            let Some(n) = [2usize, 1]
                .into_iter()
                .find(|&n| end_i >= n && run_ok(adb, end_i - n, n, self.a_bar) && self.b_bars(n).is_some())
            else {
                continue;
            };
            let nb = self.b_bars(n).unwrap_or(n);
            let (a0, a1) = (adb[end_i - n], adb[end_i]);
            if a0 < min_t {
                continue;
            }
            let exiting = self.av.section_at(a0 - 0.01);
            let ex_instr = exiting.map(|x| x.instr).unwrap_or(0.4);
            let falling = clamp01(-s.energy_jump / 4.0 + 0.3);
            let a_q = 0.35 * self.late_s(a0) + 0.25 * s.breath_s + 0.20 * falling + 0.20 * ex_instr;
            for &bi in &self.b_entry_idxs() {
                if bi + 1 >= bdb.len() {
                    continue;
                }
                // B is cued n bars early (muted, synced) and lands on Beat 1 of this phrase at bar n.
                let b_land = bdb[bi];
                if bi < nb || !run_ok(bdb, bi - nb, nb, self.b_bar) {
                    continue;
                }
                let (b_entry, b_drop) = (bdb[bi - nb], b_land);
                if self.b.duration - b_drop < (30.0f64).min(0.25 * self.b.duration) {
                    continue;
                }
                let b_sec = self.bv.section_at(b_land);
                let impact = b_sec.map(|x| clamp01(0.5 + x.lufs_rel / 4.0)).unwrap_or(0.5);
                let b_perc = b_sec.map(|x| x.perc).unwrap_or(0.15);
                let b_q = 0.35 * impact
                    + 0.25 * self.b_arrival_s(b_land).max(if bi == 0 { 0.5 } else { 0.0 })
                    + 0.20 * self.early_s(b_land)
                    + 0.20 * Self::perc_s(b_perc);
                let harm = self.local_harmonic(a0, b_land);
                let fit = 0.40 * tf + 0.30 * a_q + 0.30 * b_q;
                // A cut is less seamless than a beat-matched blend: fixed 0.8 handicap.
                let score = self.finish(self.pair.core_with(harm, 0.10), clamp01(fit), 0.8);
                let cand = TechCandidate {
                    technique: t,
                    score,
                    eligible: true,
                    reason: format!("{n}-bar phrase-end HPF + echo into B beat 1"),
                    timing: Some(Timing {
                        a_exit_start: a0,
                        a_exit_end: a1,
                        b_entry_start: b_entry,
                        b_drop,
                        total_bars: n as u32,
                        loop_region: None,
                    }),
                    a_q,
                    b_q,
                    fit: clamp01(fit),
                    local_harm: harm,
                };
                best = pick_better(best, cand);
            }
        }
        best.unwrap_or_else(|| TechCandidate::none(t, "no integer-bar phrase end in A"))
    }

    // -----------------------------------------------------------------------------------------
    // Plan construction
    // -----------------------------------------------------------------------------------------

    fn build_plan(
        &self,
        tech: Technique,
        tm: &Timing,
        opts: &PlanOptions,
        scores: TechniqueScores,
        confidence: f64,
    ) -> TransitionPlan {
        let (src, dst) = (opts.src_deck, opts.dst_deck);
        let n = tm.total_bars as f64;
        let a_bpm = r3(self.a.bpm);
        let b_bpm = r3(self.pair.b_bpm_eff);
        let tempo = tempo_ride_back(
            self.a.bpm,
            self.pair.b_bpm_eff,
            self.pair.gap,
            tech,
            tm.total_bars,
            dst,
        );
        let curves = build_curves(tech, n, src, dst);
        let loop_extend = match tm.loop_region {
            Some((ls, lb)) => LoopExtend {
                enabled: true,
                deck: src,
                loop_start_sec: r3(ls),
                loop_bars: lb,
            },
            None => LoopExtend {
                enabled: false,
                deck: src,
                loop_start_sec: 0.0,
                loop_bars: 4,
            },
        };
        let plan_id = plan_id(&self.a.content_hash, &self.b.content_hash, tech, tm);
        TransitionPlan {
            schema_version: PLAN_SCHEMA_VERSION,
            plan_id,
            technique: tech,
            src_deck: src,
            dst_deck: dst,
            a_path: self.a.canonical_path.clone(),
            b_path: self.b.canonical_path.clone(),
            a_bpm,
            b_bpm,
            sync_bpm: a_bpm,
            a_exit_start_sec: r3(tm.a_exit_start),
            a_exit_end_sec: r3(tm.a_exit_end),
            b_entry_start_sec: r3(tm.b_entry_start),
            b_drop_sec: r3(tm.b_drop),
            total_bars: tm.total_bars,
            loop_extend,
            tempo_ride_back: tempo,
            curves,
            confidence_10: confidence,
            technique_scores: scores,
            direct_mix_recommended: confidence >= DIRECT_MIX_THRESHOLD_10,
            bridge_track_suggestions: Vec::new(),
        }
    }
}

fn pick_better(cur: Option<TechCandidate>, cand: TechCandidate) -> Option<TechCandidate> {
    match cur {
        None => Some(cand),
        Some(c) => {
            // Eligible beats ineligible; then score; then earlier A exit for determinism.
            let key = |x: &TechCandidate| (x.eligible, x.score);
            let better = match key(&cand).0.cmp(&key(&c).0) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => cand.score > c.score + 1e-9,
            };
            Some(if better { cand } else { c })
        }
    }
}

fn plan_id(a_hash: &str, b_hash: &str, tech: Technique, tm: &Timing) -> String {
    let raw = format!(
        "plan-v1|{}|{}|{}|{:.3}|{:.3}|{}",
        a_hash,
        b_hash,
        tech.as_str(),
        tm.a_exit_start,
        tm.b_entry_start,
        tm.total_bars
    );
    let d = Sha1::digest(raw.as_bytes());
    d[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// Deck B tempo ride-back after the mix: from the synced tempo (`a_bpm`) back to B's own tempo
/// (`b_bpm_eff`, i.e. B's grid BPM in A's octave). Enabled when they differ by > 0.5%.
fn tempo_ride_back(
    a_bpm: f64,
    b_bpm_eff: f64,
    gap: f64,
    tech: Technique,
    total_bars: u32,
    dst: u8,
) -> TempoRideBack {
    let enabled = ((a_bpm - b_bpm_eff) / b_bpm_eff.max(1.0)).abs() > 0.005;
    let duration = match tech {
        // Long blends with a wide (>4%) sync ride back over 64 bars so the drift stays < ~0.1%/bar.
        Technique::IntroOverOutro if gap > 0.04 => 64.0,
        _ => 32.0,
    };
    TempoRideBack {
        enabled,
        deck: dst,
        start_bar: total_bars as f64,
        duration_bars: duration,
        from_bpm: r3(a_bpm),
        to_bpm: r3(b_bpm_eff),
    }
}

fn pt(bar: f64, value: f64, interp: Interp) -> CurvePoint {
    CurvePoint {
        bar: r4(bar),
        value: r4(value),
        interp,
    }
}
fn curve(deck: u8, param: CurveParam, points: Vec<CurvePoint>) -> Curve {
    Curve { deck, param, points }
}

/// Automation curves for each technique. `a` = src deck, `b` = dst deck, `n` = total bars.
/// Every non-constant segment has the same `interp` on both endpoints.
fn build_curves(tech: Technique, n: f64, a: u8, b: u8) -> Vec<Curve> {
    use CurveParam::*;
    use Interp::*;
    const BEAT: f64 = 0.25;
    match tech {
        Technique::BassSwapLive => vec![
            // B: volume in over 2 bars, highs+mids in over bars 0..4, lows killed until bar 4.
            curve(b, Volume, vec![pt(0.0, 0.0, Cos), pt(2.0, 1.0, Cos)]),
            curve(b, EqHigh, vec![pt(0.0, 0.0, Linear), pt(4.0, 1.0, Linear)]),
            curve(b, EqMid, vec![pt(0.0, 0.0, Linear), pt(4.0, 1.0, Linear)]),
            curve(
                b,
                EqLow,
                vec![
                    pt(0.0, 0.0, Linear),
                    pt(4.0, 0.0, Linear),
                    pt(4.0 + BEAT, 1.0, Linear),
                ],
            ),
            // A: clean 1-beat low swap at bar 4, then HPF sweep 0.5 -> 0.78 and fade out by bar 8.
            curve(
                a,
                EqLow,
                vec![
                    pt(0.0, 1.0, Linear),
                    pt(4.0, 1.0, Linear),
                    pt(4.0 + BEAT, 0.0, Linear),
                ],
            ),
            curve(
                a,
                Filter,
                vec![pt(0.0, 0.5, Linear), pt(4.0, 0.5, Linear), pt(n, 0.78, Linear)],
            ),
            curve(
                a,
                Volume,
                vec![pt(0.0, 1.0, Cos), pt(4.0, 1.0, Cos), pt(n, 0.0, Cos)],
            ),
        ],
        Technique::IntroOverOutro => {
            let h = n / 2.0;
            vec![
                // Equal-power crossfade across the whole overlap.
                curve(b, Volume, vec![pt(0.0, 0.0, Cos), pt(n, 1.0, Cos)]),
                curve(a, Volume, vec![pt(0.0, 1.0, Cos), pt(n, 0.0, Cos)]),
                // Subtle 1-bar bass handoff at the midpoint.
                curve(
                    b,
                    EqLow,
                    vec![pt(0.0, 0.0, Linear), pt(h, 0.0, Linear), pt(h + 1.0, 1.0, Linear)],
                ),
                curve(
                    a,
                    EqLow,
                    vec![pt(0.0, 1.0, Linear), pt(h, 1.0, Linear), pt(h + 1.0, 0.0, Linear)],
                ),
            ]
        }
        Technique::OutroLoopExtend => vec![
            // Deck A loops its tail; B comes in over bars 0..4, A leaves over bars 4..8.
            curve(b, Volume, vec![pt(0.0, 0.0, Cos), pt(4.0, 1.0, Cos)]),
            curve(
                b,
                EqLow,
                vec![
                    pt(0.0, 0.0, Linear),
                    pt(4.0, 0.0, Linear),
                    pt(4.0 + BEAT, 1.0, Linear),
                ],
            ),
            curve(
                a,
                EqLow,
                vec![
                    pt(0.0, 1.0, Linear),
                    pt(4.0, 1.0, Linear),
                    pt(4.0 + BEAT, 0.0, Linear),
                ],
            ),
            curve(
                a,
                Filter,
                vec![pt(0.0, 0.5, Linear), pt(4.0, 0.5, Linear), pt(n, 0.70, Linear)],
            ),
            curve(
                a,
                Volume,
                vec![pt(0.0, 1.0, Cos), pt(4.0, 1.0, Cos), pt(n, 0.0, Cos)],
            ),
        ],
        Technique::PhraseFilterEchoExit => {
            // B is cued `n` bars early and muted; it slams in on Beat 1 at bar n (1/64-bar declick).
            let declick = 1.0 / 64.0;
            vec![
                curve(a, Filter, vec![pt(0.0, 0.5, Linear), pt(n, 0.82, Linear)]),
                curve(a, FxWet, vec![pt(0.0, 0.0, Linear), pt(n, 0.68, Linear)]),
                curve(
                    a,
                    Volume,
                    vec![
                        pt(0.0, 1.0, Linear),
                        pt(n - BEAT, 1.0, Linear),
                        pt(n, 0.0, Linear),
                    ],
                ),
                curve(
                    b,
                    Volume,
                    vec![
                        pt(0.0, 0.0, Linear),
                        pt(n - declick, 0.0, Linear),
                        pt(n, 1.0, Linear),
                    ],
                ),
            ]
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis_store::{SectionBoundary, SectionFeature, TrackFeatures};

    /// One 8-bar section spec: (lufs, sub150_db, vocal_ratio, energy_jump, is_drop, perc_ratio).
    type Sec = (f64, f64, f64, f64, bool, f64);

    fn track(
        name: &str,
        bpm: f64,
        camelot: &str,
        secs: &[Sec],
        tail_bars: usize,
        feats: Option<TrackFeatures>,
    ) -> TrackAnalysis {
        let bar = 240.0 / bpm;
        let t0 = 0.10;
        let total_bars = secs.len() * 8 + tail_bars;
        // Partial last section if tail_bars > 0 is encoded by the last spec covering `tail_bars`.
        let downbeats: Vec<f64> = (0..=total_bars).map(|k| t0 + k as f64 * bar).collect();
        let beats: Vec<f64> = (0..=total_bars * 4).map(|k| t0 + k as f64 * bar / 4.0).collect();
        let duration = downbeats[total_bars] + 0.4;
        let mut sections = Vec::new();
        let mut sfs = Vec::new();
        let mut all: Vec<Sec> = secs.to_vec();
        if tail_bars > 0 {
            all.push(*secs.last().unwrap());
        }
        for (i, s) in all.iter().enumerate() {
            let t = t0 + (i * 8) as f64 * bar;
            sections.push(SectionBoundary {
                t,
                bar_idx: i * 8,
                lufs: s.0,
                sub150_db: s.1,
                vocal_ratio: s.2,
                energy_jump: s.3,
                is_drop: s.4,
            });
            sfs.push(SectionFeature {
                t,
                chroma: vec![],
                local_camelot: camelot.into(),
                key_strength: 0.5,
                perc_ratio: s.5,
                onset_density: 2.0,
                centroid_hz: 2000.0,
                breath_dip_db: -8.0,
                pre_chroma: vec![],
                pre_camelot: camelot.into(),
                pre_vocal_ratio: s.2,
                pre_perc_ratio: s.5,
                pre_lufs: s.0,
            });
        }
        let mut features = feats.unwrap_or_else(|| house_feats(-9.0));
        features.section_features = sfs;
        TrackAnalysis {
            content_hash: format!("hash-{name}"),
            canonical_path: format!("/music/{name}.flac"),
            duration,
            bpm,
            bpm_confidence: 0.95,
            key_name: String::new(),
            camelot: camelot.into(),
            beats,
            downbeats,
            sections,
            features: Some(features),
            updated_at: 1,
        }
    }

    fn house_feats(lufs: f64) -> TrackFeatures {
        TrackFeatures {
            energy_lufs: lufs,
            sub_ratio: 0.3,
            brightness_hz: 2500.0,
            rolloff_hz: 6000.0,
            flatness: 0.05,
            perc_ratio: 0.25,
            dynamic_range_db: 8.0,
            onset_density: 2.2,
            half_time_score: 0.3,
            groove_hist: vec![1.0, 0.2, 0.6, 0.2, 0.9, 0.2, 0.6, 0.2],
            vibe_vec: vec![0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.1, 0.2],
            section_features: vec![],
        }
    }

    // Section archetypes (vocal_ratio is relative to the track median ~0.55-0.6).
    const INTRO: Sec = (-11.0, -16.0, 0.15, 0.0, false, 0.28);
    const BUILD: Sec = (-10.0, -15.0, 0.20, 1.0, false, 0.26);
    const DROP: Sec = (-7.5, -9.0, 0.60, 4.5, true, 0.30);
    const VERSE: Sec = (-8.5, -11.0, 0.70, -1.0, false, 0.24);
    const CHORUS: Sec = (-7.0, -9.5, 0.75, 1.5, true, 0.28);
    const BREAK: Sec = (-11.5, -20.0, 0.25, -4.0, false, 0.12);
    const OUTRO: Sec = (-10.5, -14.0, 0.12, -2.0, false, 0.28);

    /// Club track with a long 16-bar instrumental intro and outro.
    fn club(name: &str, bpm: f64, cam: &str) -> TrackAnalysis {
        track(
            name,
            bpm,
            cam,
            &[
                INTRO, INTRO, DROP, VERSE, CHORUS, BREAK, BUILD, DROP, CHORUS, VERSE, CHORUS, OUTRO, OUTRO,
            ],
            0,
            None,
        )
    }

    fn opts() -> PlanOptions {
        PlanOptions::default()
    }

    fn assert_curve_bounds(p: &TransitionPlan) {
        for c in &p.curves {
            let (lo, hi) = c.param.range();
            assert!(c.deck == p.src_deck || c.deck == p.dst_deck);
            assert!(!c.points.is_empty());
            for w in c.points.windows(2) {
                assert!(w[1].bar > w[0].bar, "bars strictly increasing in {:?}", c.param);
                if (w[1].value - w[0].value).abs() > 1e-12 {
                    assert_eq!(w[0].interp, w[1].interp, "ambiguous interp in {:?}", c.param);
                }
            }
            for p2 in &c.points {
                assert!(
                    p2.value >= lo && p2.value <= hi,
                    "{:?}={} out of range",
                    c.param,
                    p2.value
                );
                assert!(p2.bar >= 0.0 && p2.bar <= p.total_bars as f64 + 1e-9);
            }
        }
    }

    /// Executor invariant: Deck B runs at `sync_bpm / b_bpm`, so over `total_bars` A-bars its file
    /// advances `total_bars * 240 / b_bpm` seconds — exactly `b_drop_sec - b_entry_start_sec`.
    fn assert_plan_invariants(p: &TransitionPlan, rel_tol: f64) {
        assert_curve_bounds(p);
        let expected = p.total_bars as f64 * 240.0 / p.b_bpm;
        let got = p.b_drop_sec - p.b_entry_start_sec;
        assert!(
            (got / expected - 1.0).abs() <= rel_tol,
            "B window {got:.3}s != {expected:.3}s ({} bars @ b_bpm {}) for {:?}",
            p.total_bars,
            p.b_bpm,
            p.technique
        );
        assert_eq!(p.sync_bpm, p.a_bpm);
        assert_eq!(p.tempo_ride_back.from_bpm, p.sync_bpm);
        assert_eq!(p.tempo_ride_back.to_bpm, p.b_bpm);
    }

    fn assert_on_grid(t: f64, dbs: &[f64]) {
        assert!(
            dbs.iter().any(|d| (d - t).abs() < 0.0015),
            "{t} not on a downbeat"
        );
    }

    #[test]
    fn intro_over_outro_wins_for_long_instrumental_outro_and_intro() {
        let a = club("a", 124.0, "8A");
        let b = club("b", 124.0, "8A");
        let r = plan_transition(&a, &b, &opts()).unwrap();
        let p = &r.plan;
        assert_eq!(p.technique, Technique::IntroOverOutro, "{:#?}", r.debug);
        assert!(p.total_bars == 8 || p.total_bars == 16);
        assert!(p.direct_mix_recommended);
        assert!(p.confidence_10 >= 7.5);
        assert_on_grid(p.a_exit_start_sec, &a.downbeats);
        assert_on_grid(p.a_exit_end_sec, &a.downbeats);
        assert_on_grid(p.b_entry_start_sec, &b.downbeats);
        assert_on_grid(p.b_drop_sec, &b.downbeats);
        // Exit is in A's outro (late), not the mid-song chorus.
        assert!(
            p.a_exit_start_sec > 0.6 * a.duration,
            "exit at {}",
            p.a_exit_start_sec
        );
        // Entry is B's intro (early).
        assert!(p.b_entry_start_sec < 0.2 * b.duration);
        assert!(!p.tempo_ride_back.enabled);
        assert!(!p.loop_extend.enabled);
        assert_plan_invariants(p, 0.01);
        // Equal-power crossfade curves.
        let a_vol = p
            .curves
            .iter()
            .find(|c| c.deck == 1 && c.param == CurveParam::Volume)
            .unwrap();
        assert_eq!(a_vol.points[0].interp, Interp::Cos);
        assert_eq!(a_vol.points.last().unwrap().value, 0.0);
    }

    #[test]
    fn bass_swap_live_wins_when_tracks_are_vocal_but_drum_driven() {
        // A ends on its vocal hook (no instrumental outro -> no intro-over-outro); B has an 8-bar
        // drum intro then a drop: the classic club bass swap, 125 -> 120 BPM (4.2%).
        let a = track(
            "a",
            125.0,
            "8A",
            &[
                INTRO, DROP, VERSE, CHORUS, BREAK, BUILD, DROP, CHORUS, VERSE, CHORUS, CHORUS,
            ],
            0,
            None,
        );
        let b = track(
            "b",
            120.0,
            "9A",
            &[
                INTRO, DROP, VERSE, CHORUS, BREAK, BUILD, DROP, CHORUS, VERSE, CHORUS, OUTRO,
            ],
            0,
            None,
        );
        let r = plan_transition(&a, &b, &opts()).unwrap();
        let p = &r.plan;
        assert_eq!(p.technique, Technique::BassSwapLive, "{:#?}", r.debug);
        assert_eq!(p.total_bars, 8);
        assert_plan_invariants(p, 0.01);
        // Clean 1-beat low swap at bar 4.
        let a_low = p
            .curves
            .iter()
            .find(|c| c.deck == 1 && c.param == CurveParam::EqLow)
            .unwrap();
        let b_low = p
            .curves
            .iter()
            .find(|c| c.deck == 2 && c.param == CurveParam::EqLow)
            .unwrap();
        assert_eq!(
            a_low.points.iter().map(|x| (x.bar, x.value)).collect::<Vec<_>>(),
            vec![(0.0, 1.0), (4.0, 1.0), (4.25, 0.0)]
        );
        assert_eq!(
            b_low.points.iter().map(|x| (x.bar, x.value)).collect::<Vec<_>>(),
            vec![(0.0, 0.0), (4.0, 0.0), (4.25, 1.0)]
        );
        let a_filt = p
            .curves
            .iter()
            .find(|c| c.deck == 1 && c.param == CurveParam::Filter)
            .unwrap();
        assert_eq!(a_filt.points.last().unwrap().value, 0.78);
        // 125 vs 120 = 4.2% -> ride-back from 125 to 120 over 32 bars starting at bar 8.
        let t = &p.tempo_ride_back;
        assert!(t.enabled);
        assert_eq!(
            (t.deck, t.start_bar, t.duration_bars, t.from_bpm, t.to_bpm),
            (2, 8.0, 32.0, 125.0, 120.0)
        );
        assert_eq!(p.sync_bpm, 125.0);
    }

    #[test]
    fn outro_loop_extend_when_clean_tail_is_short() {
        // A: vocals right up to a 3-bar instrumental tail.
        let mut secs = vec![
            INTRO, DROP, VERSE, CHORUS, VERSE, CHORUS, VERSE, CHORUS, CHORUS, VERSE,
        ];
        secs.push(OUTRO); // becomes partial (tail_bars)
        let a = {
            let mut t = track("a", 126.0, "8A", &secs[..secs.len() - 1], 3, None);
            // Make the trailing partial section the clean outro.
            let last = t.sections.len() - 1;
            t.sections[last].vocal_ratio = 0.10;
            t.sections[last].lufs = -10.5;
            t
        };
        let b = club("b", 126.0, "8A");
        let r = plan_transition(&a, &b, &opts()).unwrap();
        let p = &r.plan;
        assert_eq!(r.debug.a_clean_tail_bars, 3);
        assert_eq!(p.technique, Technique::OutroLoopExtend, "{:#?}", r.debug);
        let le = &p.loop_extend;
        assert!(le.enabled);
        assert_eq!(le.deck, 1);
        assert_eq!(le.loop_bars, 2); // 3-bar tail -> largest power-of-two loop that fits
        assert_on_grid(le.loop_start_sec, &a.downbeats);
        let loop_end = le.loop_start_sec + le.loop_bars as f64 * 240.0 / 126.0;
        assert!(loop_end <= a.downbeats[a.downbeats.len() - 1] + 0.002);
        assert_eq!(p.a_exit_start_sec, le.loop_start_sec);
        assert_eq!(p.total_bars, 8);
        assert_plan_invariants(p, 0.01);
    }

    #[test]
    fn loop_extend_uses_four_bars_when_tail_allows() {
        let secs = vec![
            INTRO, DROP, VERSE, CHORUS, VERSE, CHORUS, VERSE, CHORUS, CHORUS, VERSE,
        ];
        let mut a = track("a", 126.0, "8A", &secs, 6, None);
        let last = a.sections.len() - 1;
        a.sections[last].vocal_ratio = 0.10;
        let r = plan_transition(&a, &club("b", 126.0, "8A"), &opts()).unwrap();
        assert_eq!(r.debug.a_clean_tail_bars, 6);
        assert_eq!(r.plan.technique, Technique::OutroLoopExtend, "{:#?}", r.debug);
        assert_eq!(r.plan.loop_extend.loop_bars, 4);
    }

    #[test]
    fn echo_exit_wins_for_wide_tempo_gap_with_exact_integer_bars() {
        // 128 -> 115 BPM: 10.2% gap. Blends are out (> 6-8%), echo exit (<= 14%) remains.
        let a = club("a", 128.0, "8A");
        let b = club("b", 115.0, "8A");
        let r = plan_transition(&a, &b, &opts()).unwrap();
        let p = &r.plan;
        assert_eq!(p.technique, Technique::PhraseFilterEchoExit, "{:#?}", r.debug);
        assert!(p.total_bars == 1 || p.total_bars == 2);
        assert_on_grid(p.a_exit_start_sec, &a.downbeats);
        assert_on_grid(p.a_exit_end_sec, &a.downbeats);
        let span_bars = (p.a_exit_end_sec - p.a_exit_start_sec) / (240.0 / 128.0);
        assert!((span_bars - p.total_bars as f64).abs() < 0.01, "span {span_bars}");
        // B is cued exactly n of its own bars early (muted) and lands on Beat 1 at bar n.
        assert_on_grid(p.b_entry_start_sec, &b.downbeats);
        assert_on_grid(p.b_drop_sec, &b.downbeats);
        let pre_bars = (p.b_drop_sec - p.b_entry_start_sec) / (240.0 / 115.0);
        assert!((pre_bars - p.total_bars as f64).abs() < 0.01);
        // Synced at 128 during the exit, eased back to 115 over 32 bars.
        let t = &p.tempo_ride_back;
        assert!(t.enabled);
        assert_eq!(
            (t.from_bpm, t.to_bpm, t.start_bar, t.duration_bars),
            (128.0, 115.0, p.total_bars as f64, 32.0)
        );
        let filt = p.curves.iter().find(|c| c.param == CurveParam::Filter).unwrap();
        assert_eq!(
            (filt.points[0].value, filt.points.last().unwrap().value),
            (0.5, 0.82)
        );
        let wet = p.curves.iter().find(|c| c.param == CurveParam::FxWet).unwrap();
        assert_eq!(
            (wet.points[0].value, wet.points.last().unwrap().value),
            (0.0, 0.68)
        );
        // Blend techniques are reported but capped.
        assert!(p.technique_scores.bass_swap_live <= INELIGIBLE_CAP_10);
        assert!(p.technique_scores.intro_over_outro <= INELIGIBLE_CAP_10);
        assert_plan_invariants(p, 0.01);
    }

    #[test]
    fn echo_exit_falls_back_to_one_bar_never_fractional() {
        // Downbeat grid with a broken bar right before each phrase start forces n = 1.
        let mut a = club("a", 128.0, "8A");
        let bar = 240.0 / 128.0;
        for s in a.sections.clone() {
            if let Some(i) = downbeat_idx_near(&a.downbeats, s.t, 0.01) {
                if i >= 2 {
                    a.downbeats[i - 2] -= 0.6 * bar; // 2-bar run now spans 1.6 bars -> rejected
                }
            }
        }
        let b = club("b", 115.0, "8A");
        let p = plan_transition(&a, &b, &opts()).unwrap().plan;
        assert_eq!(p.technique, Technique::PhraseFilterEchoExit);
        assert_eq!(p.total_bars, 1);
        assert_on_grid(p.a_exit_start_sec, &a.downbeats);
        assert_on_grid(p.a_exit_end_sec, &a.downbeats);
    }

    #[test]
    fn scorer_is_competitive_not_a_ladder() {
        // Bass swap is ELIGIBLE here, yet echo exit must win because its score is higher
        // (harsh key clash punishes the long beat-matched blends, barely affects a 1-2 bar exit).
        let a = club("a", 124.0, "8A");
        let b = club("b", 124.0, "2B");
        let r = plan_transition(&a, &b, &opts()).unwrap();
        let bs = r
            .debug
            .techniques
            .iter()
            .find(|t| t.technique == Technique::BassSwapLive)
            .unwrap();
        assert!(bs.eligible, "{:#?}", r.debug);
        let best = Technique::ALL
            .iter()
            .copied()
            .max_by(|x, y| cmp_f64(r.plan.technique_scores.get(*x), r.plan.technique_scores.get(*y)))
            .unwrap();
        assert_eq!(r.plan.technique, best);
        assert_eq!(
            r.plan.confidence_10,
            r.plan.technique_scores.get(r.plan.technique)
        );
        assert_eq!(
            r.plan.technique,
            Technique::PhraseFilterEchoExit,
            "{:#?}",
            r.debug
        );
    }

    #[test]
    fn camelot_wheel_compat_has_no_pitch_shift_credit() {
        assert_eq!(camelot_wheel_compat("8A", "8A"), 1.0);
        assert_eq!(camelot_wheel_compat("8A", "8B"), 0.92);
        assert_eq!(camelot_wheel_compat("8A", "9A"), 0.88);
        assert_eq!(camelot_wheel_compat("12A", "1A"), 0.88);
        assert!(camelot_wheel_compat("8A", "2B") <= 0.25);
        assert_eq!(camelot_wheel_compat("??", "8A"), 0.60);
    }

    #[test]
    fn ride_back_math() {
        // Within 0.5% -> no ride-back (B simply stays synced).
        let r = tempo_ride_back(124.0, 124.3, 0.0024, Technique::BassSwapLive, 8, 2);
        assert!(!r.enabled);
        // > 0.5% -> 32-bar ride-back starting when the mix ends.
        let r = tempo_ride_back(125.0, 120.0, 0.04, Technique::BassSwapLive, 8, 2);
        assert!(r.enabled);
        assert_eq!(
            (r.deck, r.from_bpm, r.to_bpm, r.start_bar, r.duration_bars),
            (2, 125.0, 120.0, 8.0, 32.0)
        );
        // Intro-over-outro: wide (>4%) gap rides back over 64 bars, small gap over 32.
        assert_eq!(
            tempo_ride_back(126.0, 120.0, 0.05, Technique::IntroOverOutro, 16, 2).duration_bars,
            64.0
        );
        assert_eq!(
            tempo_ride_back(122.0, 120.0, 0.0167, Technique::IntroOverOutro, 16, 2).duration_bars,
            32.0
        );
        // Executor rate math: dst rate = sync_bpm / b_bpm, ride-back rate = bpm / b_bpm.
        let (gap, eff, m) = folded_tempo(140.0, 72.0);
        assert_eq!((eff, m), (144.0, 2.0));
        assert!((gap - 4.0 / 140.0).abs() < 1e-12);
        let r = tempo_ride_back(140.0, eff, gap, Technique::BassSwapLive, 8, 2);
        assert!(r.enabled);
        assert_eq!((r.from_bpm, r.to_bpm), (140.0, 144.0));
        // Physical playback rate of B's file: 140/144 = 0.9722 => 72 * 0.9722 = 70 BPM = half of 140.
        assert!((72.0 * (r.from_bpm / eff) - 70.0).abs() < 1e-9);
        assert!((r.to_bpm / eff - 1.0).abs() < 1e-12);
    }

    #[test]
    fn octave_folded_plan_reports_b_bpm_in_a_octave() {
        let a = club("a", 140.0, "8A");
        let b = club("b", 72.0, "8A");
        let p = plan_transition(&a, &b, &opts()).unwrap().plan;
        assert_eq!(p.b_bpm, 144.0);
        assert_eq!(p.sync_bpm, 140.0);
        assert_eq!(
            (p.tempo_ride_back.from_bpm, p.tempo_ride_back.to_bpm),
            (140.0, 144.0)
        );
        // Half-time B covers n/2 of its own bars during n A-bars.
        assert_on_grid(p.b_entry_start_sec, &b.downbeats);
        assert_on_grid(p.b_drop_sec, &b.downbeats);
        let b_native_bars = (p.b_drop_sec - p.b_entry_start_sec) / (240.0 / 72.0);
        assert!(
            (b_native_bars - p.total_bars as f64 / 2.0).abs() < 0.01,
            "{b_native_bars}"
        );
        assert_plan_invariants(&p, 0.01);
        let echo = PairContext::new(&a, &b)
            .unwrap()
            .best_candidate(Technique::PhraseFilterEchoExit, None);
        // 1 A-bar would be half a B-bar (B unmuted on beat 3): only 2-bar echo exits are allowed.
        assert_eq!(echo.timing.unwrap().total_bars, 2);

        // A 80 / B 160 (double-time): B covers 2n of its own bars.
        let a = club("a80", 80.0, "8A");
        let b = club("b160", 160.0, "8A");
        let p = plan_transition(&a, &b, &opts()).unwrap().plan;
        assert_eq!(p.b_bpm, 80.0);
        let b_native_bars = (p.b_drop_sec - p.b_entry_start_sec) / (240.0 / 160.0);
        assert!(
            (b_native_bars - 2.0 * p.total_bars as f64).abs() < 0.01,
            "{b_native_bars}"
        );
        assert_on_grid(p.b_drop_sec, &b.downbeats);
        assert_plan_invariants(&p, 0.01);
    }

    #[test]
    fn selection_prefers_eligible_over_capped_ineligible() {
        let mk = |t, score, eligible| TechCandidate {
            timing: Some(Timing {
                a_exit_start: 0.0,
                a_exit_end: 1.0,
                b_entry_start: 0.0,
                b_drop: 1.0,
                total_bars: 1,
                loop_region: None,
            }),
            score,
            eligible,
            ..TechCandidate::none(t, "")
        };
        let cands = vec![
            mk(Technique::BassSwapLive, INELIGIBLE_CAP_10, false),
            mk(Technique::IntroOverOutro, 2.4, true),
            TechCandidate {
                score: 9.0,
                ..TechCandidate::none(Technique::OutroLoopExtend, "no anchors")
            },
            mk(Technique::PhraseFilterEchoExit, 2.1, true),
        ];
        assert_eq!(select_best(&cands), Some(1));
        assert_eq!(select_best(&cands[..1]), Some(0)); // all ineligible: best capped one
        assert_eq!(select_best(&cands[2..3]), None); // nothing anchored
    }

    #[test]
    fn loop_extend_respects_playhead() {
        let secs = vec![
            INTRO, DROP, VERSE, CHORUS, VERSE, CHORUS, VERSE, CHORUS, CHORUS, VERSE,
        ];
        let mut a = track("a", 126.0, "8A", &secs, 6, None);
        let last = a.sections.len() - 1;
        a.sections[last].vocal_ratio = 0.10;
        let b = club("b", 126.0, "8A");
        let cur = a.downbeats[a.downbeats.len() - 3]; // already inside the clean tail
        let o = PlanOptions {
            a_current_pos_sec: Some(cur),
            ..opts()
        };
        let cand = PairContext::new(&a, &b)
            .unwrap()
            .best_candidate(Technique::OutroLoopExtend, Some(cur));
        assert!(cand.timing.is_none(), "{}", cand.reason);
        if let Ok(r) = plan_transition(&a, &b, &o) {
            assert!(!r.plan.loop_extend.enabled);
            assert!(r.plan.a_exit_start_sec >= cur);
        }
    }

    #[test]
    fn all_techniques_curves_within_mixxx_ranges() {
        for t in Technique::ALL {
            for n in [1.0, 2.0, 8.0, 16.0] {
                if (t == Technique::PhraseFilterEchoExit) != (n <= 2.0) {
                    continue;
                }
                let p = TransitionPlan {
                    total_bars: n as u32,
                    curves: build_curves(t, n, 1, 2),
                    ..sample_plan()
                };
                assert_curve_bounds(&p);
            }
        }
    }

    /// TOPIA TWINS-style: 80 BPM dense rage vs 160 BPM sparse chill. The octave fold makes the
    /// tempo look perfect; energy/vibe/groove feel must sink it.
    fn rage_80() -> TrackAnalysis {
        let f = TrackFeatures {
            energy_lufs: -7.0,
            perc_ratio: 0.42,
            onset_density: 3.5,
            half_time_score: 0.15,
            groove_hist: vec![1.0, 0.9, 0.8, 0.9, 1.0, 0.9, 0.8, 0.9],
            vibe_vec: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..house_feats(-7.0)
        };
        track(
            "rage80",
            80.0,
            "12A",
            &[VERSE, CHORUS, VERSE, CHORUS, VERSE, CHORUS, VERSE, CHORUS],
            0,
            Some(f),
        )
    }
    fn chill_160() -> TrackAnalysis {
        let f = TrackFeatures {
            energy_lufs: -14.5,
            perc_ratio: 0.08,
            onset_density: 1.1,
            half_time_score: 0.85,
            groove_hist: vec![1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
            vibe_vec: vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..house_feats(-14.5)
        };
        track(
            "chill160",
            160.0,
            "5B",
            &[
                INTRO, INTRO, VERSE, CHORUS, VERSE, CHORUS, BREAK, CHORUS, OUTRO, OUTRO, OUTRO, OUTRO,
            ],
            0,
            Some(f),
        )
    }
    /// Bridge: 160-ish, mid energy, half-time feel close to both.
    fn bridge_c(name: &str, bpm: f64, cam: &str, lufs: f64) -> TrackAnalysis {
        let f = TrackFeatures {
            energy_lufs: lufs,
            perc_ratio: 0.25,
            onset_density: 2.0,
            half_time_score: 0.5,
            groove_hist: vec![1.0, 0.45, 0.4, 0.45, 0.55, 0.45, 0.4, 0.45],
            vibe_vec: vec![0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ..house_feats(lufs)
        };
        track(
            name,
            bpm,
            cam,
            &[
                INTRO, INTRO, DROP, VERSE, CHORUS, BREAK, BUILD, DROP, CHORUS, OUTRO, OUTRO,
            ],
            0,
            Some(f),
        )
    }

    #[test]
    fn honest_dont_mix_directly_and_bridge_search() {
        let a = rage_80();
        let b = chill_160();
        let direct = plan_transition(&a, &b, &opts()).unwrap();
        assert!(
            direct.plan.confidence_10 < DIRECT_MIX_THRESHOLD_10,
            "{:#?}",
            direct.debug
        );
        assert!(!direct.plan.direct_mix_recommended);

        let lib = vec![
            a.clone(),
            b.clone(),
            bridge_c("bridge_good", 160.0, "12A", -10.5),
            bridge_c("bridge_ok", 158.0, "1A", -11.0),
            bridge_c("bridge_far_tempo", 120.0, "12A", -10.5), // 120 is >14% from 80*2=160 and 160
            bridge_c("bridge_meh", 161.0, "7B", -9.5),
        ];
        let res = plan_with_bridges(&a, &b, &lib, &opts()).unwrap();
        let br = &res.plan.bridge_track_suggestions;
        assert!(!br.is_empty() && br.len() <= 3, "{br:#?}");
        // Never A or B, never the tempo-unreachable one, sorted by min(score) desc.
        assert!(br
            .iter()
            .all(|s| s.path != a.canonical_path && s.path != b.canonical_path));
        assert!(br.iter().all(|s| !s.path.contains("far_tempo")));
        for w in br.windows(2) {
            assert!(w[0].bridge_score_10 >= w[1].bridge_score_10);
        }
        for s in br {
            assert!((s.bridge_score_10 - s.a_to_c_score_10.min(s.c_to_b_score_10)).abs() < 0.051);
            assert!(s.bridge_score_10 > res.plan.confidence_10);
        }
        // Deterministic.
        let again = plan_with_bridges(&a, &b, &lib, &opts()).unwrap();
        assert_eq!(again.plan, res.plan);
    }

    #[test]
    fn bridge_search_empty_when_nothing_beats_direct() {
        let a = club("a", 124.0, "8A");
        let b = club("b", 124.0, "8A");
        let direct = direct_score(&a, &b).unwrap().0;
        let lib = vec![club("c", 124.0, "8A")];
        assert!(find_bridge_tracks(&a, &b, &lib, direct.max(9.99), 3).is_empty());
        assert!(find_bridge_tracks(&a, &b, &lib, 0.0, 0).is_empty());
    }

    #[test]
    fn current_position_filters_exits() {
        let a = club("a", 124.0, "8A");
        let b = club("b", 124.0, "8A");
        let cur = 0.8 * a.duration;
        let o = PlanOptions {
            a_current_pos_sec: Some(cur),
            ..opts()
        };
        let p = plan_transition(&a, &b, &o).unwrap().plan;
        assert!(p.a_exit_start_sec >= cur, "{} < {}", p.a_exit_start_sec, cur);
    }

    #[test]
    fn inconsistent_grid_vs_bpm_is_planned_but_never_recommended() {
        let a = club("a", 124.0, "8A");
        let mut b = club("b", 124.0, "8A");
        b.bpm = 186.0; // grid still says 124-BPM bars: analysis disagreement
        let r = plan_transition(&a, &b, &opts()).unwrap();
        assert!(r.features["grid_mismatch_max"] > GRID_MISMATCH_TOL);
        assert!(!r.plan.direct_mix_recommended, "{:#?}", r.debug);
    }

    #[test]
    fn plan_request_body_defaults() {
        let r: PlanRequest = serde_json::from_str(r#"{"a_path":"/x/a.flac","b_path":"/x/b.flac"}"#).unwrap();
        assert_eq!(
            (r.options.src_deck, r.options.dst_deck, r.options.max_bridges),
            (1, 2, 3)
        );
        assert!(r.options.bridge_search && r.options.a_current_pos_sec.is_none());
        let r: PlanRequest = serde_json::from_str(
            r#"{"a_path":"a","b_path":"b","src_deck":2,"dst_deck":1,"a_current_pos_sec":61.5,"bridge_search":false}"#,
        )
        .unwrap();
        assert_eq!((r.options.src_deck, r.options.dst_deck), (2, 1));
        assert_eq!(r.options.a_current_pos_sec, Some(61.5));
        assert!(!r.options.bridge_search);
    }

    #[test]
    fn rejects_tracks_without_grid() {
        let mut a = club("a", 124.0, "8A");
        a.downbeats.clear();
        assert!(plan_transition(&a, &club("b", 124.0, "8A"), &opts()).is_err());
    }

    #[test]
    fn plan_id_is_deterministic_sha1_16hex() {
        let a = club("a", 124.0, "8A");
        let b = club("b", 124.0, "8A");
        let p1 = plan_transition(&a, &b, &opts()).unwrap().plan;
        let p2 = plan_transition(&a, &b, &opts()).unwrap().plan;
        assert_eq!(p1.plan_id, p2.plan_id);
        assert_eq!(p1.plan_id.len(), 16);
        assert!(p1
            .plan_id
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn features_map_for_ratings() {
        let r = plan_transition(&club("a", 124.0, "8A"), &club("b", 124.0, "8A"), &opts()).unwrap();
        for k in [
            "tempo_gap_pct",
            "vibe",
            "energy",
            "groove",
            "harmonic",
            "a_exit_quality",
            "b_entry_quality",
            "tech_is_intro_over_outro",
            "score_bass_swap_live",
        ] {
            assert!(r.features.contains_key(k), "missing {k}");
        }
        assert!(r.features.values().all(|v| v.is_finite()));
        let onehot: f64 = Technique::ALL
            .iter()
            .map(|t| r.features[&format!("tech_is_{}", t.as_str())])
            .sum();
        assert_eq!(onehot, 1.0);
    }

    fn sample_plan() -> TransitionPlan {
        TransitionPlan {
            schema_version: 1,
            plan_id: "0123456789abcdef".into(),
            technique: Technique::BassSwapLive,
            src_deck: 1,
            dst_deck: 2,
            a_path: "/abs/path/a.flac".into(),
            b_path: "/abs/path/b.flac".into(),
            a_bpm: 125.0,
            b_bpm: 120.0,
            sync_bpm: 125.0,
            a_exit_start_sec: 137.3,
            a_exit_end_sec: 152.66,
            b_entry_start_sec: 16.0,
            b_drop_sec: 31.36,
            total_bars: 8,
            loop_extend: LoopExtend {
                enabled: false,
                deck: 1,
                loop_start_sec: 0.0,
                loop_bars: 4,
            },
            tempo_ride_back: TempoRideBack {
                enabled: true,
                deck: 2,
                start_bar: 8.0,
                duration_bars: 32.0,
                from_bpm: 125.0,
                to_bpm: 120.0,
            },
            curves: vec![Curve {
                deck: 1,
                param: CurveParam::Volume,
                points: vec![pt(0.0, 1.0, Interp::Linear), pt(4.0, 0.0, Interp::Cos)],
            }],
            confidence_10: 9.1,
            technique_scores: TechniqueScores {
                bass_swap_live: 9.1,
                intro_over_outro: 8.4,
                outro_loop_extend: 2.0,
                phrase_filter_echo_exit: 7.7,
            },
            direct_mix_recommended: true,
            bridge_track_suggestions: vec![],
        }
    }

    #[test]
    fn exact_json_serialization_matches_contract() {
        let s = serde_json::to_string(&sample_plan()).unwrap();
        let expected = concat!(
            r#"{"schema_version":1,"plan_id":"0123456789abcdef","technique":"bass_swap_live","#,
            r#""src_deck":1,"dst_deck":2,"a_path":"/abs/path/a.flac","b_path":"/abs/path/b.flac","#,
            r#""a_bpm":125.0,"b_bpm":120.0,"sync_bpm":125.0,"a_exit_start_sec":137.3,"#,
            r#""a_exit_end_sec":152.66,"b_entry_start_sec":16.0,"b_drop_sec":31.36,"total_bars":8,"#,
            r#""loop_extend":{"enabled":false,"deck":1,"loop_start_sec":0.0,"loop_bars":4},"#,
            r#""tempo_ride_back":{"enabled":true,"deck":2,"start_bar":8.0,"duration_bars":32.0,"from_bpm":125.0,"to_bpm":120.0},"#,
            r#""curves":[{"deck":1,"param":"volume","points":[{"bar":0.0,"value":1.0,"interp":"linear"},{"bar":4.0,"value":0.0,"interp":"cos"}]}],"#,
            r#""confidence_10":9.1,"technique_scores":{"bass_swap_live":9.1,"intro_over_outro":8.4,"outro_loop_extend":2.0,"phrase_filter_echo_exit":7.7},"#,
            r#""direct_mix_recommended":true,"bridge_track_suggestions":[]}"#
        );
        assert_eq!(s, expected);
        // Round-trip the contract example.
        let back: TransitionPlan = serde_json::from_str(expected).unwrap();
        assert_eq!(back, sample_plan());
        // Every enum spelling from the contract parses.
        for (k, v) in [
            ("technique", r#""intro_over_outro""#),
            ("technique", r#""outro_loop_extend""#),
            ("technique", r#""phrase_filter_echo_exit""#),
        ] {
            let mut val: serde_json::Value = serde_json::from_str(expected).unwrap();
            val[k] = serde_json::from_str(v).unwrap();
            serde_json::from_value::<TransitionPlan>(val).unwrap();
        }
        for p in ["volume", "eq_low", "eq_mid", "eq_high", "filter", "fx_wet"] {
            serde_json::from_value::<CurveParam>(serde_json::json!(p)).unwrap();
        }
        for i in ["linear", "cos", "step"] {
            serde_json::from_value::<Interp>(serde_json::json!(i)).unwrap();
        }
    }

    #[test]
    fn generated_plan_json_has_exact_contract_keys_and_rounded_numbers() {
        let p = plan_transition(&club("a", 124.0, "8A"), &club("b", 121.0, "8A"), &opts())
            .unwrap()
            .plan;
        let v = serde_json::to_value(&p).unwrap();
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        let mut expected = vec![
            "schema_version",
            "plan_id",
            "technique",
            "src_deck",
            "dst_deck",
            "a_path",
            "b_path",
            "a_bpm",
            "b_bpm",
            "sync_bpm",
            "a_exit_start_sec",
            "a_exit_end_sec",
            "b_entry_start_sec",
            "b_drop_sec",
            "total_bars",
            "loop_extend",
            "tempo_ride_back",
            "curves",
            "confidence_10",
            "technique_scores",
            "direct_mix_recommended",
            "bridge_track_suggestions",
        ];
        let mut got = keys.clone();
        got.sort();
        expected.sort();
        assert_eq!(got, expected);
        // Serialized seconds never carry float noise like 137.30000000000001.
        let s = serde_json::to_string(&p).unwrap();
        assert!(!s.contains("00000000"), "{s}");
        assert!(!s.contains("99999999"), "{s}");
    }

    /// Real-library sanity pass (read-only). Run with:
    /// `cargo test --lib planner::tests::real_library -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn real_library_sanity() {
        let conn = rusqlite::Connection::open_with_flags(
            crate::analysis_store::ANALYSIS_DB_PATH.as_str(),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let mut st = conn
            .prepare(
                "SELECT a.content_hash, a.canonical_path, a.duration, a.bpm, a.bpm_confidence, a.camelot,
                        a.beats_json, a.downbeats_json, a.sections_json,
                        f.energy_lufs, f.perc_ratio, f.onset_density, f.half_time_score, f.flatness,
                        f.groove_hist_json, f.vibe_vec_json, f.section_features_json
                 FROM track_analysis a JOIN track_features f USING(content_hash)",
            )
            .unwrap();
        let lib: Vec<TrackAnalysis> = st
            .query_map([], |r| {
                let js = |i: usize| -> rusqlite::Result<String> { r.get(i) };
                Ok(TrackAnalysis {
                    content_hash: r.get(0)?,
                    canonical_path: r.get(1)?,
                    duration: r.get(2)?,
                    bpm: r.get(3)?,
                    bpm_confidence: r.get(4)?,
                    key_name: String::new(),
                    camelot: r.get(5)?,
                    beats: serde_json::from_str(&js(6)?).unwrap_or_default(),
                    downbeats: serde_json::from_str(&js(7)?).unwrap_or_default(),
                    sections: serde_json::from_str(&js(8)?).unwrap_or_default(),
                    features: Some(TrackFeatures {
                        energy_lufs: r.get(9)?,
                        perc_ratio: r.get(10)?,
                        onset_density: r.get(11)?,
                        half_time_score: r.get(12)?,
                        flatness: r.get(13)?,
                        groove_hist: serde_json::from_str(&js(14)?).unwrap_or_default(),
                        vibe_vec: serde_json::from_str(&js(15)?).unwrap_or_default(),
                        section_features: serde_json::from_str(&js(16)?).unwrap_or_default(),
                        sub_ratio: 0.0,
                        brightness_hz: 0.0,
                        rolloff_hz: 0.0,
                        dynamic_range_db: 0.0,
                    }),
                    updated_at: 0,
                })
            })
            .unwrap()
            .flatten()
            .collect();
        assert!(lib.len() > 100);
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut rec = 0;
        let mut total = 0;
        let mut loop_checked = 0;
        let mut grid_bad = 0;
        let started = std::time::Instant::now();
        for i in (0..lib.len()).step_by(7).take(150) {
            let j = (i * 31 + 17) % lib.len();
            if i == j {
                continue;
            }
            if let Ok(r) = plan_transition(&lib[i], &lib[j], &opts()) {
                total += 1;
                *counts.entry(r.plan.technique.as_str()).or_default() += 1;
                if r.plan.direct_mix_recommended {
                    rec += 1;
                }
                if r.features["grid_mismatch_max"] <= GRID_MISMATCH_TOL {
                    assert_plan_invariants(&r.plan, 0.25);
                } else {
                    // Analysis grid disagrees with BPM: always penalized below the threshold.
                    assert_curve_bounds(&r.plan);
                    assert!(!r.plan.direct_mix_recommended);
                    grid_bad += 1;
                }
                if r.plan.loop_extend.enabled {
                    loop_checked += 1;
                    assert_on_grid(r.plan.loop_extend.loop_start_sec, &lib[i].downbeats);
                }
            }
        }
        println!(
            "planned {total} pairs in {:?}: {counts:?}, recommended {rec}, loops {loop_checked}, grid-mismatch {grid_bad}",
            started.elapsed()
        );
        let topia = lib.iter().find(|t| t.canonical_path.contains("TOPIA TWINS"));
        if let Some(a) = topia {
            let mut shown = 0;
            for b in lib.iter().filter(|t| {
                t.bpm > 150.0
                    && t.bpm < 170.0
                    && t.features
                        .as_ref()
                        .map(|f| f.energy_lufs < -12.0 && f.onset_density < 1.8)
                        .unwrap_or(false)
            }) {
                let t0 = std::time::Instant::now();
                let Ok(r) = plan_with_bridges(a, b, &lib, &opts()) else {
                    continue;
                };
                println!(
                    "TOPIA -> {} : {:.1} {:?} rec={} bridges={:?} ({:?})",
                    b.canonical_path.rsplit('/').next().unwrap_or(""),
                    r.plan.confidence_10,
                    r.plan.technique,
                    r.plan.direct_mix_recommended,
                    r.plan
                        .bridge_track_suggestions
                        .iter()
                        .map(|s| (
                            s.path.rsplit('/').next().unwrap_or("").to_string(),
                            s.bridge_score_10
                        ))
                        .collect::<Vec<_>>(),
                    t0.elapsed()
                );
                assert!(!r.plan.direct_mix_recommended);
                shown += 1;
                if shown >= 3 {
                    break;
                }
            }
        }
        assert!(counts.len() >= 2, "degenerate technique distribution: {counts:?}");
    }
}
