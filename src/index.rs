use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use sha1::{Digest as Sha1Digest, Sha1};

use crate::analysis_store::{
    camelot_compatibility, chroma_cosine_shifted, cosine_sim, AnalysisStore, TrackAnalysis,
    BRIDGE_DIR, PROFILES_INDEX_PATH,
};

use std::sync::LazyLock;

fn default_mixxx_db_path() -> String {
    if let Ok(v) = std::env::var("MIXXX_DB_PATH") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    let container = format!(
        "{home}/Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx/mixxxdb.sqlite"
    );
    if Path::new(&container).exists() {
        return container;
    }
    let std_mac = format!("{home}/Library/Application Support/Mixxx/mixxxdb.sqlite");
    if Path::new(&std_mac).exists() {
        return std_mac;
    }
    container
}

pub static MIXXX_DB_PATH: LazyLock<String> = LazyLock::new(default_mixxx_db_path);

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TrackProfile {
    pub id: String,
    pub path: String,
    pub artist: String,
    pub title: String,
    pub bpm: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EdgeRecord {
    pub a_id: String,
    pub b_id: String,
    pub a_name: String,
    pub b_name: String,
    pub a_path: String,
    pub b_path: String,
    pub a_bpm: f64,
    pub b_bpm: f64,
    pub tempo_ratio: f64,
    pub shift_st: i32,
    pub a_t0: f64,
    pub b_t0: f64,
    #[serde(default)]
    pub cocola_both: f64,
    #[serde(default)]
    pub rank_score: f64,
}

#[derive(Debug, Deserialize)]
struct ProfilesIndexFile {
    profiles: Vec<TrackProfile>,
    #[serde(default)]
    edges_by_a_path: HashMap<String, Vec<EdgeRecord>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatibilityFactors {
    pub vibe: f64,
    pub energy: f64,
    pub harmonic: f64,
    pub groove: f64,
    pub structure: f64,
    pub lufs_diff_db: f64,
    pub chroma_sim: f64,
    pub bpm_gap_pct: f64,
    pub octave_folded: bool,
}

#[derive(Debug, Clone)]
pub struct PairCompatibility {
    pub score: f64,
    pub transition_type: &'static str,
    pub badge: &'static str,
    pub regime: &'static str,
    pub tempo_gap: f64,
    pub tempo_ratio: f64,
    pub b_bpm_eff: f64,
    pub oct_mult: f64,
    pub b_shift_st: i32,
    pub local_clash_st: i32,
    pub vocal_over_ready: bool,
    pub bass_swap_ready: bool,
    pub filter_wash_ready: bool,
    pub factors: CompatibilityFactors,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Suggestion {
    pub b_path: String,
    pub b_title: String,
    pub b_artist: String,
    pub b_bpm: f64,
    pub b_camelot: String,
    pub a_t0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub a_t_end: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b_t_start: Option<f64>,
    pub b_t0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tempo_ratio: Option<f64>,
    pub shift_st: i32,
    pub cocola: f64,
    pub style: String,
    pub transition_type: String,
    pub badge: String,
    pub regime: String,
    pub key_compat: f64,
    pub cached: bool,
    pub score: f64,
    pub rating_10: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub factors: Option<CompatibilityFactors>,
}

pub struct MusicIndex {
    pub profiles_by_path: HashMap<String, TrackProfile>,
    pub edges_by_a_path: HashMap<String, Vec<EdgeRecord>>,
    pub meta_by_path: HashMap<String, (String, String)>, // canonical_path -> (artist, title)
}

pub fn norm_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_sp = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_sp = false;
        } else if !last_sp {
            out.push(' ');
            last_sp = true;
        }
    }
    out.trim().to_string()
}

pub fn resolve_path(p: &str) -> String {
    if p.is_empty() {
        return String::new();
    }
    fs::canonicalize(p)
        .map(|pb| pb.to_string_lossy().to_string())
        .unwrap_or_else(|_| p.to_string())
}

pub fn bridge_cache_key(
    hash_a: &str,
    hash_b: &str,
    a_t0: f64,
    b_t_post: f64,
    transition_type: &str,
    blend_bars: usize,
) -> String {
    let ver = "v13gated";
    let raw = format!(
        "{}|{}|{}|{:.3}|{:.3}|{}|{}",
        ver, hash_a, hash_b, a_t0, b_t_post, transition_type, blend_bars
    );
    let mut h = Sha1::new();
    h.update(raw.as_bytes());
    let d = h.finalize();
    let mut hex = String::with_capacity(16);
    for b in &d[..8] {
        hex.push_str(&format!("{:02x}", b));
    }
    hex
}

/// Returns `(best_gap, folded_ratio, b_bpm_eff, oct_mult)` where `b_bpm_eff = b_bpm * oct_mult`
/// and `folded_ratio = b_bpm_eff / a_bpm`.
pub fn best_folded_tempo(a_bpm: f64, b_bpm: f64) -> (f64, f64, f64, f64) {
    let a = a_bpm.max(40.0);
    let b = b_bpm.max(40.0);
    let mut best_gap = 99.0;
    let mut best_tr = 1.0;
    let mut best_b_eff = b;
    let mut best_m = 1.0;
    for m in [1.0, 0.5, 2.0] {
        let b_eff = b * m;
        let tr = b_eff / a;
        let g = (tr - 1.0).abs();
        if g < best_gap {
            best_gap = g;
            best_tr = tr;
            best_b_eff = b_eff;
            best_m = m;
        }
    }
    (best_gap, best_tr, best_b_eff, best_m)
}

/// Choose blend length in bars (6 or 8 bars) so tempo glide stays <= 1.0%/bar while remaining punchy.
pub fn choose_blend_bars(a_bpm: f64, b_bpm_eff: f64, a_dur: f64, b_dur: f64) -> usize {
    let pct = ((b_bpm_eff - a_bpm).abs() / a_bpm.max(40.0)) * 100.0;
    let min_for_glide = (pct / 0.95).ceil() as usize;
    let bar_b = 240.0 / b_bpm_eff.max(40.0);
    let mut bars = if b_bpm_eff < 96.0 { 4 } else { 8 };
    bars = bars.max(min_for_glide).max(4).min(8);
    // Keep blend <= 30% of shorter track unless glide demands more
    if (bars as f64) * bar_b > b_dur * 0.30 || (bars as f64) * bar_b > a_dur * 0.35 {
        bars = min_for_glide.max(4).min(6);
    }
    bars
}

/// Pick up to `max_cands` verified Track A section downbeats for transition entry `a_t0`.
/// Guarantees:
/// - Every candidate sits exactly on a verified downbeat (from Beat This!)
/// - `a_t0 >= leadin_sec + 0.05` so >= 1 full bar bit-identical lead-in always fits
/// - `a_t0 <= duration - min_after_sec`
/// - Candidates are spaced at least ~4 bars apart so we test genuinely distinct musical phrases!
pub fn pick_a_section_candidates(
    a: &TrackAnalysis,
    current_pos_sec: Option<f64>,
    leadin_sec: f64,
    min_after_sec: f64,
    max_cands: usize,
) -> Vec<f64> {
    let min_t = leadin_sec + 0.05;
    let max_t = a.duration - min_after_sec;
    if max_t <= min_t || max_cands == 0 {
        return Vec::new();
    }
    let bar_a = 240.0 / a.bpm.max(50.0);
    let min_spacing = (3.5 * bar_a).max(4.0);

    let sec_cands: Vec<(f64, f64, f64, bool)> = a
        .sections
        .iter()
        .filter(|s| s.t >= min_t && s.t <= max_t)
        .map(|s| (s.t, s.lufs, s.vocal_ratio, s.is_drop))
        .collect();

    let mut chosen: Vec<f64> = Vec::with_capacity(max_cands);
    let push_spaced = |out: &mut Vec<f64>, t: f64| {
        if out.len() < max_cands && out.iter().all(|&prev| (prev - t).abs() >= min_spacing) {
            out.push(t);
        }
    };

    if let Some(cur) = current_pos_sec {
        if cur.is_finite() && cur >= 0.0 {
            let target_min = cur + 12.0;
            for &(t, lufs, _, _) in &sec_cands {
                if t >= target_min && lufs > -22.0 {
                    push_spaced(&mut chosen, t);
                }
            }
            if chosen.is_empty() {
                for &db in &a.downbeats {
                    if db >= (cur + 6.0).max(min_t) && db <= max_t {
                        push_spaced(&mut chosen, db);
                    }
                }
            }
            if !chosen.is_empty() {
                return chosen;
            }
        }
    }

    // No playback cursor (or near end): rank strong PHRASE-ALIGNED sections in [18%..68%] of Track A
    if !sec_cands.is_empty() {
        let lo = (0.18 * a.duration).max(min_t);
        let hi = (0.68 * a.duration).min(max_t);
        let mut pool: Vec<(f64, f64, f64, bool)> = sec_cands
            .iter()
            .filter(|c| c.0 >= lo && c.0 <= hi)
            .copied()
            .collect();
        if pool.len() < max_cands {
            pool = sec_cands;
        }
        // Phrase-alignment-first Track A ranking:
        //   1. Clean 4-bar or 8-bar phrase resolution onto the next musical section boundary
        //   2. Clean natural vocal exit breath (`breath_dip_db`) from enriched section_features
        //   3. High-impact section boundary (`is_drop`) + active loudness/vocal presence
        let phrase_rank = |t: f64, lufs: f64, voc: f64, is_drop: bool| -> f64 {
            let tol = 0.45 * bar_a;
            let lands_4b = a
                .sections
                .iter()
                .any(|s| (s.t - (t + 4.0 * bar_a)).abs() <= tol);
            let lands_8b = a
                .sections
                .iter()
                .any(|s| (s.t - (t + 8.0 * bar_a)).abs() <= tol);
            let phrase_fit = if lands_4b || lands_8b { 4.2 } else { 0.0 };

            let breath_bonus = a
                .features
                .as_ref()
                .and_then(|f| {
                    f.section_features
                        .iter()
                        .min_by(|x, y| {
                            (x.t - t)
                                .abs()
                                .partial_cmp(&(y.t - t).abs())
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .filter(|sf| (sf.t - t).abs() <= 2.5)
                })
                .map(|sf| {
                    if sf.breath_dip_db > -5.0 {
                        -2.5
                    } else {
                        ((-sf.breath_dip_db - 4.0).clamp(0.0, 14.0)) * 0.35
                    }
                })
                .unwrap_or(0.0);

            phrase_fit + breath_bonus + (if is_drop { 1.8 } else { 0.0 }) + 0.65 * lufs + 2.2 * voc
        };
        pool.sort_by(|x, y| {
            let sx = phrase_rank(x.0, x.1, x.2, x.3);
            let sy = phrase_rank(y.0, y.1, y.2, y.3);
            sy.partial_cmp(&sx).unwrap_or(std::cmp::Ordering::Equal)
        });
        for &(t, _, _, _) in &pool {
            push_spaced(&mut chosen, t);
        }
        if !chosen.is_empty() {
            return chosen;
        }
    }

    // Fallback to verified downbeats around 35% of Track A
    let target = (0.35 * a.duration).clamp(min_t, max_t);
    let mut dbs: Vec<f64> = a
        .downbeats
        .iter()
        .copied()
        .filter(|&t| t >= min_t && t <= max_t)
        .collect();
    dbs.sort_by(|x, y| {
        (*x - target)
            .abs()
            .partial_cmp(&(*y - target).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for db in dbs {
        push_spaced(&mut chosen, db);
    }
    chosen
}

/// Pick a verified Track A section downbeat for transition entry `a_t0`.
pub fn pick_a_section_anchor(
    a: &TrackAnalysis,
    current_pos_sec: Option<f64>,
    leadin_sec: f64,
    min_after_sec: f64,
) -> Result<f64, String> {
    pick_a_section_candidates(a, current_pos_sec, leadin_sec, min_after_sec, 1)
        .into_iter()
        .next()
        .ok_or_else(|| {
            format!(
                "No verified downbeats available in Track A (dur={:.1}s, leadin={:.1}s, min_after={:.1}s)",
                a.duration, leadin_sec, min_after_sec
            )
        })
}

/// Pick a verified Track B high-energy drop/chorus section downbeat `b_t_post` (where native Track B takes over!).
/// Guarantees:
/// - `b_t_post` sits on a verified downbeat
/// - `b_dur - b_t_post >= 50.5s` when `b_dur >= 90.0s` (strictly satisfies `song2_remaining`!)
/// - `b_t_post >= min_b_t_post` (so blend slice `[b_t0 .. b_t_post]` fits cleanly!)
pub fn pick_b_drop_anchor(b: &TrackAnalysis, min_b_t_post: f64) -> Result<f64, String> {
    let min_rem = if b.duration >= 90.0 { 52.0 } else { 15.0 };
    let max_t = (b.duration - min_rem).min(0.62 * b.duration);
    let min_t = min_b_t_post.max(2.0);
    if max_t <= min_t {
        // Relax 62% cap slightly if track is short, while ALWAYS preserving >= 50.5s remaining!
        let hard_max = b.duration - if b.duration >= 90.0 { 50.5 } else { 12.0 };
        if hard_max <= min_t {
            return Err(format!(
                "Track B too short ({:.1}s) for min_b_t_post={:.1}s + 50s remaining",
                b.duration, min_t
            ));
        }
        return pick_b_from_range(b, min_t, hard_max);
    }
    pick_b_from_range(b, min_t, max_t)
}

fn pick_b_from_range(b: &TrackAnalysis, min_t: f64, max_t: f64) -> Result<f64, String> {
    // Compute section-level jumps (sub150_db jump + LUFS jump from preceding 8-bar section)
    // so we prioritize TRUE Bar-1 chorus/hook drops after a build/breakdown rather than mid-verse continuations!
    let in_range: Vec<(usize, &crate::analysis_store::SectionBoundary, f64, f64)> = b
        .sections
        .iter()
        .enumerate()
        .filter(|(_, s)| s.t >= min_t && s.t <= max_t)
        .map(|(idx, s)| {
            let (prev_sub, prev_lufs) = if idx > 0 {
                (b.sections[idx - 1].sub150_db, b.sections[idx - 1].lufs)
            } else {
                (-40.0, -25.0)
            };
            let sub_jump = (s.sub150_db - prev_sub).max(0.0);
            let lufs_jump = (s.lufs - prev_lufs).max(0.0);
            (idx, s, sub_jump, lufs_jump)
        })
        .collect();

    if !in_range.is_empty() {
        let max_lufs = in_range
            .iter()
            .map(|(_, s, _, _)| s.lufs)
            .fold(f64::NEG_INFINITY, f64::max);

        // 1. Prioritize TRUE Bar-1 chorus/hook drops: strong energy + heavy sub + genuine positive jump!
        let true_drops: Vec<_> = in_range
            .iter()
            .filter(|(_, s, sub_jump, _)| {
                s.lufs >= max_lufs - 3.5
                    && s.sub150_db > -22.0
                    && (s.energy_jump >= 3.0
                        || *sub_jump >= 6.0
                        || (s.is_drop && s.energy_jump >= 1.0))
            })
            .collect();

        if !true_drops.is_empty() {
            let best = true_drops
                .iter()
                .max_by(|(_, sx, sjx, ljx), (_, sy, sjy, ljy)| {
                    let score = |s: &crate::analysis_store::SectionBoundary, sj: f64, lj: f64| {
                        let early_intro_pen = if s.t < 14.0 { 4.5 } else { 0.0 };
                        1.4 * s.lufs
                            + 0.35 * s.sub150_db
                            + 1.0 * s.energy_jump.clamp(0.0, 14.0)
                            + 0.50 * sj.clamp(0.0, 22.0)
                            + 0.70 * lj.clamp(0.0, 8.0)
                            + if s.is_drop { 3.0 } else { 0.0 }
                            - early_intro_pen
                            - 0.045 * s.t
                    };
                    score(sx, *sjx, *ljx)
                        .partial_cmp(&score(sy, *sjy, *ljy))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            return Ok(best.1.t);
        }

        // 2. Fallback: verified `is_drop == true` 8-bar sections in `[min_t .. max_t]`
        let drops: Vec<_> = in_range.iter().filter(|(_, s, _, _)| s.is_drop).collect();
        if !drops.is_empty() {
            let best = drops
                .iter()
                .max_by(|(_, x, sjx, _), (_, y, sjy, _)| {
                    let sx = x.lufs + 0.35 * x.sub150_db + 0.8 * x.energy_jump.max(0.0) + 0.3 * sjx - 0.045 * x.t;
                    let sy = y.lufs + 0.35 * y.sub150_db + 0.8 * y.energy_jump.max(0.0) + 0.3 * sjy - 0.045 * y.t;
                    sx.partial_cmp(&sy).unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();
            return Ok(best.1.t);
        }

        // 3. Otherwise strongest verified 8-bar section in `[min_t .. max_t]`
        let best = in_range
            .iter()
            .max_by(|(_, x, sjx, _), (_, y, sjy, _)| {
                let sx = x.lufs + 0.35 * x.sub150_db + 0.6 * x.energy_jump.max(0.0) + 0.3 * sjx;
                let sy = y.lufs + 0.35 * y.sub150_db + 0.6 * y.energy_jump.max(0.0) + 0.3 * sjy;
                sx.partial_cmp(&sy).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        return Ok(best.1.t);
    }

    // 4. Fallback: verified downbeat nearest to 25% of Track B within `[min_t .. max_t]`
    let target = (0.25 * b.duration).clamp(min_t, max_t);
    if let Some(&db) = b
        .downbeats
        .iter()
        .filter(|&&t| t >= min_t && t <= max_t)
        .min_by(|x, y| {
            (**x - target)
                .abs()
                .partial_cmp(&(**y - target).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    {
        return Ok(db);
    }

    Err("No verified downbeats available in Track B".to_string())
}

/// Find the verified downbeat `bars` bars AFTER `target_t` in Track B's verified downbeat grid.
pub fn downbeat_bars_after(downbeats: &[f64], target_t: f64, bars: usize, bpm: f64) -> Option<f64> {
    if downbeats.is_empty() || bars == 0 {
        return None;
    }
    let idx = downbeats
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| {
            (*x - target_t)
                .abs()
                .partial_cmp(&(*y - target_t).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)?;
    let expected_span = (bars as f64) * 240.0 / bpm.max(40.0);
    if idx + bars < downbeats.len() {
        let cand = downbeats[idx + bars];
        let actual_span = cand - downbeats[idx];
        if actual_span > 0.75 * expected_span && actual_span < 1.30 * expected_span {
            return Some(cand);
        }
    }
    let approx = target_t + expected_span;
    downbeats
        .iter()
        .copied()
        .min_by(|x, y| {
            (*x - approx)
                .abs()
                .partial_cmp(&(*y - approx).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .filter(|&t| (t - approx).abs() < 1.2 && t > target_t + 0.5)
}

/// Find the verified downbeat `bars_before` bars earlier than `b_t_post` in Track B's verified downbeat grid.
pub fn downbeat_bars_before(downbeats: &[f64], target_t: f64, bars: usize, bpm: f64) -> Option<f64> {
    if downbeats.is_empty() {
        return None;
    }
    let idx = downbeats
        .iter()
        .enumerate()
        .min_by(|(_, x), (_, y)| {
            (*x - target_t)
                .abs()
                .partial_cmp(&(*y - target_t).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)?;
    if idx >= bars {
        let cand = downbeats[idx - bars];
        let expected_span = (bars as f64) * 240.0 / bpm.max(40.0);
        let actual_span = downbeats[idx] - cand;
        if actual_span > 0.75 * expected_span && actual_span < 1.30 * expected_span {
            return Some(cand);
        }
    }
    // Search closest downbeat to `target_t - bars * bar_sec`
    let approx = target_t - (bars as f64) * 240.0 / bpm.max(40.0);
    if approx < 0.2 {
        return None;
    }
    downbeats
        .iter()
        .copied()
        .min_by(|x, y| {
            (*x - approx)
                .abs()
                .partial_cmp(&(*y - approx).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .filter(|&t| (t - approx).abs() < 1.2)
}

/// Extract `total_beats + 1` monotonically spaced, GLITCH-IMMUNE beat timestamps starting
/// from `anchor_t`.
///
/// Why PLL-smoothed instead of raw `beats[i0 + k]`:
/// `Beat This!` (`dbn=False`) occasionally emits spurious double-triggers or 80ms fill glitches
/// (e.g. `90210` at 206s: `0.32s, 0.46s, 0.28s, 0.08s`). Feeding raw glitches into RubberBand
/// stretches a 0.32s slice to 0.74s (2.3x slow-motion!) and desyncs every subsequent beat.
/// Instead, we estimate the clean local median inlier beat period around `anchor_t` and run a
/// phase-locked grid that gently tracks clean verified beats within ±45ms while completely
/// ignoring outlier/fill glitches!
pub fn build_source_beat_list(
    beats: &[f64],
    anchor_t: f64,
    total_beats: usize,
    bpm_native: f64,
    oct_mult: f64,
) -> Vec<f64> {
    let nominal_native = 60.0 / bpm_native.max(40.0);
    // Estimate true local inlier beat period in [anchor_t - 10s .. anchor_t + span + 10s]
    let span_est = (total_beats as f64) * (nominal_native / oct_mult.max(0.25));
    let mut local_ibs: Vec<f64> = beats
        .windows(2)
        .filter(|w| w[0] >= anchor_t - 10.0 && w[1] <= anchor_t + span_est + 10.0)
        .map(|w| w[1] - w[0])
        .filter(|&dt| dt >= 0.88 * nominal_native && dt <= 1.12 * nominal_native)
        .collect();
    let local_native = if local_ibs.len() >= 4 {
        local_ibs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // IMPORTANT: Beat This! outputs timestamps quantized to 20ms (50 FPS).
        // Taking the raw median (`local_ibs[len / 2]`) snaps a true 0.750s (80 BPM) beat
        // to EITHER 0.740s or 0.760s — causing a systematic ±10ms/beat (±160ms/4-bar!)
        // opposing drift between Track A and Track B!
        // A 15% trimmed mean of inlier deltas preserves sub-millisecond true tempo while
        // still rejecting Beat This! double-trigger / fill glitches completely.
        let trim = (local_ibs.len() as f64 * 0.15).floor() as usize;
        let slice = if local_ibs.len() > 2 * trim + 1 {
            &local_ibs[trim..local_ibs.len() - trim]
        } else {
            &local_ibs[..]
        };
        let mean = slice.iter().sum::<f64>() / (slice.len() as f64);
        // If trimmed mean agrees closely with global nominal BPM (within 0.6%), snap lightly
        // toward nominal to avoid finite-window quantization bias on exact studio grids.
        if ((mean - nominal_native) / nominal_native).abs() < 0.006 {
            0.5 * mean + 0.5 * nominal_native
        } else {
            mean
        }
    } else {
        nominal_native
    };
    let beat_eff = local_native / oct_mult.max(0.25);

    let mut out = Vec::with_capacity(total_beats + 1);
    out.push(anchor_t);
    if beats.len() < 4 {
        for k in 1..=total_beats {
            out.push(anchor_t + (k as f64) * beat_eff);
        }
        return out;
    }

    // Track clean verified beats via phase-locked loop (PLL) — max ±45ms pull, strict step bounds!
    let mut t_phase = anchor_t;
    for k in 1..=total_beats {
        let predicted = t_phase + beat_eff;
        let ideal = anchor_t + (k as f64) * beat_eff;
        // Blend lightly toward constant-tempo ideal so cumulative drift stays bounded
        let target = 0.65 * ideal + 0.35 * predicted;

        // Only snap to raw `beats` on integer native beat positions (for oct_mult <= 1.0 or even k on 2.0x)
        let should_snap = oct_mult <= 1.1 || (k % 2 == 0);
        let mut next_t = target;
        if should_snap {
            // Binary search nearest verified beat to `target`
            let idx = beats.partition_point(|&b| b < target);
            let mut best_cand: Option<f64> = None;
            let mut best_err = 0.045_f64;
            for j in [idx.saturating_sub(1), idx] {
                if let Some(&b) = beats.get(j) {
                    let err = (b - target).abs();
                    if err < best_err {
                        best_err = err;
                        best_cand = Some(b);
                    }
                }
            }
            if let Some(cand) = best_cand {
                let prev = *out.last().unwrap();
                let step = cand - prev;
                if step >= 0.93 * beat_eff && step <= 1.07 * beat_eff {
                    next_t = 0.40 * cand + 0.60 * target;
                }
            }
        }
        let prev = *out.last().unwrap();
        let clamped = next_t.clamp(prev + 0.94 * beat_eff, prev + 1.06 * beat_eff);
        out.push(clamped);
        t_phase = clamped;
    }
    out
}

/// Comprehensive 7-Factor Pro-DJ Pair Compatibility Scorer.
/// Evaluates:
///   1. Energy & loudness arc at Track A's exit section vs Track B's drop/entry section
///   2. Vibe / timbre / instrumentation similarity (24-dim standardized fingerprint + COCOLA)
///   3. True tempo & rhythmic groove compatibility (tightened <=5% stretch, groove histogram, half-time & onset-density feel)
///   4. Local mix-window harmonic consonance (harmonic-only local chroma + local Camelot, immune to beat switches!)
///   5. Upfront phrase & vocal-space readiness (A vocal presence + exit breath dip, B pre-drop vocal/percussion check)
///   6. Honest tier routing (`vocal_over` -> `bass_swap_blend` -> `filter_wash` -> `echo_out`)
pub fn evaluate_pair_compatibility(
    a: &TrackAnalysis,
    b: &TrackAnalysis,
    a_t0: Option<f64>,
    b_t_post: Option<f64>,
    edge_cocola: f64,
) -> PairCompatibility {
    let (gap, tr, b_bpm_eff, oct_mult) = best_folded_tempo(a.bpm, b.bpm);
    let octave_folded = (oct_mult - 1.0).abs() > 0.05;

    let a_sec = a_t0.and_then(|t| a.section_near(t));
    let b_sec = b_t_post.and_then(|t| b.section_near(t));
    let a_sf = a_t0.and_then(|t| a.section_feature_near(t));
    let b_sf = b_t_post.and_then(|t| b.section_feature_near(t));

    // ------------------------------------------------------------------
    // FACTOR 1: Energy & Loudness Arc (exit A vs entry/drop B)
    // ------------------------------------------------------------------
    let a_lufs = a_sec
        .map(|s| s.lufs)
        .or_else(|| a.features.as_ref().map(|f| f.energy_lufs))
        .unwrap_or(-11.0);
    let b_lufs = b_sec
        .map(|s| s.lufs)
        .or_else(|| b.features.as_ref().map(|f| f.energy_lufs))
        .unwrap_or(-11.0);
    let body_lufs_diff = match (&a.features, &b.features) {
        (Some(fa), Some(fb)) => (fa.energy_lufs - fb.energy_lufs).abs(),
        _ => (a_lufs - b_lufs).abs(),
    };
    let sec_lufs_diff = (a_lufs - b_lufs).abs();
    let lufs_diff = 0.60 * sec_lufs_diff + 0.40 * body_lufs_diff;
    // ReplayGain / stem gain matching handles 1990s (-12 LUFS) vs 2020s (-6 LUFS) mastering loudness!
    // Only heavily penalize loudness gaps when at least one track is genuinely quiet/ambient (< -14.5 LUFS).
    let both_loud_masters = a_lufs >= -14.5 && b_lufs >= -14.5;
    let lufs_free_band = if both_loud_masters { 4.5 } else { 1.5 };
    let lufs_score = (1.0 - ((lufs_diff - lufs_free_band).max(0.0) / 6.5)).clamp(0.0, 1.0);

    // Compare LUFS-normalized sub balance (sub150_db - lufs) so older quieter masters aren't double-penalized!
    let sub_diff = match (a_sec, b_sec) {
        (Some(sa), Some(sb)) => {
            let a_rel_sub = sa.sub150_db - sa.lufs;
            let b_rel_sub = sb.sub150_db - sb.lufs;
            (a_rel_sub - b_rel_sub).abs()
        }
        _ => 3.0,
    };
    let sub_score = (1.0 - ((sub_diff - 3.5).max(0.0) / 10.5)).clamp(0.0, 1.0);

    let perc_diff = match (a_sf, b_sf) {
        (Some(sfa), Some(sfb)) => (sfa.perc_ratio - sfb.perc_ratio).abs(),
        _ => match (&a.features, &b.features) {
            (Some(fa), Some(fb)) => (fa.perc_ratio - fb.perc_ratio).abs(),
            _ => 0.12,
        },
    };
    let perc_score = (1.0 - ((perc_diff - 0.08).max(0.0) / 0.30)).clamp(0.0, 1.0);
    let energy_score = (0.48 * lufs_score + 0.26 * sub_score + 0.26 * perc_score).clamp(0.0, 1.0);

    // ------------------------------------------------------------------
    // FACTOR 2: Vibe / Timbre / Instrumentation Similarity (library-centered + local section!)
    // ------------------------------------------------------------------
    let mut vibe_score = match (&a.features, &b.features) {
        (Some(fa), Some(fb)) => {
            // Centered vibe_vec cosine now has true zero mean [-1..+1]!
            let raw_cos = cosine_sim(&fa.vibe_vec, &fb.vibe_vec);
            let vibe_cos = ((raw_cos + 0.35) / 1.25).clamp(0.0, 1.0);
            // Local section brightness & percussion match (catches 2-part songs like Pyramids!)
            let (a_cent, b_cent) = match (a_sf, b_sf) {
                (Some(sfa), Some(sfb)) if sfa.centroid_hz > 100.0 && sfb.centroid_hz > 100.0 => {
                    (sfa.centroid_hz, sfb.centroid_hz)
                }
                _ => (fa.brightness_hz.max(250.0), fb.brightness_hz.max(250.0)),
            };
            let bright_oct = (a_cent.max(250.0) / b_cent.max(250.0)).log2().abs();
            let bright_s = (1.0 - (bright_oct / 1.05).min(1.0)).clamp(0.0, 1.0);
            let sec_perc_diff = match (a_sf, b_sf) {
                (Some(sfa), Some(sfb)) => (sfa.perc_ratio - sfb.perc_ratio).abs(),
                _ => (fa.perc_ratio - fb.perc_ratio).abs(),
            };
            let sec_perc_s = (1.0 - (sec_perc_diff / 0.28).min(1.0)).clamp(0.0, 1.0);
            let flat_log_diff = ((fa.flatness.max(1e-4) / fb.flatness.max(1e-4)).log10()).abs();
            let flat_s = (1.0 - (flat_log_diff / 1.05).min(1.0)).clamp(0.0, 1.0);
            (0.54 * vibe_cos + 0.20 * bright_s + 0.16 * sec_perc_s + 0.10 * flat_s).clamp(0.0, 1.0)
        }
        _ => 0.52,
    };
    if edge_cocola > 0.0 {
        let coco_boost = ((edge_cocola / 80.0).clamp(0.0, 1.0)) * 0.14;
        vibe_score = (vibe_score + coco_boost).clamp(0.0, 1.0);
    }

    // ------------------------------------------------------------------
    // FACTOR 3: True Rhythmic Feel & Groove Pocket (not just math 2:1!)
    // ------------------------------------------------------------------
    let (mut groove_score, octave_feel_ok) = match (&a.features, &b.features) {
        (Some(fa), Some(fb)) => {
            let gh_raw = cosine_sim(&fa.groove_hist, &fb.groove_hist);
            let gh_s = ((gh_raw - 0.60) / 0.38).clamp(0.0, 1.0);
            let dens_min = fa.onset_density.min(fb.onset_density);
            let dens_max = fa.onset_density.max(fb.onset_density);
            let dens_ratio = (dens_min + 0.30) / (dens_max + 0.30);
            let ht_compat = (1.0 - (fa.half_time_score - fb.half_time_score).abs() * 1.15).clamp(0.0, 1.0);
            let mut g = 0.44 * gh_s + 0.30 * dens_ratio + 0.26 * ht_compat;

            let mut oct_ok = true;
            if octave_folded {
                // Octave fold (2x / 0.5x) only feels natural if drum density & rhythmic vibe actually match!
                let feel_mismatch = dens_ratio < 0.52 || (fa.perc_ratio - fb.perc_ratio).abs() > 0.20;
                if feel_mismatch {
                    g *= 0.62;
                    oct_ok = false;
                } else {
                    g *= 0.88;
                }
            }
            (g.clamp(0.0, 1.0), oct_ok)
        }
        _ => (if octave_folded { 0.58 } else { 0.72 }, !octave_folded),
    };
    if edge_cocola >= 45.0 {
        groove_score = (groove_score + 0.10).clamp(0.0, 1.0);
    }

    // ------------------------------------------------------------------
    // FACTOR 4: Local Mix-Window Harmonic Consonance (Chroma + Local Key)
    // ------------------------------------------------------------------
    let a_cam_eff = match a_sf {
        Some(sf) if !sf.local_camelot.is_empty() && sf.key_strength >= 0.22 => sf.local_camelot.as_str(),
        _ => a.camelot.as_str(),
    };
    let b_cam_eff = match b_sf {
        Some(sf) if !sf.pre_camelot.is_empty() && sf.key_strength >= 0.22 => sf.pre_camelot.as_str(),
        Some(sf) if !sf.local_camelot.is_empty() && sf.key_strength >= 0.22 => sf.local_camelot.as_str(),
        _ => b.camelot.as_str(),
    };
    let (cam_score, raw_b_shift, mut local_clash_st) = camelot_compatibility(a_cam_eff, b_cam_eff);
    let (glob_cam_score, _, glob_clash_st) = camelot_compatibility(&a.camelot, &b.camelot);

    let b_key_str_early = b_sf.map(|s| s.key_strength).unwrap_or(0.55);
    let (chroma_sim, best_b_shift) = match (a_sf, b_sf) {
        (Some(sfa), Some(sfb)) if sfa.chroma.len() == 12 && sfb.pre_chroma.len() == 12 => {
            // Compare A's exit chroma against B's pre-drop + drop chroma via mean-centered Pearson correlation!
            let mut b_mix_chroma = [0.0f64; 12];
            for i in 0..12 {
                let c_drop = sfb.chroma.get(i).copied().unwrap_or(0.0);
                let c_pre = sfb.pre_chroma.get(i).copied().unwrap_or(c_drop);
                b_mix_chroma[i] = 0.65 * c_pre + 0.35 * c_drop;
            }
            let p0 = chroma_cosine_shifted(&sfa.chroma, &b_mix_chroma, 0);
            let p_cam = chroma_cosine_shifted(&sfa.chroma, &b_mix_chroma, raw_b_shift);
            let mut best_p = p0;
            let mut best_s = 0;
            if raw_b_shift != 0 && p_cam > best_p + 0.08 {
                best_p = p_cam;
                best_s = raw_b_shift;
            }
            for s in [-1, 1] {
                let ps = chroma_cosine_shifted(&sfa.chroma, &b_mix_chroma, s);
                if ps > best_p + 0.14 {
                    best_p = ps;
                    best_s = s;
                }
            }
            // NEVER let sparse 2-note chroma erase a global tritone/major clash (e.g. 11A vs 5A)!
            // Only relax local Camelot clash when global Camelot isn't a severe clash (<= 3) OR Track B is non-tonal (< 0.40).
            if best_p >= 0.62 && local_clash_st > 2 && (glob_clash_st <= 3 || b_key_str_early < 0.40) {
                local_clash_st = best_s.abs();
            }
            // Map Pearson [-0.40 .. +0.85] -> [0.0 .. 1.0]
            (((best_p + 0.40) / 1.25).clamp(0.0, 1.0), best_s)
        }
        _ => (0.40 + 0.50 * cam_score, raw_b_shift),
    };

    let chroma_norm = chroma_sim;
    let tonal_clarity = match (a_sf, b_sf) {
        (Some(sfa), Some(sfb)) => (0.5 * (sfa.key_strength + sfb.key_strength)).clamp(0.25, 1.0),
        _ => 0.70,
    };
    let raw_harm = 0.48 * cam_score + 0.22 * glob_cam_score + 0.30 * chroma_norm;
    let harmonic_score = (tonal_clarity * raw_harm + (1.0 - tonal_clarity) * (0.45 * cam_score + 0.35)).clamp(0.0, 1.0);

    // ------------------------------------------------------------------
    // FACTOR 5: Phrase & Vocal-Space Readiness (upfront before suggesting!)
    // ------------------------------------------------------------------
    let a_voc_ratio = a_sec.map(|s| s.vocal_ratio).unwrap_or(0.42);
    let a_breath_dip = a_sf.map(|s| s.breath_dip_db).unwrap_or(-6.0);
    let b_pre_voc = b_sf
        .map(|s| s.pre_vocal_ratio)
        .or_else(|| b_sec.map(|s| s.vocal_ratio))
        .unwrap_or(0.40);
    let b_pre_perc = b_sf
        .map(|s| s.pre_perc_ratio)
        .or_else(|| b.features.as_ref().map(|f| f.perc_ratio))
        .unwrap_or(0.30);
    let b_pre_lufs = b_sf
        .map(|s| s.pre_lufs)
        .or_else(|| b_sec.map(|s| s.lufs))
        .unwrap_or(-13.0);

    let a_exit_breath_s = ((-a_breath_dip - 2.0) / 10.0).clamp(0.0, 1.0);
    let b_pre_groove_s = ((b_pre_perc - 0.10) / 0.30).clamp(0.0, 1.0);
    let b_pre_level_s = ((b_pre_lufs + 28.0) / 16.0).clamp(0.0, 1.0);
    let vocal_space_s = (1.0 - ((b_pre_voc - 0.25).max(0.0) / 0.50)).clamp(0.0, 1.0);

    // True Phrase Alignment sub-scores:
    //   1. Does Track A's anchor resolve cleanly after 4 or 8 bars onto a Track A section boundary?
    let bar_a = 240.0 / a.bpm.max(50.0);
    let a_phrase_align_s = if let Some(at0_val) = a_t0.or_else(|| a_sec.map(|s| s.t)) {
        let best_err_bars = [4.0, 8.0]
            .iter()
            .flat_map(|&nb| {
                a.sections
                    .iter()
                    .map(move |s| ((s.t - (at0_val + nb * bar_a)).abs()) / bar_a)
            })
            .fold(99.0_f64, f64::min);
        if best_err_bars <= 0.45 {
            1.0
        } else if best_err_bars <= 1.0 {
            0.70
        } else {
            0.35
        }
    } else {
        0.55
    };
    //   2. Does Track B's handoff land on a genuine high-impact drop/chorus phrase boundary?
    let b_drop_phrase_s = match b_sec {
        Some(s) if s.is_drop => 1.0,
        Some(s) if s.energy_jump >= 1.2 => 0.90,
        Some(s) if s.energy_jump >= 0.4 => 0.72,
        Some(_) => 0.48,
        None => 0.50,
    };

    let structure_score = (0.28 * a_exit_breath_s
        + 0.26 * a_phrase_align_s
        + 0.20 * b_drop_phrase_s
        + 0.14 * b_pre_groove_s
        + 0.06 * b_pre_level_s
        + 0.06 * vocal_space_s)
        .clamp(0.0, 1.0);

    // ------------------------------------------------------------------
    // FACTOR 6 & 7: Honest Tier Eligibility & Transparent Overall Score
    //   - Cap Vocal-Over pitch shift at <= ±1st (NEVER ±2st synth warble/snap!)
    //   - Recognize BOTH acoustic drum pockets AND 808-sub hip-hop pockets (e.g. Hit The Quan:
    //     sub_ratio >= 0.65 & onset_density >= 2.6, where HPSS classifies 808s as tonal)
    //     vs dense melodic synth walls (e.g. Pyramids: key_strength >= 0.52, low onset)
    //     and severe global key clashes (e.g. 11A vs 5A tritone on Crank That)!
    // ------------------------------------------------------------------
    let b_key_str = b_sf.map(|s| s.key_strength).unwrap_or(0.55);
    let b_sub_ratio = b.features.as_ref().map(|f| f.sub_ratio).unwrap_or(0.35);
    let b_onset_density = b.features.as_ref().map(|f| f.onset_density).unwrap_or(1.5);
    let b_808_pocket = b_sub_ratio >= 0.65 && b_onset_density >= 2.6 && b_pre_lufs >= -14.0;
    // True open drum pocket requires real low-end body (sub >= 0.25) AND open vocal space (b_pre_voc <= 0.58)
    // so sparse snap/vocal-heavy tracks (e.g. Crank That: sub=0.04, pre_voc=0.93) don't spoof a club drum bed!
    let b_open_drum_pocket =
        ((b_pre_perc >= 0.20 && b_sub_ratio >= 0.25) || b_808_pocket)
            && b_key_str < 0.48
            && b_pre_voc <= 0.58;
    let b_dense_melodic = b_key_str >= 0.52 && b_pre_perc < 0.28 && !b_808_pocket;
    let b_has_groove_bed = (b_pre_perc >= 0.14 && b_sub_ratio >= 0.15) || b_808_pocket;
    let severe_global_clash = glob_clash_st >= 4 && !b_open_drum_pocket;

    let best_b_shift_clamped = best_b_shift.clamp(-1, 1);
    let harm_ok_for_vocal = if b_808_pocket {
        // Pure 808 hip-hop drum pocket (e.g. Hit The Quan): minimal harmonic wall so ±1st covers up to 2st local / 4st global!
        local_clash_st <= 2 && glob_clash_st <= 4 && harmonic_score >= 0.48
    } else if b_open_drum_pocket {
        local_clash_st <= 1 && glob_clash_st <= 3 && harmonic_score >= 0.54
    } else if b_dense_melodic {
        local_clash_st <= 1 && glob_clash_st <= 3 && harmonic_score >= 0.66
    } else {
        local_clash_st <= 1 && glob_clash_st <= 3 && harmonic_score >= 0.58
    };

    let max_lufs_diff_blend = if both_loud_masters { 7.5 } else { 5.0 };
    let vocal_over_ready = gap <= 0.05
        && octave_feel_ok
        && a.bpm_confidence >= 0.55
        && b.bpm_confidence >= 0.55
        && harm_ok_for_vocal
        && vibe_score >= 0.44
        && energy_score >= 0.48
        && groove_score >= 0.50
        && lufs_diff <= max_lufs_diff_blend
        && a_voc_ratio >= 0.32
        && b_pre_lufs >= -26.0
        && b_pre_voc <= 0.80
        && b_has_groove_bed;

    let dual_vocal_wall = a_voc_ratio > 0.38 && b_pre_voc > 0.42;
    let bass_swap_ready = gap <= 0.05
        && octave_feel_ok
        && a.bpm_confidence >= 0.45
        && b.bpm_confidence >= 0.45
        && vibe_score >= 0.46
        && energy_score >= 0.48
        && groove_score >= 0.48
        && lufs_diff <= max_lufs_diff_blend
        && !dual_vocal_wall
        && !severe_global_clash
        && (b_pre_perc >= 0.16 || b_808_pocket)
        && b_pre_lufs >= -25.0;

    let filter_wash_ready = vibe_score >= 0.50
        && energy_score >= 0.48
        && lufs_diff <= (max_lufs_diff_blend + 0.5)
        && (gap <= 0.12 || harmonic_score >= 0.68);

    let (transition_type, badge, regime) = if vocal_over_ready {
        ("vocal_over", "Vocal-Over", "Tier 1 · Stems")
    } else if bass_swap_ready {
        ("bass_swap_blend", "Bass-Swap", "Tier 2 · Blend")
    } else if filter_wash_ready {
        ("filter_wash", "Filter-Wash", "Tier 2 · Wash")
    } else {
        ("echo_out", "Echo-Out", "Tier 3 · Echo-Out")
    };

    // Weighted musical core — Phrase Alignment (`structure_score`) prioritized as a top-tier pillar!
    let core = 0.24 * vibe_score
        + 0.22 * structure_score
        + 0.20 * energy_score
        + 0.19 * harmonic_score
        + 0.15 * groove_score;

    // Hard incompatibility penalties (one major clash sinks the match below 8.5/10!)
    let mut penalty = 0.0;
    if vibe_score < 0.50 {
        penalty += (0.50 - vibe_score) * 58.0;
    }
    if energy_score < 0.50 {
        penalty += (0.50 - energy_score) * 48.0;
    }
    if structure_score < 0.50 {
        penalty += (0.50 - structure_score) * 38.0;
    }
    let lufs_pen_thresh = if both_loud_masters { 7.0 } else { 4.5 };
    if lufs_diff > lufs_pen_thresh {
        penalty += (lufs_diff - lufs_pen_thresh) * 3.5;
    }
    if !octave_feel_ok {
        penalty += 11.0;
    }
    if b_dense_melodic && local_clash_st >= 2 {
        penalty += 10.0;
    }
    if severe_global_clash {
        penalty += 9.5;
    }

    let pocket_bonus = if b_open_drum_pocket && transition_type == "vocal_over" {
        2.5
    } else {
        0.0
    };
    let coco_bonus = if edge_cocola > 0.0 {
        (edge_cocola * 0.07).min(5.0)
    } else {
        0.0
    };

    // Calibrated so:
    //   9.0 - 9.8 / 10 (90..98) = genuinely locked bangers (0-2% gap, 0..1st, high vibe/energy/harmony)
    //   8.5 - 8.9 / 10 (85..89) = solid club blends / clean washes
    //   < 8.5 / 10     (< 85)   = filtered out by default so bottom bar stays high-signal!
    let raw_score = match transition_type {
        "vocal_over" => 36.0 + 62.0 * core - gap * 115.0 + pocket_bonus + coco_bonus - penalty,
        "bass_swap_blend" => 34.0 + 58.0 * core - gap * 95.0 - penalty,
        "filter_wash" => (30.0 + 54.0 * core - gap.min(0.25) * 32.0 - penalty).min(79.5),
        _ => (24.0 + 46.0 * core - gap.min(0.45) * 20.0 - penalty).min(65.0),
    };

    PairCompatibility {
        score: raw_score.clamp(10.0, 98.5),
        transition_type,
        badge,
        regime,
        tempo_gap: gap,
        tempo_ratio: tr,
        b_bpm_eff,
        oct_mult,
        b_shift_st: if transition_type == "vocal_over" {
            best_b_shift_clamped
        } else {
            0
        },
        local_clash_st,
        vocal_over_ready,
        bass_swap_ready,
        filter_wash_ready,
        factors: CompatibilityFactors {
            vibe: (vibe_score * 100.0).round() / 100.0,
            energy: (energy_score * 100.0).round() / 100.0,
            harmonic: (harmonic_score * 100.0).round() / 100.0,
            groove: (groove_score * 100.0).round() / 100.0,
            structure: (structure_score * 100.0).round() / 100.0,
            lufs_diff_db: (lufs_diff * 10.0).round() / 10.0,
            chroma_sim: (chroma_sim * 100.0).round() / 100.0,
            bpm_gap_pct: (gap * 1000.0).round() / 10.0,
            octave_folded,
        },
    }
}

impl MusicIndex {
    pub fn load() -> Self {
        let mut profiles_by_path = HashMap::new();
        let mut edges_by_a_path = HashMap::new();
        let mut meta_by_path = HashMap::new();

        if let Ok(raw) = fs::read_to_string(PROFILES_INDEX_PATH.as_str()) {
            match serde_json::from_str::<ProfilesIndexFile>(&raw) {
                Ok(parsed) => {
                    for p in parsed.profiles {
                        meta_by_path.insert(p.path.clone(), (p.artist.clone(), p.title.clone()));
                        profiles_by_path.insert(p.path.clone(), p);
                    }
                    edges_by_a_path = parsed.edges_by_a_path;
                }
                Err(e) => {
                    eprintln!(
                        "[ai-copilot-rs] Failed parsing {}: {e}",
                        PROFILES_INDEX_PATH.as_str()
                    );
                }
            }
        }

        // Load artist/title display strings ONLY from Mixxx DB (NEVER BPM!)
        if Path::new(MIXXX_DB_PATH.as_str()).exists() {
            if let Ok(con) = Connection::open_with_flags(
                MIXXX_DB_PATH.as_str(),
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            ) {
                if let Ok(mut stmt) = con.prepare(
                    "SELECT tl.location, l.artist, l.title FROM library l \
                     JOIN track_locations tl ON l.location = tl.id WHERE l.mixxx_deleted = 0",
                ) {
                    if let Ok(rows) = stmt.query_map([], |row| {
                        Ok((
                            row.get::<_, Option<String>>(0)?.unwrap_or_default(),
                            row.get::<_, Option<String>>(1)?.unwrap_or_default(),
                            row.get::<_, Option<String>>(2)?.unwrap_or_default(),
                        ))
                    }) {
                        for (loc, art, tit) in rows.flatten() {
                            if !loc.is_empty() && !meta_by_path.contains_key(&loc) {
                                meta_by_path.insert(loc, (art, tit));
                            }
                        }
                    }
                }
            }
        }

        Self {
            profiles_by_path,
            edges_by_a_path,
            meta_by_path,
        }
    }

    pub fn display_artist_title(&self, canonical_path: &str) -> (String, String) {
        if let Some((art, tit)) = self.meta_by_path.get(canonical_path) {
            let title = if tit.is_empty() {
                Path::new(canonical_path)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "Unknown".to_string())
            } else {
                tit.clone()
            };
            return (art.clone(), title);
        }
        let stem = Path::new(canonical_path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "Unknown".to_string());
        if let Some((a, t)) = stem.split_once(" - ") {
            (a.trim().to_string(), t.trim().to_string())
        } else {
            (String::new(), stem)
        }
    }

    pub fn find_edge(&self, rp_a: &str, rp_b: &str) -> Option<&EdgeRecord> {
        self.edges_by_a_path
            .get(rp_a)?
            .iter()
            .find(|e| e.b_path == rp_b)
    }

    /// Smart suggestions built STRICTLY from verified BPMs (`analysis.sqlite` + `profiles_index.json`).
    /// NEVER guesses BPMs and NEVER labels large tempo gaps as `Vocal-Over` / `V5 Club Drop`!
    pub fn get_suggestions_verified(
        &self,
        a: &TrackAnalysis,
        a_artist: &str,
        store: &AnalysisStore,
        limit: usize,
        min_rating_10: f64,
    ) -> Vec<Suggestion> {
        let min_score = (min_rating_10 * 10.0).clamp(0.0, 99.0);
        let mut results: Vec<Suggestion> = Vec::new();
        let mut seen_hashes: HashSet<String> = HashSet::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        seen_hashes.insert(a.content_hash.clone());
        seen_paths.insert(a.canonical_path.clone());

        let (disp_a_art, disp_a_title) = self.display_artist_title(&a.canonical_path);
        let norm_a_art = norm_str(if !a_artist.is_empty() {
            a_artist
        } else {
            &disp_a_art
        });
        let norm_title_core = |t: &str| -> String {
            let mut s = t.to_lowercase();
            // Strip parenthetical / bracketed suffixes like (feat. ...), (Original Version), [Remix]
            if let Some(idx) = s.find('(') {
                s.truncate(idx);
            }
            if let Some(idx) = s.find('[') {
                s.truncate(idx);
            }
            if let Some(idx) = s.find(" ft.") {
                s.truncate(idx);
            }
            if let Some(idx) = s.find(" feat.") {
                s.truncate(idx);
            }
            norm_str(&s)
        };
        let norm_a_title = norm_title_core(&disp_a_title);
        let mut seen_titles: HashSet<String> = HashSet::new();
        if !norm_a_title.is_empty() {
            seen_titles.insert(norm_a_title.clone());
        }

        let bar_a = 240.0 / a.bpm.max(60.0);
        let a_leadin = bar_a.max(1.60);
        let default_a_t0 = pick_a_section_anchor(a, None, a_leadin, 16.0).ok();

        // 1. All verified tracks in analysis.sqlite (highest fidelity: Beat This! BPM + Camelot + 8-bar sections!)
        for cand in store.all_analyses() {
            if seen_hashes.contains(&cand.content_hash)
                || seen_paths.contains(&cand.canonical_path)
                || !Path::new(&cand.canonical_path).exists()
            {
                continue;
            }
            if cand.bpm < 50.0 || cand.bpm_confidence < 0.35 {
                continue;
            }
            let (b_artist, b_title) = self.display_artist_title(&cand.canonical_path);
            let b_title_key = norm_title_core(&b_title);
            if !b_title_key.is_empty() && seen_titles.contains(&b_title_key) {
                continue;
            }
            if !norm_a_art.is_empty() && norm_str(&b_artist) == norm_a_art {
                continue;
            }

            let edge_cocola = self
                .find_edge(&a.canonical_path, &cand.canonical_path)
                .map(|e| e.cocola_both)
                .unwrap_or(0.0);

            let (_gap_pre, _tr_pre, b_bpm_eff_pre, _) = best_folded_tempo(a.bpm, cand.bpm);
            let prelim_bars = choose_blend_bars(a.bpm, b_bpm_eff_pre, a.duration, cand.duration);
            let min_b_post_blend = (prelim_bars as f64) * 240.0 / b_bpm_eff_pre.max(40.0) + 0.5;
            let b_t_post = pick_b_drop_anchor(&cand, min_b_post_blend)
                .or_else(|_| pick_b_drop_anchor(&cand, 4.0))
                .ok();

            let compat = evaluate_pair_compatibility(a, &cand, default_a_t0, b_t_post, edge_cocola);
            if compat.score < min_score {
                continue;
            }
            let ttype = compat.transition_type;
            let blend_bars = match ttype {
                "vocal_over" | "bass_swap_blend" => prelim_bars,
                "filter_wash" => if bar_a <= 2.35 { 2 } else { 1 },
                _ => 0,
            };

            let a_span_sec = match ttype {
                "vocal_over" | "bass_swap_blend" => (blend_bars as f64) * bar_a,
                "filter_wash" => (blend_bars as f64) * bar_a,
                _ => 60.0 / a.bpm.max(60.0),
            };
            let a_t_end = default_a_t0.map(|t| (t + a_span_sec).min(a.duration));
            let b_bar_eff = 240.0 / compat.b_bpm_eff.max(40.0);
            let b_t_start = b_t_post.map(|btp| match ttype {
                "vocal_over" | "bass_swap_blend" => (btp - (blend_bars as f64) * b_bar_eff).max(0.0),
                _ => (btp - (240.0 / cand.bpm.max(50.0))).max(0.0),
            });

            let is_cached = match (default_a_t0, b_t_post) {
                (Some(at0), Some(btp)) => {
                    let ck = bridge_cache_key(&a.content_hash, &cand.content_hash, at0, btp, ttype, blend_bars);
                    PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.json")).exists()
                        && PathBuf::from(BRIDGE_DIR.as_str()).join(format!("{ck}.wav")).exists()
                }
                _ => false,
            };

            let score_r = (compat.score * 10.0).round() / 10.0;
            let rating_10 = (compat.score).round() / 10.0;

            results.push(Suggestion {
                b_path: cand.canonical_path.clone(),
                b_title,
                b_artist,
                b_bpm: (cand.bpm * 10.0).round() / 10.0,
                b_camelot: cand.camelot.clone(),
                a_t0: default_a_t0,
                a_t_end,
                b_t_start,
                b_t0: b_t_post,
                tempo_ratio: Some((compat.tempo_ratio * 10000.0).round() / 10000.0),
                shift_st: compat.b_shift_st,
                cocola: (edge_cocola * 10.0).round() / 10.0,
                style: ttype.to_string(),
                transition_type: ttype.to_string(),
                badge: compat.badge.to_string(),
                regime: compat.regime.to_string(),
                key_compat: compat.factors.harmonic,
                cached: is_cached,
                score: score_r,
                rating_10,
                factors: Some(compat.factors),
            });
            seen_hashes.insert(cand.content_hash);
            seen_paths.insert(cand.canonical_path);
            if !b_title_key.is_empty() {
                seen_titles.insert(b_title_key);
            }
        }

        // 2. Also include profiled tracks from profiles_index.json not yet in analysis.sqlite (only if >= min_score)
        for (bp, pb) in &self.profiles_by_path {
            if seen_paths.contains(bp) || !Path::new(bp).exists() || pb.bpm < 50.0 {
                continue;
            }
            if !norm_a_art.is_empty() && norm_str(&pb.artist) == norm_a_art {
                continue;
            }
            let (gap, tr, _, _) = best_folded_tempo(a.bpm, pb.bpm);
            let edge_cocola = self
                .find_edge(&a.canonical_path, bp)
                .map(|e| e.cocola_both)
                .unwrap_or(0.0);

            let (ttype, badge, regime, score) = if gap <= 0.05 && edge_cocola >= 45.0 {
                let s = 74.0 - gap * 100.0 + (edge_cocola * 0.08).min(8.0);
                ("vocal_over", "Vocal-Over", "Tier 1 · Stems", s)
            } else {
                let s = 54.0 - (gap.min(0.45) * 18.0);
                ("echo_out", "Echo-Out", "Tier 3 · Echo-Out", s)
            };
            if score < min_score {
                continue;
            }

            results.push(Suggestion {
                b_path: bp.clone(),
                b_title: pb.title.clone(),
                b_artist: pb.artist.clone(),
                b_bpm: (pb.bpm * 10.0).round() / 10.0,
                b_camelot: String::new(),
                a_t0: default_a_t0,
                a_t_end: None,
                b_t_start: None,
                b_t0: None,
                tempo_ratio: Some((tr * 10000.0).round() / 10000.0),
                shift_st: 0,
                cocola: (edge_cocola * 10.0).round() / 10.0,
                style: ttype.to_string(),
                transition_type: ttype.to_string(),
                badge: badge.to_string(),
                regime: regime.to_string(),
                key_compat: 0.65,
                cached: false,
                score: (score * 10.0).round() / 10.0,
                rating_10: score.round() / 10.0,
                factors: None,
            });
            seen_paths.insert(bp.clone());
        }

        results.sort_by(|x, y| {
            y.score
                .partial_cmp(&x.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results.truncate(limit);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_source_beat_list_quantized_80bpm_no_drift() {
        // Exact 50-FPS (20ms quantized) Beat This! grid for 80.0 BPM (true period 0.750s)
        // where 0.74s and 0.76s alternate with a slight 0.74s majority — raw median would
        // pick 0.740s and drift -160ms over 16 beats!
        let mut beats = Vec::new();
        let mut t = 160.20_f64;
        for i in 0..50 {
            beats.push((t * 50.0).round() / 50.0);
            // Slight bias: 55% 0.74, 45% 0.76 around 0.75
            t += if i % 11 == 0 { 0.74 } else { 0.75 };
        }
        let anchor = beats[19];
        let list = build_source_beat_list(&beats, anchor, 16, 80.0, 1.0);
        assert_eq!(list.len(), 17);
        let span = list[16] - list[0];
        let drift_ms = ((span - 12.0).abs()) * 1000.0;
        assert!(
            drift_ms < 20.0,
            "16-beat span drifted {drift_ms:.1}ms (span={span:.4}s vs expected 12.0s)"
        );
    }
}
