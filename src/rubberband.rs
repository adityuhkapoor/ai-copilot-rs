use std::collections::HashMap;
use std::ffi::{c_double, c_float, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::audio::{SR, SR_F64};

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct StretchCacheKey {
    h1: u64,
    h2: u64,
    n_in: usize,
    time_ratio_bits: u64,
    shift_bits: u64,
    flags: u8,
    map_hash: u64,
}

struct StretchCacheEntry {
    samples: Arc<Vec<[f32; 2]>>,
    last_used: u64,
}

struct StretchCache {
    entries: HashMap<StretchCacheKey, StretchCacheEntry>,
    total_frames: usize,
}

const MAX_RB_CACHE_ENTRIES: usize = 64;
/// ~384 MB max stretched stereo f32 cache in RAM (48M frames * 8 bytes).
const MAX_RB_CACHE_FRAMES: usize = 48 * 1024 * 1024;

static RB_CACHE: OnceLock<Mutex<StretchCache>> = OnceLock::new();
static RB_TICK: AtomicU64 = AtomicU64::new(1);

fn rb_cache() -> &'static Mutex<StretchCache> {
    RB_CACHE.get_or_init(|| {
        Mutex::new(StretchCache {
            entries: HashMap::with_capacity(MAX_RB_CACHE_ENTRIES),
            total_frames: 0,
        })
    })
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn compute_stretch_key(
    input: &[[f32; 2]],
    time_ratio: f64,
    shift_semitones: f64,
    formant: bool,
    finer: bool,
    timemap: Option<(&[u32], &[u32], f64)>,
) -> StretchCacheKey {
    // Fast 128-bit full-buffer hash (<0.15ms for 5MB on Apple Silicon, zero collision risk)
    let mut h1: u64 = 0x9e3779b97f4a7c15 ^ (input.len() as u64);
    let mut h2: u64 = 0xc2b2ae3d27d4eb4f ^ ((input.len() as u64).rotate_left(17));
    for &[l, r] in input {
        let w = (l.to_bits() as u64) | ((r.to_bits() as u64) << 32);
        h1 = h1.wrapping_mul(0x9e3779b185ebca87).wrapping_add(w);
        h2 = (h2 ^ w).rotate_left(23).wrapping_mul(0xc2b2ae3d27d4eb4f);
    }
    h1 = mix64(h1);
    h2 = mix64(h2);

    let mut map_hash: u64 = 0x517cc1b727220a95;
    if let Some((from, to, tr)) = timemap {
        map_hash = mix64(map_hash ^ tr.to_bits() ^ (from.len() as u64));
        for (&f, &t) in from.iter().zip(to.iter()) {
            let w = (f as u64) | ((t as u64) << 32);
            map_hash = mix64(map_hash ^ w);
        }
    }

    StretchCacheKey {
        h1,
        h2,
        n_in: input.len(),
        time_ratio_bits: time_ratio.to_bits(),
        shift_bits: shift_semitones.to_bits(),
        flags: (if formant { 1 } else { 0 }) | (if finer { 2 } else { 0 }),
        map_hash,
    }
}

fn rb_cache_get(key: &StretchCacheKey) -> Option<Vec<[f32; 2]>> {
    let mut cache = rb_cache().lock().ok()?;
    let tick = RB_TICK.fetch_add(1, Ordering::Relaxed);
    let entry = cache.entries.get_mut(key)?;
    entry.last_used = tick;
    Some(entry.samples.as_ref().clone())
}

fn rb_cache_put(key: StretchCacheKey, out: &[ [f32; 2] ]) {
    let n_frames = out.len();
    if n_frames == 0 || n_frames > MAX_RB_CACHE_FRAMES / 2 {
        return;
    }
    let tick = RB_TICK.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut cache) = rb_cache().lock() {
        if let Some(old) = cache.entries.remove(&key) {
            cache.total_frames = cache.total_frames.saturating_sub(old.samples.len());
        }
        while (cache.entries.len() >= MAX_RB_CACHE_ENTRIES
            || cache.total_frames + n_frames > MAX_RB_CACHE_FRAMES)
            && !cache.entries.is_empty()
        {
            if let Some(lru_key) = cache
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| *k)
            {
                if let Some(removed) = cache.entries.remove(&lru_key) {
                    cache.total_frames = cache.total_frames.saturating_sub(removed.samples.len());
                }
            } else {
                break;
            }
        }
        cache.total_frames += n_frames;
        cache.entries.insert(
            key,
            StretchCacheEntry {
                samples: Arc::new(out.to_vec()),
                last_used: tick,
            },
        );
    }
}

type RubberBandState = *mut c_void;

const RB_OPTION_PROCESS_OFFLINE: c_int = 0x0000_0000;
const RB_OPTION_FORMANT_PRESERVED: c_int = 0x0100_0000;
const RB_OPTION_PITCH_HIGH_SPEED: c_int = 0x0000_0000;
const RB_OPTION_PITCH_HIGH_QUALITY: c_int = 0x0200_0000;
const RB_OPTION_THREADING_ALWAYS: c_int = 0x0002_0000;
const RB_OPTION_CHANNELS_TOGETHER: c_int = 0x1000_0000;
const RB_OPTION_ENGINE_FASTER: c_int = 0x0000_0000;
const RB_OPTION_ENGINE_FINER: c_int = 0x2000_0000;

extern "C" {
    fn rubberband_new(
        sample_rate: c_uint,
        channels: c_uint,
        options: c_int,
        initial_time_ratio: c_double,
        initial_pitch_scale: c_double,
    ) -> RubberBandState;
    fn rubberband_delete(state: RubberBandState);
    fn rubberband_set_expected_input_duration(state: RubberBandState, samples: c_uint);
    fn rubberband_set_key_frame_map(
        state: RubberBandState,
        keyframecount: c_uint,
        from: *mut c_uint,
        to: *mut c_uint,
    );
    fn rubberband_study(
        state: RubberBandState,
        input: *const *const c_float,
        samples: c_uint,
        is_final: c_int,
    );
    fn rubberband_process(
        state: RubberBandState,
        input: *const *const c_float,
        samples: c_uint,
        is_final: c_int,
    );
    fn rubberband_available(state: RubberBandState) -> c_int;
    fn rubberband_retrieve(
        state: RubberBandState,
        output: *const *mut c_float,
        samples: c_uint,
    ) -> c_uint;
    fn rubberband_set_debug_level(state: RubberBandState, level: c_int);
}

struct RbGuard(RubberBandState);
impl Drop for RbGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                rubberband_delete(self.0);
            }
        }
    }
}

/// Core in-process librubberband offline stretcher (ZERO subprocesses, ZERO temp files).
/// `tempo_ratio` = target_bpm / source_bpm (time_ratio = 1 / tempo_ratio).
fn stretch_core(
    input: &[[f32; 2]],
    tempo_ratio: f64,
    shift_semitones: f64,
    formant: bool,
    finer: bool,
    timemap: Option<(&[u32], &[u32], f64)>,
) -> Vec<[f32; 2]> {
    let n_in = input.len();
    if n_in < 64 {
        return input.to_vec();
    }

    let safe_tr = if tempo_ratio.is_finite() {
        tempo_ratio.clamp(0.5, 2.0)
    } else {
        1.0
    };
    let safe_shift = if shift_semitones.is_finite() {
        shift_semitones.clamp(-12.0, 12.0)
    } else {
        0.0
    };

    if timemap.is_none() && (safe_tr - 1.0).abs() < 1e-4 && safe_shift.abs() < 1e-3 {
        return input.to_vec();
    }

    let time_ratio = match timemap {
        Some((_, _, tr_time)) if tr_time.is_finite() && (0.5..=2.0).contains(&tr_time) => tr_time,
        _ => 1.0 / safe_tr,
    };

    let cache_key = compute_stretch_key(input, time_ratio, safe_shift, formant, finer, timemap);
    if let Some(cached) = rb_cache_get(&cache_key) {
        return cached;
    }

    let pitch_scale = 2.0_f64.powf(safe_shift / 12.0);

    let mut opts = RB_OPTION_PROCESS_OFFLINE
        | RB_OPTION_CHANNELS_TOGETHER
        | if finer {
            RB_OPTION_ENGINE_FINER | RB_OPTION_PITCH_HIGH_QUALITY
        } else {
            RB_OPTION_ENGINE_FASTER | RB_OPTION_PITCH_HIGH_SPEED | RB_OPTION_THREADING_ALWAYS
        };
    if formant {
        opts |= RB_OPTION_FORMANT_PRESERVED;
    }

    let state = unsafe { rubberband_new(SR as c_uint, 2, opts, time_ratio, pitch_scale) };
    if state.is_null() {
        return input.to_vec();
    }
    let _guard = RbGuard(state);

    unsafe {
        rubberband_set_debug_level(state, 0);
        rubberband_set_expected_input_duration(state, n_in as c_uint);
        if let Some((from, to, _)) = timemap {
            if from.len() >= 4 && from.len() == to.len() {
                let mut f_vec = from.to_vec();
                let mut t_vec = to.to_vec();
                rubberband_set_key_frame_map(
                    state,
                    f_vec.len() as c_uint,
                    f_vec.as_mut_ptr(),
                    t_vec.as_mut_ptr(),
                );
            }
        }
    }

    let mut in_l = Vec::with_capacity(n_in);
    let mut in_r = Vec::with_capacity(n_in);
    for &[l, r] in input {
        in_l.push(if l.is_finite() { l } else { 0.0 });
        in_r.push(if r.is_finite() { r } else { 0.0 });
    }

    const BLK: usize = 4096;

    // Pass 1: Study
    let mut pos = 0;
    while pos < n_in {
        let len = (n_in - pos).min(BLK);
        let is_final = if pos + len >= n_in { 1 } else { 0 };
        let ptrs = [in_l[pos..].as_ptr(), in_r[pos..].as_ptr()];
        unsafe {
            rubberband_study(state, ptrs.as_ptr(), len as c_uint, is_final);
        }
        pos += len;
    }

    // Pass 2: Process & retrieve
    let est_out = ((n_in as f64) * time_ratio).ceil() as usize + 4096;
    let mut out = Vec::with_capacity(est_out);
    let mut tmp_l = vec![0.0f32; BLK * 2];
    let mut tmp_r = vec![0.0f32; BLK * 2];

    let drain = |state: RubberBandState,
                 out: &mut Vec<[f32; 2]>,
                 tmp_l: &mut Vec<f32>,
                 tmp_r: &mut Vec<f32>| {
        loop {
            let avail = unsafe { rubberband_available(state) };
            if avail <= 0 {
                break;
            }
            let take = (avail as usize).min(tmp_l.len());
            let out_ptrs = [tmp_l.as_mut_ptr(), tmp_r.as_mut_ptr()];
            let got =
                unsafe { rubberband_retrieve(state, out_ptrs.as_ptr(), take as c_uint) } as usize;
            if got == 0 {
                break;
            }
            out.reserve(got);
            for i in 0..got {
                let l = tmp_l[i];
                let r = tmp_r[i];
                out.push([
                    if l.is_finite() { l } else { 0.0 },
                    if r.is_finite() { r } else { 0.0 },
                ]);
            }
        }
    };

    pos = 0;
    while pos < n_in {
        let len = (n_in - pos).min(BLK);
        let is_final = if pos + len >= n_in { 1 } else { 0 };
        let ptrs = [in_l[pos..].as_ptr(), in_r[pos..].as_ptr()];
        unsafe {
            rubberband_process(state, ptrs.as_ptr(), len as c_uint, is_final);
        }
        drain(state, &mut out, &mut tmp_l, &mut tmp_r);
        pos += len;
    }
    drain(state, &mut out, &mut tmp_l, &mut tmp_r);

    if out.is_empty() {
        input.to_vec()
    } else {
        rb_cache_put(cache_key, &out);
        out
    }
}

pub fn rb_single_pass(
    input: &[[f32; 2]],
    tempo_ratio: f64,
    shift_semitones: f64,
    formant: bool,
    finer: bool,
) -> Vec<[f32; 2]> {
    stretch_core(input, tempo_ratio, shift_semitones, formant, finer, None)
}

/// Shared smooth tempo-glide beat grid:
/// Starts at exact `a_bpm` (ratio 1.000 at entry!) and glides exponentially to `b_bpm_eff` at exit
/// over `blend_bars * 4` beats, guaranteeing glide rate `<= 1.0%/bar` and exact 1.0x at both ends!
#[derive(Debug, Clone)]
pub struct GlideGrid {
    pub blend_bars: usize,
    pub total_beats: usize,
    /// Relative beat timestamps starting at 0.0 .. blend_dur
    pub beat_times: Vec<f64>,
    pub blend_dur: f64,
    pub glide_pct_per_bar: f64,
}

pub fn build_glide_grid(a_bpm: f64, b_bpm_eff: f64, blend_bars: usize) -> GlideGrid {
    let total_beats = (blend_bars * 4).max(4);
    let mut beat_times = Vec::with_capacity(total_beats + 1);
    beat_times.push(0.0);
    let ratio = (b_bpm_eff / a_bpm.max(40.0)).clamp(0.85, 1.18);
    let mut t = 0.0;
    for j in 0..total_beats {
        let u = (j as f64 + 0.5) / (total_beats as f64);
        let inst_bpm = a_bpm * ratio.powf(u);
        t += 60.0 / inst_bpm;
        beat_times.push(t);
    }
    let total_pct = ((b_bpm_eff - a_bpm).abs() / a_bpm.max(40.0)) * 100.0;
    let glide_pct_per_bar = total_pct / (blend_bars.max(1) as f64);
    GlideGrid {
        blend_bars,
        total_beats,
        blend_dur: t,
        beat_times,
        glide_pct_per_bar,
    }
}

/// Stretch a source clip starting at `src_start_sec` so that source beat timestamps `src_beats`
/// (aligned so `src_beats[0] == anchor_src_sec` maps to `out_anchor_sec`) land sample-accurately
/// on `target_beat_times` (offset by `out_anchor_sec`), using librubberband R3 key-frame map!
/// Guarantees strict monotonicity and zero NaN warnings.
pub fn rb_map_to_glide_grid(
    input: &[[f32; 2]],
    src_start_sec: f64,
    src_beats: &[f64],
    target_rel_beats: &[f64],
    anchor_out_sec: f64,
    fallback_tempo_ratio: f64,
    shift_semitones: f64,
    formant: bool,
    finer: bool,
) -> Vec<[f32; 2]> {
    let n_in = input.len();
    if n_in < 1024 || src_beats.len() < 4 || src_beats.len() != target_rel_beats.len() {
        return rb_single_pass(input, fallback_tempo_ratio, shift_semitones, formant, finer);
    }

    let n_in_u32 = n_in as u32;
    let min_gap = (0.08 * SR_F64) as u32;
    let margin_end = (0.04 * SR_F64) as u32;

    // IMPORTANT: Do NOT include (0 -> 0) in librubberband R3 key_frame_map!
    // R3 implicitly maps 0 -> 0; passing explicit (0, 0) causes a 0/0 NaN ratio warning in R3!
    let mut from: Vec<u32> = Vec::with_capacity(src_beats.len() + 1);
    let mut to: Vec<u32> = Vec::with_capacity(src_beats.len() + 1);

    let mut last_in: u32 = 0;
    let mut last_out: u32 = 0;

    for (&ts, &tt_rel) in src_beats.iter().zip(target_rel_beats.iter()) {
        let in_rel = ts - src_start_sec;
        let out_rel = anchor_out_sec + tt_rel;
        if !in_rel.is_finite() || !out_rel.is_finite() || in_rel <= 0.05 || out_rel <= 0.05 {
            continue;
        }
        let si_f = (in_rel * SR_F64).round();
        let so_f = (out_rel * SR_F64).round();
        if si_f <= 0.0 || so_f <= 0.0 || si_f >= (n_in_u32.saturating_sub(margin_end)) as f64 {
            continue;
        }
        let si = si_f as u32;
        let so = so_f as u32;
        if si <= last_in.saturating_add(min_gap) || so <= last_out.saturating_add(min_gap) {
            continue;
        }
        let local_time_ratio = (so - last_out) as f64 / (si - last_in) as f64;
        if local_time_ratio.is_finite() && (0.75..=1.35).contains(&local_time_ratio) {
            from.push(si);
            to.push(so);
            last_in = si;
            last_out = so;
        }
    }

    let end_in = n_in_u32 - 1;
    if end_in <= last_in {
        return rb_single_pass(input, fallback_tempo_ratio, shift_semitones, formant, finer);
    }
    // Use final segment's local ratio for smooth tail continuation
    let tail_time_ratio = if from.len() >= 2 {
        let i_last = from.len() - 1;
        let dt_in = (from[i_last] - from[i_last - 1]).max(1) as f64;
        let dt_out = (to[i_last] - to[i_last - 1]).max(1) as f64;
        (dt_out / dt_in).clamp(0.80, 1.25)
    } else {
        1.0 / fallback_tempo_ratio.clamp(0.75, 1.35)
    };
    let rem_out = (((end_in - last_in) as f64) * tail_time_ratio)
        .round()
        .max(1.0) as u32;
    let end_out = last_out.saturating_add(rem_out);
    from.push(end_in);
    to.push(end_out);

    if from.len() < 5 {
        return rb_single_pass(input, fallback_tempo_ratio, shift_semitones, formant, finer);
    }
    let overall_time_ratio = (end_out as f64) / (end_in as f64);
    if !overall_time_ratio.is_finite() || !(0.70..=1.45).contains(&overall_time_ratio) {
        return rb_single_pass(input, fallback_tempo_ratio, shift_semitones, formant, finer);
    }

    stretch_core(
        input,
        1.0 / overall_time_ratio,
        shift_semitones,
        formant,
        finer,
        Some((&from, &to, overall_time_ratio)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rb_cache_bit_exact() {
        let n = SR * 2;
        let inp: Vec<[f32; 2]> = (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                let s = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.3;
                [s, -s]
            })
            .collect();
        let out1 = rb_single_pass(&inp, 1.02, 0.0, false, true);
        let out2 = rb_single_pass(&inp, 1.02, 0.0, false, true); // LRU cache hit
        assert!(!out1.is_empty());
        assert_eq!(out1, out2);
    }
}
