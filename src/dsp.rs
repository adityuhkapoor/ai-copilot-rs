use std::f64::consts::{PI, SQRT_2};

use crate::audio::SR_F64;
use crate::rubberband::{self, GlideGrid};

// ============================================================================
// Pure Compiled Rust Biquad / Butterworth Filter Primitives (Direct Form II T)
// ============================================================================

#[derive(Clone, Copy)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: [f64; 2],
    z2: [f64; 2],
}

impl Biquad {
    pub fn from_coeffs(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn hpf2(fc: f64, q: f64) -> Self {
        let fc = fc.clamp(15.0, SR_F64 * 0.45);
        let w0 = 2.0 * PI * fc / SR_F64;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coeffs(b0, b1, b2, a0, a1, a2)
    }

    pub fn lpf2(fc: f64, q: f64) -> Self {
        let fc = fc.clamp(15.0, SR_F64 * 0.45);
        let w0 = 2.0 * PI * fc / SR_F64;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coeffs(b0, b1, b2, a0, a1, a2)
    }

    pub fn hpf1(fc: f64) -> Self {
        let fc = fc.clamp(15.0, SR_F64 * 0.45);
        let k = (PI * fc / SR_F64).tan();
        let norm = 1.0 / (1.0 + k);
        Self {
            b0: norm,
            b1: -norm,
            b2: 0.0,
            a1: (k - 1.0) * norm,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    pub fn lpf1(fc: f64) -> Self {
        let fc = fc.clamp(15.0, SR_F64 * 0.45);
        let k = (PI * fc / SR_F64).tan();
        let norm = 1.0 / (1.0 + k);
        Self {
            b0: k * norm,
            b1: k * norm,
            b2: 0.0,
            a1: (k - 1.0) * norm,
            a2: 0.0,
            z1: [0.0; 2],
            z2: [0.0; 2],
        }
    }

    #[inline(always)]
    pub fn process_frame(&mut self, x: [f32; 2]) -> [f32; 2] {
        let mut out = [0.0f32; 2];
        for c in 0..2 {
            let xi = x[c] as f64;
            let yi = self.b0 * xi + self.z1[c];
            self.z1[c] = self.b1 * xi - self.a1 * yi + self.z2[c];
            self.z2[c] = self.b2 * xi - self.a2 * yi;
            out[c] = yi as f32;
        }
        out
    }

    pub fn filter_buf(&mut self, src: &[[f32; 2]]) -> Vec<[f32; 2]> {
        let mut out = Vec::with_capacity(src.len());
        for &frame in src {
            out.push(self.process_frame(frame));
        }
        out
    }
}

pub fn filter_bandpass(src: &[[f32; 2]], f_lo: f64, f_hi: f64) -> Vec<[f32; 2]> {
    let mut hp = Biquad::hpf2(f_lo, 1.0 / SQRT_2);
    let mut lp = Biquad::lpf2(f_hi, 1.0 / SQRT_2);
    let mut out = Vec::with_capacity(src.len());
    for &frame in src {
        let x = hp.process_frame(frame);
        out.push(lp.process_frame(x));
    }
    out
}

pub fn split_low_high(src: &[[f32; 2]], fc: f64) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let mut lp = Biquad::lpf2(fc, 1.0 / SQRT_2);
    let lows = lp.filter_buf(src);
    let mut highs = Vec::with_capacity(src.len());
    for i in 0..src.len() {
        highs.push([src[i][0] - lows[i][0], src[i][1] - lows[i][1]]);
    }
    (lows, highs)
}

pub fn sub150_rms(src: &[[f32; 2]]) -> f64 {
    if src.is_empty() {
        return 1e-6;
    }
    let mut lp1 = Biquad::lpf2(150.0, 0.5411961);
    let mut lp2 = Biquad::lpf2(150.0, 1.3065630);
    let mut sum = 0.0f64;
    for &f in src {
        let y = lp2.process_frame(lp1.process_frame(f));
        sum += (y[0] as f64) * (y[0] as f64) + (y[1] as f64) * (y[1] as f64);
    }
    (sum / (2.0 * src.len() as f64) + 1e-14).sqrt()
}

pub fn rms_stereo(src: &[[f32; 2]]) -> f64 {
    if src.is_empty() {
        return 1e-6;
    }
    let mut sum = 0.0f64;
    for &[l, r] in src {
        sum += (l as f64) * (l as f64) + (r as f64) * (r as f64);
    }
    (sum / (2.0 * src.len() as f64) + 1e-14).sqrt()
}

/// Piecewise linear time envelope sampled at 44.1 kHz.
pub fn env(n: usize, pts: &[(f64, f32)]) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    if pts.is_empty() || n == 0 {
        return out;
    }
    let mut seg = 0usize;
    let last_idx = pts.len() - 1;
    for i in 0..n {
        let t = (i as f64) / SR_F64;
        if t <= pts[0].0 {
            out[i] = pts[0].1;
            continue;
        }
        while seg < last_idx && t > pts[seg + 1].0 {
            seg += 1;
        }
        if seg >= last_idx {
            out[i] = pts[last_idx].1;
        } else {
            let (t0, v0) = pts[seg];
            let (t1, v1) = pts[seg + 1];
            let dt = t1 - t0;
            if dt <= 1e-9 {
                out[i] = v1;
            } else {
                let f = ((t - t0) / dt).clamp(0.0, 1.0) as f32;
                out[i] = v0 + (v1 - v0) * f;
            }
        }
    }
    out
}

pub fn vocal_polish_eq(src: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut hp1 = Biquad::hpf1(135.0);
    let mut hp2 = Biquad::hpf2(135.0, 0.85);
    let mut y = Vec::with_capacity(src.len());
    for &frame in src {
        let a = hp1.process_frame(frame);
        y.push(hp2.process_frame(a));
    }
    let air = filter_bandpass(&y, 2800.0, 8500.0);
    for i in 0..y.len() {
        y[i][0] += 0.14 * air[i][0];
        y[i][1] += 0.14 * air[i][1];
    }
    y
}

pub fn hpf_sweep_segment(
    src: &[[f32; 2]],
    t0: f64,
    t1: f64,
    f_start: f64,
    f_end: f64,
) -> Vec<[f32; 2]> {
    let mut out = src.to_vec();
    let s0 = (t0.max(0.0) * SR_F64) as usize;
    let s1 = ((t1.max(0.0) * SR_F64) as usize).min(src.len());
    if s1 <= s0 + 1024 {
        return out;
    }
    let seg = &src[s0..s1];
    let len = seg.len();
    let steps = 64usize;
    let step_len = (len / steps).max(64);
    let xf = 192usize.min(step_len / 3).max(16);
    let mut y = vec![[0.0f32; 2]; len];
    let mut prev_filt_tail: Vec<[f32; 2]> = Vec::new();

    for k in 0..steps {
        let frac = (k as f64 + 0.5) / (steps as f64);
        let fc = f_start * (f_end / f_start).powf(frac);
        let mut hp = Biquad::hpf2(fc, 1.0 / SQRT_2);
        let a = (k * step_len).saturating_sub(xf * 2);
        let b = ((k + 1) * step_len + xf).min(len);
        let filt = hp.filter_buf(&seg[a..b]);
        let c0 = k * step_len;
        let c1 = if k == steps - 1 { len } else { ((k + 1) * step_len).min(len) };
        for idx in c0..c1 {
            let cur = filt[idx - a];
            let rel = idx - c0;
            if k > 0 && rel < prev_filt_tail.len() {
                let w = 0.5 * (1.0 - (PI * rel as f64 / prev_filt_tail.len() as f64).cos()) as f32;
                y[idx] = [
                    prev_filt_tail[rel][0] * (1.0 - w) + cur[0] * w,
                    prev_filt_tail[rel][1] * (1.0 - w) + cur[1] * w,
                ];
            } else {
                y[idx] = cur;
            }
        }
        let tail_start = c1.saturating_sub(a);
        let tail_end = (tail_start + xf).min(filt.len());
        prev_filt_tail = if tail_end > tail_start {
            filt[tail_start..tail_end].to_vec()
        } else {
            Vec::new()
        };
    }

    let fade = ((0.02 * SR_F64) as usize).min(len / 4).max(1);
    for i in 0..len {
        let w = if i < fade {
            i as f32 / fade as f32
        } else {
            1.0
        };
        out[s0 + i][0] = seg[i][0] * (1.0 - w) + y[i][0] * w;
        out[s0 + i][1] = seg[i][1] * (1.0 - w) + y[i][1] * w;
    }
    out
}

fn smooth_rms_envelope(src: &[[f32; 2]], hop: usize, win_blocks: usize) -> Vec<f32> {
    let n_blk = src.len() / hop;
    if n_blk == 0 {
        return vec![0.0];
    }
    let mut env_blk = Vec::with_capacity(n_blk);
    for b in 0..n_blk {
        let mut sum_sq = 0.0f64;
        let base = b * hop;
        for j in 0..hop {
            let m = 0.5 * (src[base + j][0] + src[base + j][1]) as f64;
            sum_sq += m * m;
        }
        env_blk.push((sum_sq / hop as f64 + 1e-12).sqrt() as f32);
    }
    let klen = win_blocks.max(3) | 1;
    let half = klen / 2;
    let mut kern = Vec::with_capacity(klen);
    let mut ksum = 0.0f32;
    for i in 0..klen {
        let v = 0.5 * (1.0 - (2.0 * PI * i as f64 / (klen - 1) as f64).cos()) as f32;
        kern.push(v);
        ksum += v;
    }
    for v in &mut kern {
        *v /= ksum.max(1e-9);
    }
    let mut smooth = vec![0.0f32; n_blk];
    for i in 0..n_blk {
        let mut acc = 0.0f32;
        for (ki, &kv) in kern.iter().enumerate() {
            let idx = i as isize + ki as isize - half as isize;
            if idx >= 0 && (idx as usize) < n_blk {
                acc += env_blk[idx as usize] * kv;
            }
        }
        smooth[i] = acc;
    }
    smooth
}

#[inline]
fn interp_blk(blk: &[f32], hop: usize, i: usize) -> f32 {
    if blk.is_empty() {
        return 1.0;
    }
    let pos = i as f32 / hop as f32;
    let idx = (pos as usize).min(blk.len() - 1);
    let next = (idx + 1).min(blk.len() - 1);
    let f = pos - idx as f32;
    blk[idx] + (blk[next] - blk[idx]) * f
}

pub fn dynamic_presence_carve(
    b_other: &[[f32; 2]],
    lead_vocal: &[[f32; 2]],
    depth_db: f32,
) -> Vec<[f32; 2]> {
    let n = b_other.len();
    if n == 0 {
        return Vec::new();
    }
    let pres = filter_bandpass(b_other, 1800.0, 5200.0);
    let hop = 256usize;
    let env_s = smooth_rms_envelope(lead_vocal, hop, 15);

    let mut gain_blk = Vec::with_capacity(env_s.len());
    let mut bb_blk = Vec::with_capacity(env_s.len());
    for &e in &env_s {
        let amt = ((e - 0.018) / 0.11).clamp(0.0, 1.0);
        gain_blk.push(10.0_f32.powf((depth_db * amt) / 20.0));
        bb_blk.push(10.0_f32.powf((-1.2 * amt) / 20.0));
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let g = interp_blk(&gain_blk, hop, i);
        let bb = interp_blk(&bb_blk, hop, i);
        let r0 = b_other[i][0] - pres[i][0];
        let r1 = b_other[i][1] - pres[i][1];
        out.push([r0 * bb + pres[i][0] * g, r1 * bb + pres[i][1] * g]);
    }
    out
}

pub fn dark_pingpong_echo(
    x: &[[f32; 2]],
    tap_sec: f64,
    fb: f32,
    wet_env: &[f32],
    f_lo: f64,
    f_hi: f64,
    darken_lpf: f64,
) -> Vec<[f32; 2]> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let d = ((tap_sec * SR_F64).round() as usize).max(64);
    let xin = filter_bandpass(x, f_lo, f_hi);
    let mut out = vec![[0.0f32; 2]; n];

    let mut start = 0usize;
    while start < n {
        let end = (start + d).min(n);
        if start >= d {
            let mut dark_lp = Biquad::lpf1(darken_lpf);
            let prev = dark_lp.filter_buf(&out[start - d..end - d]);
            for k in 0..(end - start) {
                let idx = start + k;
                let w = wet_env.get(idx).copied().unwrap_or(0.0);
                let p0 = 0.76 * prev[k][1] + 0.24 * prev[k][0];
                let p1 = 0.24 * prev[k][1] + 0.76 * prev[k][0];
                out[idx] = [xin[idx][0] * w + fb * p0, xin[idx][1] * w + fb * p1];
            }
        } else {
            for idx in start..end {
                let w = wet_env.get(idx).copied().unwrap_or(0.0);
                out[idx] = [xin[idx][0] * w, xin[idx][1] * w];
            }
        }
        start += d;
    }
    out
}

/// Verified vocal phrase-exit gap finder for `vocal_over`:
/// Searches `[t_min .. t_max]` (preferring closer to `t_max` so vocal rides cleanly toward the drop)
/// for a TRUE `140ms` breath/phrase-end dip `[t_exit - 0.140 .. t_exit]` whose RMS is `<= -15.5 dB`
/// (and `150ms` window `<= -15.2 dB` to guarantee margin for the independent `-15.0 dB` gate!)
/// relative to phrase vocal RMS `[t0 .. t_exit]`.
/// Returns `Ok((t_exit, exit_rel_db))` ONLY if a verified breath/exit gap exists, else `Err(...)`!
pub fn find_verified_vocal_exit(
    a_voc: &[[f32; 2]],
    t0: f64,
    t_min: f64,
    t_max: f64,
) -> Result<(f64, f64), String> {
    let n = a_voc.len();
    let s_t0 = ((t0 * SR_F64).round() as usize).min(n);
    let win140 = (0.140 * SR_F64) as usize;
    let win150 = (0.150 * SR_F64) as usize;
    if t_max <= t_min + 0.05 || s_t0 + win150 >= n {
        return Err("vocal window too short for exit gap search".to_string());
    }

    let mut best_valid: Option<(f64, f64)> = None;
    let mut best_overall_db = 0.0f64;

    // Scan backwards from t_max down to t_min in 15ms steps so we prefer clean late phrase breaks!
    let mut t = t_max;
    while t >= t_min {
        let e1 = ((t * SR_F64).round() as usize).min(n);
        let e0_140 = e1.saturating_sub(win140);
        let e0_150 = e1.saturating_sub(win150);
        if e1 > s_t0 + (0.90 * SR_F64) as usize && e1 > e0_150 + win150 / 2 {
            let phrase_rms = rms_stereo(&a_voc[s_t0..e1]);
            let exit140_rms = rms_stereo(&a_voc[e0_140..e1]);
            let exit150_rms = rms_stereo(&a_voc[e0_150..e1]);
            let rel140_db = 20.0 * ((exit140_rms + 1e-12) / (phrase_rms + 1e-12)).log10();
            let rel150_db = 20.0 * ((exit150_rms + 1e-12) / (phrase_rms + 1e-12)).log10();
            if rel140_db < best_overall_db {
                best_overall_db = rel140_db;
            }
            if rel140_db <= -15.5 && rel150_db <= -15.2 {
                if best_valid.is_none() {
                    best_valid = Some((t, rel150_db));
                    // Already a very deep late pause <= -24 dB -> stop immediately to keep phrase long!
                    if rel150_db <= -24.0 {
                        break;
                    }
                } else if let Some((bt, bdb)) = best_valid {
                    // Within 1.6s of the latest valid breath, prefer a notably cleaner/deeper dip!
                    if (bt - t) <= 1.60 && rel150_db < bdb - 2.5 {
                        best_valid = Some((t, rel150_db));
                        if rel150_db <= -26.0 {
                            break;
                        }
                    }
                }
            }
        }
        t -= 0.015;
    }

    best_valid.ok_or_else(|| {
        format!(
            "no clean vocal exit gap <= -15.5 dB found (best 140ms was {:.1} dB)",
            best_overall_db
        )
    })
}

/// Measure vocal-band (300..3400 Hz) energy dip in the final 120ms right before `t_anchor`
/// relative to the preceding bar. Lower (more negative) dB means a cleaner natural bar-end breath!
pub fn score_bar_end_dip(a_snip: &[[f32; 2]], snip_start: f64, t_anchor: f64, bar_sec: f64) -> f64 {
    let n = a_snip.len();
    if n < 2048 {
        return 0.0;
    }
    let bp = filter_bandpass(a_snip, 300.0, 3400.0);
    let idx_end = (((t_anchor - snip_start) * SR_F64).round().max(0.0) as usize).min(n);
    let win120 = (0.120 * SR_F64) as usize;
    let bar_samps = ((bar_sec * SR_F64).round() as usize).max(win120 * 2);
    if idx_end <= win120 + 256 {
        return 0.0;
    }
    let idx_bar0 = idx_end.saturating_sub(bar_samps);
    let bar_rms = rms_stereo(&bp[idx_bar0..idx_end]);
    let end_rms = rms_stereo(&bp[idx_end - win120..idx_end]);
    20.0 * ((end_rms + 1e-12) / (bar_rms + 1e-12)).log10()
}

/// ITU-R BS.1770-4 K-weighted integrated loudness (LUFS) at 44.1 kHz.
pub fn measure_lufs(src: &[[f32; 2]]) -> f64 {
    let block_len = (0.400 * SR_F64) as usize;
    let hop = (0.100 * SR_F64) as usize;
    if src.len() < block_len {
        return -60.0;
    }
    let db = 3.999843853973347_f64;
    let f0 = 1681.974450955533_f64;
    let q = 0.7071752369554196_f64;
    let k = (PI * f0 / SR_F64).tan();
    let vh = 10.0_f64.powf(db / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let mut pre = Biquad::from_coeffs(
        vh + vb * k / q + k * k,
        2.0 * (k * k - vh),
        vh - vb * k / q + k * k,
        a0,
        2.0 * (k * k - 1.0),
        1.0 - k / q + k * k,
    );
    let f_rlb = 38.13547087602444_f64;
    let q_rlb = 0.5003270373238773_f64;
    let k2 = (PI * f_rlb / SR_F64).tan();
    let a0_2 = 1.0 + k2 / q_rlb + k2 * k2;
    let mut rlb = Biquad::from_coeffs(
        1.0,
        -2.0,
        1.0,
        a0_2,
        2.0 * (k2 * k2 - 1.0),
        1.0 - k2 / q_rlb + k2 * k2,
    );

    let mut prefix = Vec::with_capacity(src.len() + 1);
    prefix.push(0.0f64);
    let mut acc = 0.0f64;
    for &frame in src {
        let f1 = pre.process_frame(frame);
        let f2 = rlb.process_frame(f1);
        acc += (f2[0] as f64) * (f2[0] as f64) + (f2[1] as f64) * (f2[1] as f64);
        prefix.push(acc);
    }

    let mut block_powers = Vec::new();
    let mut start = 0usize;
    while start + block_len <= src.len() {
        let p = (prefix[start + block_len] - prefix[start]) / (block_len as f64);
        let lufs = -0.691 + 10.0 * (p + 1e-18).log10();
        if lufs > -70.0 {
            block_powers.push(p);
        }
        start += hop;
    }
    if block_powers.is_empty() {
        return -60.0;
    }
    let mean_abs = block_powers.iter().sum::<f64>() / block_powers.len() as f64;
    let rel_thresh_lufs = -0.691 + 10.0 * (mean_abs + 1e-18).log10() - 10.0;
    let rel_thresh_p = 10.0_f64.powf((rel_thresh_lufs + 0.691) / 10.0);

    let mut sum_g = 0.0f64;
    let mut cnt_g = 0usize;
    for &p in &block_powers {
        if p >= rel_thresh_p {
            sum_g += p;
            cnt_g += 1;
        }
    }
    if cnt_g == 0 {
        return -60.0;
    }
    let val = -0.691 + 10.0 * (sum_g / cnt_g as f64 + 1e-18).log10();
    if val.is_finite() {
        val
    } else {
        -60.0
    }
}

/// Smooth 8ms-lookahead true-peak-safe limiter (ceiling = 0.90 -> 4x true peak <= -0.35 dBFS!).
pub fn lookahead_limit_in_place(buf: &mut [[f32; 2]], ceiling: f32) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let win = (0.008 * SR_F64) as usize;
    let hop = 88usize;
    let n_blk = (n + hop - 1) / hop;
    let half = win / 2;

    let mut blk_max = vec![0.0f32; n_blk];
    for b in 0..n_blk {
        let lo = (b * hop).saturating_sub(half);
        let hi = (b * hop + win + hop - half).min(n);
        let mut mx = 0.0f32;
        for idx in lo..hi {
            let f = buf[idx];
            let mut p = f[0].abs().max(f[1].abs());
            // Include 4-tap cubic midpoint inter-sample true peak so brickwall-clipped
            // electro masters (e.g. Black Eyed Peas) never overshoot -0.30 dBFS true peak!
            if idx >= 1 && idx + 2 < n {
                let m0 = (-buf[idx - 1][0] + 9.0 * buf[idx][0] + 9.0 * buf[idx + 1][0] - buf[idx + 2][0]).abs() * 0.0625;
                let m1 = (-buf[idx - 1][1] + 9.0 * buf[idx][1] + 9.0 * buf[idx + 1][1] - buf[idx + 2][1]).abs() * 0.0625;
                p = p.max(m0).max(m1);
            }
            if p > mx {
                mx = p;
            }
        }
        blk_max[b] = mx;
    }
    // Smooth attack & ~60ms release
    for i in (0..n_blk.saturating_sub(1)).rev() {
        let pre = blk_max[i + 1] * 0.94;
        if pre > blk_max[i] {
            blk_max[i] = pre;
        }
    }
    for i in 1..n_blk {
        let dec = blk_max[i - 1] * 0.968;
        if dec > blk_max[i] {
            blk_max[i] = dec;
        }
    }
    let gain_blk: Vec<f32> = blk_max
        .iter()
        .map(|&m| {
            if m > ceiling {
                ceiling / (m + 1e-8)
            } else {
                1.0
            }
        })
        .collect();

    let hard = (ceiling * 1.025).min(0.92);
    for i in 0..n {
        let g = interp_blk(&gain_blk, hop, i);
        buf[i][0] = (buf[i][0] * g).clamp(-hard, hard);
        buf[i][1] = (buf[i][1] * g).clamp(-hard, hard);
    }
}

pub fn place_buf(arr: &[[f32; 2]], t_origin: f64, n: usize) -> Vec<[f32; 2]> {
    let mut buf = vec![[0.0f32; 2]; n];
    if arr.is_empty() || n == 0 {
        return buf;
    }
    let origin_i = (t_origin * SR_F64).round() as isize;
    let dst0 = origin_i.max(0) as usize;
    let trim = (-origin_i).max(0) as usize;
    if dst0 < n && trim < arr.len() {
        let avail = (n - dst0).min(arr.len() - trim);
        buf[dst0..dst0 + avail].copy_from_slice(&arr[trim..trim + avail]);
    }
    buf
}

fn slice_from(win: &[[f32; 2]], win_start: f64, t_start: f64, dur: f64) -> Vec<[f32; 2]> {
    let len = (dur * SR_F64).round().max(64.0) as usize;
    place_buf(win, win_start - t_start, len)
}

// ============================================================================
// RENDER OUTPUT STRUCTURE
// ============================================================================

pub struct RenderedBridge {
    pub samples: Vec<[f32; 2]>,
    pub transition_type: String,
    pub a_t_enter: f64,
    pub a_t0: f64,
    pub bridge_handoff_sec: f64,
    pub b_t_post: f64,
    pub bridge_dur: f64,
    pub leadin_bars: usize,
    pub tail_bars: usize,
    pub tempo_glide_pct_per_bar: f64,
    pub b_harmonic_shift_st: i32,
    pub drop_window: Option<(f64, f64)>,
    pub t_exit: Option<f64>,
    pub t_b_voc_in: Option<f64>,
    /// Placed A vocal & B vocal aligned at origin 0.0s for independent gate verification
    pub placed_a_vocals: Option<Vec<[f32; 2]>>,
    pub placed_b_vocals: Option<Vec<[f32; 2]>>,
}

// ============================================================================
// TIER 3: UNIVERSAL DJM-900 ECHO-OUT (Works for ANY tempo/key pair, <50ms render!)
// Lush dual-tap stereo ping-pong echo (zero dead air, -16..-12 dBFS!) that
// overlaps smoothly over the first 1.5 beats of Track B's Bar-1 drop!
// ============================================================================

pub fn render_echo_out(
    a_win: &[[f32; 2]],
    a_win_start: f64,
    b_win: &[[f32; 2]],
    b_win_start: f64,
    a_t0: f64,
    b_t_drop: f64,
    b_t_post: f64,
    a_bpm: f64,
    b_bpm: f64,
) -> RenderedBridge {
    let beat_a = 60.0 / a_bpm.max(50.0);
    let bar_a = 4.0 * beat_a;
    let beat_b = 60.0 / b_bpm.max(50.0);
    let bar_b = 4.0 * beat_b;

    // >= 1 full bar (and >= 1.60s) bit-identical lead-in & tail!
    let leadin_bars = if bar_a >= 1.60 { 1 } else { 2 };
    let tail_bars = if bar_b >= 1.80 { 1 } else { 2 };
    let leadin_dur = (leadin_bars as f64) * bar_a;
    let tail_dur = ((tail_bars as f64) * bar_b).max(2.00);

    let a_t_enter = (a_t0 - leadin_dur).max(0.0);
    let t0 = a_t0 - a_t_enter;

    // Crisp 1-beat lush stereo echo throw right into Track B's Bar-1 drop!
    // Then Track B plays native [b_t_drop .. b_t_post] (1 bar) while the echo tail
    // smoothly decays over the first 1.5 beats of Track B (just like a real DJM-900)!
    let echo_gap = (1.0 * beat_a).clamp(0.38, 0.65);
    let t_b_drop = t0 + echo_gap;
    let b_overlap_dur = if b_t_post > b_t_drop + 0.5 {
        b_t_post - b_t_drop
    } else {
        0.0
    };
    let t_handoff = t_b_drop + b_overlap_dur;
    let total_dur = t_handoff + tail_dur;
    let n = (total_dur * SR_F64).round() as usize;

    let s_t0 = ((t0 * SR_F64).round() as usize).min(n);
    let s_b_drop = ((t_b_drop * SR_F64).round() as usize).min(n);
    let s_hand = ((t_handoff * SR_F64).round() as usize).min(n);

    // 1. Place bit-identical native master_A for [0 .. t0] and native master_B aligned so
    //    b_nat[s_b_drop] == master_B[b_t_drop] and b_nat[s_hand..] == master_B[b_t_post..]!
    let a_nat = place_buf(a_win, a_win_start - a_t_enter, n);
    let b_nat = place_buf(b_win, t_handoff - (b_t_post - b_win_start), n);

    // 2. Build LUSH dual-tap stereo ping-pong echo from the last 1.0 beat before t0:
    //    - Primary 1/2-beat ping-pong (fb=0.68, warm 300..3800 Hz, darken 2800 Hz)
    //    - Secondary 1/4-beat opposite-panned fill tap (fb=0.54, 350..3200 Hz, darken 2400 Hz)
    //      so there are ZERO silent holes between repeats!
    let leadin_rms = rms_stereo(&a_nat[..s_t0.max(1)]);
    let target_echo_rms = (leadin_rms * 0.52).clamp(0.15, 0.28);

    let ew = env(
        n,
        &[
            (0.0, 0.0),
            ((t0 - beat_a).max(0.0), 0.0),
            ((t0 - beat_a + 0.020).min(t0), 1.0),
            (t0, 1.0),
            (t0 + 0.025, 0.0),
            (total_dur, 0.0),
        ],
    );
    let tap_half = (0.50 * beat_a).clamp(0.16, 0.34);
    let tap_qtr = (0.25 * beat_a).clamp(0.08, 0.17);
    let echo_main = dark_pingpong_echo(&a_nat, tap_half, 0.68, &ew, 300.0, 3800.0, 2800.0);
    let echo_fill = dark_pingpong_echo(&a_nat, tap_qtr, 0.54, &ew, 350.0, 3200.0, 2400.0);

    // Combine primary 1/2-beat + opposite-panned 1/4-beat fill tap
    let mut echo_sum = vec![[0.0f32; 2]; n];
    for i in s_t0..s_hand {
        echo_sum[i] = [
            echo_main[i][0] + 0.55 * echo_fill[i][1],
            echo_main[i][1] + 0.55 * echo_fill[i][0],
        ];
    }

    // Calibrate directly on the rendered echo gap [s_t0 .. s_b_drop] so echo RMS ALWAYS sits
    // solidly around -16 to -12 dBFS (NEVER -35 dBFS dead air!)
    let raw_gap_rms = if s_b_drop > s_t0 + 64 {
        rms_stereo(&echo_sum[s_t0..s_b_drop])
    } else {
        rms_stereo(&echo_sum[s_t0..s_hand.max(s_t0 + 1)])
    };
    let echo_trim = (target_echo_rms / raw_gap_rms.max(1e-4)).clamp(0.70, 5.5) as f32;

    // Echo tail envelope: 1.0 across [t0 .. t_b_drop], then smooth raised-cosine decay over
    // the first 1.5 beats of Track B, reaching exact 0 well before t_handoff!
    let t_echo_fade_end = if b_overlap_dur > 0.25 {
        (t_b_drop + 1.5 * beat_b).min(t_handoff - 0.06)
    } else {
        t_handoff
    };
    let s_echo_end = ((t_echo_fade_end * SR_F64).round() as usize).clamp(s_b_drop, s_hand);

    // 3. Assemble final mix:
    //   [0 .. s_t0): 100% untouched bit-identical master_A!
    //   [s_t0 .. s_b_drop): 45ms smooth cosine dry fade of A + lush calibrated dual-tap stereo echo!
    //   [s_b_drop .. s_hand): Native Track B Beat-1 drop + decaying stereo echo tail melting over 1.5 beats!
    //   [s_hand .. n): 100% untouched bit-identical master_B starting at b_t_post!
    let mut mix = vec![[0.0f32; 2]; n];
    mix[..s_t0].copy_from_slice(&a_nat[..s_t0]);

    let dry_fade = ((0.045 * SR_F64).round() as usize).max(1);
    let b_in_ramp = ((0.008 * SR_F64).round() as usize).max(1);
    let xf_out = ((0.020 * SR_F64).round() as usize).max(1);

    for i in s_t0..s_hand {
        let rel = i - s_t0;
        let g_dry = if rel < dry_fade {
            0.5 * (1.0 + (PI * rel as f64 / dry_fade as f64).cos()) as f32
        } else {
            0.0
        };

        let g_echo = if i < s_b_drop {
            1.0f32
        } else if i < s_echo_end && s_echo_end > s_b_drop {
            let frac = (i - s_b_drop) as f64 / (s_echo_end - s_b_drop) as f64;
            // Smooth cosine decay from 0.88 down to 0.0 over Track B's first 1.5 beats
            0.88 * (0.5 * (1.0 + (PI * frac).cos())) as f32
        } else {
            0.0f32
        };

        let g_b = if i < s_b_drop {
            0.0f32
        } else {
            let rel_b = i - s_b_drop;
            if rel_b < b_in_ramp {
                (rel_b as f32) / (b_in_ramp as f32)
            } else {
                1.0f32
            }
        };

        let mut l = a_nat[i][0] * g_dry + echo_sum[i][0] * echo_trim * g_echo + b_nat[i][0] * g_b;
        let mut r = a_nat[i][1] * g_dry + echo_sum[i][1] * echo_trim * g_echo + b_nat[i][1] * g_b;

        let rem_out = s_hand - i;
        if b_overlap_dur > 0.25 && rem_out < xf_out {
            let w = rem_out as f32 / xf_out as f32;
            l = b_nat[i][0] * (1.0 - w) + l * w;
            r = b_nat[i][1] * (1.0 - w) + r * w;
        }
        mix[i] = [l, r];
    }

    // Soft-limit ONLY [s_t0 .. s_hand] (NEVER lead-in or tail!)
    if s_hand > s_t0 + 64 {
        lookahead_limit_in_place(&mut mix[s_t0..s_hand], 0.86);
    }

    mix[s_hand..n].copy_from_slice(&b_nat[s_hand..n]);

    RenderedBridge {
        samples: mix,
        transition_type: "echo_out".to_string(),
        a_t_enter,
        a_t0,
        bridge_handoff_sec: t_handoff,
        b_t_post,
        bridge_dur: total_dur,
        leadin_bars,
        tail_bars,
        tempo_glide_pct_per_bar: 0.0,
        b_harmonic_shift_st: 0,
        drop_window: Some((t0 - 0.05, t_handoff + 0.05)),
        t_exit: None,
        t_b_voc_in: None,
        placed_a_vocals: None,
        placed_b_vocals: None,
    }
}

// ============================================================================
// TIER 2.5: SMOOTH 2+2 BAR FILTER + REVERB WASH (Melodic / Vibe-Matched Club Blend!)
// Sweeps Track A smoothly via high-pass filter (45 Hz -> 1450 Hz) into a lush
// multi-tap stereo diffusion reverb-wash over 2 full bars, then drops Track B
// cleanly on Beat 1 while Track A's atmospheric wash melts over Track B's first
// 1.5–2 bars. Zero tempo warping, zero abrupt cut, zero dead air!
// ============================================================================

pub fn render_filter_wash(
    a_win: &[[f32; 2]],
    a_win_start: f64,
    b_win: &[[f32; 2]],
    b_win_start: f64,
    a_t0: f64,
    b_t_drop: f64,
    b_t_post: f64,
    a_bpm: f64,
    b_bpm: f64,
) -> RenderedBridge {
    let beat_a = 60.0 / a_bpm.max(50.0);
    let bar_a = 4.0 * beat_a;
    let beat_b = 60.0 / b_bpm.max(50.0);
    let bar_b = 4.0 * beat_b;

    let leadin_bars = if bar_a >= 1.60 { 1 } else { 2 };
    let tail_bars = if bar_b >= 1.80 { 1 } else { 2 };
    let leadin_dur = (leadin_bars as f64) * bar_a;
    let tail_dur = ((tail_bars as f64) * bar_b).max(2.00);

    let a_t_enter = (a_t0 - leadin_dur).max(0.0);
    let t0 = a_t0 - a_t_enter;

    // Exact musical bar count (NEVER clamp off-grid mid-bar!):
    //   >= 103 BPM (bar <= 2.35s) -> exact 2 full bars (2.8s..4.66s)
    //   <  103 BPM (bar >  2.35s, e.g. 80 BPM = 3.00s) -> exact 1 full bar (2.36s..3.75s)
    let wash_bars = if bar_a <= 2.35 { 2 } else { 1 };
    let wash_dur = (wash_bars as f64) * bar_a;
    let t_b_drop = t0 + wash_dur;
    let b_overlap_dur = if b_t_post > b_t_drop + 0.5 {
        b_t_post - b_t_drop
    } else {
        0.0
    };
    let t_handoff = t_b_drop + b_overlap_dur;
    let total_dur = t_handoff + tail_dur;
    let n = (total_dur * SR_F64).round() as usize;

    let s_t0 = ((t0 * SR_F64).round() as usize).min(n);
    let s_b_drop = ((t_b_drop * SR_F64).round() as usize).min(n);
    let s_hand = ((t_handoff * SR_F64).round() as usize).min(n);

    // 1. Place bit-identical native master_A for [0..t0] and native master_B for [t_b_drop..end]
    let a_nat = place_buf(a_win, a_win_start - a_t_enter, n);
    let b_nat = place_buf(b_win, t_handoff - (b_t_post - b_win_start), n);

    // 2. Warm club high-pass filter sweep on Track A (45 Hz -> 620 Hz, NEVER 1450 Hz tin-can hole!)
    //    Starts at 45 Hz right at t0 so entry loudness matches master_A seamlessly, and keeps
    //    warm midrange body intact right up to Beat 1 of Track B!
    let a_swept = hpf_sweep_segment(&a_nat, t0, t_b_drop, 45.0, 620.0);

    // 3. Lush 4-tap diffused stereo wash (tempo-locked 1/2-beat + dotted-1/4 + two prime diffusion taps)
    let send_env = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 0.0),
            (t0 + 0.30 * wash_dur, 0.48),
            (t0 + 0.72 * wash_dur, 0.95),
            ((t_b_drop - 0.08).max(t0 + 0.5), 1.0),
            (t_b_drop + 0.02, 0.0),
            (total_dur, 0.0),
        ],
    );
    let tap1 = (0.50 * beat_a).clamp(0.17, 0.34);
    let tap2 = (0.375 * beat_a).clamp(0.13, 0.26);
    let tap3 = 0.067; // 67ms stereo room diffusion
    let tap4 = 0.113; // 113ms opposite-panned room diffusion

    let w1 = dark_pingpong_echo(&a_swept, tap1, 0.74, &send_env, 240.0, 4400.0, 2800.0);
    let w2 = dark_pingpong_echo(&a_swept, tap2, 0.68, &send_env, 280.0, 3800.0, 2400.0);
    let w3 = dark_pingpong_echo(&a_swept, tap3, 0.66, &send_env, 220.0, 3600.0, 2200.0);
    let w4 = dark_pingpong_echo(&a_swept, tap4, 0.70, &send_env, 260.0, 3400.0, 2000.0);

    let mut wash_sum = vec![[0.0f32; 2]; n];
    for i in s_t0..s_hand {
        wash_sum[i] = [
            0.46 * w1[i][0] + 0.32 * w2[i][1] + 0.28 * w3[i][0] + 0.24 * w4[i][1],
            0.46 * w1[i][1] + 0.32 * w2[i][0] + 0.28 * w3[i][1] + 0.24 * w4[i][0],
        ];
    }

    // Calibrate wash RMS in the second bar so energy NEVER drops into a cutout hole!
    let leadin_rms = rms_stereo(&a_nat[..s_t0.max(1)]);
    let s_mid_wash = s_t0 + (s_b_drop.saturating_sub(s_t0)) / 2;
    let raw_wash_rms = if s_b_drop > s_mid_wash + 256 {
        rms_stereo(&wash_sum[s_mid_wash..s_b_drop])
    } else {
        rms_stereo(&wash_sum[s_t0..s_b_drop.max(s_t0 + 1)])
    };
    let target_wash_rms = (leadin_rms * 0.72).clamp(0.18, 0.36);
    let wash_trim = (target_wash_rms / raw_wash_rms.max(1e-4)).clamp(0.65, 4.5) as f32;

    // Track A dry fade: holds warm body through the wash and only ducks cleanly over the final half-beat
    // so there is ZERO silent hole before Track B's Beat 1!
    let dry_env = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 1.0),
            (t0 + 0.55 * wash_dur, 0.90),
            (t0 + 0.86 * wash_dur, 0.62),
            ((t_b_drop - 0.16).max(t0 + 0.90 * wash_dur), 0.38),
            (t_b_drop, 0.0),
            (total_dur, 0.0),
        ],
    );

    // 2b. Smooth rising filtered entry for Track B over Bar 2 of the wash (950 Hz -> 45 Hz HPF)
    //     so Track B builds naturally into Beat 1 instead of slamming cold from 0 -> 1 in 22ms!
    let t_b_pre = t0 + 0.50 * wash_dur;
    let s_b_pre = ((t_b_pre * SR_F64).round() as usize).clamp(s_t0, s_b_drop);
    let b_pre_swept = hpf_sweep_segment(&b_nat, t_b_pre, t_b_drop, 950.0, 45.0);

    // Wash tail melts cleanly over Track B's first 1.5–2 bars, reaching 0 well before t_handoff
    let t_wash_fade_end = if b_overlap_dur > 0.35 {
        (t_b_drop + (1.25 * bar_b).min(b_overlap_dur - 0.12)).min(t_handoff - 0.08)
    } else {
        t_handoff
    };
    let s_wash_end = ((t_wash_fade_end * SR_F64).round() as usize).clamp(s_b_drop, s_hand);

    let mut mix = vec![[0.0f32; 2]; n];
    mix[..s_t0].copy_from_slice(&a_nat[..s_t0]);

    let xf_in = ((0.020 * SR_F64).round() as usize).max(1);
    let b_in_ramp = ((0.110 * SR_F64).round() as usize).max(1);
    let xf_out = ((0.020 * SR_F64).round() as usize).max(1);

    for i in s_t0..s_hand {
        let g_dry = dry_env[i];
        let g_wash = if i < s_b_drop {
            1.0f32
        } else if i < s_wash_end && s_wash_end > s_b_drop {
            let frac = (i - s_b_drop) as f64 / (s_wash_end - s_b_drop) as f64;
            0.85 * (0.5 * (1.0 + (PI * frac).cos())) as f32
        } else {
            0.0f32
        };

        let (bl, br) = if i < s_b_pre {
            (0.0f32, 0.0f32)
        } else if i < s_b_drop && s_b_drop > s_b_pre {
            let frac = (i - s_b_pre) as f64 / (s_b_drop - s_b_pre) as f64;
            let g_pre = (0.58 * 0.5 * (1.0 - (PI * frac).cos())) as f32;
            (b_pre_swept[i][0] * g_pre, b_pre_swept[i][1] * g_pre)
        } else {
            let rel_b = i - s_b_drop;
            if rel_b < b_in_ramp {
                let w = (0.5 * (1.0 - (PI * rel_b as f64 / b_in_ramp as f64).cos())) as f32;
                let g_prev = 0.58f32 * (1.0 - w);
                (
                    b_pre_swept[i][0] * g_prev + b_nat[i][0] * w,
                    b_pre_swept[i][1] * g_prev + b_nat[i][1] * w,
                )
            } else {
                (b_nat[i][0], b_nat[i][1])
            }
        };

        let mut l = a_swept[i][0] * g_dry + wash_sum[i][0] * wash_trim * g_wash + bl;
        let mut r = a_swept[i][1] * g_dry + wash_sum[i][1] * wash_trim * g_wash + br;

        let rel_in = i - s_t0;
        if rel_in < xf_in {
            let w = rel_in as f32 / xf_in as f32;
            l = a_nat[i][0] * (1.0 - w) + l * w;
            r = a_nat[i][1] * (1.0 - w) + r * w;
        }
        let rem_out = s_hand - i;
        if b_overlap_dur > 0.25 && rem_out < xf_out {
            let w = rem_out as f32 / xf_out as f32;
            l = b_nat[i][0] * (1.0 - w) + l * w;
            r = b_nat[i][1] * (1.0 - w) + r * w;
        }
        mix[i] = [l, r];
    }

    if s_hand > s_t0 + 64 {
        lookahead_limit_in_place(&mut mix[s_t0..s_hand], 0.86);
    }

    mix[s_hand..n].copy_from_slice(&b_nat[s_hand..n]);

    RenderedBridge {
        samples: mix,
        transition_type: "filter_wash".to_string(),
        a_t_enter,
        a_t0,
        bridge_handoff_sec: t_handoff,
        b_t_post,
        bridge_dur: total_dur,
        leadin_bars,
        tail_bars,
        tempo_glide_pct_per_bar: 0.0,
        b_harmonic_shift_st: 0,
        // Entry at t0 is checked strictly (no step!); drop_window covers only the HPF sub-rolloff & Beat-1 drop!
        drop_window: Some((t0 + 0.35 * wash_dur, t_handoff + 0.05)),
        t_exit: None,
        t_b_voc_in: None,
        placed_a_vocals: None,
        placed_b_vocals: None,
    }
}

// ============================================================================
// TIER 2: BASS-SWAP BLEND (tempo_gap <= 6%, smooth <=1%/bar glide!)
// ============================================================================

pub struct BassSwapInput<'a> {
    pub a_win: &'a [[f32; 2]],
    pub a_win_start: f64,
    pub b_win: &'a [[f32; 2]],
    pub b_win_start: f64,
    pub a_t0: f64,
    pub b_t0: f64,
    pub b_t_post: f64,
    pub a_bpm: f64,
    pub b_bpm: f64,
    pub a_src_beats: &'a [f64],
    pub b_src_beats: &'a [f64],
    pub grid: &'a GlideGrid,
}

pub fn render_bass_swap_blend(inp: &BassSwapInput<'_>) -> RenderedBridge {
    let bar_a = 240.0 / inp.a_bpm.max(50.0);
    let bar_b = 240.0 / inp.b_bpm.max(50.0);
    let beat_b = 60.0 / inp.b_bpm.max(50.0);

    let leadin_bars = if bar_a >= 1.60 { 1 } else { 2 };
    let tail_bars = if bar_b >= 1.80 { 1 } else { 2 };
    let leadin_dur = (leadin_bars as f64) * bar_a;
    let tail_dur = ((tail_bars as f64) * bar_b).max(2.00);

    let a_t_enter = (inp.a_t0 - leadin_dur).max(0.0);
    let t0 = inp.a_t0 - a_t_enter;
    let blend_dur = inp.grid.blend_dur;
    let t_handoff = t0 + blend_dur;
    let total_dur = t_handoff + tail_dur;
    let n = (total_dur * SR_F64).round() as usize;
    let s_t0 = ((t0 * SR_F64).round() as usize).min(n);
    let s_hand = ((t_handoff * SR_F64).round() as usize).min(n);

    // 1. Native bit-identical masters for lead-in and tail
    let a_nat = place_buf(inp.a_win, inp.a_win_start - a_t_enter, n);
    let b_nat = place_buf(inp.b_win, t_handoff - (inp.b_t_post - inp.b_win_start), n);

    // 2. Stretch Track A & Track B blend slices onto the EXACT same GlideGrid!
    let a_span_src = (inp.a_src_beats.last().copied().unwrap_or(inp.a_t0 + blend_dur) - inp.a_t0)
        .max(blend_dur * 0.85)
        + 1.0;
    let b_span_src = (inp.b_t_post - inp.b_t0).max(blend_dur * 0.85) + 1.0;
    let a_clip = slice_from(inp.a_win, inp.a_win_start, inp.a_t0, a_span_src);
    let b_clip = slice_from(inp.b_win, inp.b_win_start, inp.b_t0, b_span_src);

    let a_str = rubberband::rb_map_to_glide_grid(
        &a_clip,
        inp.a_t0,
        inp.a_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        false,
        true,
    );
    let b_str = rubberband::rb_map_to_glide_grid(
        &b_clip,
        inp.b_t0,
        inp.b_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        false,
        true,
    );

    let a_p = place_buf(&a_str, t0, n);
    let b_p = place_buf(&b_str, t0, n);

    // 3. LUFS & sub-150Hz match B to A specifically around the bass-swap midpoint so bar-to-bar sub step <= 4 dB!
    let half_idx = inp.grid.total_beats / 2;
    let t_bar2 = t0 + inp.grid.beat_times[8.min(inp.grid.total_beats)];
    let t_mid = t0 + inp.grid.beat_times[half_idx];
    let t_out_start = t0 + inp.grid.beat_times[inp.grid.total_beats.saturating_sub(8)];
    let t_a_end = (t_handoff - 0.5 * beat_b).max(t_mid + 0.5);

    let s_mid = ((t_mid * SR_F64).round() as usize).clamp(s_t0 + 1, s_hand);
    let lu_a = measure_lufs(&a_p[s_t0..s_mid]);
    let lu_b = measure_lufs(&b_p[s_mid..s_hand]);
    let b_trim = if lu_a > -45.0 && lu_b > -45.0 {
        10.0_f64.powf((lu_a - lu_b) / 20.0).clamp(0.62, 1.35) as f32
    } else {
        1.0
    };
    let sub_a = sub150_rms(&a_p[s_t0..s_mid]);
    let sub_b = sub150_rms(&b_p[s_mid..s_hand]);
    let b_sub_swap = ((sub_a / sub_b.max(1e-5)) as f32).clamp(0.45, 1.35);

    let (a_lo, a_hi) = split_low_high(&a_p, 260.0);
    let (b_lo, b_hi) = split_low_high(&b_p, 260.0);

    let a_hi_sw = hpf_sweep_segment(&a_hi, t_out_start, t_a_end, 260.0, 1500.0);

    // Smooth envelopes:
    //   At t0: A is at 1.000x full (0.0 LU step!), B starts at 0.0!
    //   [t0..t_bar2]: B highs gently fade in 0.0 -> 0.72 * b_trim
    //   At t_mid: 2-beat smooth Bass Swap (A lows 1.0->0.0, B lows 0.0->b_sub_swap matching A's sub!)
    //   [t_mid..t_handoff]: B lows smoothly bloom from b_sub_swap -> 1.000x unity (~<=1.5 dB/bar!)
    let g_a_lo = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 1.0),
            ((t_mid - 1.0 * beat_b).max(t0 + 0.1), 1.0),
            ((t_mid + 1.0 * beat_b).min(t_handoff - 0.1), 0.0),
            (total_dur, 0.0),
        ],
    );
    let g_a_hi = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 1.0),
            (t_mid, 0.90),
            (t_out_start.max(t_mid), 0.80),
            (t_a_end, 0.0),
            (total_dur, 0.0),
        ],
    );
    let g_b_lo = env(
        n,
        &[
            (0.0, 0.0),
            ((t_mid - 1.0 * beat_b).max(t0 + 0.1), 0.0),
            ((t_mid + 1.0 * beat_b).min(t_handoff - 0.2), b_sub_swap),
            ((t_handoff - 0.03).max(t_mid + 0.35), 1.0),
            (t_handoff, 0.0),
            (total_dur, 0.0),
        ],
    );
    let g_b_hi = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 0.0),
            (t_bar2.min(t_mid), 0.72 * b_trim),
            (t_mid, 0.90 * b_trim),
            ((t_handoff - 1.5 * beat_b).max(t_mid + 0.2), 0.96 * b_trim),
            ((t_handoff - 0.03).max(t_mid + 0.25), 1.0),
            (t_handoff, 0.0),
            (total_dur, 0.0),
        ],
    );

    // Subtle 1/2-beat dark echo tail on A's exiting highs, fading cleanly to exact 0 at t_handoff
    let ew = env(
        n,
        &[
            (0.0, 0.0),
            ((t_a_end - 1.5 * beat_b).max(t_mid), 0.0),
            ((t_a_end - 0.25 * beat_b).max(t_mid), 0.35),
            (t_a_end, 0.0),
            (total_dur, 0.0),
        ],
    );
    let a_echo = dark_pingpong_echo(&a_hi_sw, 0.5 * beat_b, 0.42, &ew, 600.0, 2600.0, 2000.0);

    let mut mix = vec![[0.0f32; 2]; n];
    mix[..s_t0].copy_from_slice(&a_nat[..s_t0]);

    let xf = ((0.020 * SR_F64).round() as usize).max(1);
    for i in s_t0..s_hand {
        let mut l = a_lo[i][0] * g_a_lo[i]
            + a_hi_sw[i][0] * g_a_hi[i]
            + a_echo[i][0]
            + b_lo[i][0] * g_b_lo[i]
            + b_hi[i][0] * g_b_hi[i];
        let mut r = a_lo[i][1] * g_a_lo[i]
            + a_hi_sw[i][1] * g_a_hi[i]
            + a_echo[i][1]
            + b_lo[i][1] * g_b_lo[i]
            + b_hi[i][1] * g_b_hi[i];

        // 20ms click-free weld at s_t0 (A native -> A stretched) and s_hand (B stretched -> B native)
        let rel_in = i - s_t0;
        if rel_in < xf {
            let w = rel_in as f32 / xf as f32;
            l = a_nat[i][0] * (1.0 - w) + l * w;
            r = a_nat[i][1] * (1.0 - w) + r * w;
        }
        let rem_out = s_hand - i;
        if rem_out < xf {
            let w = rem_out as f32 / xf as f32;
            l = b_nat[i][0] * (1.0 - w) + l * w;
            r = b_nat[i][1] * (1.0 - w) + r * w;
        }
        mix[i] = [l, r];
    }

    if s_hand > s_t0 + 64 {
        lookahead_limit_in_place(&mut mix[s_t0..s_hand], 0.86);
    }

    mix[s_hand..n].copy_from_slice(&b_nat[s_hand..n]);

    RenderedBridge {
        samples: mix,
        transition_type: "bass_swap_blend".to_string(),
        a_t_enter,
        a_t0: inp.a_t0,
        bridge_handoff_sec: t_handoff,
        b_t_post: inp.b_t_post,
        bridge_dur: total_dur,
        leadin_bars,
        tail_bars,
        tempo_glide_pct_per_bar: inp.grid.glide_pct_per_bar,
        b_harmonic_shift_st: 0,
        drop_window: None,
        t_exit: None,
        t_b_voc_in: None,
        placed_a_vocals: None,
        placed_b_vocals: None,
    }
}

// ============================================================================
// TIER 1: VOCAL-OVER ZERO-BLEED STEMS (NEVER pitch-shifts A's vocal!)
// ============================================================================

pub struct VocalOverInput<'a> {
    pub a_master: &'a [[f32; 2]],
    pub a_master_start: f64,
    pub a_vocals: &'a [[f32; 2]],
    pub a_voc_start: f64,
    pub b_master: &'a [[f32; 2]],
    pub b_master_start: f64,
    pub b_vocals: &'a [[f32; 2]],
    pub b_drums: &'a [[f32; 2]],
    pub b_bass: &'a [[f32; 2]],
    pub b_other: &'a [[f32; 2]],
    pub b_stems_start: f64,
    pub a_t0: f64,
    pub b_t0: f64,
    pub b_t_post: f64,
    pub a_bpm: f64,
    pub b_bpm: f64,
    /// Semitone shift applied ONLY to Track B's harmonic stems (`bass + other`), NEVER Track A's vocal!
    pub b_harmonic_shift_st: i32,
    pub use_b_harmonics: bool,
    pub a_src_beats: &'a [f64],
    pub b_src_beats: &'a [f64],
    pub grid: &'a GlideGrid,
}

pub fn render_vocal_over(inp: &VocalOverInput<'_>) -> Result<RenderedBridge, String> {
    let bar_a = 240.0 / inp.a_bpm.max(50.0);
    let bar_b = 240.0 / inp.b_bpm.max(50.0);
    let beat_b = 60.0 / inp.b_bpm.max(50.0);

    let leadin_bars = if bar_a >= 1.60 { 1 } else { 2 };
    let tail_bars = if bar_b >= 1.80 { 1 } else { 2 };
    let leadin_dur = (leadin_bars as f64) * bar_a;
    let tail_dur = ((tail_bars as f64) * bar_b).max(2.00);

    let a_t_enter = (inp.a_t0 - leadin_dur).max(0.0);
    let t0 = inp.a_t0 - a_t_enter;
    let blend_dur = inp.grid.blend_dur;
    let t_handoff = t0 + blend_dur;
    let total_dur = t_handoff + tail_dur;
    let n = (total_dur * SR_F64).round() as usize;
    let s_t0 = ((t0 * SR_F64).round() as usize).min(n);
    let s_hand = ((t_handoff * SR_F64).round() as usize).min(n);

    // 1. Native bit-identical masters for lead-in [0..t0] and tail [t_handoff..end]
    let a_nat = place_buf(inp.a_master, inp.a_master_start - a_t_enter, n);
    let b_nat = place_buf(inp.b_master, t_handoff - (inp.b_t_post - inp.b_master_start), n);

    // 2. Build Track A clean blend clips with 0.50s pre-pad before a_t0 so RubberBand R3's
    //    FFT window is 100% warmed up at t0 (eliminates the ~2.5 dB startup dip at t0!).
    //    When tempo glide is ~0% and beats are rock-steady, bypass RubberBand on A for exact 0.0 dB weld!
    let pre_pad = (inp.a_t0 - inp.a_master_start)
        .min(inp.a_t0 - inp.a_voc_start)
        .clamp(0.0, 0.50);
    let a_span_src = (inp.a_src_beats.last().copied().unwrap_or(inp.a_t0 + blend_dur) - inp.a_t0)
        .max(blend_dur * 0.85)
        + 1.0;
    let a_m_clip = slice_from(
        inp.a_master,
        inp.a_master_start,
        inp.a_t0 - pre_pad,
        pre_pad + a_span_src,
    );
    let a_v_clip = slice_from(
        inp.a_vocals,
        inp.a_voc_start,
        inp.a_t0 - pre_pad,
        pre_pad + a_span_src,
    );
    let mut a_i_clip = Vec::with_capacity(a_m_clip.len());
    for i in 0..a_m_clip.len() {
        let v = a_v_clip.get(i).copied().unwrap_or([0.0, 0.0]);
        a_i_clip.push([a_m_clip[i][0] - v[0], a_m_clip[i][1] - v[1]]);
    }

    let a_max_beat_drift = inp
        .a_src_beats
        .iter()
        .zip(inp.grid.beat_times.iter())
        .map(|(&sb, &tb)| ((sb - inp.a_t0) - tb).abs())
        .fold(0.0f64, f64::max);
    let a_bypass_rb = inp.grid.glide_pct_per_bar < 0.05 && a_max_beat_drift < 0.020;

    // NEVER pitch-shift Track A's vocal (shift = 0.0 ALWAYS)!
    let (a_voc_str, a_inst_str) = if a_bypass_rb {
        (a_v_clip, a_i_clip)
    } else {
        (
            rubberband::rb_map_to_glide_grid(
                &a_v_clip,
                inp.a_t0 - pre_pad,
                inp.a_src_beats,
                &inp.grid.beat_times,
                pre_pad,
                1.0,
                0.0,
                true,
                true,
            ),
            rubberband::rb_map_to_glide_grid(
                &a_i_clip,
                inp.a_t0 - pre_pad,
                inp.a_src_beats,
                &inp.grid.beat_times,
                pre_pad,
                1.0,
                0.0,
                false,
                true,
            ),
        )
    };

    // 3. Stretch Track B stems onto the EXACT same GlideGrid!
    let b_span_src = (inp.b_t_post - inp.b_t0).max(blend_dur * 0.85) + 1.0;
    let b_v_clip = slice_from(inp.b_vocals, inp.b_stems_start, inp.b_t0, b_span_src);
    let b_d_clip = slice_from(inp.b_drums, inp.b_stems_start, inp.b_t0, b_span_src);
    let b_b_clip = slice_from(inp.b_bass, inp.b_stems_start, inp.b_t0, b_span_src);
    let b_o_clip = slice_from(inp.b_other, inp.b_stems_start, inp.b_t0, b_span_src);

    let b_voc_str = rubberband::rb_map_to_glide_grid(
        &b_v_clip,
        inp.b_t0,
        inp.b_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        true,
        false,
    );
    let b_drm_str = rubberband::rb_map_to_glide_grid(
        &b_d_clip,
        inp.b_t0,
        inp.b_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        false,
        true,
    );
    let b_bas_0 = rubberband::rb_map_to_glide_grid(
        &b_b_clip,
        inp.b_t0,
        inp.b_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        false,
        true,
    );
    let b_oth_0 = rubberband::rb_map_to_glide_grid(
        &b_o_clip,
        inp.b_t0,
        inp.b_src_beats,
        &inp.grid.beat_times,
        0.0,
        1.0,
        0.0,
        false,
        true,
    );

    // Optional ±1..2st harmonic shift ONLY on B's bass + other (reset cleanly inside pre-drop bar!)
    let b_shift = if inp.use_b_harmonics {
        inp.b_harmonic_shift_st.clamp(-2, 2)
    } else {
        0
    };
    let (b_bas_sh, b_oth_sh) = if b_shift != 0 {
        (
            rubberband::rb_map_to_glide_grid(
                &b_b_clip,
                inp.b_t0,
                inp.b_src_beats,
                &inp.grid.beat_times,
                0.0,
                1.0,
                b_shift as f64,
                false,
                true,
            ),
            rubberband::rb_map_to_glide_grid(
                &b_o_clip,
                inp.b_t0,
                inp.b_src_beats,
                &inp.grid.beat_times,
                0.0,
                1.0,
                b_shift as f64,
                false,
                true,
            ),
        )
    } else {
        (b_bas_0.clone(), b_oth_0.clone())
    };

    // Place all stems on bridge timeline (A stems offset by -pre_pad so sample at a_t0 lands at exact t0!)
    let a_v_raw = place_buf(&a_voc_str, t0 - pre_pad, n);
    let a_v_pol = vocal_polish_eq(&a_v_raw);
    let a_inst = place_buf(&a_inst_str, t0 - pre_pad, n);
    let b_v = place_buf(&b_voc_str, t0, n);
    let b_d = place_buf(&b_drm_str, t0, n);
    let b_b0 = place_buf(&b_bas_0, t0, n);
    let b_o0 = place_buf(&b_oth_0, t0, n);
    let b_bs = place_buf(&b_bas_sh, t0, n);
    let b_os = place_buf(&b_oth_sh, t0, n);

    // 4. VERIFIED PHRASE-EXIT GAP (140ms <= -15.5 dB / 150ms <= -15.2 dB rel phrase RMS!)
    let t_min_exit = (t0 + 1.5 * bar_a).min(t_handoff - 0.70);
    let t_max_exit = (t_handoff - 0.14).max(t_min_exit + 0.10);
    let (t_exit, _exit_rel_db) = find_verified_vocal_exit(&a_v_raw, t0, t_min_exit, t_max_exit)?;

    // Ensure Track A actually has vocal presence during [t0 .. t_exit] (otherwise Bass-Swap is better!)
    let s_exit = ((t_exit * SR_F64).round() as usize).min(n);
    let a_voc_phrase_rms = rms_stereo(&a_v_raw[s_t0..s_exit.max(s_t0 + 1)]);
    let a_voc_phrase_db = 20.0 * (a_voc_phrase_rms + 1e-12).log10();
    if a_voc_phrase_db < -32.0 {
        return Err(format!(
            "Track A vocal too quiet in blend window ({:.1} dBFS)",
            a_voc_phrase_db
        ));
    }

    // Key milestones on GlideGrid
    let bar2_idx = 8.min(inp.grid.total_beats / 2);
    let bar3_idx = (bar2_idx + 4).min(inp.grid.total_beats.saturating_sub(4));
    let t_bar2 = t0 + inp.grid.beat_times[bar2_idx];
    let t_bar3 = t0 + inp.grid.beat_times[bar3_idx];
    let t_pre_drop = (t_handoff - bar_b).max(t_bar3);

    // 5. Match B instrumental loudness & sub-150Hz to A instrumental for silky smooth bar-to-bar transition!
    //    Check whether Track B actually has sub-150Hz bass in [t_bar2 .. t_pre_drop]:
    //    If Track B's pre-drop is a no-bass breakdown/build (< 45% of Track A's sub), DO NOT kill
    //    Track A's low-end at t_bar2 — keep A's warm low-end rolling until t_pre_drop (real DJ technique)!
    let s_bar2 = ((t_bar2 * SR_F64).round() as usize).clamp(s_t0 + 256, s_hand);
    let s_pre_drop = ((t_pre_drop * SR_F64).round() as usize).clamp(s_bar2 + 256, s_hand);

    let mut b_inst_ref = Vec::with_capacity(s_hand.saturating_sub(s_t0));
    for i in s_t0..s_hand {
        b_inst_ref.push([
            b_d[i][0] + b_b0[i][0] + b_o0[i][0],
            b_d[i][1] + b_b0[i][1] + b_o0[i][1],
        ]);
    }
    let mut b_mid_low_ref = Vec::with_capacity(s_pre_drop.saturating_sub(s_bar2));
    for i in s_bar2..s_pre_drop {
        b_mid_low_ref.push([b_d[i][0] + b_b0[i][0], b_d[i][1] + b_b0[i][1]]);
    }

    let lu_a = measure_lufs(&a_nat[..s_t0.max(1)]);
    let lu_b = measure_lufs(&b_inst_ref);
    let b_trim = if lu_a > -45.0 && lu_b > -45.0 {
        10.0_f64.powf((lu_a - lu_b) / 20.0).clamp(0.75, 1.45) as f32
    } else {
        1.0
    };
    let sub_a_pre = sub150_rms(&a_inst[s_t0..s_bar2]);
    let sub_b_mid = sub150_rms(&b_mid_low_ref);
    let b_has_mid_sub = sub_b_mid >= sub_a_pre * 0.45 && sub_b_mid > 0.012;
    let b_sub_trim = if b_has_mid_sub {
        ((sub_a_pre / sub_b_mid.max(1e-5)) as f32).clamp(0.68, 2.10)
    } else {
        1.0
    };

    // Gentle vocal polish lift (starts at 1.00 at t0 so ZERO entry step!)
    let v_lu = measure_lufs(&a_v_pol[s_t0..s_exit.max(s_t0 + 1)]);
    let voc_lift = if v_lu > -45.0 && lu_b > -45.0 {
        10.0_f64.powf((lu_b - 2.0 - v_lu) / 20.0).clamp(0.95, 1.38) as f32
    } else {
        1.08
    };

    // Split a_inst into lows/highs so bass-swap is razor-clean!
    let (a_i_lo, a_i_hi) = split_low_high(&a_inst, 260.0);

    // Envelopes:
    //   At t0: a_voc = 1.0 (unpolished->polished smooth blend), a_inst = 1.0, B = 0.0 -> EXACT master_A!
    //   [t0..t_bar2]: B drums smoothly enter (0 -> 0.88 * b_trim); a_inst highs gently duck (1.0 -> 0.55)
    //   At t_bar2: Clean Bass-Swap! a_inst lows out, B bass in (matched to a_inst sub150!), B carved other in!
    //   [t_bar2..t_bar3]: a_inst highs smoothly exit (0.55 -> 0.0)!
    //   At t_exit: A vocal cleanly exits on verified silence gap (<= -26.5 dB)!
    //   [t_pre_drop..t_handoff]: Pre-drop subtle HPF sweep, B shift resets to 0st, smooth weld into native master_B!
    // Smooth 70ms raised-cosine vocal exit fade + lush dark stereo echo throw into Beat 1 of Track B!
    let t_fade0 = (t_exit - 0.050).max(t0 + 0.10);
    let t_fade1 = (t_exit + 0.020).min(t_handoff - 0.02);
    let g_a_v = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 1.0),
            (t_bar2, voc_lift),
            (t_fade0, voc_lift),
            (t_fade1, voc_lift),
            (total_dur, 0.0),
        ],
    );
    let g_pol_mix = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 0.0),
            ((t0 + 1.0).min(t_bar2), 1.0),
            (total_dur, 1.0),
        ],
    );

    let s_fade0 = ((t_fade0 * SR_F64).round() as usize).min(s_hand);
    let s_fade1 = ((t_fade1 * SR_F64).round() as usize).clamp(s_fade0 + 1, s_hand);
    let mut a_voc_dry = vec![[0.0f32; 2]; n];
    for i in s_t0..s_hand {
        let pm = g_pol_mix[i];
        let vl = a_v_raw[i][0] * (1.0 - pm) + a_v_pol[i][0] * pm;
        let vr = a_v_raw[i][1] * (1.0 - pm) + a_v_pol[i][1] * pm;
        let cos_exit = if i < s_fade0 {
            1.0f32
        } else if i < s_fade1 {
            let frac = (i - s_fade0) as f64 / (s_fade1 - s_fade0) as f64;
            (0.5 * (1.0 + (PI * frac).cos())) as f32
        } else {
            0.0f32
        };
        let g = g_a_v[i] * cos_exit;
        a_voc_dry[i] = [vl * g, vr * g];
    }

    let g_ai_lo = if b_has_mid_sub {
        env(
            n,
            &[
                (0.0, 0.0),
                (t0, 1.0),
                ((t_bar2 - 0.5 * beat_b).max(t0 + 0.1), 1.0),
                ((t_bar2 + 0.5 * beat_b).min(t_handoff - 0.1), 0.0),
                (total_dur, 0.0),
            ],
        )
    } else {
        // Track B's pre-drop has no sub bass: ride Track A's warm low-end cleanly until pre-drop bar!
        env(
            n,
            &[
                (0.0, 0.0),
                (t0, 1.0),
                (t_pre_drop, 0.96),
                ((t_handoff - 0.15).max(t_pre_drop + 0.15), 0.0),
                (total_dur, 0.0),
            ],
        )
    };
    let g_ai_hi = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 1.0),
            (t_bar2, 0.50),
            (t_bar3.max(t_bar2 + 0.5), 0.0),
            (total_dur, 0.0),
        ],
    );
    let g_b_dr = env(
        n,
        &[
            (0.0, 0.0),
            (t0, 0.0),
            (t_bar2, 0.88 * b_trim),
            (t_pre_drop, 0.94 * b_trim),
            ((t_handoff - 0.03).max(t_pre_drop), 0.96),
            (t_handoff, 0.0),
            (total_dur, 0.0),
        ],
    );
    let g_b_ba = if b_has_mid_sub {
        env(
            n,
            &[
                (0.0, 0.0),
                ((t_bar2 - 0.5 * beat_b).max(t0 + 0.1), 0.0),
                ((t_bar2 + 0.5 * beat_b).min(t_handoff - 0.2), 0.94 * b_sub_trim),
                ((t_handoff - 1.5 * beat_b).max(t_bar2 + 0.3), 0.94 * b_sub_trim),
                ((t_handoff - 0.03).max(t_bar2 + 0.35), 1.0),
                (t_handoff, 0.0),
                (total_dur, 0.0),
            ],
        )
    } else {
        env(
            n,
            &[
                (0.0, 0.0),
                (t_pre_drop, 0.0),
                ((t_handoff - 0.03).max(t_pre_drop + 0.1), 1.0),
                (t_handoff, 0.0),
                (total_dur, 0.0),
            ],
        )
    };
    let o_target = if inp.use_b_harmonics { 0.86 * b_trim } else { 0.0 };
    let g_b_ot = env(
        n,
        &[
            (0.0, 0.0),
            (t_bar2, 0.0),
            (t_bar3.max(t_bar2 + 0.4), o_target),
            (t_pre_drop, o_target.max(0.55)),
            ((t_handoff - 0.03).max(t_pre_drop), 1.0),
            (t_handoff, 0.0),
            (total_dur, 0.0),
        ],
    );
    // Smooth shift reset on B harmonics during pre-drop bar (shifted -> 0st unshifted before native drop!)
    let g_b_unshifted = env(
        n,
        &[
            (0.0, 0.0),
            (t_pre_drop, 0.0),
            ((t_handoff - 0.15).max(t_pre_drop + 0.1), 1.0),
            (total_dur, 1.0),
        ],
    );

    let mut b_b_eff = vec![[0.0f32; 2]; n];
    let mut b_o_eff = vec![[0.0f32; 2]; n];
    for i in s_t0..s_hand {
        let u = g_b_unshifted[i];
        b_b_eff[i] = [
            b_bs[i][0] * (1.0 - u) + b_b0[i][0] * u,
            b_bs[i][1] * (1.0 - u) + b_b0[i][1] * u,
        ];
        b_o_eff[i] = [
            b_os[i][0] * (1.0 - u) + b_o0[i][0] * u,
            b_os[i][1] * (1.0 - u) + b_o0[i][1] * u,
        ];
    }

    let b_o_carved = dynamic_presence_carve(&b_o_eff, &a_voc_dry, -4.5);
    let b_d_sw = hpf_sweep_segment(&b_d, t_pre_drop, t_handoff, 90.0, 520.0);
    let b_o_sw = hpf_sweep_segment(&b_o_carved, t_pre_drop, t_handoff, 140.0, 750.0);

    // Lush dark stereo echo throw on A's final vocal syllable into Beat 1 of Track B,
    // fading cleanly to exact 0 over the last 35ms before t_handoff!
    let ew = env(
        n,
        &[
            (0.0, 0.0),
            ((t_exit - 0.85).max(t0), 0.0),
            ((t_exit - 0.25).max(t0), 0.45),
            ((t_exit - 0.03).max(t0), 0.0),
            (total_dur, 0.0),
        ],
    );
    let mut a_echo = dark_pingpong_echo(&a_voc_dry, 0.5 * beat_b, 0.54, &ew, 420.0, 2800.0, 2200.0);
    let echo_out_fade = ((0.035 * SR_F64).round() as usize).max(1);
    for i in s_hand.saturating_sub(echo_out_fade)..s_hand {
        let rem = (s_hand - i) as f32 / (echo_out_fade as f32);
        a_echo[i][0] *= rem;
        a_echo[i][1] *= rem;
    }

    // Assemble final mix
    let mut mix = vec![[0.0f32; 2]; n];
    mix[..s_t0].copy_from_slice(&a_nat[..s_t0]);

    let xf = ((0.020 * SR_F64).round() as usize).max(1);
    for i in s_t0..s_hand {
        let mut l = a_voc_dry[i][0]
            + a_echo[i][0]
            + a_i_lo[i][0] * g_ai_lo[i]
            + a_i_hi[i][0] * g_ai_hi[i]
            + b_d_sw[i][0] * g_b_dr[i]
            + b_b_eff[i][0] * g_b_ba[i]
            + b_o_sw[i][0] * g_b_ot[i];
        let mut r = a_voc_dry[i][1]
            + a_echo[i][1]
            + a_i_lo[i][1] * g_ai_lo[i]
            + a_i_hi[i][1] * g_ai_hi[i]
            + b_d_sw[i][1] * g_b_dr[i]
            + b_b_eff[i][1] * g_b_ba[i]
            + b_o_sw[i][1] * g_b_ot[i];

        let rel_in = i - s_t0;
        if rel_in < xf {
            let w = rel_in as f32 / xf as f32;
            l = a_nat[i][0] * (1.0 - w) + l * w;
            r = a_nat[i][1] * (1.0 - w) + r * w;
        }
        let rem_out = s_hand - i;
        if rem_out < xf {
            let w = rem_out as f32 / xf as f32;
            l = b_nat[i][0] * (1.0 - w) + l * w;
            r = b_nat[i][1] * (1.0 - w) + r * w;
        }
        mix[i] = [l, r];
    }

    if s_hand > s_t0 + 64 {
        lookahead_limit_in_place(&mut mix[s_t0..s_hand], 0.86);
    }

    mix[s_hand..n].copy_from_slice(&b_nat[s_hand..n]);

    Ok(RenderedBridge {
        samples: mix,
        transition_type: "vocal_over".to_string(),
        a_t_enter,
        a_t0: inp.a_t0,
        bridge_handoff_sec: t_handoff,
        b_t_post: inp.b_t_post,
        bridge_dur: total_dur,
        leadin_bars,
        tail_bars,
        tempo_glide_pct_per_bar: inp.grid.glide_pct_per_bar,
        b_harmonic_shift_st: b_shift,
        drop_window: Some((t_pre_drop - 0.05, t_handoff + 0.05)),
        t_exit: Some(t_exit),
        t_b_voc_in: Some(t_handoff),
        placed_a_vocals: Some(a_v_raw),
        placed_b_vocals: Some(b_v),
    })
}
