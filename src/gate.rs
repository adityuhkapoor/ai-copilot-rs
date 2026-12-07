use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::audio::{self, SR_F64};
use crate::dsp::Biquad;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GatePlan {
    pub a_path: String,
    pub b_path: String,
    pub a_t_enter: f64,
    #[serde(default)]
    pub a_t0: Option<f64>,
    pub bridge_handoff_sec: f64,
    pub b_t_post: f64,
    pub a_dur: f64,
    pub b_dur: f64,
    #[serde(default)]
    pub bridge_dur: Option<f64>,
    #[serde(default)]
    pub style: String,
    #[serde(default)]
    pub transition_type: Option<String>,
    #[serde(default)]
    pub shift_st: i32,
    #[serde(default)]
    pub a_vocal_shift_st: Option<i32>,
    #[serde(default)]
    pub entry_stretch_ratio: Option<f64>,
    #[serde(default)]
    pub tempo_glide_pct_per_bar: Option<f64>,
    #[serde(default)]
    pub a_bpm: Option<f64>,
    #[serde(default)]
    pub b_bpm: Option<f64>,
    #[serde(default)]
    pub planned_a_t0: Option<f64>,
    #[serde(default)]
    pub planned_b_t_post: Option<f64>,
    #[serde(default)]
    pub a_downbeats: Option<Vec<f64>>,
    #[serde(default)]
    pub b_downbeats: Option<Vec<f64>>,
    #[serde(default)]
    pub drop_window: Option<(f64, f64)>,
    #[serde(default)]
    pub t_exit: Option<f64>,
    #[serde(default)]
    pub t_b_voc_in: Option<f64>,
    #[serde(default)]
    pub a_vocals_path: Option<String>,
    #[serde(default)]
    pub a_voc_origin_sec: Option<f64>,
    #[serde(default)]
    pub b_vocals_path: Option<String>,
    #[serde(default)]
    pub b_voc_origin_sec: Option<f64>,
}

impl GatePlan {
    pub fn effective_transition_type(&self) -> String {
        if let Some(ref tt) = self.transition_type {
            if !tt.is_empty() {
                return tt.clone();
            }
        }
        let s = self.style.to_ascii_lowercase();
        if s.contains("echo") {
            "echo_out".to_string()
        } else if s.contains("wash") || s.contains("filter") {
            "filter_wash".to_string()
        } else if s.contains("bass") {
            "bass_swap_blend".to_string()
        } else {
            "vocal_over".to_string()
        }
    }

    pub fn effective_a_t0(&self) -> f64 {
        self.a_t0.unwrap_or(self.a_t_enter + 0.50)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateCheckResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
    pub metrics: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateVerdict {
    pub passed: bool,
    pub wav_path: String,
    pub wav_sha256: String,
    pub transition_type: String,
    pub decoder_offset_frames: i32,
    pub checks: Vec<GateCheckResult>,
    pub failures: Vec<String>,
}

fn rms_stereo(slice: &[[f32; 2]]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &[l, r] in slice {
        sum += (l as f64) * (l as f64) + (r as f64) * (r as f64);
    }
    (sum / (2.0 * slice.len() as f64)).sqrt()
}

fn rms_db(slice: &[[f32; 2]]) -> f64 {
    let r = rms_stereo(slice);
    20.0 * (r + 1e-12).log10()
}

/// K-weighted short-term loudness (LUFS-like, works reliably on windows >= 0.30s without gating dropouts).
fn k_weighted_lufs(slice: &[[f32; 2]]) -> f64 {
    if slice.len() < 1024 {
        return -70.0;
    }
    let pi = std::f64::consts::PI;
    let db = 3.999843853973347_f64;
    let f0 = 1681.974450955533_f64;
    let q = 0.7071752369554196_f64;
    let k = (pi * f0 / SR_F64).tan();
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
    let k2 = (pi * f_rlb / SR_F64).tan();
    let a0_2 = 1.0 + k2 / q_rlb + k2 * k2;
    let mut rlb = Biquad::from_coeffs(
        1.0,
        -2.0,
        1.0,
        a0_2,
        2.0 * (k2 * k2 - 1.0),
        1.0 - k2 / q_rlb + k2 * k2,
    );

    let mut sum = 0.0f64;
    for &frame in slice {
        let f1 = pre.process_frame(frame);
        let f2 = rlb.process_frame(f1);
        sum += (f2[0] as f64) * (f2[0] as f64) + (f2[1] as f64) * (f2[1] as f64);
    }
    let mean_sq = sum / (slice.len() as f64);
    -0.691 + 10.0 * (mean_sq + 1e-18).log10()
}

/// 4th-order Butterworth low-pass at 150 Hz.
fn sub150_filter(src: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut lp1 = Biquad::lpf2(150.0, 0.5411961);
    let mut lp2 = Biquad::lpf2(150.0, 1.3065630);
    let mut out = Vec::with_capacity(src.len());
    for &f in src {
        let x = lp1.process_frame(f);
        out.push(lp2.process_frame(x));
    }
    out
}

/// 4x oversampled Catmull-Rom true-peak estimator (linear).
fn true_peak_linear(src: &[[f32; 2]]) -> f64 {
    if src.is_empty() {
        return 0.0;
    }
    let mut mx = 0.0f64;
    for &[l, r] in src {
        let p = (l.abs() as f64).max(r.abs() as f64);
        if p > mx {
            mx = p;
        }
    }
    if src.len() < 4 {
        return mx;
    }
    let fracs = [0.25f64, 0.50, 0.75];
    for i in 1..(src.len() - 2) {
        for c in 0..2 {
            let y0 = src[i - 1][c] as f64;
            let y1 = src[i][c] as f64;
            let y2 = src[i + 1][c] as f64;
            let y3 = src[i + 2][c] as f64;
            // Quick bound skip if local neighborhood can't beat current max
            if y1.abs().max(y2.abs()) < mx * 0.72 {
                continue;
            }
            let a0 = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
            let a1 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
            let a2 = -0.5 * y0 + 0.5 * y2;
            let a3 = y1;
            for &t in &fracs {
                let v = (((a0 * t + a1) * t + a2) * t + a3).abs();
                if v > mx {
                    mx = v;
                }
            }
        }
    }
    mx
}

/// Compute minimum null residual (dB) between `wav_seg` and `ref_buf` around expected offset `ref_base`,
/// searching lags in `[-200..=200]` samples.
fn measure_null_residual(
    wav_seg: &[[f32; 2]],
    ref_buf: &[[f32; 2]],
    ref_base: isize,
) -> (f64, i32) {
    let n = wav_seg.len();
    if n < 256 || ref_buf.len() < 256 {
        return (0.0, 0);
    }
    // Use up to 1.5s interior for lag search (fast & accurate)
    let search_n = n.min((1.5 * SR_F64) as usize);

    let eval_lag = |lag: isize, len: usize| -> (f64, f64) {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..len {
            let ri = ref_base + i as isize + lag;
            if ri < 0 || (ri as usize) >= ref_buf.len() {
                continue;
            }
            let r = ref_buf[ri as usize];
            let rl = (r[0].clamp(-0.9999, 0.9999)) as f64;
            let rr = (r[1].clamp(-0.9999, 0.9999)) as f64;
            let wl = wav_seg[i][0] as f64;
            let wr = wav_seg[i][1] as f64;
            let dl = wl - rl;
            let dr = wr - rr;
            err_sq += dl * dl + dr * dr;
            ref_sq += rl * rl + rr * rr;
            cnt += 1;
        }
        if cnt < 128 {
            return (1e9, 1e-12);
        }
        (err_sq / cnt as f64, ref_sq / cnt as f64)
    };

    // Pass 1: coarse search every 4 samples over [-200..=200] (plus exact 0)
    let mut best_lag = 0isize;
    let mut best_err = f64::INFINITY;
    let mut lag = -200isize;
    while lag <= 200 {
        let (e, _) = eval_lag(lag, search_n.min(22050));
        if e < best_err {
            best_err = e;
            best_lag = lag;
        }
        lag += 4;
    }
    // Always test 0
    let (e0, _) = eval_lag(0, search_n.min(22050));
    if e0 < best_err {
        best_lag = 0;
    }

    // Pass 2: exact 1-sample fine search around best_lag ± 6 (and also ± 6 around 0)
    let mut final_lag = best_lag;
    let mut final_err = f64::INFINITY;
    for center in [best_lag, 0isize] {
        for d in -6..=6 {
            let l = (center + d).clamp(-200, 200);
            let (e, _) = eval_lag(l, search_n);
            if e < final_err {
                final_err = e;
                final_lag = l;
            }
        }
    }

    // Evaluate over the full segment at final_lag
    let (full_err, full_ref) = eval_lag(final_lag, n);
    let ratio = (full_err / full_ref.max(1e-10)).sqrt();
    let db = 20.0 * (ratio + 1e-12).log10();
    (db, final_lag as i32)
}

fn nearest_dist(t: f64, grid: &[f64]) -> f64 {
    grid.iter()
        .map(|&g| (g - t).abs())
        .fold(f64::INFINITY, f64::min)
}

fn load_stem_any(path: &Path) -> Result<Vec<[f32; 2]>, String> {
    if path.extension().and_then(|e| e.to_str()) == Some("f32") {
        audio::read_f32(path)
    } else {
        audio::read_wav_stereo_44k(path)
    }
}

fn in_window(t: f64, win: Option<(f64, f64)>) -> bool {
    if let Some((w0, w1)) = win {
        t >= w0 && t <= w1
    } else {
        false
    }
}

pub fn verify_bridge_wav(wav_path: &Path, plan: &GatePlan) -> Result<GateVerdict, String> {
    let wav = audio::read_wav_stereo_44k(wav_path)?;
    let wav_sha256 = audio::sha256_file(wav_path)?;
    let n = wav.len();
    let wav_dur = n as f64 / SR_F64;

    let ttype = plan.effective_transition_type();
    let a_t0 = plan.effective_a_t0();
    let t0_wav = a_t0 - plan.a_t_enter;
    let t_handoff = plan.bridge_handoff_sec;
    let tail_dur = wav_dur - t_handoff;

    let drop_window = plan.drop_window.or_else(|| {
        if ttype == "echo_out" {
            // In echo_out, [t0_wav .. t_handoff] is the declared 1-2 beat echo decay & drop slam window!
            Some((t0_wav - 0.05, t_handoff + 0.05))
        } else {
            None
        }
    });

    let mut checks: Vec<GateCheckResult> = Vec::with_capacity(9);

    // ------------------------------------------------------------------------
    // 1. anchor_integrity
    // ------------------------------------------------------------------------
    {
        let mut errs = Vec::new();
        let a_plan_err_ms = plan.planned_a_t0.map(|p| (a_t0 - p).abs() * 1000.0);
        let b_plan_err_ms = plan
            .planned_b_t_post
            .map(|p| (plan.b_t_post - p).abs() * 1000.0);
        let a_db_err_ms = plan
            .a_downbeats
            .as_ref()
            .filter(|g| !g.is_empty())
            .map(|g| nearest_dist(a_t0, g) * 1000.0);
        let b_db_err_ms = plan
            .b_downbeats
            .as_ref()
            .filter(|g| !g.is_empty())
            .map(|g| nearest_dist(plan.b_t_post, g) * 1000.0);

        if plan.a_t_enter < -0.001 || a_t0 <= plan.a_t_enter {
            errs.push(format!("invalid a_t_enter={:.3} / a_t0={:.3}", plan.a_t_enter, a_t0));
        }
        if t_handoff <= t0_wav + 0.05 || t_handoff >= wav_dur {
            errs.push(format!("invalid handoff={:.3} vs t0={:.3}, dur={:.3}", t_handoff, t0_wav, wav_dur));
        }
        if plan.b_t_post < 0.0 || (plan.b_dur > 1.0 && plan.b_t_post >= plan.b_dur) {
            errs.push(format!("invalid b_t_post={:.3} vs b_dur={:.3}", plan.b_t_post, plan.b_dur));
        }
        if let Some(ms) = a_plan_err_ms {
            if ms > 10.0 {
                errs.push(format!("a_t0 drift {:.1}ms > 10ms", ms));
            }
        }
        if let Some(ms) = b_plan_err_ms {
            if ms > 10.0 {
                errs.push(format!("b_t_post drift {:.1}ms > 10ms", ms));
            }
        }
        if let Some(ms) = a_db_err_ms {
            if ms > 25.0 {
                errs.push(format!("a_t0 off downbeat by {:.1}ms > 25ms", ms));
            }
        }
        if let Some(ms) = b_db_err_ms {
            if ms > 25.0 {
                errs.push(format!("b_t_post off downbeat by {:.1}ms > 25ms", ms));
            }
        }
        let passed = errs.is_empty();
        checks.push(GateCheckResult {
            name: "anchor_integrity".to_string(),
            passed,
            detail: if passed {
                "anchors match plan and verified downbeats".to_string()
            } else {
                errs.join("; ")
            },
            metrics: serde_json::json!({
                "a_t0": a_t0,
                "b_t_post": plan.b_t_post,
                "a_plan_err_ms": a_plan_err_ms,
                "b_plan_err_ms": b_plan_err_ms,
                "a_downbeat_err_ms": a_db_err_ms,
                "b_downbeat_err_ms": b_db_err_ms,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 2. no_a_vocal_shift
    // ------------------------------------------------------------------------
    {
        let a_voc_shift = plan.a_vocal_shift_st.unwrap_or(plan.shift_st);
        let entry_ratio = plan.entry_stretch_ratio.unwrap_or(1.0);
        let mut errs = Vec::new();
        if a_voc_shift != 0 {
            errs.push(format!("Track A vocal pitch-shifted by {} st (forbidden)", a_voc_shift));
        }
        if (entry_ratio - 1.0).abs() > 0.002 {
            errs.push(format!(
                "entry stretch ratio {:.5} != 1.0 ± 0.002",
                entry_ratio
            ));
        }
        let passed = errs.is_empty();
        checks.push(GateCheckResult {
            name: "no_a_vocal_shift".to_string(),
            passed,
            detail: if passed {
                "a_vocal_shift_st=0 and entry_stretch_ratio=1.0".to_string()
            } else {
                errs.join("; ")
            },
            metrics: serde_json::json!({
                "a_vocal_shift_st": a_voc_shift,
                "entry_stretch_ratio": entry_ratio,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 3. leadin_tail_null (independent re-decode of source masters!)
    // ------------------------------------------------------------------------
    let mut decoder_offset_frames: i32 = 0;
    let mut master_a_ref_win: Option<audio::AudioWindow> = None;
    {
        let mut errs = Vec::new();
        if t0_wav < 1.50 {
            errs.push(format!("lead-in {:.3}s < 1.50s (need >= 1 full bar)", t0_wav));
        }
        if tail_dur < 1.50 {
            errs.push(format!("tail {:.3}s < 1.50s (need >= 1 full bar)", tail_dur));
        }

        let mut leadin_res_db = 0.0f64;
        let mut leadin_lag = 0i32;
        let mut tail_res_db = 0.0f64;
        let mut tail_lag = 0i32;

        // Decode master A independently
        let a_win_s = (plan.a_t_enter - 0.15).max(0.0);
        let a_win_e = (a_t0 + 0.50).min(plan.a_dur.max(a_t0 + 0.50));
        match audio::decode_window(Path::new(&plan.a_path), a_win_s, a_win_e) {
            Ok(win_a) => {
                let margin = (0.04 * SR_F64) as usize;
                let s0 = margin.min(n);
                let s1 = (((t0_wav - 0.04).max(0.10)) * SR_F64).round() as usize;
                let s1 = s1.min(n);
                if s1 > s0 + 256 {
                    let ref_base = ((plan.a_t_enter + (s0 as f64 / SR_F64) - win_a.start_sec)
                        * SR_F64)
                        .round() as isize;
                    let (db, lag) = measure_null_residual(&wav[s0..s1], &win_a.samples, ref_base);
                    leadin_res_db = db;
                    leadin_lag = lag;
                    decoder_offset_frames = lag;
                    if db > -52.0 {
                        errs.push(format!("lead-in null residual {:.1} dB > -52.0 dB (lag={})", db, lag));
                    }
                } else {
                    errs.push("lead-in slice too short for null test".to_string());
                }
                master_a_ref_win = Some(win_a);
            }
            Err(e) => errs.push(format!("failed re-decoding master A: {e}")),
        }

        // Decode master B independently
        let b_win_s = (plan.b_t_post - 0.15).max(0.0);
        let b_win_e = (plan.b_t_post + tail_dur + 0.25).min(plan.b_dur.max(plan.b_t_post + tail_dur + 0.25));
        match audio::decode_window(Path::new(&plan.b_path), b_win_s, b_win_e) {
            Ok(win_b) => {
                let s0 = (((t_handoff + 0.04) * SR_F64).round() as usize).min(n);
                let s1 = (((wav_dur - 0.04).max(t_handoff + 0.10)) * SR_F64).round() as usize;
                let s1 = s1.min(n);
                if s1 > s0 + 256 {
                    let t_in_b = plan.b_t_post + ((s0 as f64 / SR_F64) - t_handoff);
                    let ref_base = ((t_in_b - win_b.start_sec) * SR_F64).round() as isize;
                    let (db, lag) = measure_null_residual(&wav[s0..s1], &win_b.samples, ref_base);
                    tail_res_db = db;
                    tail_lag = lag;
                    if db > -52.0 {
                        errs.push(format!("tail null residual {:.1} dB > -52.0 dB (lag={})", db, lag));
                    }
                } else {
                    errs.push("tail slice too short for null test".to_string());
                }
            }
            Err(e) => errs.push(format!("failed re-decoding master B: {e}")),
        }

        let passed = errs.is_empty();
        checks.push(GateCheckResult {
            name: "leadin_tail_null".to_string(),
            passed,
            detail: if passed {
                format!(
                    "leadin={:.2}s ({:.1}dB, lag={}), tail={:.2}s ({:.1}dB, lag={})",
                    t0_wav, leadin_res_db, leadin_lag, tail_dur, tail_res_db, tail_lag
                )
            } else {
                errs.join("; ")
            },
            metrics: serde_json::json!({
                "leadin_sec": t0_wav,
                "tail_sec": tail_dur,
                "leadin_residual_db": (leadin_res_db * 10.0).round() / 10.0,
                "leadin_lag_samples": leadin_lag,
                "tail_residual_db": (tail_res_db * 10.0).round() / 10.0,
                "tail_lag_samples": tail_lag,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 4. no_entry_step (bar-to-bar LUFS <= 3.5 LU & sub-150Hz <= 6.5 dB outside drop_window)
    // ------------------------------------------------------------------------
    {
        let sub = sub150_filter(&wav);
        let eff_bpm = plan.a_bpm.or(plan.b_bpm).unwrap_or(120.0).clamp(65.0, 175.0);
        let bar_sec = (240.0 / eff_bpm).clamp(1.4, 2.6);

        // Build ordered analysis windows:
        //   w[0] = lead-in bar [max(0, t0 - bar_sec) .. t0]
        //   w[1..] = consecutive bar windows [t0 .. t0+bar], [t0+bar .. t0+2*bar], ... up to t_handoff
        let mut windows: Vec<(f64, f64)> = Vec::new();
        let lead_start = (t0_wav - bar_sec).max(0.0);
        if t0_wav - lead_start >= 0.35 {
            windows.push((lead_start, t0_wav));
        }
        let mut cur = t0_wav;
        while cur + 0.60 <= t_handoff {
            let nxt = (cur + bar_sec).min(t_handoff);
            if nxt - cur >= 0.60 {
                windows.push((cur, nxt));
            }
            cur += bar_sec;
        }

        let mut max_lu_step = 0.0f64;
        let mut max_sub_step = 0.0f64;
        let mut worst_boundary = 0.0f64;
        let mut errs = Vec::new();

        for w_pair in windows.windows(2) {
            let (a0, a1) = w_pair[0];
            let (b0, b1) = w_pair[1];
            let boundary = a1;
            if in_window(boundary, drop_window) || in_window(b1 - 0.05, drop_window) {
                continue;
            }
            let i_a0 = (a0 * SR_F64).round() as usize;
            let i_a1 = ((a1 * SR_F64).round() as usize).min(n);
            let i_b0 = (b0 * SR_F64).round() as usize;
            let i_b1 = ((b1 * SR_F64).round() as usize).min(n);
            if i_a1 <= i_a0 + 1024 || i_b1 <= i_b0 + 1024 {
                continue;
            }
            let lu_a = k_weighted_lufs(&wav[i_a0..i_a1]);
            let lu_b = k_weighted_lufs(&wav[i_b0..i_b1]);
            let d_lu = (lu_b - lu_a).abs();

            let sub_a = rms_db(&sub[i_a0..i_a1]).max(-55.0);
            let sub_b = rms_db(&sub[i_b0..i_b1]).max(-55.0);
            let d_sub = (sub_b - sub_a).abs();

            if d_lu > max_lu_step {
                max_lu_step = d_lu;
                worst_boundary = boundary;
            }
            if d_sub > max_sub_step {
                max_sub_step = d_sub;
                if d_sub > 6.5 {
                    worst_boundary = boundary;
                }
            }
            if d_lu > 3.5 {
                errs.push(format!(
                    "loudness step {:.1} LU > 3.5 LU at t={:.2}s ({:.1} -> {:.1} LUFS)",
                    d_lu, boundary, lu_a, lu_b
                ));
            }
            if d_sub > 6.5 {
                errs.push(format!(
                    "sub-150Hz step {:.1} dB > 6.5 dB at t={:.2}s ({:.1} -> {:.1} dB)",
                    d_sub, boundary, sub_a, sub_b
                ));
            }
        }

        let passed = errs.is_empty();
        checks.push(GateCheckResult {
            name: "no_entry_step".to_string(),
            passed,
            detail: if passed {
                format!(
                    "max bar-to-bar step: {:.2} LU, sub150 {:.2} dB",
                    max_lu_step, max_sub_step
                )
            } else {
                errs.join("; ")
            },
            metrics: serde_json::json!({
                "max_lufs_step_lu": (max_lu_step * 100.0).round() / 100.0,
                "max_sub150_step_db": (max_sub_step * 100.0).round() / 100.0,
                "worst_boundary_sec": (worst_boundary * 100.0).round() / 100.0,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 5. smooth_tempo_glide (<= 1.2% per bar)
    // ------------------------------------------------------------------------
    {
        let glide_pct = if ttype == "echo_out" {
            0.0
        } else if let Some(g) = plan.tempo_glide_pct_per_bar {
            g.abs()
        } else if let (Some(ab), Some(bb)) = (plan.a_bpm, plan.b_bpm) {
            // Legacy plan with no declared glide: check folded BPM gap as instant step!
            let mut best_gap = 99.0f64;
            for m in [1.0, 0.5, 2.0] {
                let g = ((bb / ab.max(40.0)) * m - 1.0).abs();
                if g < best_gap {
                    best_gap = g;
                }
            }
            best_gap * 100.0
        } else {
            0.0
        };
        let passed = glide_pct <= 1.2 + 1e-6;
        checks.push(GateCheckResult {
            name: "smooth_tempo_glide".to_string(),
            passed,
            detail: if passed {
                format!("tempo glide {:.2}%/bar <= 1.2%/bar", glide_pct)
            } else {
                format!("tempo glide {:.2}%/bar > 1.2%/bar", glide_pct)
            },
            metrics: serde_json::json!({
                "tempo_glide_pct_per_bar": (glide_pct * 100.0).round() / 100.0,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 6. clean_vocal_exit (vocal_over: 150ms before t_exit <= -15.0 dB rel phrase RMS)
    // ------------------------------------------------------------------------
    let a_voc_loaded = plan
        .a_vocals_path
        .as_ref()
        .and_then(|p| load_stem_any(Path::new(p)).ok());
    let b_voc_loaded = plan
        .b_vocals_path
        .as_ref()
        .and_then(|p| load_stem_any(Path::new(p)).ok());

    {
        if ttype != "vocal_over" {
            checks.push(GateCheckResult {
                name: "clean_vocal_exit".to_string(),
                passed: true,
                detail: format!("not applicable for {ttype}"),
                metrics: serde_json::json!({ "skipped": true }),
            });
        } else if let (Some(ref av), Some(t_exit)) = (&a_voc_loaded, plan.t_exit) {
            let origin = plan.a_voc_origin_sec.unwrap_or(0.0);
            let idx_of = |t: f64| -> usize {
                (((t - origin) * SR_F64).round().max(0.0) as usize).min(av.len())
            };
            let p0 = idx_of(t0_wav);
            let p1 = idx_of(t_exit);
            let e0 = idx_of((t_exit - 0.150).max(t0_wav));
            let e1 = idx_of(t_exit);

            let phrase_rms = if p1 > p0 + 1024 {
                rms_stereo(&av[p0..p1])
            } else {
                1e-6
            };
            let exit_rms = if e1 > e0 + 256 {
                rms_stereo(&av[e0..e1])
            } else {
                phrase_rms
            };
            let rel_db = 20.0 * ((exit_rms + 1e-12) / (phrase_rms + 1e-12)).log10();
            let passed = rel_db <= -15.0;
            checks.push(GateCheckResult {
                name: "clean_vocal_exit".to_string(),
                passed,
                detail: if passed {
                    format!("exit 150ms vocal RMS {:.1} dB rel phrase <= -15.0 dB", rel_db)
                } else {
                    format!("mid-word vocal chop: exit 150ms RMS {:.1} dB > -15.0 dB", rel_db)
                },
                metrics: serde_json::json!({
                    "t_exit": t_exit,
                    "exit_150ms_rel_db": (rel_db * 10.0).round() / 10.0,
                    "phrase_rms_db": (20.0 * (phrase_rms + 1e-12).log10() * 10.0).round() / 10.0,
                }),
            });
        } else {
            checks.push(GateCheckResult {
                name: "clean_vocal_exit".to_string(),
                passed: false,
                detail: "missing a_vocals_path or t_exit for vocal_over verification".to_string(),
                metrics: serde_json::json!({ "verified": false }),
            });
        }
    }

    // ------------------------------------------------------------------------
    // 7. no_vocal_collision (vocal_over: co-active A+B vocals <= 0.50 s)
    // ------------------------------------------------------------------------
    {
        if ttype != "vocal_over" {
            checks.push(GateCheckResult {
                name: "no_vocal_collision".to_string(),
                passed: true,
                detail: format!("not applicable for {ttype}"),
                metrics: serde_json::json!({ "skipped": true }),
            });
        } else if let (Some(ref av), Some(ref bv), Some(t_exit)) =
            (&a_voc_loaded, &b_voc_loaded, plan.t_exit)
        {
            let a_orig = plan.a_voc_origin_sec.unwrap_or(0.0);
            let b_orig = plan.b_voc_origin_sec.unwrap_or(0.0);
            let t_b_in = plan.t_b_voc_in.unwrap_or(t_handoff);
            let hop_sec = 0.050_f64;
            let win_samps = (hop_sec * SR_F64) as usize;
            let mut co_active = 0.0f64;
            let mut t = t0_wav;
            let t_end = (t_handoff + 1.5).min(wav_dur);
            while t + hop_sec <= t_end {
                let a_active_window = t <= t_exit + 0.04;
                let b_active_window = t >= t_b_in - 0.02;
                if a_active_window && b_active_window {
                    let ai0 = ((t - a_orig) * SR_F64).round() as isize;
                    let bi0 = ((t - b_orig) * SR_F64).round() as isize;
                    let a_db = if ai0 >= 0 && (ai0 as usize) + win_samps <= av.len() {
                        rms_db(&av[ai0 as usize..(ai0 as usize) + win_samps])
                    } else {
                        -90.0
                    };
                    let b_db = if bi0 >= 0 && (bi0 as usize) + win_samps <= bv.len() {
                        rms_db(&bv[bi0 as usize..(bi0 as usize) + win_samps])
                    } else {
                        -90.0
                    };
                    if a_db > -34.0 && b_db > -34.0 {
                        co_active += hop_sec;
                    }
                }
                t += hop_sec;
            }
            let passed = co_active <= 0.50 + 1e-6;
            checks.push(GateCheckResult {
                name: "no_vocal_collision".to_string(),
                passed,
                detail: if passed {
                    format!("co-active A+B vocals {:.2}s <= 0.50s", co_active)
                } else {
                    format!("vocal collision: co-active A+B vocals {:.2}s > 0.50s", co_active)
                },
                metrics: serde_json::json!({
                    "co_active_sec": (co_active * 100.0).round() / 100.0,
                    "t_exit": t_exit,
                    "t_b_voc_in": t_b_in,
                }),
            });
        } else {
            checks.push(GateCheckResult {
                name: "no_vocal_collision".to_string(),
                passed: false,
                detail: "missing a_vocals_path/b_vocals_path/t_exit for collision verification"
                    .to_string(),
                metrics: serde_json::json!({ "verified": false }),
            });
        }
    }

    // ------------------------------------------------------------------------
    // 8. peak_and_limiter (true peak <= -0.3 dBFS, zero NaN/Inf, no DC, no limiter edge step, min 100ms RMS >= -38 dBFS)
    // ------------------------------------------------------------------------
    {
        let mut errs = Vec::new();
        let mut non_finite = 0usize;
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        for &[l, r] in &wav {
            if !l.is_finite() || !r.is_finite() {
                non_finite += 1;
            } else {
                sum_l += l as f64;
                sum_r += r as f64;
            }
        }
        let dc_l = sum_l / (n.max(1) as f64);
        let dc_r = sum_r / (n.max(1) as f64);
        if non_finite > 0 {
            errs.push(format!("{non_finite} non-finite samples"));
        }
        if dc_l.abs() > 0.01 || dc_r.abs() > 0.01 {
            errs.push(format!("DC offset too high ({:.4}, {:.4})", dc_l, dc_r));
        }

        let b0 = ((t0_wav * SR_F64).round() as usize).min(n);
        let b1 = ((t_handoff * SR_F64).round() as usize).min(n);
        let blend_tp = if b1 > b0 + 16 {
            true_peak_linear(&wav[b0..b1])
        } else {
            true_peak_linear(&wav)
        };
        let blend_tp_db = 20.0 * (blend_tp + 1e-12).log10();
        if blend_tp_db > -0.30 {
            errs.push(format!("blend true peak {:.2} dBFS > -0.30 dBFS", blend_tp_db));
        }

        // Check limiter edge continuity at t0 outside drop_window (compare first 80ms post-t0 vs master A)
        let mut edge_step_db = 0.0f64;
        if !in_window(t0_wav, drop_window) {
            if let Some(ref win_a) = master_a_ref_win {
                let win_len = (0.08 * SR_F64) as usize;
                let ref_s0 = ((a_t0 - win_a.start_sec) * SR_F64).round() as isize;
                if b0 + win_len <= n
                    && ref_s0 >= 0
                    && (ref_s0 as usize) + win_len <= win_a.samples.len()
                {
                    let w_db = rms_db(&wav[b0..b0 + win_len]);
                    let r_db = rms_db(&win_a.samples[ref_s0 as usize..ref_s0 as usize + win_len]);
                    // Only flag sudden limiter attenuation/boost when signal is active
                    if r_db > -35.0 {
                        edge_step_db = (w_db - r_db).abs();
                        if edge_step_db > 2.5 {
                            errs.push(format!(
                                "entry edge step {:.2} dB > 2.5 dB vs master A at t0={:.2}s",
                                edge_step_db, t0_wav
                            ));
                        }
                    }
                }
            }
        }

        // Minimum 100ms RMS during active bridge [t0 .. t_handoff]:
        //   1. Absolute dead-silence guard: >= -38.0 dBFS
        //   2. Relative energy-cutout guard (non-echo_out): must not dip > 12.5 dB below active lead-in RMS!
        let win100 = (0.100 * SR_F64) as usize;
        let hop50 = (0.050 * SR_F64) as usize;
        let mut min_rms_db = 0.0f64;
        let mut min_rms_t = t0_wav;
        let leadin_rms_db = if b0 > win100 {
            let ls = b0.saturating_sub((1.5 * SR_F64) as usize);
            rms_db(&wav[ls..b0])
        } else {
            -40.0
        };
        if b1 > b0 + win100 {
            min_rms_db = 100.0;
            let mut idx = b0;
            while idx + win100 <= b1 {
                let d = rms_db(&wav[idx..idx + win100]);
                if d < min_rms_db {
                    min_rms_db = d;
                    min_rms_t = idx as f64 / SR_F64;
                }
                idx += hop50;
            }
            let abs_silence_floor = match ttype.as_str() {
                "vocal_over" => -44.0,
                "echo_out" => -46.0,
                _ => -38.0,
            };
            if min_rms_db < abs_silence_floor {
                // Check whether Track B's own native master has a genuine musical beat-stop /
                // dramatic pause at the corresponding source timestamp (e.g. What's Luv? -64 dBFS,
                // In Da Club -48.6 dBFS, Candy Shop -44.7 dBFS). Never fail a clean transition
                // because the original song itself pauses before the drop!
                let mut native_source_pause = false;
                let dist_before_handoff = t_handoff - min_rms_t;
                if dist_before_handoff >= -0.05 && dist_before_handoff <= 16.0 {
                    let b_nat_t = (plan.b_t_post - dist_before_handoff).max(0.0);
                    let w0 = (b_nat_t - 0.30).max(0.0);
                    let w1 = (b_nat_t + 0.35).min(plan.b_dur.max(b_nat_t + 0.35));
                    if let Ok(b_chk) = audio::decode_window(Path::new(&plan.b_path), w0, w1) {
                        if b_chk.samples.len() >= win100 {
                            let mut b_min_db = 100.0f64;
                            let mut bi = 0usize;
                            while bi + win100 <= b_chk.samples.len() {
                                let bd = rms_db(&b_chk.samples[bi..bi + win100]);
                                if bd < b_min_db {
                                    b_min_db = bd;
                                }
                                bi += hop50;
                            }
                            if b_min_db <= -32.0 {
                                native_source_pause = true;
                            }
                        }
                    }
                }
                if !native_source_pause {
                    errs.push(format!(
                        "dead silence cutout: min 100ms RMS {:.1} dBFS < {:.1} dBFS at t={:.2}s",
                        min_rms_db, abs_silence_floor, min_rms_t
                    ));
                }
            } else if ttype == "filter_wash"
                && leadin_rms_db > -20.0
                && min_rms_db < leadin_rms_db - 12.5
            {
                errs.push(format!(
                    "energy cutout hole: min 100ms RMS {:.1} dBFS is {:.1} dB below lead-in {:.1} dBFS at t={:.2}s",
                    min_rms_db,
                    leadin_rms_db - min_rms_db,
                    leadin_rms_db,
                    min_rms_t
                ));
            }
        }

        let passed = errs.is_empty();
        checks.push(GateCheckResult {
            name: "peak_and_limiter".to_string(),
            passed,
            detail: if passed {
                format!(
                    "blend true_peak={:.2}dBFS, min_100ms_rms={:.1}dBFS, dc=({:.4},{:.4})",
                    blend_tp_db, min_rms_db, dc_l, dc_r
                )
            } else {
                errs.join("; ")
            },
            metrics: serde_json::json!({
                "blend_true_peak_dbfs": (blend_tp_db * 100.0).round() / 100.0,
                "min_100ms_rms_dbfs": (min_rms_db * 10.0).round() / 10.0,
                "min_rms_t_sec": (min_rms_t * 100.0).round() / 100.0,
                "entry_edge_step_db": (edge_step_db * 100.0).round() / 100.0,
                "non_finite": non_finite,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 9. song2_remaining (>= 50.0 s when b_dur >= 90.0 s)
    // ------------------------------------------------------------------------
    {
        let rem = plan.b_dur - plan.b_t_post;
        let passed = if plan.b_dur >= 90.0 {
            rem >= 50.0 - 1e-6
        } else {
            rem >= 10.0
        };
        checks.push(GateCheckResult {
            name: "song2_remaining".to_string(),
            passed,
            detail: if passed {
                format!("song2 remaining {:.1}s (b_dur={:.1}s)", rem, plan.b_dur)
            } else {
                format!(
                    "song2 remaining {:.1}s < 50.0s (b_t_post={:.1}s / b_dur={:.1}s)",
                    rem, plan.b_t_post, plan.b_dur
                )
            },
            metrics: serde_json::json!({
                "b_dur": plan.b_dur,
                "b_t_post": plan.b_t_post,
                "remaining_sec": (rem * 10.0).round() / 10.0,
            }),
        });
    }

    // ------------------------------------------------------------------------
    // 10. onset_pocket_lock (Factor 6: vocal_over must carry active vocals without
    //     empty dead bars AND lock vocal onsets to beat/8th-note pocket!)
    // ------------------------------------------------------------------------
    {
        if ttype != "vocal_over" {
            checks.push(GateCheckResult {
                name: "onset_pocket_lock".to_string(),
                passed: true,
                detail: format!("not applicable for {ttype}"),
                metrics: serde_json::json!({ "skipped": true }),
            });
        } else if let (Some(ref av), Some(t_exit)) = (&a_voc_loaded, plan.t_exit) {
            let a_orig = plan.a_voc_origin_sec.unwrap_or(0.0);
            let span_dur = (t_exit - t0_wav).max(0.0);
            let mut errs = Vec::new();

            // 10a. Active vocal coverage & longest silent gap inside [t0 .. t_exit - 0.15]
            let hop_cov = 0.100_f64;
            let win_cov = (hop_cov * SR_F64) as usize;
            let mut active_cnt = 0usize;
            let mut total_cnt = 0usize;
            let mut cur_gap = 0.0f64;
            let mut max_gap = 0.0f64;
            let mut t = t0_wav;
            let t_cov_end = (t_exit - 0.15).max(t0_wav);
            while t + hop_cov <= t_cov_end {
                let i0 = ((t - a_orig) * SR_F64).round() as isize;
                let db = if i0 >= 0 && (i0 as usize) + win_cov <= av.len() {
                    rms_db(&av[i0 as usize..(i0 as usize) + win_cov])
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

            // Also ensure vocal carries past at least 45% of the blend window (no 2+ empty trailing bars!)
            let blend_span = (t_handoff - t0_wav).max(0.5);
            let trailing_empty_sec = (t_handoff - t_exit).max(0.0);
            let eff_bpm = plan.b_bpm.or(plan.a_bpm).unwrap_or(120.0).clamp(65.0, 175.0);
            let bar_sec = 240.0 / eff_bpm;
            if span_dur >= 1.5 && cov_frac < 0.45 {
                errs.push(format!(
                    "sparse vocal coverage {:.0}% < 45% in vocal_over",
                    cov_frac * 100.0
                ));
            }
            if max_gap > (1.35 * bar_sec).max(2.3) {
                errs.push(format!(
                    "empty vocal hole {:.2}s > {:.2}s inside vocal_over phrase",
                    max_gap,
                    (1.35 * bar_sec).max(2.3)
                ));
            }
            if blend_span > 5.0 && trailing_empty_sec > (2.15 * bar_sec).max(4.2) {
                errs.push(format!(
                    "too many empty bars after vocal exit ({:.2}s > {:.2}s)",
                    trailing_empty_sec,
                    (2.15 * bar_sec).max(4.2)
                ));
            }

            // 10b. Vocal onset pocket alignment to nearest 8th-note grid
            let hop_ons = 0.010_f64;
            let win_ons = (0.025 * SR_F64) as usize;
            let mut env_vals: Vec<f64> = Vec::new();
            let mut tt = t0_wav;
            while tt + 0.025 <= t_exit {
                let i0 = ((tt - a_orig) * SR_F64).round() as isize;
                let r = if i0 >= 0 && (i0 as usize) + win_ons <= av.len() {
                    rms_stereo(&av[i0 as usize..(i0 as usize) + win_ons])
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
                    if flux[i] > thresh
                        && flux[i] >= flux[i - 1]
                        && flux[i] >= flux[i + 1]
                    {
                        let t_pk = t0_wav + (i as f64) * hop_ons;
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
                    let rel = (to - t0_wav).max(0.0);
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
            // Scale vocal pocket tolerance proportionally to beat length (8.2% of a beat: 42ms @ >=117 BPM, 60ms @ 80 BPM)
            let max_allowed_ms = (0.082 * beat_s * 1000.0).clamp(42.0, 60.0);
            if phase_errs_ms.len() >= 8 && med_err_ms > max_allowed_ms {
                errs.push(format!(
                    "vocal off-pocket: median onset error {:.1}ms > {:.1}ms ({} onsets)",
                    med_err_ms,
                    max_allowed_ms,
                    phase_errs_ms.len()
                ));
            }

            let passed = errs.is_empty();
            checks.push(GateCheckResult {
                name: "onset_pocket_lock".to_string(),
                passed,
                detail: if passed {
                    format!(
                        "vocal_cov={:.0}%, max_gap={:.2}s, trailing={:.2}s, pocket_err={:.1}ms ({} onsets)",
                        cov_frac * 100.0,
                        max_gap,
                        trailing_empty_sec,
                        med_err_ms,
                        phase_errs_ms.len()
                    )
                } else {
                    errs.join("; ")
                },
                metrics: serde_json::json!({
                    "vocal_coverage": (cov_frac * 100.0).round() / 100.0,
                    "max_gap_sec": (max_gap * 100.0).round() / 100.0,
                    "trailing_empty_sec": (trailing_empty_sec * 100.0).round() / 100.0,
                    "median_pocket_err_ms": (med_err_ms * 10.0).round() / 10.0,
                    "onset_count": phase_errs_ms.len(),
                }),
            });
        } else {
            checks.push(GateCheckResult {
                name: "onset_pocket_lock".to_string(),
                passed: true,
                detail: "no vocal stem reference for pocket check".to_string(),
                metrics: serde_json::json!({ "skipped": true }),
            });
        }
    }

    let failures: Vec<String> = checks
        .iter()
        .filter(|c| !c.passed)
        .map(|c| format!("{}: {}", c.name, c.detail))
        .collect();
    let passed = failures.is_empty();

    Ok(GateVerdict {
        passed,
        wav_path: wav_path.to_string_lossy().to_string(),
        wav_sha256,
        transition_type: ttype,
        decoder_offset_frames,
        checks,
        failures,
    })
}
