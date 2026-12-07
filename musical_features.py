#!/tmp/dj-ml-venv/bin/python
"""
Deep Musical Compatibility Feature Extractor for AI-DJ.
Computes all track-level and local section-level acoustic features needed for
pro-DJ 7-factor matching:
  1. Energy & loudness arc (LUFS, sub-150Hz weight, dynamic range)
  2. Vibe / timbre / instrumentation fingerprint (24-dim standardized vibe_vec)
  3. True rhythmic feel & pocket (onset_density, half_time_score, 8-bin groove_hist)
  4. Local mix-window harmonic consonance (harmonic-only 12-dim chroma + local Camelot + key_strength)
  5. Pre-drop & exit phrase readiness (pre_vocal_ratio, pre_perc_ratio, pre_lufs, pre_chroma, breath_dip_db)

Designed to run in ~0.20s/track on 22.05kHz mono audio (pure numpy/scipy/librosa).
"""
from __future__ import annotations

import numpy as np
import scipy.signal as sig
import librosa

NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]

KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
KS_MAJOR = (KS_MAJOR - KS_MAJOR.mean()) / KS_MAJOR.std()
KS_MINOR = (KS_MINOR - KS_MINOR.mean()) / KS_MINOR.std()


def chroma_to_camelot(chroma_12: np.ndarray) -> tuple[str, str, float]:
    """Convert 12-dim pitch-class profile to (key_name, camelot, key_strength)."""
    c = np.asarray(chroma_12, dtype=np.float64)
    if c.size != 12 or np.std(c) < 1e-8:
        return "C major", "8B", 0.0
    p = (c - c.mean()) / (c.std() + 1e-12)
    best_corr = -2.0
    best_name = "C major"
    best_cam = "8B"
    for pc in range(12):
        cmaj = float(np.dot(p, np.roll(KS_MAJOR, pc))) / 12.0
        if cmaj > best_corr:
            best_corr = cmaj
            best_name = f"{NOTE_NAMES[pc]} major"
            best_cam = CAMELOT_MAJOR[pc]
        cmin = float(np.dot(p, np.roll(KS_MINOR, pc))) / 12.0
        if cmin > best_corr:
            best_corr = cmin
            best_name = f"{NOTE_NAMES[pc]} minor"
            best_cam = CAMELOT_MINOR[pc]
    strength = float(np.clip((best_corr - 0.15) / 0.70, 0.0, 1.0))
    return best_name, best_cam, round(strength, 3)


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-9 or not np.isfinite(n):
        return np.zeros_like(v, dtype=np.float64)
    return v / n


def _safe_round_list(arr: np.ndarray, decimals: int = 4) -> list[float]:
    out = []
    for x in arr:
        fx = float(x)
        if not np.isfinite(fx):
            fx = 0.0
        out.append(round(fx, decimals))
    return out


def extract_track_and_section_features(
    mono: np.ndarray,
    sr: int,
    bpm: float,
    beats: list[float] | np.ndarray,
    downbeats: list[float] | np.ndarray,
    sections: list[dict],
) -> dict:
    """
    Extract track-level vibe/groove/energy fingerprint and per-section local
    harmonic/percussive/pre-drop features.
    """
    mono = np.asarray(mono, dtype=np.float32)
    n = len(mono)
    dur = float(n) / float(sr) if sr > 0 else 0.0
    beats_arr = np.asarray(beats, dtype=np.float64)
    downbeats_arr = np.asarray(downbeats, dtype=np.float64)

    if n < sr * 2:
        return {
            "energy_lufs": -18.0,
            "sub_ratio": 0.25,
            "brightness_hz": 1800.0,
            "rolloff_hz": 4200.0,
            "flatness": 0.05,
            "perc_ratio": 0.35,
            "dynamic_range_db": 6.0,
            "onset_density": 1.0,
            "half_time_score": 0.5,
            "groove_hist": [0.3536] * 8,
            "vibe_vec": [0.0] * 24,
            "section_features": [],
        }

    # --- 1. Fast full-track STFT (hop=512, n_fft=2048 -> ~43.07 fps) ---
    n_fft = 2048
    hop = 512
    fps = float(sr) / float(hop)
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop))  # (1025, T)
    S_pow = S * S
    n_frames = S.shape[1]

    # Fast lightweight HPSS on magnitude spectrogram (margin=1.0, kernel=15 -> ~25ms!)
    S_harm, S_perc = librosa.decompose.hpss(S, kernel_size=15, margin=1.0)
    harm_e_frame = np.sum(S_harm * S_harm, axis=0) + 1e-12
    perc_e_frame = np.sum(S_perc * S_perc, axis=0) + 1e-12
    perc_ratio_frame = perc_e_frame / (harm_e_frame + perc_e_frame)

    # Harmonic-only chroma across entire track (so kicks/808s/hi-hats don't corrupt local key!)
    chroma_harm = librosa.feature.chroma_stft(S=S_harm * S_harm, sr=sr, n_fft=n_fft)

    # Spectral centroid, rolloff, flatness per frame
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    s_sum = np.sum(S, axis=0) + 1e-12
    centroid_frame = np.sum(freqs[:, None] * S, axis=0) / s_sum
    flatness_frame = librosa.feature.spectral_flatness(S=S)[0]
    rolloff_frame = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]

    # Sub-150Hz power ratio per frame
    sub_mask = freqs <= 150.0
    total_pow_frame = np.sum(S_pow, axis=0) + 1e-12
    sub_ratio_frame = np.sum(S_pow[sub_mask, :], axis=0) / total_pow_frame

    # Vocal-band (300..3400 Hz) RMS per frame for local breath-dip & pre-drop vocal checks
    voc_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    voc_pow_frame = np.sum(S_pow[voc_mask, :], axis=0) + 1e-12
    voc_ratio_frame = np.sqrt(np.clip(voc_pow_frame / total_pow_frame, 0.0, 1.0))

    # Percussive onset flux envelope (log-compressed positive spectral flux on percussive stem)
    log_p = np.log1p(10.0 * S_perc)
    onset_env = np.maximum(0.0, np.diff(log_p, axis=1, prepend=log_p[:, :1])).mean(axis=0)
    onset_mean = float(np.mean(onset_env))
    onset_std = float(np.std(onset_env)) + 1e-9

    # Snare-band (200..4500 Hz) percussive onset flux for half-time vs standard backbeat detection
    snare_mask = (freqs >= 200.0) & (freqs <= 4500.0)
    log_sn = np.log1p(10.0 * S_perc[snare_mask, :])
    snare_env = np.maximum(0.0, np.diff(log_sn, axis=1, prepend=log_sn[:, :1])).mean(axis=0)

    # Active body frames [15% .. 85%] (capped to middle 75s for MFCC speed)
    f0 = int(0.15 * n_frames)
    f1 = max(f0 + 16, int(0.85 * n_frames))
    max_body_frames = int(75.0 * fps)
    if f1 - f0 > max_body_frames:
        mid = (f0 + f1) // 2
        f0 = mid - max_body_frames // 2
        f1 = f0 + max_body_frames

    # MFCCs over active body (using precomputed power spectrogram!)
    mel_body = librosa.feature.melspectrogram(S=S_pow[:, f0:f1], sr=sr, n_mels=64)
    mfcc_body = librosa.feature.mfcc(S=librosa.power_to_db(mel_body + 1e-10), n_mfcc=14)
    # Drop MFCC[0] (pure energy, handled explicitly by LUFS) -> keep MFCCs 1..13 (13 dims)
    mfcc_1_13_mean = np.mean(mfcc_body[1:14, :], axis=1)
    mfcc_1_5_std = np.std(mfcc_body[1:6, :], axis=1)

    # Body energy / loudness (K-weighted proxy on active body)
    s0_samp = int(round(f0 * hop))
    s1_samp = min(n, int(round(f1 * hop)))
    body_mono = mono[s0_samp:s1_samp]
    sos_k = sig.butter(2, 60.0, btype="high", fs=sr, output="sos")
    body_k = sig.sosfilt(sos_k, body_mono)
    p_k = float(np.mean(body_k * body_k)) + 1e-12
    energy_lufs = float(-0.691 + 10.0 * np.log10(2.0 * p_k))

    # Dynamic range (p90 - p30 of 0.5s windows in active body)
    win_half = max(1, int(0.5 * sr))
    n_wins = len(body_k) // win_half
    if n_wins >= 6:
        blocks = body_k[: n_wins * win_half].reshape(n_wins, win_half)
        w_db = -0.691 + 10.0 * np.log10(2.0 * np.mean(blocks * blocks, axis=1) + 1e-12)
        active_w = w_db[w_db > -45.0]
        if len(active_w) >= 4:
            dynamic_range_db = float(np.percentile(active_w, 90) - np.percentile(active_w, 30))
        else:
            dynamic_range_db = 6.0
    else:
        dynamic_range_db = 6.0

    brightness_hz = float(np.median(centroid_frame[f0:f1]))
    rolloff_hz = float(np.median(rolloff_frame[f0:f1]))
    flatness = float(np.median(flatness_frame[f0:f1]))
    perc_ratio = float(np.median(perc_ratio_frame[f0:f1]))
    sub_ratio = float(np.median(sub_ratio_frame[f0:f1]))

    # --- 2. Rhythmic Feel: onset_density, half_time_score, 8-bin groove_hist ---
    beat_sec = 60.0 / max(bpm, 50.0)
    active_t0 = 0.15 * dur
    active_t1 = 0.85 * dur

    # Onset density (strong percussive hits per beat in active body)
    strong_thresh = onset_mean + 0.75 * onset_std
    oe_body = onset_env[f0:f1]
    peaks, _ = sig.find_peaks(oe_body, height=strong_thresh, distance=max(2, int(0.065 * fps)))
    body_beats = max(1.0, (f1 - f0) / (fps * beat_sec))
    onset_density = float(len(peaks) / body_beats)

    # Half-time score: compare snare energy on beat 3 (half-time trap/ballad backbeat)
    # vs beats 2 & 4 (standard 4/4 pop/house/hip-hop backbeat)
    e_b24 = []
    e_b3 = []
    win_rad = max(1, int(round(0.065 * fps)))
    for db_i in range(len(downbeats_arr) - 1):
        t_bar0 = float(downbeats_arr[db_i])
        t_bar1 = float(downbeats_arr[db_i + 1])
        if t_bar0 < active_t0 or t_bar0 > active_t1:
            continue
        bar_len = t_bar1 - t_bar0
        if not (0.75 * 4.0 * beat_sec <= bar_len <= 1.25 * 4.0 * beat_sec):
            continue
        b_step = bar_len / 4.0
        vals = []
        for k in range(4):
            cf = int(round((t_bar0 + k * b_step) * fps))
            lo = max(0, cf - win_rad)
            hi = min(n_frames, cf + win_rad + 1)
            vals.append(float(np.max(snare_env[lo:hi])) if hi > lo else 0.0)
        e_b24.append(0.5 * (vals[1] + vals[3]))
        e_b3.append(vals[2])

    if len(e_b3) >= 4:
        m_b3 = float(np.median(e_b3))
        m_b24 = float(np.median(e_b24))
        half_time_score = float(np.clip(m_b3 / (m_b3 + m_b24 + 1e-9), 0.0, 1.0))
    else:
        half_time_score = 0.5

    # 8-bin Groove Histogram across 2-beat cycles (16th-note phase grid!)
    groove_acc = np.zeros(8, dtype=np.float64)
    groove_cnt = 0
    for bi in range(0, len(beats_arr) - 2, 2):
        t0 = float(beats_arr[bi])
        t2 = float(beats_arr[bi + 2])
        if t0 < active_t0 or t0 > active_t1:
            continue
        span = t2 - t0
        if not (1.5 * beat_sec <= span <= 2.5 * beat_sec):
            continue
        for k in range(8):
            tk = t0 + (k / 8.0) * span
            fk = int(round(tk * fps))
            lo = max(0, fk - 1)
            hi = min(n_frames, fk + 2)
            if hi > lo:
                groove_acc[k] += float(np.max(onset_env[lo:hi]))
        groove_cnt += 1
    if groove_cnt >= 4:
        groove_hist = _l2_norm(groove_acc / groove_cnt)
    else:
        groove_hist = _l2_norm(np.ones(8, dtype=np.float64))

    # --- 3. Standardized 24-dim Vibe / Timbre / Production Fingerprint ---
    # Scaled by typical across-genre standard deviations so MFCC timbre (~55%),
    # brightness/flatness (~18%), percussive/sub weight (~15%), and loudness/dynamics (~12%)
    # all contribute meaningfully to cosine similarity!
    raw_vibe = np.zeros(24, dtype=np.float64)
    # 13 MFCC means (normalized by typical cross-track spread)
    mfcc_scales = np.array([45.0, 28.0, 22.0, 18.0, 16.0, 15.0, 14.0, 13.0, 12.0, 12.0, 11.0, 11.0, 10.0])
    mfcc_centers = np.array([85.0, -5.0, 15.0, 2.0, 8.0, 0.0, 4.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    raw_vibe[0:13] = (mfcc_1_13_mean - mfcc_centers) / mfcc_scales
    # 5 MFCC stds (textural movement: pads vs percussive chop)
    raw_vibe[13:18] = (mfcc_1_5_std - 18.0) / 10.0 * 0.65
    # 6 explicit musical-vibe descriptors (weighted strongly so rage != ballad!)
    raw_vibe[18] = ((energy_lufs + 10.5) / 3.2) * 1.45          # Loudness intensity
    raw_vibe[19] = ((perc_ratio - 0.32) / 0.14) * 1.40          # Drum/beat heaviness vs melodic pads
    raw_vibe[20] = ((sub_ratio - 0.25) / 0.14) * 1.20           # 808/sub-bass dominance
    raw_vibe[21] = ((np.log2(max(brightness_hz, 300.0) / 1800.0)) / 0.65) * 1.25  # Spectral brightness/warmth
    raw_vibe[22] = ((np.log10(max(flatness, 1e-4) / 0.015)) / 0.70) * 1.00        # Lo-fi/noisy vs clean tonal
    raw_vibe[23] = ((dynamic_range_db - 6.0) / 3.0) * 0.90      # Brickwalled vs dynamic acoustic
    vibe_vec = _l2_norm(raw_vibe)

    # --- 4. Per-Section Local Harmonic, Percussive, Breath-Dip, and Pre-Drop Features ---
    bar_sec = 4.0 * beat_sec
    sec_feats = []
    for idx, sec in enumerate(sections):
        t_s = float(sec.get("t", 0.0))
        # Local forward window: [t_s .. min(next_sec, t_s + 8 bars)]
        if idx + 1 < len(sections):
            t_next = min(float(sections[idx + 1].get("t", t_s + 4.0 * bar_sec)), t_s + 8.0 * bar_sec)
        else:
            t_next = min(dur, t_s + 8.0 * bar_sec)
        t_end = max(t_s + 2.0 * bar_sec, min(dur, t_next))

        sf0 = max(0, min(n_frames - 1, int(round(t_s * fps))))
        sf1 = max(sf0 + 1, min(n_frames, int(round(t_end * fps))))

        loc_chroma = _l2_norm(np.mean(chroma_harm[:, sf0:sf1], axis=1))
        _, loc_cam, key_str = chroma_to_camelot(loc_chroma)
        loc_perc = float(np.median(perc_ratio_frame[sf0:sf1]))
        loc_cent = float(np.median(centroid_frame[sf0:sf1]))

        oe_seg = onset_env[sf0:sf1]
        pks_seg, _ = sig.find_peaks(oe_seg, height=strong_thresh, distance=max(2, int(0.065 * fps)))
        seg_beats = max(1.0, (t_end - t_s) / beat_sec)
        loc_onset_dens = float(len(pks_seg) / seg_beats)

        # Cleanest 160ms vocal-band dip near bar boundaries inside [t_s + 1.5*bar .. t_end]
        # (proxies whether Track A has a clean vocal breath / phrase exit!)
        sec_voc_rms = float(np.sqrt(np.mean(voc_pow_frame[sf0:sf1]))) + 1e-12
        dip_win = max(2, int(round(0.160 * fps)))
        min_dip_db = 0.0
        for b_off in range(2, 9):
            tb = t_s + b_off * bar_sec
            if tb > t_end - 0.10:
                break
            bf = int(round(tb * fps))
            # Search [-0.25s .. +0.10s] around bar boundary for a breath gap
            lo_s = max(sf0, bf - int(round(0.28 * fps)))
            hi_s = min(sf1 - dip_win, bf + int(round(0.10 * fps)))
            for ff in range(lo_s, max(lo_s + 1, hi_s + 1), 2):
                w_rms = float(np.sqrt(np.mean(voc_pow_frame[ff : ff + dip_win]))) + 1e-12
                rel_db = 20.0 * np.log10(w_rms / sec_voc_rms)
                if rel_db < min_dip_db:
                    min_dip_db = rel_db

        # Pre-drop window: 4 bars immediately BEFORE t_s (what Track B sounds like during a blend into t_s!)
        pre_t0 = max(0.0, t_s - 4.0 * bar_sec)
        pf0 = max(0, min(n_frames - 1, int(round(pre_t0 * fps))))
        pf1 = max(pf0 + 1, min(n_frames, sf0))
        if t_s >= 2.0 * bar_sec and pf1 > pf0 + 4:
            pre_chroma = _l2_norm(np.mean(chroma_harm[:, pf0:pf1], axis=1))
            _, pre_cam, _ = chroma_to_camelot(pre_chroma)
            pre_voc_ratio = float(np.median(voc_ratio_frame[pf0:pf1]))
            pre_perc_ratio = float(np.median(perc_ratio_frame[pf0:pf1]))
            ps0 = max(0, int(round(pre_t0 * sr)))
            ps1 = min(n, max(ps0 + 1, int(round(t_s * sr))))
            pre_seg = mono[ps0:ps1]
            pre_lufs = float(-0.691 + 10.0 * np.log10(2.0 * float(np.mean(pre_seg * pre_seg)) + 1e-12))
        else:
            pre_chroma = loc_chroma
            pre_cam = loc_cam
            pre_voc_ratio = float(sec.get("vocal_ratio", 0.4))
            pre_perc_ratio = loc_perc
            pre_lufs = float(sec.get("lufs", energy_lufs))

        sec_feats.append({
            "t": round(t_s, 4),
            "chroma": _safe_round_list(loc_chroma, 4),
            "local_camelot": loc_cam,
            "key_strength": key_str,
            "perc_ratio": round(loc_perc, 3),
            "onset_density": round(loc_onset_dens, 3),
            "centroid_hz": round(loc_cent, 1),
            "breath_dip_db": round(float(min_dip_db), 2),
            "pre_chroma": _safe_round_list(pre_chroma, 4),
            "pre_camelot": pre_cam,
            "pre_vocal_ratio": round(pre_voc_ratio, 3),
            "pre_perc_ratio": round(pre_perc_ratio, 3),
            "pre_lufs": round(pre_lufs, 2),
        })

    return {
        "energy_lufs": round(energy_lufs, 2),
        "sub_ratio": round(sub_ratio, 4),
        "brightness_hz": round(brightness_hz, 1),
        "rolloff_hz": round(rolloff_hz, 1),
        "flatness": round(flatness, 5),
        "perc_ratio": round(perc_ratio, 4),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "onset_density": round(onset_density, 3),
        "half_time_score": round(half_time_score, 3),
        "groove_hist": _safe_round_list(groove_hist, 4),
        "vibe_vec": _safe_round_list(vibe_vec, 4),
        "section_features": sec_feats,
    }
