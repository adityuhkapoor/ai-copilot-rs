#!/tmp/dj-ml-venv/bin/python
"""
Persistent Warm Resident GPU Worker for ai-copilot-rs (Apple Silicon MPS).
Permanently keeps THREE models warm in unified VRAM:
  1. Beat This! (final0, MPS) — <0.5s full-track beat & downbeat tracking
  2. BS-RoFormer-1296 (native BF16) — zero-bleed vocal separation
  3. htdemucs_ft (4-bag FP16) — drums/bass/other separation on clean instrumental

Protocol: JSON-lines over stdin/stdout (ALL logs go to stderr ONLY!).
Commands:
  {"cmd": "ping"}
  {"cmd": "analyze", "path": "..."}
  {"cmd": "sep_vocals", "in_f32": "...", "out_voc_f32": "...", "n_frames": N, "gen": G, "gen_file": "..."}
  {"cmd": "sep_b_stems", "in_f32": "...", "out_dir": "...", "n_frames": N, "gen": G, "gen_file": "..."}
"""
import hashlib
import json
import logging
import os
import struct
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.signal as sig
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import musical_features as mf

warnings.filterwarnings("ignore")

# Keep stdout 100% pure JSON-lines; route all library logging to stderr!
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
os.environ["TQDM_DISABLE"] = "1"

SR = 44100
AI_DJ_ROOT = Path(os.environ.get("AI_DJ_ROOT", str(Path.home() / "Library/Application Support/AI-DJ")))
WORKER_TMP_DIR = AI_DJ_ROOT / "stems" / "_worker_tmp"

# Krumhansl-Schmuckler major & minor key profiles (C=0 .. B=11)
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
KS_MAJOR = (KS_MAJOR - KS_MAJOR.mean()) / (KS_MAJOR.std() + 1e-12)
KS_MINOR = (KS_MINOR - KS_MINOR.mean()) / (KS_MINOR.std() + 1e-12)

NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]


def log(msg: str):
    sys.stderr.write(f"[gpu_worker] {msg}\n")
    sys.stderr.flush()


def audio_content_hash(path: Path) -> str:
    """Identical to Rust analysis_store::audio_content_hash: sha256(size_u64_le || first_1MB || last_256KB)."""
    st = path.stat()
    file_size = st.st_size
    h = hashlib.sha256()
    h.update(struct.pack("<Q", file_size))
    with path.open("rb") as f:
        head = f.read(min(file_size, 1024 * 1024))
        h.update(head)
        tail_len = min(file_size, 256 * 1024)
        if file_size > 0 and tail_len > 0:
            f.seek(max(0, file_size - tail_len))
            h.update(f.read(tail_len))
    return h.hexdigest()


def is_cancelled(req: dict) -> bool:
    gen_file = req.get("gen_file")
    want_gen = req.get("gen")
    if not gen_file or want_gen is None:
        return False
    try:
        cur = int(Path(gen_file).read_text().strip())
        return cur != int(want_gen)
    except Exception:
        return False


def load_mono_fast(path: Path, target_sr: int = 22050) -> tuple[np.ndarray, int, float]:
    """Fast mono decode at 22.05 kHz for chroma/loudness/onset analysis (<0.15s)."""
    ext = path.suffix.lower()
    if ext in (".flac", ".wav"):
        try:
            y, sr = sf.read(str(path), dtype="float32", always_2d=True)
            dur = float(len(y)) / float(sr)
            mono = 0.5 * (y[:, 0] + y[:, -1])
            if sr == target_sr * 2:
                mono = mono[::2].copy()
                return mono, target_sr, dur
            elif sr == target_sr:
                return mono, target_sr, dur
            else:
                n_out = max(1, int(round(len(mono) * target_sr / sr)))
                mono_rs = sig.resample_poly(mono, target_sr, sr).astype(np.float32) if sr % 100 == 0 else np.interp(
                    np.linspace(0, len(mono) - 1, n_out), np.arange(len(mono)), mono
                ).astype(np.float32)
                return mono_rs, target_sr, dur
        except Exception:
            pass
    # Fallback / MP3 / M4A via ffmpeg pipe (ultra-fast)
    cmd = [
        "/opt/homebrew/bin/ffmpeg",
        "-v", "error",
        "-i", str(path),
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    mono = np.frombuffer(raw, dtype=np.float32).copy()
    dur = float(len(mono)) / float(target_sr)
    return mono, target_sr, dur


def compute_onset_autocorr_score(mono: np.ndarray, sr: int, bpm_candidates: list[float]) -> dict[float, float]:
    """Compute spectral-flux onset-strength autocorrelation score at each candidate BPM."""
    hop = 256  # ~86.13 Hz frame rate at 22050 Hz
    n_fft = 1024
    # Trim to central 120s max for speed
    max_samps = sr * 120
    if len(mono) > max_samps:
        mid = len(mono) // 2
        x = mono[mid - max_samps // 2 : mid + max_samps // 2]
    else:
        x = mono
    if len(x) < n_fft * 4:
        return {b: 0.0 for b in bpm_candidates}

    _, _, Z = sig.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=None)
    mag = np.log1p(10.0 * np.abs(Z))
    flux = np.maximum(0.0, np.diff(mag, axis=1)).mean(axis=0)
    flux = flux - flux.mean()
    norm = float(np.dot(flux, flux)) + 1e-12

    fps = float(sr) / float(hop)
    n_f = len(flux)
    # Fast FFT autocorrelation
    n_pad = 1 << int(np.ceil(np.log2(2 * n_f)))
    F = np.fft.rfft(flux, n=n_pad)
    ac = np.fft.irfft(F * np.conj(F), n=n_pad)[:n_f] / norm

    scores = {}
    for bpm in bpm_candidates:
        if bpm < 35.0 or bpm > 260.0:
            scores[bpm] = 0.0
            continue
        lag_f = (60.0 / bpm) * fps
        # Score 1-beat + 2-beat + 4-beat harmonic reinforcement
        s = 0.0
        for mult, w in ((1.0, 0.50), (2.0, 0.30), (4.0, 0.20)):
            lag = int(round(lag_f * mult))
            if 2 <= lag < n_f - 2:
                s += w * float(np.max(ac[lag - 1 : lag + 2]))
        scores[bpm] = s
    return scores


def validate_tempo_and_grid(
    beats: np.ndarray,
    downbeats: np.ndarray,
    mono: np.ndarray,
    sr: int,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Explicit Tempo Validation on Beat This! output:
      1. Eliminates 20ms frame quantization error via 4-beat inlier spans.
      2. Fixes mixed half/double spacing (e.g. Trap Queen 74/148 BPM alternating).
      3. Tests {1.0, 2.0, 0.5, 1.5, 4/3, 2/3, 3/4} autocorrelation hypotheses.
      4. Normalizes DJ tempo into [80, 172] BPM (folding 70->140, 74->148, 75->150)
         while keeping beats & downbeats 4-beats-per-bar consistent.
      5. Computes honest bpm_confidence in [0.0, 1.0].
    """
    beats = np.asarray(beats, dtype=np.float64)
    downbeats = np.asarray(downbeats, dtype=np.float64)
    if len(beats) < 8:
        return 120.0, 0.1, beats, downbeats

    ib = np.diff(beats)
    ib = ib[(ib > 0.18) & (ib < 1.8)]
    if len(ib) < 4:
        return 120.0, 0.1, beats, downbeats

    med_ib = float(np.median(ib))
    # Detect bimodal half/double beat density (e.g. Trap Queen where Beat This! flips between 0.405s and 0.81s)
    short_mode = ib[(ib >= 0.42 * med_ib) & (ib <= 0.62 * med_ib)]
    long_mode = ib[(ib >= 1.75 * med_ib) & (ib <= 2.25 * med_ib)]
    if len(short_mode) >= 0.20 * len(ib):
        # Significant faster subdivision present -> normalize pulse to faster subdivision
        med_ib = float(np.median(short_mode))
    elif len(long_mode) >= 0.25 * len(ib):
        # Mostly fast with some missed half-beats -> keep med_ib as fast pulse
        pass

    # Normalize intervals to unit pulse (folding exact 2x gaps to single pulse for tight BPM estimation)
    folded = np.where(ib > 1.65 * med_ib, ib * 0.5, ib)
    folded = np.where(folded < 0.62 * med_ib, folded * 2.0, folded)
    inlier_mask = np.abs(folded - med_ib) <= 0.12 * med_ib
    inliers = folded[inlier_mask] if np.sum(inlier_mask) >= 4 else folded

    iqr = float(np.percentile(inliers, 75) - np.percentile(inliers, 25))
    med_in = float(np.median(inliers))
    iqr_ratio = iqr / max(med_in, 1e-6)

    # High-precision BPM using 4-beat spans (eliminates 20ms frame quantization error!)
    span_bpms = []
    for i in range(0, len(beats) - 4):
        dt = beats[i + 4] - beats[i]
        # Only use clean 4-beat spans where all 4 individual gaps are close to med_in
        sub = np.diff(beats[i : i + 5])
        if np.all(np.abs(sub - med_in) <= 0.10 * med_in):
            span_bpms.append(4.0 * 60.0 / dt)
    if len(span_bpms) >= 6:
        raw_bpm = float(np.median(span_bpms))
    else:
        raw_bpm = 60.0 / float(np.mean(inliers))

    # Check beats per bar from downbeats
    bpb = 4.0
    if len(downbeats) >= 3:
        idb = np.diff(downbeats)
        idb = idb[(idb > 0.8) & (idb < 8.0)]
        if len(idb) >= 2:
            bpb = float(np.median(idb)) / max(med_in, 1e-6)
            # If beats were folded 2x faster than raw Beat This!, downbeat spacing may be ~8 beats
            if 7.2 <= bpb <= 8.8:
                bpb *= 0.5

    # Autocorrelation hypothesis test across {1.0, 2.0, 0.5, 1.5, 4/3, 2/3, 3/4}
    hyps = {
        "1.0": raw_bpm,
        "2.0": raw_bpm * 2.0,
        "0.5": raw_bpm * 0.5,
        "1.5": raw_bpm * 1.5,
        "4/3": raw_bpm * (4.0 / 3.0),
        "2/3": raw_bpm * (2.0 / 3.0),
        "3/4": raw_bpm * 0.75,
    }
    ac_scores = compute_onset_autocorr_score(mono, sr, list(hyps.values()))
    s1 = ac_scores.get(hyps["1.0"], 0.0)

    final_bpm = raw_bpm
    oct_mult = 1.0

    # Only override with 2/3, 3/4, 4/3, 3/2 if Beat This! grid itself was erratic AND autocorr decisively disagrees
    bpb_err = abs(bpb - 4.0)
    if (iqr_ratio > 0.08 or bpb_err > 0.65) and s1 < 0.25:
        for k in ("1.5", "4/3", "2/3", "3/4"):
            cand_b = hyps[k]
            if 78.0 <= cand_b <= 175.0 and ac_scores.get(cand_b, 0.0) > max(0.30, s1 * 1.45):
                final_bpm = cand_b
                break

    # Standard DJ octave folding into [80, 172] BPM (e.g., 70->140, 74->148, 75->150)
    if final_bpm < 80.0:
        final_bpm *= 2.0
        oct_mult = 2.0
    elif final_bpm > 172.0:
        final_bpm *= 0.5
        oct_mult = 0.5

    # Round very close to integer or .5 BPM if within 0.08 BPM (avoids 149.99 / 120.01 jitter)
    if abs(final_bpm - round(final_bpm * 2.0) / 2.0) < 0.08:
        final_bpm = round(final_bpm * 2.0) / 2.0
    else:
        final_bpm = round(final_bpm, 2)

    # Rebuild consistent beat & downbeat grids when oct_mult == 2.0 or half-time gaps existed
    target_ib = 60.0 / final_bpm
    if oct_mult == 2.0 or len(short_mode) >= 0.20 * len(ib):
        # Densify beats: wherever consecutive beats are ~2*target_ib apart, insert exact midpoint!
        dense = [float(beats[0])]
        for b in beats[1:]:
            prev = dense[-1]
            dt = float(b) - prev
            if 1.65 * target_ib <= dt <= 2.35 * target_ib:
                dense.append(prev + 0.5 * dt)
            dense.append(float(b))
        beats_out = np.array(dense, dtype=np.float64)
    else:
        beats_out = beats.copy()

    # Ensure downbeats are spaced ~4 beats (at final_bpm) apart
    bar_sec = 4.0 * target_ib
    if len(downbeats) >= 2:
        med_db = float(np.median(np.diff(downbeats)))
        if 1.65 * bar_sec <= med_db <= 2.35 * bar_sec:
            # Downbeats were at half-time (every 8 beats at doubled BPM) -> insert mid-bar downbeats!
            dense_db = [float(downbeats[0])]
            for db in downbeats[1:]:
                prev = dense_db[-1]
                dt = float(db) - prev
                if 1.65 * bar_sec <= dt <= 2.35 * bar_sec:
                    dense_db.append(prev + 0.5 * dt)
                dense_db.append(float(db))
            downbeats_out = np.array(dense_db, dtype=np.float64)
        else:
            downbeats_out = downbeats.copy()
    else:
        downbeats_out = beats_out[::4]

    # Honest BPM confidence in [0.0, 1.0]
    iqr_score = float(np.clip(1.0 - (iqr_ratio / 0.12), 0.0, 1.0))
    bpb_score = float(np.clip(1.0 - (bpb_err / 1.0), 0.0, 1.0))
    inlier_frac = float(np.mean(inlier_mask))
    ac_best = max(ac_scores.get(hyps["1.0"], 0.0), ac_scores.get(hyps["2.0"], 0.0), ac_scores.get(hyps["0.5"], 0.0))
    ac_score = float(np.clip(ac_best / 0.35, 0.25, 1.0))
    confidence = round(float(np.clip(0.45 * iqr_score + 0.25 * bpb_score + 0.15 * inlier_frac + 0.15 * ac_score, 0.05, 0.99)), 3)

    return final_bpm, confidence, beats_out, downbeats_out


def detect_key_camelot(mono: np.ndarray, sr: int) -> tuple[str, str]:
    """Krumhansl-Schmuckler key & Camelot detection over the harmonic center [15%..85%] of the track."""
    n = len(mono)
    if n < sr * 2:
        return "C major", "8B"
    s0 = int(0.15 * n)
    s1 = int(0.85 * n)
    seg = mono[s0:s1]
    # Cap at 90s for fast analysis (<0.12s)
    if len(seg) > sr * 90:
        mid = len(seg) // 2
        seg = seg[mid - sr * 45 : mid + sr * 45]

    import librosa
    chroma = librosa.feature.chroma_stft(y=seg, sr=sr, n_fft=4096, hop_length=2048)
    profile = np.mean(chroma, axis=1).astype(np.float64)
    if np.std(profile) < 1e-8:
        return "C major", "8B"
    profile = (profile - profile.mean()) / (profile.std() + 1e-12)

    best_corr = -2.0
    best_name = "C major"
    best_cam = "8B"
    for pc in range(12):
        # Major rotated so tonic is at pc
        maj_rot = np.roll(KS_MAJOR, pc)
        c_maj = float(np.dot(profile, maj_rot)) / 12.0
        if c_maj > best_corr:
            best_corr = c_maj
            best_name = f"{NOTE_NAMES[pc]} major"
            best_cam = CAMELOT_MAJOR[pc]
        min_rot = np.roll(KS_MINOR, pc)
        c_min = float(np.dot(profile, min_rot)) / 12.0
        if c_min > best_corr:
            best_corr = c_min
            best_name = f"{NOTE_NAMES[pc]} minor"
            best_cam = CAMELOT_MINOR[pc]
    return best_name, best_cam


def compute_8bar_sections(
    mono: np.ndarray,
    sr: int,
    downbeats: np.ndarray,
    duration: float,
) -> list[dict]:
    """
    Compute per-bar loudness (LUFS proxy), sub-150Hz energy, vocal-band presence ratio,
    and 8-bar snapped section boundaries with `energy_jump` and `is_drop` flags!
    """
    if len(downbeats) < 4:
        return []

    # Filter banks once over full track (fast vectorized scipy sosfilt!)
    sos_sub = sig.butter(4, 150.0, btype="low", fs=sr, output="sos")
    sos_voc = sig.butter(3, [300.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_k = sig.butter(2, 60.0, btype="high", fs=sr, output="sos")

    y_sub = sig.sosfilt(sos_sub, mono)
    y_voc = sig.sosfilt(sos_voc, mono)
    y_k = sig.sosfilt(sos_k, mono)

    n = len(mono)
    n_bars = len(downbeats) - 1
    bar_lufs = np.zeros(n_bars, dtype=np.float64)
    bar_sub = np.zeros(n_bars, dtype=np.float64)
    bar_voc_ratio = np.zeros(n_bars, dtype=np.float64)

    for i in range(n_bars):
        i0 = max(0, min(n - 1, int(round(downbeats[i] * sr))))
        i1 = max(i0 + 1, min(n, int(round(downbeats[i + 1] * sr))))
        seg_full = mono[i0:i1]
        seg_k = y_k[i0:i1]
        seg_sub = y_sub[i0:i1]
        seg_voc = y_voc[i0:i1]

        p_k = float(np.mean(seg_k * seg_k)) + 1e-12
        p_full = float(np.mean(seg_full * seg_full)) + 1e-12
        p_sub = float(np.mean(seg_sub * seg_sub)) + 1e-12
        p_voc = float(np.mean(seg_voc * seg_voc)) + 1e-12

        # Stereo-equivalent K-weighted LUFS approx (+3 dB for 2 channels)
        bar_lufs[i] = -0.691 + 10.0 * np.log10(2.0 * p_k)
        bar_sub[i] = 10.0 * np.log10(p_sub)
        bar_voc_ratio[i] = float(np.clip(np.sqrt(p_voc / p_full), 0.0, 1.0))

    # Find optimal 8-bar phrase phase offset (0..7) maximizing cumulative loudness + sub energy contrast
    best_phase = 0
    best_score = -1e9
    for ph in range(min(8, max(1, n_bars))):
        idxs = list(range(ph, n_bars, 8))
        score = 0.0
        for bi in idxs:
            if bi >= 2 and bi + 2 <= n_bars:
                prev_lu = float(np.mean(bar_lufs[max(0, bi - 2) : bi]))
                next_lu = float(np.mean(bar_lufs[bi : min(n_bars, bi + 2)]))
                prev_sub = float(np.mean(bar_sub[max(0, bi - 2) : bi]))
                next_sub = float(np.mean(bar_sub[bi : min(n_bars, bi + 2)]))
                score += abs(next_lu - prev_lu) + 0.35 * abs(next_sub - prev_sub)
        if score > best_score:
            best_score = score
            best_phase = ph

    # Track-wide loudness reference for drop/chorus identification
    active_lufs = bar_lufs[bar_lufs > -40.0]
    p55_lufs = float(np.percentile(active_lufs, 55)) if len(active_lufs) >= 4 else -15.0
    p65_lufs = float(np.percentile(active_lufs, 65)) if len(active_lufs) >= 4 else -13.5
    active_sub = bar_sub[bar_sub > -50.0]
    p45_sub = float(np.percentile(active_sub, 45)) if len(active_sub) >= 4 else -24.0

    sections = []
    # Step every 8 bars (or 4 bars if very short track)
    step = 8 if n_bars >= 16 else 4
    for bi in range(best_phase, n_bars, step):
        t_sec = float(downbeats[bi])
        if t_sec < 0.0 or t_sec >= duration - 2.0:
            continue
        # 2-bar average at section entry for stable loudness/sub/vocal reading
        j1 = min(n_bars, bi + 2)
        lu = float(np.mean(bar_lufs[bi:j1]))
        sb = float(np.mean(bar_sub[bi:j1]))
        vr = float(np.mean(bar_voc_ratio[bi:j1]))
        if bi >= 2:
            prev_lu = float(np.mean(bar_lufs[bi - 2 : bi]))
            prev_sb = float(np.mean(bar_sub[bi - 2 : bi]))
            e_jump = (lu - prev_lu) + 0.25 * (sb - prev_sb)
        else:
            e_jump = 0.0

        is_drop = bool((lu >= p55_lufs and sb >= p45_sub) and (e_jump >= 0.8 or lu >= p65_lufs))
        sections.append({
            "t": round(t_sec, 4),
            "bar_idx": int(bi),
            "lufs": round(lu, 2),
            "sub150_db": round(sb, 2),
            "vocal_ratio": round(vr, 3),
            "energy_jump": round(e_jump, 2),
            "is_drop": is_drop,
        })

    # Ensure there is always a strong drop/chorus marked in the early half (t <= min(0.55*dur, dur-55))
    early_cap = min(0.58 * duration, max(20.0, duration - 55.0))
    early_secs = [s for s in sections if 6.0 <= s["t"] <= early_cap]
    if early_secs and not any(s["is_drop"] for s in early_secs):
        best_early = max(early_secs, key=lambda s: s["lufs"] + 0.35 * s["sub150_db"] + 0.5 * max(0.0, s["energy_jump"]))
        best_early["is_drop"] = True
    if sections and not any(s["is_drop"] for s in sections):
        best_s = max(sections, key=lambda s: s["lufs"] + 0.3 * s["sub150_db"] + 0.5 * max(0.0, s["energy_jump"]))
        best_s["is_drop"] = True

    return sections


class ResidentStemEngine:
    def __init__(self):
        t0 = time.time()
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.use_bf16 = self.device.type == "mps"
        WORKER_TMP_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Load Beat This! (final0) permanently on MPS
        t_bt0 = time.time()
        from beat_this.inference import File2Beats
        self.beat_this = File2Beats(
            checkpoint_path="final0",
            device="mps" if self.device.type == "mps" else "cpu",
            dbn=False,
        )
        t_bt = time.time() - t_bt0

        # 2. Load BS-RoFormer-1296 once into VRAM
        t_rof0 = time.time()
        from audio_separator.separator import Separator
        sep = Separator(
            output_dir=str(WORKER_TMP_DIR),
            output_format="WAV",
            log_level=logging.WARNING,
            mdxc_params={"batch_size": 8, "overlap": 1},
        )
        sep.load_model("model_bs_roformer_ep_368_sdr_12.9628.ckpt")
        mi = sep.model_instance
        self.chunk_size = int(mi.model_data["audio"]["chunk_size"])  # 352800 (8.0s)
        self.roformer = mi.model_run.eval()
        if self.use_bf16:
            self.roformer = self.roformer.to(device=self.device, dtype=torch.bfloat16)
        else:
            self.roformer = self.roformer.to(self.device)
        t_rof = time.time() - t_rof0

        # 3. Load htdemucs_ft (4-bag) once into VRAM
        t1 = time.time()
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        self.apply_model = apply_model
        self.demucs = get_model("htdemucs_ft").to(self.device).eval()
        self.demucs_sources = list(self.demucs.sources)  # ['drums', 'bass', 'other', 'vocals']
        t_dem = time.time() - t1

        # 4. Warmup Metal shaders on tiny dummy tensors so first live request has ZERO JIT stall!
        t2 = time.time()
        with torch.no_grad():
            dummy_r = torch.zeros((1, 2, self.chunk_size), device=self.device, dtype=torch.bfloat16 if self.use_bf16 else torch.float32)
            _ = self.roformer(dummy_r)
            dummy_d = torch.zeros((1, 2, SR * 4), device=self.device, dtype=torch.float32)
            if self.device.type == "mps":
                with torch.autocast("mps", dtype=torch.float16):
                    _ = self.apply_model(self.demucs, dummy_d, shifts=0, split=True, overlap=0.1, progress=False)
                torch.mps.synchronize()
            else:
                _ = self.apply_model(self.demucs, dummy_d, shifts=0, split=True, overlap=0.1, progress=False)
        log(
            f"READY on {self.device} (beat_this={t_bt:.2f}s, roformer={t_rof:.2f}s, "
            f"htdemucs_ft={t_dem:.2f}s, warmup={time.time()-t2:.2f}s, total={time.time()-t0:.2f}s)"
        )

    def analyze_track(self, audio_path: str) -> dict:
        """Full verified track analysis: Beat This! + tempo validation + Camelot key + 8-bar sections."""
        t0 = time.time()
        p = Path(audio_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"track not found: {audio_path}")

        content_hash = audio_content_hash(p)
        beats_raw, downbeats_raw = self.beat_this(str(p))
        mono, sr, duration = load_mono_fast(p, target_sr=22050)

        bpm, bpm_conf, beats, downbeats = validate_tempo_and_grid(
            beats_raw, downbeats_raw, mono, sr
        )
        key_name, camelot = detect_key_camelot(mono, sr)
        sections = compute_8bar_sections(mono, sr, downbeats, duration)
        features = mf.extract_track_and_section_features(mono, sr, bpm, beats, downbeats, sections)

        elapsed = time.time() - t0
        log(
            f"analyze {p.name}: bpm={bpm:.2f} (conf={bpm_conf:.2f}), key={key_name} ({camelot}), "
            f"beats={len(beats)}, db={len(downbeats)}, sections={len(sections)}, lufs={features['energy_lufs']:.1f} in {elapsed:.2f}s"
        )
        return {
            "ok": True,
            "content_hash": content_hash,
            "canonical_path": str(p),
            "duration": round(duration, 4),
            "bpm": bpm,
            "bpm_confidence": bpm_conf,
            "key_name": key_name,
            "camelot": camelot,
            "beats": [round(float(x), 4) for x in beats],
            "downbeats": [round(float(x), 4) for x in downbeats],
            "sections": sections,
            "features": features,
            "elapsed_sec": round(elapsed, 3),
        }

    def run_roformer(self, stereo_f32: np.ndarray, req: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """Zero-bleed BS-RoFormer-1296 vocal separation in native BF16 with raised-cosine overlap-add."""
        n_frames = stereo_f32.shape[0]
        cs = self.chunk_size  # 352800 (8.0s)
        x = stereo_f32.T  # (2, N)

        if n_frames <= cs:
            starts = [0]
        else:
            min_ov = int(1.0 * SR)
            n_chunks = max(2, int(np.ceil((n_frames - min_ov) / (cs - min_ov))))
            starts = [int(round(i * (n_frames - cs) / (n_chunks - 1))) for i in range(n_chunks)]

        chunks = []
        for s in starts:
            c = x[:, s : s + cs]
            if c.shape[1] < cs:
                c = np.pad(c, ((0, 0), (0, cs - c.shape[1])))
            chunks.append(c)

        if is_cancelled(req):
            return None

        dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        outs = []
        with torch.no_grad():
            for i in range(0, len(chunks), 4):
                if is_cancelled(req):
                    return None
                sub = np.stack(chunks[i : i + 4])  # (B, 2, cs)
                inp = torch.from_numpy(sub).to(device=self.device, dtype=dtype)
                y = self.roformer(inp).float().cpu().numpy()
                outs.append(y)
        pred = np.concatenate(outs, axis=0)  # (K, 2, cs)

        acc = np.zeros((2, n_frames), dtype=np.float32)
        wsum = np.zeros((1, n_frames), dtype=np.float32)
        fade = int(0.75 * SR)
        base_w = np.ones(cs, dtype=np.float32)
        if len(starts) > 1 and fade * 2 < cs:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
            base_w[:fade] = ramp
            base_w[-fade:] = ramp[::-1]

        for idx, s in enumerate(starts):
            w = base_w.copy()
            if idx == 0:
                w[:fade] = 1.0
            if idx == len(starts) - 1:
                w[-fade:] = 1.0
            end = min(n_frames, s + cs)
            L = end - s
            acc[:, s:end] += pred[idx, :, :L] * w[:L]
            wsum[:, s:end] += w[:L]

        voc = (acc / np.maximum(wsum, 1e-6)).T.astype(np.float32)
        if not np.isfinite(voc).all():
            voc = np.nan_to_num(voc, nan=0.0, posinf=0.0, neginf=0.0)
        inst = (stereo_f32 - voc).astype(np.float32)
        return voc, inst

    def run_demucs_on_inst(self, inst_f32: np.ndarray) -> dict[str, np.ndarray]:
        """Run htdemucs_ft on clean BS-RoFormer instrumental ONLY -> drums, bass, other."""
        n_frames = inst_f32.shape[0]
        mix_t = torch.from_numpy(inst_f32.T.copy()).unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.device.type == "mps":
                with torch.autocast("mps", dtype=torch.float16):
                    out = self.apply_model(self.demucs, mix_t, shifts=0, split=True, overlap=0.1, progress=False)
                torch.mps.synchronize()
            else:
                out = self.apply_model(self.demucs, mix_t, shifts=0, split=True, overlap=0.1, progress=False)
        out_np = out[0].float().cpu().numpy()
        res = {}
        for name in ("drums", "bass", "other"):
            idx = self.demucs_sources.index(name)
            arr = out_np[idx].T[:n_frames].astype(np.float32)
            if not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            res[name] = arr
        return res


def atomic_write_f32(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(path.suffix + ".tmp")
    np.ascontiguousarray(arr, dtype=np.float32).tofile(str(tmp))
    os.replace(str(tmp), str(path))


def main():
    engine = ResidentStemEngine()
    sys.stdout.write(json.dumps({"event": "ready", "device": str(engine.device), "beat_this": True}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                resp = {"ok": True, "cmd": "ping", "beat_this": True}
            elif cmd == "analyze":
                resp = engine.analyze_track(req["path"])
            elif cmd == "sep_vocals":
                t0 = time.time()
                in_path = Path(req["in_f32"])
                out_voc = Path(req["out_voc_f32"])
                n_frames = int(req["n_frames"])
                raw = np.fromfile(str(in_path), dtype=np.float32).reshape(n_frames, 2)
                res = engine.run_roformer(raw, req)
                if res is None:
                    resp = {"ok": False, "cancelled": True}
                else:
                    voc, _ = res
                    out_voc.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_f32(out_voc, voc)
                    resp = {"ok": True, "elapsed_sec": round(time.time() - t0, 3), "out_voc_f32": str(out_voc)}
            elif cmd == "sep_b_stems":
                t0 = time.time()
                in_path = Path(req["in_f32"])
                out_dir = Path(req["out_dir"])
                n_frames = int(req["n_frames"])
                raw = np.fromfile(str(in_path), dtype=np.float32).reshape(n_frames, 2)
                res = engine.run_roformer(raw, req)
                if res is None or is_cancelled(req):
                    resp = {"ok": False, "cancelled": True}
                else:
                    voc, inst = res
                    t_rof = time.time() - t0
                    t1 = time.time()
                    stems = engine.run_demucs_on_inst(inst)
                    if is_cancelled(req):
                        resp = {"ok": False, "cancelled": True}
                    else:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        atomic_write_f32(out_dir / "vocals.f32", voc)
                        atomic_write_f32(out_dir / "drums.f32", stems["drums"])
                        atomic_write_f32(out_dir / "bass.f32", stems["bass"])
                        atomic_write_f32(out_dir / "other.f32", stems["other"])
                        resp = {
                            "ok": True,
                            "roformer_sec": round(t_rof, 3),
                            "demucs_sec": round(time.time() - t1, 3),
                            "elapsed_sec": round(time.time() - t0, 3),
                            "out_dir": str(out_dir),
                        }
            else:
                resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
        except Exception as e:
            log(f"Error handling request: {e}")
            resp = {"ok": False, "error": str(e)}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
