#!/usr/bin/env python3
"""
End-to-end BEFORE/AFTER benchmark for ai-copilot-rs POST /api/prepare.
Runs an isolated scratch ai-copilot-rs on port 8796 (never touches :8790/:8792 or Mixxx).
Measures:
  1. True COLD prepare (no stems, no bridge)
  2. STEM-WARM prepare (stems on disk, no bridge -> isolates decode + RubberBand + DSP + gate)
  3. BRIDGE-WARM prepare (bridge cached -> isolates cache hit latency)
  4. Realistic Mixxx click flow (GET /api/suggest -> wait -> POST /api/prepare with a_t0, b_t0, current_pos_sec)
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

AI_DJ_ROOT = Path(os.environ.get("AI_DJ_ROOT", str(Path.home() / "Library/Application Support/AI-DJ")))
BRIDGES_DIR = AI_DJ_ROOT / "bridges"
STEMS_DIR = AI_DJ_ROOT / "stems"
COPILOT_BIN = Path(__file__).resolve().parents[1] / "target/release/ai-copilot-rs"

# Provide benchmark track pairs via BENCH_PAIRS_JSON (path to a JSON list of [label, track_a, track_b]).
def _load_pairs() -> list[tuple[str, str, str]]:
    cfg = os.environ.get("BENCH_PAIRS_JSON", "").strip()
    if cfg and Path(cfg).is_file():
        raw = json.loads(Path(cfg).read_text(encoding="utf-8"))
        return [(str(x[0]), str(x[1]), str(x[2])) for x in raw]
    return []

PAIRS = _load_pairs()


def audio_content_hash(path: Path) -> str:
    st = path.stat()
    file_size = st.st_size
    h = hashlib.sha256()
    h.update(struct.pack("<Q", file_size))
    with path.open("rb") as f:
        h.update(f.read(min(file_size, 1024 * 1024)))
        tail_len = min(file_size, 256 * 1024)
        if file_size > 0 and tail_len > 0:
            f.seek(max(0, file_size - tail_len))
            h.update(f.read(tail_len))
    return h.hexdigest()


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict, float]:
    t0 = time.perf_counter()
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, body, (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return e.code, body, (time.perf_counter() - t0) * 1000.0


def backup_and_clear(paths: list[Path], backup_dir: Path, clear_stems: bool = True, clear_bridges: bool = True):
    hashes = {audio_content_hash(p)[:16] for p in paths if p.exists()}
    full_hashes = {audio_content_hash(p) for p in paths if p.exists()}
    moved = []

    if clear_stems and STEMS_DIR.exists():
        for entry in list(STEMS_DIR.iterdir()):
            if any(h in entry.name for h in hashes):
                dst = backup_dir / "stems" / entry.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(entry), str(dst))
                moved.append((entry, dst))
        stems_cache = AI_DJ_ROOT / "stems_cache"
        if stems_cache.exists():
            for entry in list(stems_cache.iterdir()):
                if any(h in entry.name for h in hashes):
                    dst = backup_dir / "stems_cache" / entry.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(entry), str(dst))
                    moved.append((entry, dst))

    if clear_bridges and BRIDGES_DIR.exists():
        for jp in list(BRIDGES_DIR.glob("*.json")):
            if jp.name.endswith(".plan.json") or jp.name.endswith(".verdict.json"):
                continue
            try:
                meta = json.loads(jp.read_text())
            except Exception:
                continue
            a_p = meta.get("a_path", "")
            b_p = meta.get("b_path", "")
            if a_p in [str(p) for p in paths] and b_p in [str(p) for p in paths]:
                key = jp.stem
                for ext in (".json", ".wav", ".plan.json", ".verdict.json"):
                    f = BRIDGES_DIR / f"{key}{ext}"
                    if f.exists():
                        dst = backup_dir / "bridges" / f.name
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(f), str(dst))
                        moved.append((f, dst))
    return moved


def clear_bridge_key(key: str):
    for ext in (".json", ".wav", ".plan.json", ".verdict.json"):
        f = BRIDGES_DIR / f"{key}{ext}"
        if f.exists():
            f.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--gpu-sock", default=os.environ.get("AI_DJ_GPU_SOCK", "/tmp/ai-dj-gpu-worker.sock"))
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--save-wavs-dir", default="")
    args = parser.parse_args()

    log_file = Path(f"/tmp/ai-copilot-bench-{args.port}.log")
    env = os.environ.copy()
    env["AI_DJ_GPU_SOCK"] = args.gpu_sock

    proc = subprocess.Popen(
        [str(COPILOT_BIN), "--port", str(args.port)],
        stdout=subprocess.DEVNULL,
        stderr=open(log_file, "w"),
        env=env,
    )
    base_url = f"http://127.0.0.1:{args.port}"
    backup_dir = Path(tempfile.mkdtemp(prefix="aidj_bench_bak_"))
    all_paths = [Path(p) for _, a, b in PAIRS for p in (a, b)]
    moved = []

    try:
        # Wait for health + gpu_worker_ready
        for _ in range(100):
            try:
                st, h, _ = http_json(f"{base_url}/api/health", timeout=2.0)
                if st == 200 and h.get("ok") and h.get("gpu_worker_ready"):
                    print(f"[{args.label}] Scratch server ready on :{args.port} (analyzed={h.get('analyzed_tracks')}, gpu_ready={h.get('gpu_worker_ready')})")
                    break
            except Exception:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("Scratch server failed to become ready")

        moved = backup_and_clear(all_paths, backup_dir, clear_stems=True, clear_bridges=True)
        print(f"[{args.label}] Cleared {len(moved)} cached files/dirs for true cold test")

        results = []
        for name, a_path, b_path in PAIRS:
            print(f"\n=== {name} ===")
            # 1. TRUE COLD
            st, r_cold, cold_ms = http_json(
                f"{base_url}/api/prepare",
                {"a_path": a_path, "b_path": b_path},
            )
            key = r_cold.get("key", "")
            print(f"  COLD      : {cold_ms:7.1f} ms (build_ms={r_cold.get('build_ms')}) status={st} type={r_cold.get('transition_type')} gate={r_cold.get('gate_passed')} key={key} summary={r_cold.get('gate_summary')}")

            if args.save_wavs_dir and r_cold.get("bridge_path"):
                out_dir = Path(args.save_wavs_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                safe = name.replace(" ", "_").replace("->", "to").replace("'", "").replace("(", "").replace(")", "")
                shutil.copy2(r_cold["bridge_path"], out_dir / f"{args.label}_{safe}.wav")
                if r_cold.get("verdict_path") and Path(r_cold["verdict_path"]).exists():
                    shutil.copy2(r_cold["verdict_path"], out_dir / f"{args.label}_{safe}.verdict.json")

            # 2. BRIDGE-WARM (immediately re-query same pair!)
            st2, r_warm, warm_ms = http_json(
                f"{base_url}/api/prepare",
                {"a_path": a_path, "b_path": b_path},
            )
            print(f"  BRIDGE-WRM: {warm_ms:7.1f} ms (build_ms={r_warm.get('build_ms')}) status={st2} type={r_warm.get('transition_type')} gate={r_warm.get('gate_passed')}")

            # 3. STEM-WARM (remove bridge files only, keep stems on disk + RAM caches!)
            if key:
                clear_bridge_key(key)
            # Clear in-memory status by using a fresh request? Note: get_bridge_status doesn't short-circuit prepare_bridge; prepare_bridge checks disk!
            st3, r_stem, stem_ms = http_json(
                f"{base_url}/api/prepare",
                {"a_path": a_path, "b_path": b_path},
            )
            print(f"  STEM-WARM : {stem_ms:7.1f} ms (build_ms={r_stem.get('build_ms')}) status={st3} type={r_stem.get('transition_type')} gate={r_stem.get('gate_passed')}")

            results.append({
                "pair": name,
                "cold_ms": round(cold_ms, 1),
                "cold_build_ms": r_cold.get("build_ms"),
                "stem_warm_ms": round(stem_ms, 1),
                "bridge_warm_ms": round(warm_ms, 2),
                "transition_type": r_cold.get("transition_type"),
                "gate_passed": r_cold.get("gate_passed"),
                "gate_summary": r_cold.get("gate_summary"),
                "key": key,
                "a_t0": r_cold.get("a_t0"),
                "b_t_post": r_cold.get("b_t_post"),
            })

        # 4. Realistic Mixxx suggest -> prewarm -> click flow on Wasted -> GUMMO
        print("\n=== Mixxx Click Flow (Wasted -> GUMMO with a_t0, b_t0, current_pos_sec) ===")
        qs = urllib.parse.urlencode({"path": PAIRS[0][1]})
        st_s, sug_resp, sug_ms = http_json(f"{base_url}/api/suggest?{qs}")
        gummo_sug = next((s for s in sug_resp.get("suggestions", []) if "GUMMO" in s.get("b_path", "")), None)
        print(f"  /api/suggest: {sug_ms:.1f} ms, found GUMMO={gummo_sug is not None}, total_sugs={len(sug_resp.get('suggestions', []))}")
        if gummo_sug:
            # First wait up to 15s for background prewarm to finish (simulating user listening to Deck 1)
            t_pw0 = time.perf_counter()
            for _ in range(150):
                _, h, _ = http_json(f"{base_url}/api/health", timeout=2.0)
                if h.get("prewarm_queued", 0) == 0:
                    time.sleep(0.5)
                    break
                time.sleep(0.1)
            pw_wait_ms = (time.perf_counter() - t_pw0) * 1000.0
            st_c, r_click, click_ms = http_json(
                f"{base_url}/api/prepare",
                {
                    "a_path": PAIRS[0][1],
                    "b_path": gummo_sug["b_path"],
                    "a_t0": gummo_sug["a_t0"],
                    "b_t0": gummo_sug["b_t0"],
                    "current_pos_sec": 12.5,
                },
            )
            print(f"  CLICK (after {pw_wait_ms:.0f}ms prewarm): {click_ms:7.2f} ms (build_ms={r_click.get('build_ms')}) type={r_click.get('transition_type')} gate={r_click.get('gate_passed')} key={r_click.get('key')}")

            # Also test clicking an UNCACHED bridge with stems warm (clear the clicked key, re-click immediately!)
            if r_click.get("key"):
                clear_bridge_key(r_click["key"])
            st_c2, r_click2, click2_ms = http_json(
                f"{base_url}/api/prepare",
                {
                    "a_path": PAIRS[0][1],
                    "b_path": gummo_sug["b_path"],
                    "a_t0": gummo_sug["a_t0"],
                    "b_t0": gummo_sug["b_t0"],
                    "current_pos_sec": 12.5,
                },
            )
            print(f"  CLICK (0ms uncached bridge, stem-warm): {click2_ms:7.1f} ms (build_ms={r_click2.get('build_ms')}) type={r_click2.get('transition_type')} gate={r_click2.get('gate_passed')} key={r_click2.get('key')}")

        out_json = Path(f"/tmp/bench_{args.label}.json")
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved results to {out_json}")
        print("\n--- Scratch server log ---")
        print(log_file.read_text()[-2500:])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        # Restore original files only if not already regenerated
        for orig, bak in moved:
            if not orig.exists() and bak.exists():
                orig.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(bak), str(orig))
        shutil.rmtree(backup_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
