#!/tmp/dj-ml-venv/bin/python
"""
Fast Parallel Backfill of Deep Musical Compatibility Features (`track_features` table)
into `$AI_DJ_ROOT/analysis.sqlite` (default `~/Library/Application Support/AI-DJ/analysis.sqlite`).

Uses all available Apple Silicon CPU cores to extract vibe/timbre/groove/local-chroma/
pre-drop features for every track already in `track_analysis` (~20-35s for 1,003 tracks).

Usage:
  ./enrich_library_features.py --workers 12
  ./enrich_library_features.py --limit 10 --dry-run
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_stem_worker as gw
import musical_features as mf

AI_DJ_ROOT = Path(os.environ.get("AI_DJ_ROOT", str(Path.home() / "Library/Application Support/AI-DJ")))
ANALYSIS_DB = AI_DJ_ROOT / "analysis.sqlite"
FEATURE_SCHEMA_VERSION = 1


def init_features_table(con: sqlite3.Connection) -> None:
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS track_features (
            content_hash TEXT PRIMARY KEY,
            schema_version INTEGER NOT NULL,
            energy_lufs REAL NOT NULL,
            sub_ratio REAL NOT NULL,
            brightness_hz REAL NOT NULL,
            rolloff_hz REAL NOT NULL,
            flatness REAL NOT NULL,
            perc_ratio REAL NOT NULL,
            dynamic_range_db REAL NOT NULL,
            onset_density REAL NOT NULL,
            half_time_score REAL NOT NULL,
            groove_hist_json TEXT NOT NULL,
            vibe_vec_json TEXT NOT NULL,
            section_features_json TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    con.commit()


def process_one(row: tuple) -> tuple[str, dict | None, str | None]:
    content_hash, canonical_path, bpm, beats_json, downbeats_json, sections_json = row
    p = Path(canonical_path)
    if not p.exists():
        return content_hash, None, f"missing file: {canonical_path}"
    try:
        mono, sr, _dur = gw.load_mono_fast(p, target_sr=22050)
        beats = json.loads(beats_json) if beats_json else []
        downbeats = json.loads(downbeats_json) if downbeats_json else []
        sections = json.loads(sections_json) if sections_json else []
        feats = mf.extract_track_and_section_features(mono, sr, float(bpm), beats, downbeats, sections)
        return content_hash, feats, None
    except Exception as e:
        return content_hash, None, str(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="0 = all missing")
    ap.add_argument("--force", action="store_true", help="Recompute even if already present")
    args = ap.parse_args()

    con = sqlite3.connect(str(ANALYSIS_DB), timeout=30.0)
    init_features_table(con)

    existing = set()
    if not args.force:
        existing = {
            r[0]
            for r in con.execute(
                "SELECT content_hash FROM track_features WHERE schema_version = ?",
                (FEATURE_SCHEMA_VERSION,),
            ).fetchall()
        }

    all_rows = con.execute(
        """
        SELECT content_hash, canonical_path, bpm, beats_json, downbeats_json, sections_json
        FROM track_analysis
        """
    ).fetchall()

    todo = [r for r in all_rows if r[0] not in existing]
    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"[enrich] {len(all_rows)} tracks in analysis.sqlite, {len(existing)} already have v{FEATURE_SCHEMA_VERSION} features, {len(todo)} to compute (workers={args.workers})",
        flush=True,
    )
    if not todo:
        return

    t0 = time.time()
    ok = 0
    fail = 0
    batch = []

    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for idx, (chash, feats, err) in enumerate(ex.map(process_one, todo, chunksize=4), 1):
            if err or feats is None:
                fail += 1
                if fail <= 15:
                    print(f"[enrich] WARN ({idx}/{len(todo)}): {err}", flush=True)
                continue
            now_ts = int(time.time())
            batch.append((
                chash,
                FEATURE_SCHEMA_VERSION,
                feats["energy_lufs"],
                feats["sub_ratio"],
                feats["brightness_hz"],
                feats["rolloff_hz"],
                feats["flatness"],
                feats["perc_ratio"],
                feats["dynamic_range_db"],
                feats["onset_density"],
                feats["half_time_score"],
                json.dumps(feats["groove_hist"]),
                json.dumps(feats["vibe_vec"]),
                json.dumps(feats["section_features"]),
                now_ts,
            ))
            ok += 1
            if len(batch) >= 50:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO track_features (
                        content_hash, schema_version, energy_lufs, sub_ratio,
                        brightness_hz, rolloff_hz, flatness, perc_ratio,
                        dynamic_range_db, onset_density, half_time_score,
                        groove_hist_json, vibe_vec_json, section_features_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    batch,
                )
                con.commit()
                batch.clear()
                dt = time.time() - t0
                rate = ok / max(dt, 0.1)
                print(
                    f"[enrich] {ok}/{len(todo)} done ({rate:.1f} tracks/s, {dt:.1f}s elapsed, fail={fail})",
                    flush=True,
                )

    if batch:
        con.executemany(
            """
            INSERT OR REPLACE INTO track_features (
                content_hash, schema_version, energy_lufs, sub_ratio,
                brightness_hz, rolloff_hz, flatness, perc_ratio,
                dynamic_range_db, onset_density, half_time_score,
                groove_hist_json, vibe_vec_json, section_features_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
        con.commit()

    total = con.execute("SELECT COUNT(*) FROM track_features").fetchone()[0]
    print(
        f"[enrich] Finished: {ok} ok, {fail} fail in {time.time() - t0:.1f}s (total track_features rows: {total})",
        flush=True,
    )


if __name__ == "__main__":
    main()
