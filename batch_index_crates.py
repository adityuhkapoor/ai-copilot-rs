#!/tmp/dj-ml-venv/bin/python
"""
Resumable Priority Batch Indexer for AI-DJ analysis.sqlite.
Queries Mixxx DB for optional `--playlist` names, optional `--dir` folders,
and top played tracks ordered by `timesplayed DESC`, and populates
`$AI_DJ_ROOT/analysis.sqlite` (default `~/Library/Application Support/AI-DJ/analysis.sqlite`)
with Beat This! beats/downbeats, validated BPM + confidence, Camelot key, and 8-bar sections.

Usage:
  ./batch_index_crates.py --limit 60
  ./batch_index_crates.py --playlist "My Crate" --dir ~/Music/Crates --limit 0 --reload-url http://127.0.0.1:8790/api/reload_store
"""
import argparse
import json
import os
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_stem_worker as gw

AI_DJ_ROOT = Path(os.environ.get("AI_DJ_ROOT", str(Path.home() / "Library/Application Support/AI-DJ")))
ANALYSIS_DB = AI_DJ_ROOT / "analysis.sqlite"
MIXXX_DB = Path(
    os.environ.get(
        "MIXXX_DB_PATH",
        str(Path.home() / "Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx/mixxxdb.sqlite"),
    )
)

AUDIO_EXTS = {".flac", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".aiff", ".aif"}


def init_db() -> sqlite3.Connection:
    AI_DJ_ROOT.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ANALYSIS_DB), timeout=15.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS track_analysis (
            content_hash TEXT PRIMARY KEY,
            canonical_path TEXT NOT NULL,
            duration REAL NOT NULL,
            bpm REAL NOT NULL,
            bpm_confidence REAL NOT NULL,
            key_name TEXT NOT NULL,
            camelot TEXT NOT NULL,
            beats_json TEXT NOT NULL,
            downbeats_json TEXT NOT NULL,
            sections_json TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        """
    )
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_track_analysis_path ON track_analysis(canonical_path);"
    )
    con.commit()
    return con


def collect_priority_paths(
    playlists: list[str], priority_dirs: list[Path], priority_files: list[str]
) -> list[Path]:
    ordered: list[Path] = []
    seen: set[str] = set()

    def add(p_str: str):
        if not p_str:
            return
        p = Path(p_str).expanduser()
        if not p.exists() or not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            return
        rp = str(p.resolve())
        if rp not in seen:
            seen.add(rp)
            ordered.append(Path(rp))

    # 1. Explicit priority files
    for vp in priority_files:
        add(vp)

    # 2. Explicit priority directories
    for d in priority_dirs:
        d = d.expanduser()
        if d.exists():
            for f in sorted(d.iterdir()):
                add(str(f))

    # 3. Mixxx DB: optional playlists + top played tracks
    if MIXXX_DB.exists():
        try:
            mcon = sqlite3.connect(f"file:{MIXXX_DB}?mode=ro", uri=True)
            cur = mcon.cursor()
            for pname in playlists:
                for (loc,) in cur.execute(
                    """
                    SELECT tl.location
                    FROM Playlists p
                    JOIN PlaylistTracks pt ON pt.playlist_id = p.id
                    JOIN library l ON l.id = pt.track_id
                    JOIN track_locations tl ON tl.id = l.location
                    WHERE p.name = ? AND l.mixxx_deleted = 0
                    ORDER BY l.timesplayed DESC, pt.position ASC
                    """,
                    (pname,),
                ).fetchall():
                    add(loc)

            # Top played tracks across entire library
            for (loc,) in cur.execute(
                """
                SELECT tl.location
                FROM library l
                JOIN track_locations tl ON tl.id = l.location
                WHERE l.mixxx_deleted = 0 AND l.duration > 45
                ORDER BY l.timesplayed DESC, l.rating DESC
                LIMIT 600
                """
            ).fetchall():
                add(loc)
            mcon.close()
        except Exception as e:
            print(f"[batch_index] Warning querying Mixxx DB: {e}", flush=True)

    return ordered


def trigger_reload(url: str):
    if not url:
        return
    try:
        req = urllib.request.Request(url, data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=3) as _:
            pass
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60, help="Max tracks to index (0 = all)")
    ap.add_argument("--reload-url", type=str, default="", help="Optional /api/reload_store POST URL")
    ap.add_argument("--playlist", action="append", default=[], help="Mixxx playlist name(s) to prioritize")
    ap.add_argument("--dir", action="append", default=[], help="Audio directory(ies) to prioritize")
    ap.add_argument("--priority-file", action="append", default=[], help="Explicit audio file(s) to prioritize")
    args = ap.parse_args()

    con = init_db()
    existing_hashes = {
        r[0] for r in con.execute("SELECT content_hash FROM track_analysis").fetchall()
    }
    candidates = collect_priority_paths(
        args.playlist, [Path(d) for d in args.dir], args.priority_file
    )
    print(
        f"[batch_index] Collected {len(candidates)} priority tracks ({len(existing_hashes)} already in analysis.sqlite)",
        flush=True,
    )

    # Filter out already-indexed tracks by content hash (<1ms per file)
    todo: list[tuple[Path, str]] = []
    for p in candidates:
        try:
            h = gw.audio_content_hash(p)
        except Exception:
            continue
        if h not in existing_hashes:
            todo.append((p, h))
            existing_hashes.add(h)
        if args.limit > 0 and len(todo) >= args.limit:
            break

    if not todo:
        print("[batch_index] Nothing new to index — all requested tracks already verified!", flush=True)
        return

    print(f"[batch_index] Loading Beat This! (final0) on MPS for {len(todo)} tracks...", flush=True)
    import torch
    from beat_this.inference import File2Beats

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    f2b = File2Beats(checkpoint_path="final0", device=device, dbn=False)
    print(f"[batch_index] Beat This! ready on {device}. Starting analysis...", flush=True)

    t_all = time.time()
    ok_cnt = 0
    for idx, (p, content_hash) in enumerate(todo, 1):
        t0 = time.time()
        try:
            beats_raw, downbeats_raw = f2b(str(p))
            mono, sr, dur = gw.load_mono_fast(p, target_sr=22050)
            bpm, bpm_conf, beats, downbeats = gw.validate_tempo_and_grid(
                beats_raw, downbeats_raw, mono, sr
            )
            key_name, camelot = gw.detect_key_camelot(mono, sr)
            sections = gw.compute_8bar_sections(mono, sr, downbeats, dur)

            con.execute(
                """
                INSERT OR REPLACE INTO track_analysis (
                    content_hash, canonical_path, duration, bpm, bpm_confidence,
                    key_name, camelot, beats_json, downbeats_json, sections_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    content_hash,
                    str(p),
                    round(dur, 4),
                    bpm,
                    bpm_conf,
                    key_name,
                    camelot,
                    json.dumps([round(float(x), 4) for x in beats]),
                    json.dumps([round(float(x), 4) for x in downbeats]),
                    json.dumps(sections),
                    int(time.time()),
                ),
            )
            con.commit()
            ok_cnt += 1
            dt = time.time() - t0
            print(
                f"[{idx}/{len(todo)}] {p.name[:48]:48s} | {dt:.2f}s | BPM={bpm:6.2f} (c={bpm_conf:.2f}) | {camelot:3s} {key_name:10s} | secs={len(sections)}",
                flush=True,
            )
            if args.reload_url and (ok_cnt % 15 == 0):
                trigger_reload(args.reload_url)
        except Exception as e:
            print(f"[{idx}/{len(todo)}] FAILED {p.name}: {e}", flush=True)

    if args.reload_url:
        trigger_reload(args.reload_url)
    total_rows = con.execute("SELECT COUNT(*) FROM track_analysis").fetchone()[0]
    print(
        f"[batch_index] Done: indexed {ok_cnt}/{len(todo)} tracks in {time.time() - t_all:.1f}s (total in analysis.sqlite: {total_rows})",
        flush=True,
    )


if __name__ == "__main__":
    main()
