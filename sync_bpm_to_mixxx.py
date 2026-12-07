#!/usr/bin/env python3
"""Sync verified Beat This! BPMs from AI-DJ analysis.sqlite into Mixxx's mixxxdb.sqlite.

Safe, idempotent script intended to be run ONLY while Mixxx is closed (e.g. inside apply_all.sh
right after Mixxx quits). Updates `bpm`, `bpm_lock = 1`, and the `BeatGrid-2.0` protobuf blob
(`beats`, `beats_version`, `beats_sub_version`) for every track with `bpm_confidence >= 0.70`
so Mixxx decks immediately display verified BPMs (e.g. 148.15 on Trap Queen instead of 98.67).
"""

import argparse
import json
import os
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

AI_DJ_ROOT = Path(os.environ.get("AI_DJ_ROOT", str(Path.home() / "Library/Application Support/AI-DJ")))
ANALYSIS_DB = AI_DJ_ROOT / "analysis.sqlite"
MIXXX_DB = Path(
    os.environ.get(
        "MIXXX_DB_PATH",
        str(Path.home() / "Library/Containers/org.mixxx.mixxx/Data/Library/Application Support/Mixxx/mixxxdb.sqlite"),
    )
)


def is_mixxx_running() -> bool:
    try:
        res = subprocess.run(
            ["pgrep", "-x", "Mixxx"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def encode_varint(value: int) -> bytes:
    """Encode a non-negative integer as protobuf base-128 varint."""
    if value < 0:
        value = 0
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def decode_existing_first_beat_frame(blob: Optional[bytes]) -> Optional[int]:
    """Extract existing Beat.frame_position from a Mixxx BeatGrid-2.0 protobuf blob if present."""
    if not blob or len(blob) < 12:
        return None
    i = 0
    n = len(blob)
    while i < n:
        tag = blob[i]
        i += 1
        wire = tag & 0x07
        field = tag >> 3
        if wire == 2:  # length-delimited
            length = 0
            shift = 0
            while i < n:
                b = blob[i]
                i += 1
                length |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            sub = blob[i : i + length]
            i += length
            if field == 2 and len(sub) >= 2 and sub[0] == 0x08:
                # Beat.frame_position varint
                val = 0
                shift = 0
                for b in sub[1:]:
                    val |= (b & 0x7F) << shift
                    if not (b & 0x80):
                        break
                    shift += 7
                return val
        elif wire == 1:
            i += 8
        elif wire == 0:
            while i < n and (blob[i] & 0x80):
                i += 1
            i += 1
        elif wire == 5:
            i += 4
        else:
            break
    return None


def encode_beatgrid_v2(bpm: float, first_beat_frame: int) -> bytes:
    """Build exact Mixxx BeatGrid-2.0 protobuf blob:
      message BeatGridData {
        Bpm bpm = 1;           // message Bpm { double bpm = 1; }
        Beat first_beat = 2;   // message Beat { int32 frame_position = 1; }
      }
    """
    bpm_sub = b"\x09" + struct.pack("<d", float(bpm))
    beat_sub = b"\x08" + encode_varint(max(0, int(first_beat_frame)))
    return b"\x0a" + encode_varint(len(bpm_sub)) + bpm_sub + b"\x12" + encode_varint(len(beat_sub)) + beat_sub


def load_verified_analyses(analysis_db: Path, min_conf: float) -> dict[str, tuple[float, float, Optional[float]]]:
    """Return map: canonical_path (and realpath) -> (bpm, bpm_confidence, first_downbeat_sec)."""
    con = sqlite3.connect(f"file:{analysis_db}?mode=ro", uri=True)
    mapping: dict[str, tuple[float, float, Optional[float]]] = {}
    try:
        rows = con.execute(
            "SELECT canonical_path, bpm, bpm_confidence, downbeats_json, beats_json "
            "FROM track_analysis WHERE bpm_confidence >= ? AND bpm > 40.0",
            (min_conf,),
        ).fetchall()
        for cpath, bpm, conf, db_json, b_json in rows:
            first_t: Optional[float] = None
            try:
                dbs = json.loads(db_json) if db_json else []
                if dbs:
                    first_t = float(dbs[0])
                else:
                    bs = json.loads(b_json) if b_json else []
                    if bs:
                        first_t = float(bs[0])
            except Exception:
                first_t = None
            val = (round(float(bpm), 4), float(conf), first_t)
            mapping[cpath] = val
            try:
                rp = os.path.realpath(cpath)
                if rp != cpath:
                    mapping[rp] = val
            except Exception:
                pass
    finally:
        con.close()
    return mapping


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync verified AI-DJ BPMs to Mixxx database.")
    parser.add_argument("--min-confidence", type=float, default=0.70, help="Minimum bpm_confidence (default 0.70)")
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without modifying mixxxdb.sqlite")
    parser.add_argument("--force", action="store_true", help="Allow running even if Mixxx appears open (unsafe)")
    parser.add_argument("--analysis-db", type=Path, default=ANALYSIS_DB)
    parser.add_argument("--mixxx-db", type=Path, default=MIXXX_DB)
    args = parser.parse_args()

    if not args.analysis_db.exists():
        print(f"[sync_bpm_to_mixxx] ERROR: analysis DB not found: {args.analysis_db}", file=sys.stderr)
        return 1
    if not args.mixxx_db.exists():
        print(f"[sync_bpm_to_mixxx] ERROR: Mixxx DB not found: {args.mixxx_db}", file=sys.stderr)
        return 1

    if not args.dry_run and not args.force and is_mixxx_running():
        print(
            "[sync_bpm_to_mixxx] REFUSING TO RUN: Mixxx is currently running! "
            "Quit Mixxx first (or pass --dry-run to inspect).",
            file=sys.stderr,
        )
        return 2

    verified = load_verified_analyses(args.analysis_db, args.min_confidence)
    print(f"[sync_bpm_to_mixxx] Loaded {len(verified)} verified path entries (conf >= {args.min_confidence:.2f})")

    if args.dry_run:
        con = sqlite3.connect(f"file:{args.mixxx_db}?mode=ro", uri=True)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = args.mixxx_db.with_name(f"{args.mixxx_db.name}.bak.{ts}")
        shutil.copy2(args.mixxx_db, backup_path)
        print(f"[sync_bpm_to_mixxx] Created backup: {backup_path}")
        con = sqlite3.connect(str(args.mixxx_db), timeout=15.0)

    updated = 0
    already_synced = 0
    matched = 0
    sample_changes: list[str] = []

    try:
        rows = con.execute(
            "SELECT l.id, tl.location, l.bpm, l.bpm_lock, l.samplerate, l.beats, l.beats_version "
            "FROM library l JOIN track_locations tl ON l.location = tl.id "
            "WHERE l.mixxx_deleted = 0"
        ).fetchall()

        updates: list[tuple[float, int, bytes, str, str, int]] = []
        for track_id, loc, cur_bpm, cur_lock, sr, cur_beats, cur_ver in rows:
            if not loc:
                continue
            entry = verified.get(loc)
            if entry is None:
                try:
                    entry = verified.get(os.path.realpath(loc))
                except Exception:
                    entry = None
            if entry is None:
                continue

            matched += 1
            v_bpm, v_conf, first_t = entry
            sr_val = int(sr) if sr and int(sr) > 0 else 44100
            if first_t is not None and first_t >= 0.0:
                first_frame = int(round(first_t * sr_val))
            else:
                prev_frame = decode_existing_first_beat_frame(cur_beats)
                first_frame = prev_frame if prev_frame is not None else 0

            new_blob = encode_beatgrid_v2(v_bpm, first_frame)
            cur_bpm_f = float(cur_bpm) if cur_bpm is not None else 0.0
            cur_lock_i = int(cur_lock) if cur_lock is not None else 0

            if (
                abs(cur_bpm_f - v_bpm) < 0.01
                and cur_lock_i == 1
                and cur_ver == "BeatGrid-2.0"
                and cur_beats == new_blob
            ):
                already_synced += 1
                continue

            updates.append((v_bpm, 1, new_blob, "BeatGrid-2.0", "", int(track_id)))
            if len(sample_changes) < 20:
                fname = os.path.basename(loc)
                sample_changes.append(
                    f"  id={track_id:5d} | {cur_bpm_f:6.2f} -> {v_bpm:6.2f} BPM (conf={v_conf:.2f}, lock=1) | {fname}"
                )

        if not args.dry_run and updates:
            with con:
                con.executemany(
                    "UPDATE library SET bpm = ?, bpm_lock = ?, beats = ?, "
                    "beats_version = ?, beats_sub_version = ? WHERE id = ?",
                    updates,
                )
        updated = len(updates)
    finally:
        con.close()

    mode = "DRY-RUN" if args.dry_run else "APPLIED"
    print(
        f"[sync_bpm_to_mixxx] {mode}: matched={matched}, updated={updated}, already_synced={already_synced}"
    )
    if sample_changes:
        print("[sync_bpm_to_mixxx] Sample changes:")
        for line in sample_changes:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
