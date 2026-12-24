#!/usr/bin/env python3
"""Which heroes are *on screen* in the broadcast, from the player name tags.

Spectator HUD prints a name tag ("TEAM.player") above every visible hero.
OCR of the central 80%x70% of each broadcast frame (1 fps) gives the tags and
their screen positions; the tags are matched to the match's ten players
(OpenDota ``name`` / ``personaname``) and hence to hero slots.  The hero
whose tag is nearest the frame centre is what the camera is looking at.

Final per-second label (rewrites ``labels.jsonl``):
  1. ``hud_visible``     HUD-selected hero and it is on screen;
  2. ``screen_nearest``  no HUD hero on screen: visible hero nearest centre;
  3. ``hud_only``        nothing readable on screen, HUD hero readable;
  4. otherwise the previous (observer) label is kept.
``vod_screen.jsonl`` keeps the raw tags per second for auditing.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _cap():
    n = 16
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    import ocr_threads
    ocr_threads.limit(n)
    return n


_cap()
import numpy as np  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg"
PD = Path(os.environ.get("PD_ROOT", Path(__file__).resolve().parents[1]))
CROP = "crop=iw*0.8:ih*0.7:iw*0.1:ih*0.07,scale=1536:-2"
CW = 1536


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def player_keys(mid: int) -> dict[int, list[str]]:
    meta = json.loads((PD / "data" / "meta" / "matches" / f"{mid}.json").read_text(encoding="utf-8"))
    keys = {}
    for i, p in enumerate(meta["players"][:10]):
        cands = set()
        for k in ("name", "personaname"):
            v = p.get(k)
            if v and len(norm(v)) >= 3:
                cands.add(norm(v))
        keys[i] = sorted(cands)
    return keys


def match_tag(text: str, keys: dict[int, list[str]]) -> tuple[int | None, float]:
    # Strip a team prefix ("LYNX.name", "M-Monsters.name", "LYNX name").
    raw = text.strip()
    variants = {norm(raw)}
    for sep in (".", " ", "|"):
        if sep in raw:
            variants.add(norm(raw.split(sep, 1)[1]))
            variants.add(norm(raw.rsplit(sep, 1)[1]))
    variants = {v for v in variants if len(v) >= 3}
    best, score = None, 0.0
    for slot, cands in keys.items():
        for c in cands:
            for v in variants:
                if c in v or (len(v) >= 4 and v in c):
                    s = 1.0 if min(len(c), len(v)) >= 4 else 0.8
                else:
                    s = difflib.SequenceMatcher(None, v, c).ratio()
                if s > score:
                    best, score = slot, s
    return best, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-score", type=float, default=0.8)
    ap.add_argument("--dry-run", action="store_true", help="write vod_screen.jsonl only; do not touch labels.jsonl")
    args = ap.parse_args()
    lab_path = args.window_dir / "labels" / "labels.jsonl"
    labels = [json.loads(l) for l in lab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads((args.window_dir / "labels" / "window.json").read_text(encoding="utf-8"))
    vod = args.window_dir / "labels" / "directed_gt.mp4"
    if not vod.exists():
        print(json.dumps({"window": str(args.window_dir), "status": "no_vod"}))
        sys.exit(3)
    keys = player_keys(int(meta["match_id"]))
    cams = json.loads(Path(meta["camera_set"]).read_text(encoding="utf-8"))
    cam_of_slot = {int(c["slot"]): c["camera_id"] for c in cams if c.get("mode") == "hero"}
    n = len(labels)
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(vod), "-vf", f"fps=1,{CROP},format=rgb24",
                                   "-frames:v", str(n), "-f", "rawvideo", "-"])
    ch = len(raw) // (n * CW * 3) if n else 0
    frames = np.frombuffer(raw[: n * ch * CW * 3], np.uint8).reshape(-1, ch, CW, 3)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    cx, cy = CW / 2, ch / 2
    rows = []
    for t in range(min(n, len(frames))):
        r = labels[t]
        if r.get("vod_state") not in (None, "LIVE") or not r.get("vod_covered", True):
            rows.append({"time_sec": t, "tags": [], "visible": {}, "nearest": None})
            continue
        res, _ = ocr(frames[t])
        tags = []
        visible: dict[int, float] = {}
        for box, text, score in (res or []):
            if float(score) < 0.5 or len(text) < 3:
                continue
            slot, s = match_tag(text, keys)
            x = float(np.mean([p[0] for p in box])); y = float(np.mean([p[1] for p in box]))
            d = float(np.hypot((x - cx) / CW, (y - cy) / ch))
            tags.append({"text": text, "x": round(x), "y": round(y), "slot": slot if s >= args.min_score else None, "score": round(s, 2)})
            if slot is not None and s >= args.min_score and (slot not in visible or d < visible[slot]):
                visible[slot] = d
        nearest = min(visible, key=visible.get) if visible else None
        rows.append({"time_sec": t, "tags": tags, "visible": {str(k): round(v, 3) for k, v in visible.items()}, "nearest": nearest})
    (args.window_dir / "labels" / "vod_screen.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    stats = {"seconds": len(rows), "with_tags": sum(1 for x in rows if x["visible"])}
    if args.dry_run:
        print(json.dumps({"window": str(args.window_dir), "status": "dry_run", **stats}))
        return
    # Temporal decision.  Name tags are read intermittently, so: a visible hero
    # only takes over after it has been the nearest for 2 consecutive seconds
    # (or is the HUD-selected hero); seconds without tags inherit the current
    # label for up to GAP seconds; after a longer blind stretch the HUD hero
    # (if readable) is used, otherwise the current label is kept.
    GAP = 4
    cur = None
    blind = 0
    pending = None  # (slot, count)
    decisions = []
    for r, x in zip(labels, rows):
        hud = r.get("vod_hud_slot")
        vis = {int(k): v for k, v in x["visible"].items()}
        cand = None
        if vis:
            cand = hud if (hud is not None and hud in vis) else x["nearest"]
        if cand is None:
            blind += 1
            pending = None
            if cur is not None and blind <= GAP:
                slot, q = cur, "screen_carry"
            elif hud is not None:
                slot, q = hud, "hud_only"
                cur = hud
            else:
                slot, q = cur, "kept"
        else:
            blind = 0
            if cand == cur:
                slot, q = cur, "hud_visible" if cand == hud else "screen_nearest"
                pending = None
            elif cand == hud or cur is None:
                cur = cand
                slot, q = cur, "hud_visible" if cand == hud else "screen_nearest"
                pending = None
            else:
                if pending and pending[0] == cand:
                    pending = (cand, pending[1] + 1)
                else:
                    pending = (cand, 1)
                if pending[1] >= 2:
                    cur = cand
                    pending = None
                    slot, q = cur, "screen_nearest"
                else:
                    slot, q = cur, "screen_hold"
        decisions.append((slot, q))
    stats.update({"screen_carry": 0, "screen_hold": 0})
    for (slot, q), r, x in zip(decisions, labels, rows):
        vis = {int(k): v for k, v in x["visible"].items()}
        r["vod_screen_visible"] = sorted(vis)
        r["vod_screen_nearest"] = x["nearest"]
        stats[q] = stats.get(q, 0) + 1
        if slot is not None and cam_of_slot.get(slot):
            r["camera_id"] = cam_of_slot[slot]
            r["camera_index"] = slot
            r["target_entity"] = meta["hero_of_slot"].get(str(slot), r.get("target_entity"))
            r["label_quality"] = q
    prev = None
    for r in labels:
        r["action"] = "CUT_CAMERA" if (prev is None or r["camera_id"] != prev) else "HOLD_LIVE"
        prev = r["camera_id"]
    for i, row in enumerate(labels):
        j = i + 1
        while j < len(labels) and labels[j]["camera_id"] == row["camera_id"]:
            j += 1
        row["hold_duration_sec"] = j - i
    lab_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
    meta["camera_label_semantics"] = "on-screen hero from broadcast name tags: HUD-selected hero when visible, else visible hero nearest the frame centre, else HUD hero, else observer focus"
    (args.window_dir / "labels" / "window.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"window": str(args.window_dir), "status": "ok", **stats, "cuts": sum(r["action"] == "CUT_CAMERA" for r in labels)}))


if __name__ == "__main__":
    main()
    # onnxruntime occasionally faults while tearing down its thread pool at
    # interpreter exit (bus error) after all output was written; exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
