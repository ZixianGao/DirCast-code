#!/usr/bin/env python3
"""Director label straight from the broadcast HUD: the selected hero's name.

The Dota HUD prints the name of the unit the on-air observer has selected
just above the portrait (bottom centre-left).  Reading that name per second
gives the hero the director is showing, without guessing which of the
replay's several observers is on air.  This script

  1. OCRs the unit-name strip of ``labels/directed_gt.mp4`` at 1 fps
     (RapidOCR, CPU, pinned to --threads cores);
  2. maps the text to one of the ten hero slots by fuzzy matching against
     each hero's display name (OpenDota localized name when available, the
     class name otherwise);
  3. scores every replay observer by how often their focused hero equals
     the HUD hero and records the best one in ``observer_selection.json``
     (method ``hud_name``);
  4. rewrites ``labels.jsonl``: on seconds with a confident HUD hero the
     camera label is that hero's feed (``label_quality: vod_hud_hero``);
     otherwise the best observer's focused hero is kept.  Cut/hold fields
     are recomputed.

Seconds without VOD coverage are left to the observer label.  If fewer than
``--min-coverage`` of the covered seconds yield a readable hero name (other
HUD layout, heavy overlays), nothing is rewritten and the script exits 3 so
the caller can fall back to the colour-grid observer selection.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def _cap_cpus() -> int:
    n = 16
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ORT_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[: max(1, n)]))
    except (AttributeError, OSError):
        pass
    return n


_cap_cpus()

import numpy as np  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg"
CROP = "crop=300:40:330:598,scale=1200:160"   # 1280x720 Dota HUD unit-name strip
CH, CW = 160, 1200
TIGHT_CROP = "crop=230:22:360:600,scale=502:48"  # the name row alone, recogniser input height
TH, TW = 48, 502
HERO_CONSTANTS = Path(os.environ.get("PD_ROOT", Path(__file__).resolve().parents[1])) / "data" / "s4" / "hero_constants.json"


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def display_names(hero_of_slot: dict[str, str]) -> dict[int, list[str]]:
    """Slot -> candidate normalized names (localized + class-derived)."""
    loc: dict[str, str] = {}
    if HERO_CONSTANTS.exists():
        try:
            for v in json.loads(HERO_CONSTANTS.read_text(encoding="utf-8")).values():
                loc[norm(v["name"].replace("npc_dota_hero_", ""))] = v["localized_name"]
        except Exception:
            loc = {}
    out: dict[int, list[str]] = {}
    for slot, cls in hero_of_slot.items():
        cands = {norm(cls)}
        # CamelCase / underscore class names ("Winter_Wyvern", "AbyssalUnderlord")
        key = norm(cls)
        if key in loc:
            cands.add(norm(loc[key]))
        # common HUD/localized divergences
        for a, b in (("abyssalunderlord", "underlord"), ("doombringer", "doom"), ("lifestealer", "lifestealer"),
                     ("nevermore", "shadowfiend"), ("wisp", "io"), ("necrolyte", "necrophos"), ("obsidiandestroyer", "outworlddestroyer"),
                     ("skeletonking", "wraithking"), ("magnataur", "magnus"), ("furion", "naturesprophet"), ("rattletrap", "clockwerk"),
                     ("shredder", "timbersaw"), ("zuus", "zeus"), ("treant", "treantprotector"), ("windrunner", "windranger"),
                     ("queenofpain", "queenofpain"), ("vengefulspirit", "vengefulspirit"), ("antimage", "antimage")):
            if key == a:
                cands.add(b)
        out[int(slot)] = sorted(cands)
    return out


def match_slot(text: str, names: dict[int, list[str]]) -> tuple[int | None, float]:
    t = norm(text)
    if len(t) < 3:
        return None, 0.0
    best, score = None, 0.0
    for slot, cands in names.items():
        for c in cands:
            if len(c) >= 3 and c in t:
                s = 1.0
            else:
                s = max(difflib.SequenceMatcher(None, t, c).ratio(),
                        max((difflib.SequenceMatcher(None, w, c).ratio() for w in re.findall(r"[a-z]{3,}", text.lower())), default=0.0))
            if s > score:
                best, score = slot, s
    return best, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--min-score", type=float, default=0.8)
    ap.add_argument("--min-coverage", type=float, default=0.3)
    args = ap.parse_args()
    lab_path = args.window_dir / "labels" / "labels.jsonl"
    labels = [json.loads(l) for l in lab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads((args.window_dir / "labels" / "window.json").read_text(encoding="utf-8"))
    vod = args.window_dir / "labels" / "directed_gt.mp4"
    covered = [r.get("vod_covered", True) for r in labels]
    if not vod.exists() or not any(covered):
        print(json.dumps({"window": str(args.window_dir), "status": "no_vod"}))
        sys.exit(3)
    names = display_names(meta["hero_of_slot"])
    cam_of_slot = {int(c["slot"]): c["camera_id"] for c in json.loads(Path(meta["camera_set"]).read_text(encoding="utf-8")) if c.get("mode") == "hero"}
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(vod), "-vf", f"fps=1,{CROP},format=rgb24",
                                   "-frames:v", str(len(labels)), "-f", "rawvideo", "-"])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, CH, CW, 3)
    # Tight single-line crop of the same name row for the fast recogniser-only
    # pass (about 12 ms/frame versus 500 ms for detection + recognition).
    raw2 = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(vod), "-vf", f"fps=1,{TIGHT_CROP},format=rgb24",
                                    "-frames:v", str(len(labels)), "-f", "rawvideo", "-"])
    tight = np.frombuffer(raw2, np.uint8).reshape(-1, TH, TW, 3)
    import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "common"))
    import ocr_threads
    ocr_threads.limit(args.threads)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(intra_op_num_threads=args.threads)
    rec = ocr.text_recognizer
    rows = []
    n_fast = 0
    for t in range(min(len(labels), len(frames))):
        if not covered[t]:
            rows.append({"time_sec": t, "text": None, "slot": None, "score": 0.0})
            continue
        text, slot, score, stage = "", None, 0.0, "det"
        if t < len(tight):
            out = rec([tight[t][:, :, ::-1]])
            fast = out[0][0][0] if out and out[0] else ""
            fslot, fscore = match_slot(fast, names)
            if fslot is not None and fscore >= args.min_score:
                text, slot, score, stage = fast, fslot, fscore, "rec"
                n_fast += 1
        if stage == "det":
            res, _ = ocr(frames[t])
            text = " ".join(r[1] for r in (res or []))
            slot, score = match_slot(text, names)
            if score < args.min_score:
                slot = None
        rows.append({"time_sec": t, "text": text, "slot": slot, "score": round(score, 3), "stage": stage})
    # De-bounce single-second misreads: a slot that differs from both
    # neighbours while the neighbours agree is replaced by them; an isolated
    # unreadable second between two equal slots is filled.
    for i in range(1, len(rows) - 1):
        a, b, c = rows[i - 1]["slot"], rows[i]["slot"], rows[i + 1]["slot"]
        if a is not None and a == c and b != a:
            rows[i]["slot"] = a
            rows[i]["smoothed"] = True
    (args.window_dir / "labels" / "vod_focus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    n_cov = sum(covered)
    n_hit = sum(1 for r in rows if r["slot"] is not None)
    if n_cov and n_hit / n_cov < args.min_coverage:
        print(json.dumps({"window": str(args.window_dir), "status": "hud_unreadable", "readable": n_hit, "covered": n_cov}))
        sys.exit(3)

    # Observer agreement with the HUD hero.
    agree: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r, row in zip(labels, rows):
        if row["slot"] is None:
            continue
        for pid, o in r["observers"].items():
            if o.get("unit_slot") is not None:
                agree[pid][1] += 1
                agree[pid][0] += int(o["unit_slot"] == row["slot"])
    rates = {p: (a / b if b else 0.0) for p, (a, b) in agree.items()}
    ranked = sorted(rates.items(), key=lambda kv: -kv[1])
    chosen = int(ranked[0][0]) if ranked else meta.get("primary_observer")
    margin = (ranked[0][1] / ranked[1][1]) if len(ranked) > 1 and ranked[1][1] > 0 else float("inf")
    (args.window_dir / "labels" / "observer_selection.json").write_text(json.dumps({
        "chosen_observer": chosen, "agreement": {p: round(v, 4) for p, v in ranked},
        "seconds": {p: b for p, (a, b) in agree.items()}, "margin_over_second": round(margin, 3),
        "method": "hud_name: P(observer's focused hero == hero named in the broadcast HUD)",
        "hud_readable_seconds": n_hit, "covered_seconds": n_cov}, indent=2) + "\n", encoding="utf-8")

    # Rewrite the per-second label.
    prev_cam = None
    n_hud = 0
    for r, row in zip(labels, rows):
        obs = r["observers"].get(str(chosen), {})
        r["observer_used"] = chosen
        r["observer_camera_id"] = obs.get("nearest_camera")
        r["vod_hud_text"] = row["text"]
        r["vod_hud_slot"] = row["slot"]
        if row["slot"] is not None and cam_of_slot.get(row["slot"]):
            cam = cam_of_slot[row["slot"]]
            r["target_entity"] = meta["hero_of_slot"].get(str(row["slot"]), r.get("target_entity"))
            r["label_quality"] = "vod_hud_hero"
            n_hud += 1
        elif obs.get("nearest_camera"):
            cam = obs["nearest_camera"]
            r["target_entity"] = obs.get("unit")
            r["label_quality"] = "observer_focused_hero" if obs.get("unit_slot") is not None else "derived_nearest_hero"
        else:
            cam = prev_cam or r["camera_id"]
            r["label_quality"] = "carried_forward"
        r["camera_id"] = cam
        r["camera_index"] = next(i for i, c in enumerate(cam_of_slot.values()) if c == cam) if cam in cam_of_slot.values() else r.get("camera_index")
        r["action"] = "CUT_CAMERA" if (prev_cam is None or cam != prev_cam) else "HOLD_LIVE"
        prev_cam = cam
    for i, row in enumerate(labels):
        j = i + 1
        while j < len(labels) and labels[j]["camera_id"] == row["camera_id"]:
            j += 1
        row["hold_duration_sec"] = j - i
    lab_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
    meta["primary_observer"] = chosen
    meta["camera_label_semantics"] = "hero named in the broadcast HUD (selected unit) when readable; else focused hero of the observer that best agrees with the HUD"
    meta["hud_label_seconds"] = n_hud
    (args.window_dir / "labels" / "window.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"window": str(args.window_dir), "status": "ok", "hud_seconds": n_hud, "covered": n_cov, "fast_pass": n_fast,
                      "observer": chosen, "agreement": {p: round(v, 3) for p, v in ranked[:3]}, "margin": round(margin, 2),
                      "cuts": sum(r["action"] == "CUT_CAMERA" for r in labels)}))


if __name__ == "__main__":
    main()
    # onnxruntime occasionally faults while tearing down its thread pool at
    # interpreter exit (bus error) after all output was written; exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
