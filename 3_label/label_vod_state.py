#!/usr/bin/env python3
"""Per-second broadcast state of the directed VOD clip: LIVE / REPLAY / PRODUCTION.

The hero-focus labels come from the replay, but the broadcast is not always
showing the live game: replays (an earlier moment, with the older game clock
burned into the HUD) and production segments (casters, draft, break, with no
game HUD) also appear.  Seconds in those states must not be trained as
"director picked feed X".

Per second of ``labels/directed_gt.mp4``:
  * gameplay cue (minimap texture bottom-left + hero top-bar variance, same
    heuristic as PD ``vod_locate.py``) -> PRODUCTION when absent;
  * otherwise OCR the top-centre game clock (RapidOCR, CPU) and compare with
    the expected clock from the replay alignment: |diff| <= tolerance -> LIVE,
    a readable but different clock -> REPLAY, unreadable -> UNKNOWN (kept as
    LIVE-by-continuity only if the neighbours are LIVE).

Writes ``labels/vod_state.jsonl`` and adds ``vod_state`` to ``labels.jsonl``.
No GPU is used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _cap_cpus() -> int:
    """Hard-cap this process to N cores before any BLAS/onnxruntime pool starts.

    onnxruntime ignores its thread arguments on this host and spins up one
    thread per core, which starves the concurrent Dota captures.
    """
    n = 8
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            n = int(sys.argv[i + 1])
        elif a.startswith("--threads="):
            n = int(a.split("=", 1)[1])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ORT_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[: max(1, n)]))
    except (AttributeError, OSError):
        pass
    return n


_cap_cpus()

import numpy as np  # noqa: E402  (after the CPU cap on purpose)

FFMPEG = "/usr/bin/ffmpeg"
W, H = 320, 180
CLOCK_RE = re.compile(r"(-?)(\d{1,3})[:;.](\d{2})\b")


def frames_small(path: Path, n: int) -> np.ndarray:
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(path), "-vf", f"fps=1,scale={W}:{H},format=rgb24",
                                   "-frames:v", str(n), "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def clock_crops(path: Path, n: int) -> np.ndarray:
    # top-centre HUD block, 3x upscaled for OCR (same crop as PD align_vods.py)
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(path),
                                   "-vf", "fps=1,crop=ih*0.30:ih*0.075:iw/2-ih*0.15:0,scale=iw*3:ih*3,format=rgb24",
                                   "-frames:v", str(n), "-f", "rawvideo", "-"])
    # crop size for 1280x720: 216x54 -> 648x162
    h, w = 162, 648
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def gameplay(img: np.ndarray) -> tuple[float, float]:
    mm = img[int(.70 * H):, :int(.17 * W)].astype(np.float32).mean(-1)
    tex = float(np.abs(np.diff(mm, axis=1)).mean() + np.abs(np.diff(mm, axis=0)).mean())
    top = img[:int(.07 * H), int(.25 * W):int(.75 * W)].astype(np.float32)
    return tex, float(top.std())


def parse_clock(texts) -> int | None:
    for t in texts:
        m = CLOCK_RE.search(t.replace(" ", ""))
        if m:
            sign, mm, ss = m.groups()
            if int(ss) < 60 and int(mm) < 200:
                v = int(mm) * 60 + int(ss)
                return -v if sign else v
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", type=Path, required=True)
    ap.add_argument("--clock-tolerance", type=float, default=3.0)
    ap.add_argument("--clock-step", type=int, default=3, help="OCR the clock every N seconds")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for OCR (renders share the machine)")
    args = ap.parse_args()
    lab_path = args.window_dir / "labels" / "labels.jsonl"
    labels = [json.loads(l) for l in lab_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(labels)
    vod = args.window_dir / "labels" / "directed_gt.mp4"
    if not vod.exists() or not any(r.get("vod_covered", True) for r in labels):
        rows = [{"time_sec": r["time_sec"], "state": "NO_VOD", "ocr_clock": None,
                 "expected_clock": round(r["game_clock_sec"], 1), "minimap_tex": None, "topbar_var": None} for r in labels]
        (args.window_dir / "labels" / "vod_state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for r in labels:
            r["vod_state"] = "NO_VOD"
        lab_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
        print(json.dumps({"window": str(args.window_dir), "seconds": len(rows), "states": {"NO_VOD": len(rows)}}))
        return
    small = frames_small(vod, n)
    crops = clock_crops(vod, n)
    import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "common"))
    import ocr_threads
    ocr_threads.limit(args.threads)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(intra_op_num_threads=args.threads)
    rows = []
    for t in range(min(n, len(small), len(crops))):
        tex, tv = gameplay(small[t])
        expected = labels[t]["game_clock_sec"]
        state, clock = "PRODUCTION", None
        if labels[t].get("game_paused"):
            state = "PAUSED"   # game paused: feeds are frozen, the broadcast shows anything
        elif not labels[t].get("vod_covered", True):
            state = "NO_VOD"
        elif tex > 15.0 and tv > 36.0:
            # The clock is OCR'd every --clock-step seconds (replays and
            # production segments last far longer); other seconds inherit by
            # neighbour continuity below.
            if t % args.clock_step == 0:
                res, _ = ocr(crops[t])
                clock = parse_clock([r[1] for r in (res or [])])
            if clock is None:
                state = "UNKNOWN"
            elif abs(clock - expected) <= args.clock_tolerance:
                state = "LIVE"
            else:
                state = "REPLAY"
        rows.append({"time_sec": t, "state": state, "ocr_clock": clock, "expected_clock": round(expected, 1),
                     "minimap_tex": round(tex, 2), "topbar_var": round(tv, 2)})
    # UNKNOWN -> neighbour continuity (nearest decided second on either side)
    decided = [i for i, r in enumerate(rows) if r["state"] != "UNKNOWN"]
    for i, r in enumerate(rows):
        if r["state"] == "UNKNOWN":
            prev = max((j for j in decided if j < i), default=None)
            nxt = min((j for j in decided if j > i), default=None)
            ps = rows[prev]["state"] if prev is not None else None
            ns = rows[nxt]["state"] if nxt is not None else None
            if ps == ns or ns is None:
                r["state"] = ps or "UNKNOWN"
            elif ps is None:
                r["state"] = ns
            else:  # transition inside the gap: split it in the middle
                r["state"] = ps if (i - prev) <= (nxt - i) else ns
    (args.window_dir / "labels" / "vod_state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    by = {r["time_sec"]: r["state"] for r in rows}
    for r in labels:
        r["vod_state"] = by.get(r["time_sec"], "UNKNOWN")
    lab_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")
    counts = {}
    for r in rows:
        counts[r["state"]] = counts.get(r["state"], 0) + 1
    print(json.dumps({"window": str(args.window_dir), "seconds": len(rows), "states": counts}))


if __name__ == "__main__":
    main()
    # onnxruntime occasionally faults while tearing down its thread pool at
    # interpreter exit (bus error) after all output was written; exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
