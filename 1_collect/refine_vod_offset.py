#!/usr/bin/env python3
"""Refine the VOD <-> game-clock offset of a match with clock OCR.

The PD alignment record gives ``offset`` (VOD seconds at game clock 0) with a
per-match uncertainty ``offset_std`` that reaches 5-6 s for some matches.
Everything downstream (directed_gt cut, LIVE/REPLAY decision) needs the
offset to about one second, so this script samples the VOD inside the covered
clock range, OCRs the HUD clock (RapidOCR, CPU, pinned to a few cores) and
fits ``offset_true = offset0 - median(ocr_clock - expected_clock)`` over the
samples that read a plausible live clock.  It writes a copy of the alignment
record with the refined offset (and the evidence) next to the match outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path


def _cap_cpus(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ORT_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[: max(1, n)]))
    except (AttributeError, OSError):
        pass


_threads = 8
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _threads = int(sys.argv[_i + 1])
_cap_cpus(_threads)

import numpy as np  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg"
CLOCK_RE = re.compile(r"(-?)(\d{1,3})[:;.](\d{2})\b")


def parse_clock(texts) -> int | None:
    for t in texts:
        m = CLOCK_RE.search(t.replace(" ", ""))
        if m:
            sign, mm, ss = m.groups()
            if int(ss) < 60 and int(mm) < 200:
                v = int(mm) * 60 + int(ss)
                return -v if sign else v
    return None


def clock_crop(vod: Path, t: float) -> np.ndarray | None:
    try:
        raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", str(vod), "-frames:v", "1",
                                       "-vf", "crop=ih*0.30:ih*0.075:iw/2-ih*0.15:0,scale=iw*3:ih*3,format=rgb24",
                                       "-f", "rawvideo", "-"], timeout=120)
    except subprocess.CalledProcessError:
        return None
    if len(raw) < 162 * 648 * 3:
        return None
    return np.frombuffer(raw[: 162 * 648 * 3], np.uint8).reshape(162, 648, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alignment", type=Path, required=True)
    ap.add_argument("--vod", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="refined alignment JSON")
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    align = json.loads(args.alignment.read_text(encoding="utf-8"))
    offset0 = float(align["vod_time_of_game_time"]["offset"])
    seg = align.get("segment", {})
    lo, hi = float(seg.get("clock_min", 0)), float(seg.get("clock_max", align.get("match_duration", 0)))
    if hi - lo < 60:
        raise SystemExit("covered clock range too short to refine")
    import sys as _sys; from pathlib import Path as _P; _sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "common"))
    import ocr_threads
    ocr_threads.limit(args.threads)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR(intra_op_num_threads=args.threads)
    clocks = np.linspace(lo + 20, hi - 20, args.samples)
    rows = []
    for c in clocks:
        img = clock_crop(args.vod, c + offset0)
        o = None
        if img is not None:
            res, _ = ocr(img)
            o = parse_clock([r[1] for r in (res or [])])
        rows.append({"expected_clock": round(float(c), 1), "vod_time": round(float(c + offset0), 3), "ocr_clock": o})
    diffs = np.array([r["ocr_clock"] - r["expected_clock"] for r in rows if r["ocr_clock"] is not None])
    # Live samples cluster at one diff; replays/production give outliers.
    live = diffs[np.abs(diffs) <= 60] if len(diffs) else diffs
    if len(live) < 5:
        raise SystemExit(f"only {len(live)} readable live clock samples; cannot refine")
    med = float(np.median(live))
    inl = live[np.abs(live - med) <= 2.0]
    refined = offset0 - float(np.median(inl))
    spread = float(np.std(inl)) if len(inl) > 1 else 0.0
    out = dict(align)
    out["vod_time_of_game_time"] = {"offset": refined, "offset_original": offset0, "refined_by": "clock_ocr",
                                    "samples": len(rows), "readable": int(len(diffs)), "inliers": int(len(inl)),
                                    "median_diff_sec": float(np.median(inl)), "inlier_std_sec": spread}
    out["segment"] = dict(seg)
    out["segment"]["offset"] = refined
    out["segment"]["offset_std_original"] = seg.get("offset_std")
    out["segment"]["offset_std"] = spread
    out["refine_samples"] = rows
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"match_id": align.get("match_id"), "offset_original": offset0, "offset_refined": round(refined, 3),
                      "shift_sec": round(refined - offset0, 3), "readable": int(len(diffs)), "inliers": int(len(inl)),
                      "inlier_std_sec": round(spread, 3)}))


if __name__ == "__main__":
    main()
