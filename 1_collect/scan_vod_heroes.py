#!/usr/bin/env python3
"""Scan a broadcast VOD: every STEP seconds read the HUD game clock and the
selected hero's name.  The table is the evidence for verifying (and, when the
PD record is wrong, re-deriving) which replay each VOD segment shows.

Output JSONL rows: {"t": vod_seconds, "clock": int|null, "hero": text|null}.
CPU only; OCR threads are capped through ocr_threads.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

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


def grab(vod: Path, t: float, vf: str, h: int, w: int):
    try:
        raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", f"{t:.3f}", "-i", str(vod), "-frames:v", "1",
                                       "-vf", vf, "-f", "rawvideo", "-"], timeout=120)
    except subprocess.CalledProcessError:
        return None
    if len(raw) < h * w * 3:
        return None
    import numpy as np
    return np.frombuffer(raw[: h * w * 3], np.uint8).reshape(h, w, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vod", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=float, default=60.0)
    ap.add_argument("--from-t", type=float, default=0.0)
    ap.add_argument("--to-t", type=float, default=None)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    import ocr_threads
    ocr_threads.limit(args.threads)
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    if args.to_t is None:
        args.to_t = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                   "-of", "csv=p=0", str(args.vod)]).decode().strip()) - 2
    done = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["t"])
    with args.out.open("a", encoding="utf-8") as fh:
        t = args.from_t
        while t < args.to_t:
            if round(t, 3) in done:
                t += args.step
                continue
            clock = hero = None
            img = grab(args.vod, t, "scale=1280:720,crop=216:54:532:0,scale=648:162,format=rgb24", 162, 648)
            if img is not None:
                res, _ = ocr(img)
                clock = parse_clock([r[1] for r in (res or [])])
            img = grab(args.vod, t, "scale=1280:720,crop=300:40:330:598,scale=1200:160,format=rgb24", 160, 1200)
            if img is not None:
                res, _ = ocr(img)
                txt = " ".join(r[1] for r in (res or [])).strip()
                hero = txt or None
            fh.write(json.dumps({"t": round(t, 3), "clock": clock, "hero": hero}) + "\n")
            fh.flush()
            t += args.step
    print(json.dumps({"vod": str(args.vod), "out": str(args.out), "to_t": args.to_t}))


if __name__ == "__main__":
    main()
