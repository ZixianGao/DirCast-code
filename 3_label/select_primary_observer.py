#!/usr/bin/env python3
"""Pick the on-air observer for a window by agreement with the broadcast VOD.

Tournament replays contain several human observers (assisted-camera
controllers); only one of them is on air in a given broadcast.  For every
second, ``labels.jsonl`` records each observer's focused hero and the feed
that hero maps to.  This script decodes the broadcast clip and the aligned
hero feeds at 1 fps, scores every feed against the VOD frame with a
scale-tolerant colour-grid correlation, and reports for each observer how
often the feed of *their* focused hero is the most VOD-similar feed.  The
observer with the highest agreement is the on-air one.

The similarity metric is crude (about 30% top-1 for the right observer on
match 8969774562 versus about 10% for the others), but the ranking is stable
across windows, which is all that is needed here.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

FFMPEG = "/usr/bin/ffmpeg"
G = 12
SCALES = (1.0, 0.85, 0.7, 0.55)
SIDE = 288


def grid(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    ys = np.linspace(0, h, G + 1).astype(int)
    xs = np.linspace(0, w, G + 1).astype(int)
    return np.stack([[img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean((0, 1)) for j in range(G)] for i in range(G)])


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def decode_1fps(path: Path, n: int, vf: str) -> np.ndarray:
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-i", str(path), "-vf", vf,
                                   "-frames:v", str(n), "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, SIDE, SIDE, 3).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="JSON report (default <window>/labels/observer_selection.json)")
    args = ap.parse_args()
    labels = [json.loads(l) for l in (args.window_dir / "labels" / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(labels)
    cams = sorted({o["nearest_camera"] for r in labels for o in r["observers"].values() if o.get("nearest_camera")})
    vod = decode_1fps(args.window_dir / "labels" / "directed_gt.mp4", n,
                      f"fps=1,crop=iw*0.72:ih*0.66:iw*0.14:ih*0.08,scale={SIDE}:{SIDE},format=rgb24")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(10, len(cams))) as pool:
        feeds = dict(zip(cams, pool.map(lambda c: decode_1fps(args.window_dir / "aligned" / f"{c}.mp4", n, f"fps=1,scale={SIDE}:{SIDE},format=rgb24"), cams)))
    agree: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    best_feed = []
    for t, r in enumerate(labels):
        if t >= len(vod):
            break
        gv = grid(vod[t])
        sims = {}
        for c in cams:
            if t >= len(feeds[c]):
                continue
            f = feeds[c][t]
            sims[c] = max(ncc(gv, grid(f[(SIDE - int(SIDE * s)) // 2:(SIDE - int(SIDE * s)) // 2 + int(SIDE * s),
                                         (SIDE - int(SIDE * s)) // 2:(SIDE - int(SIDE * s)) // 2 + int(SIDE * s)])) for s in SCALES)
        if not sims:
            continue
        best = max(sims, key=sims.get)
        best_feed.append(best)
        for pid, o in r["observers"].items():
            if o.get("nearest_camera"):
                agree[pid][1] += 1
                agree[pid][0] += int(o["nearest_camera"] == best)
    rates = {pid: (a / b if b else 0.0) for pid, (a, b) in agree.items()}
    ranked = sorted(rates.items(), key=lambda kv: -kv[1])
    chosen = int(ranked[0][0]) if ranked else None
    margin = (ranked[0][1] / ranked[1][1]) if len(ranked) > 1 and ranked[1][1] > 0 else float("inf")
    report = {"chosen_observer": chosen, "agreement": {p: round(v, 4) for p, v in ranked},
              "seconds": {p: b for p, (a, b) in agree.items()}, "margin_over_second": round(margin, 3),
              "method": "scale-tolerant 12x12 colour-grid NCC between VOD centre crop and each hero feed; agreement = P(focused hero feed is the most similar feed)"}
    out = args.out or (args.window_dir / "labels" / "observer_selection.json")
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chosen_observer": chosen, "agreement": report["agreement"], "margin": report["margin_over_second"]}))


if __name__ == "__main__":
    main()
