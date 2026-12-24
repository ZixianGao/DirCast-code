#!/usr/bin/env python3
"""Package synchronized, independently rendered camera videos for streaming.

This is intentionally a strict boundary between rendering and training.  It
accepts one continuous video per camera, samples the same one-second grid from
each file, and writes windowed ``[T,K,H,W,3]`` NPZ files plus a JSONL index.
Crop specifications or a single broadcast video are rejected unless the
caller explicitly opts into a non-gold smoke package.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,duration,nb_frames",
        "-of", "json", str(path),
    ]
    out = subprocess.check_output(cmd, text=True)
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise ValueError(f"no video stream: {path}")
    row = streams[0]
    rate = row.get("avg_frame_rate", "0/1").split("/")
    fps = float(rate[0]) / max(float(rate[1]), 1.0)
    return {
        "width": int(row.get("width", 0)),
        "height": int(row.get("height", 0)),
        "fps": fps,
        "duration": float(row.get("duration", 0.0) or 0.0),
        "nb_frames": row.get("nb_frames"),
    }


def decode_window(path: Path, start: float, duration: float, width: int,
                  height: int, steps: int) -> np.ndarray:
    # fps=1: the grid is anchored at the beginning of every window.  The
    # same -ss/-t arguments are used for every camera, so timestamps remain
    # synchronized even when files have different GOP layouts.
    vf = f"fps=1,scale={width}:{height}:flags=lanczos,format=rgb24"
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.6f}", "-i", str(path),
           "-t", f"{duration:.6f}", "-vf", vf, "-f", "rawvideo", "-"]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n = len(raw) // frame_bytes
    if n < steps:
        raise RuntimeError(
            f"{path}: decoded {n} frames for [{start}, {start + duration}), "
            f"expected {steps}; media are not long/aligned enough")
    arr = np.frombuffer(raw[: steps * frame_bytes], dtype=np.uint8)
    return arr.reshape(steps, height, width, 3).copy()


def load_labels(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row.get("clip_id")
        if not cid:
            raise ValueError(f"labels line {line_no} has no clip_id")
        out[str(cid)] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera-dir", type=Path, required=True,
                    help="directory containing <camera_id>.mp4")
    ap.add_argument("--camera-ids", nargs="+", required=True)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path,
                    help="JSONL with one row per window and gold camera labels")
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--window", type=int, default=36)
    ap.add_argument("--stride", type=int, default=18)
    ap.add_argument("--allow-incomplete-labels", action="store_true",
                    help="for loader smoke tests only; never a gold benchmark")
    args = ap.parse_args()
    if args.window <= 0 or args.stride <= 0:
        raise ValueError("window and stride must be positive")
    if len(set(args.camera_ids)) != len(args.camera_ids):
        raise ValueError("camera ids must be unique")

    videos: dict[str, Path] = {}
    for cam in args.camera_ids:
        path = args.camera_dir / f"{cam}.mp4"
        if not path.exists():
            raise FileNotFoundError(path)
        videos[cam] = path
    info = {cam: ffprobe(path) for cam, path in videos.items()}
    for cam, meta in info.items():
        if meta["duration"] + 1e-3 < args.duration:
            raise ValueError(f"{cam} is only {meta['duration']:.2f}s, "
                             f"need {args.duration:.2f}s")
    ref = info[args.camera_ids[0]]
    for cam in args.camera_ids[1:]:
        meta = info[cam]
        if abs(meta["duration"] - ref["duration"]) > 0.25:
            raise ValueError(f"camera duration mismatch: {cam} vs "
                             f"{args.camera_ids[0]}")

    labels = load_labels(args.labels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    starts = list(range(0, max(1, int(args.duration) - args.window + 1), args.stride))
    last = max(0, int(args.duration) - args.window)
    if not starts or starts[-1] != last:
        starts.append(last)
    # Decoding and compressing the clips is independent per window; run them
    # in parallel (ffmpeg subprocesses + zlib release the GIL).
    from concurrent.futures import ThreadPoolExecutor

    def build_clip(item):
        wi, start = item
        steps = min(args.window, int(args.duration - start))
        if steps <= 0:
            return None
        per_cam = [decode_window(videos[cam], float(start), float(steps),
                                 args.width, args.height, steps)
                   for cam in args.camera_ids]
        frames = np.stack(per_cam, axis=1)  # [T,K,H,W,3]
        clip_id = f"dota_{args.video_id}_stream_{wi:05d}"
        npz_path = args.output_dir / f"{clip_id}.npz"
        np.savez_compressed(npz_path, frames=frames,
                            timestamps=np.arange(start, start + steps,
                                                  dtype=np.float32))
        return wi, start, steps, clip_id, npz_path, list(frames.shape)

    with ThreadPoolExecutor(max_workers=8) as pool:
        built = [b for b in pool.map(build_clip, list(enumerate(starts))) if b is not None]
    for wi, start, steps, clip_id, npz_path, shape in built:
        frames_shape = shape
        lab = labels.get(clip_id, {})
        complete = bool(lab.get("camera_labels") and
                        len(lab["camera_labels"]) == steps)
        if not complete and not args.allow_incomplete_labels:
            raise ValueError(f"missing complete camera_labels for {clip_id}; "
                             "refusing to create gold package")
        rows.append({
            "clip_id": clip_id, "video_id": str(args.video_id), "split": lab.get("split", "unassigned"),
            "frame_npz": str(npz_path.resolve()), "frames_shape": frames_shape,
            "camera_ids": args.camera_ids, "fps": 1, "duration_sec": steps,
            "source_window_sec": [start, start + steps],
            "camera_labels": lab.get("camera_labels", [-1] * steps),
            "action_labels": lab.get("action_labels", [-1] * steps),
            "target_labels": lab.get("target_labels", [-1] * steps),
            "hold_labels": lab.get("hold_labels", [-1] * steps),
            "speed_labels": lab.get("speed_labels", [-1] * steps),
            "provenance": {"true_multicamera": True,
                           "independent_camera": True,
                           "render_source": "dota_client",
                           "gold_labels_complete": complete},
        })
    out_manifest = args.output_dir / "manifest.jsonl"
    out_manifest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                            encoding="utf-8")
    print(json.dumps({"windows": len(rows), "cameras": len(args.camera_ids),
                      "frames": sum(r["frames_shape"][0] for r in rows),
                      "manifest": str(out_manifest),
                      "gold_labels_complete": all(r["provenance"]["gold_labels_complete"] for r in rows)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
