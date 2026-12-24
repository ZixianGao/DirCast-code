#!/usr/bin/env python3
"""Trim raw camera captures to a common replay-tick grid.

``render_dota_camera.sh`` records each capture together with a ``*.ticks.jsonl``
sidecar: the paused origin tick (``at_start_tick``), the wall-clock instant the
``demo_resume`` command was sent, and one ``demo_marktick`` sample per second
during capture.  Every capture starts on the paused (desaturated) frame, so
the first frame that changes colour is the resume frame; the capture itself
runs at a constant 30 fps of wall-clock time.

Playback is *nominally* real time (30 ticks/s), but a client that is loading
assets (game start, big fights) stalls for fractions of a second, so the tick
is not a linear function of wall time.  The per-second tick samples give a
piecewise-linear wall-time -> tick map; for every target tick the frame whose
wall time maps closest is selected (frames repeat where the client stalled).
The result ``aligned/<camera>.mp4`` holds exactly ``duration * 30`` frames with
frame ``i`` at tick ``start_tick + i`` for every camera of the window.

A capture is rejected when tick samples are missing (client crashed), when
the map is not monotone, or when the client stalled for more than
``--max-stall-ticks`` between two samples.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FPS = 30
TICK_RATE = 30
FFMPEG = "/usr/bin/ffmpeg"
W, H = 1280, 720


def probe_frames(path: Path) -> int:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)])
    return int(out.decode().strip())


def small_frames(path: Path, max_frames: int) -> np.ndarray:
    raw = subprocess.check_output([
        FFMPEG, "-v", "error", "-i", str(path), "-frames:v", str(max_frames),
        "-vf", "scale=160:90,format=rgb24", "-f", "rawvideo", "-"])
    n = len(raw) // (160 * 90 * 3)
    return np.frombuffer(raw[: n * 160 * 90 * 3], np.uint8).reshape(n, 90, 160, 3).astype(np.float32)


def find_resume_frame(path: Path, hint_sec: float, threshold: float) -> tuple[int, list[float]]:
    """First frame that differs from the paused frame (colour returns on resume)."""
    frames = small_frames(path, int(FPS * max(4.0, hint_sec + 3.0)))
    ref = frames[0]
    diffs = [float(np.abs(f - ref).mean()) for f in frames]
    cutoff = max(threshold, 0.5 * max(diffs))
    for k, d in enumerate(diffs):
        if d > cutoff:
            return k, diffs
    raise RuntimeError(f"{path}: no resume step found (max diff {max(diffs):.2f})")


def load_marks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_selected(src: Path, dst: Path, frame_ids: list[int], crf: int) -> int:
    """Stream-decode ``src`` once and write frames in ``frame_ids`` order (non-decreasing)."""
    # The decoder is stopped as soon as the last needed frame is read, so its
    # own "broken pipe" complaint is expected and silenced.
    dec = subprocess.Popen([FFMPEG, "-v", "quiet", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           stdout=subprocess.PIPE)
    enc = subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
                            "-threads", "8", "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
    size = W * H * 3
    need = list(frame_ids)
    pos = 0
    written = 0
    j = 0
    last = need[-1] if need else -1
    try:
        while j <= last:
            buf = dec.stdout.read(size)
            if len(buf) < size:
                break
            while pos < len(need) and need[pos] == j:
                enc.stdin.write(buf)
                written += 1
                pos += 1
            j += 1
    finally:
        dec.stdout.close()
        dec.kill()
        dec.wait()
        enc.stdin.close()
        enc.wait()
    return written


def resume_latency(cam: str, args) -> float | None:
    """Seconds between the nominal ffmpeg start and the detected resume frame, minus the
    scripted delay; used to estimate the resume frame of captures without a visible step."""
    try:
        marks = load_marks(args.render_dir / f"{cam}.ticks.jsonl")
        bp = {m["phase"]: m for m in marks if m["phase"] != "capture"}
        k, _ = find_resume_frame(args.render_dir / f"{cam}.mp4", float(bp["resume_sent"]["wall"]) - float(bp["ffmpeg_started"]["wall"]) + 1.0, args.motion_threshold)
        nominal = float(bp["resume_sent"]["wall"]) - (float(bp["ffmpeg_started"]["wall"]) - 1.0)
        return k / FPS - nominal
    except Exception:
        return None


def process_camera(cam: str, args, out_dir: Path, need_frames: int, latency_hint: float | None = None) -> tuple[str, dict, bool]:
    video = args.render_dir / f"{cam}.mp4"
    marks = load_marks(args.render_dir / f"{cam}.ticks.jsonl")
    by_phase = {m["phase"]: m for m in marks if m["phase"] != "capture"}
    origin = int(by_phase["at_start_tick"]["tick"])
    resume_wall = float(by_phase["resume_sent"]["wall"])
    ffmpeg_wall = float(by_phase["ffmpeg_started"]["wall"])
    captures_all = [m for m in marks if m["phase"] == "capture"]
    missing = sum(1 for m in captures_all if m["tick"] is None)
    # A netconsole reply can time out under load without the client dying;
    # tolerate isolated gaps (the piecewise map interpolates across them) and
    # reject only a sustained silence, which means the client crashed.
    run = best = 0
    for m in captures_all:
        run = run + 1 if m["tick"] is None else 0
        best = max(best, run)
    if best >= 3 or missing > 5:
        msg = f"client stopped answering during capture ({missing} tick samples missing, longest gap {best}; likely crashed)"
        print(f"[finalize] {cam}: {msg}", file=sys.stderr)
        return cam, {"status": msg}, False
    captures = [m for m in captures_all if m["tick"] is not None]
    estimated = False
    try:
        k_resume, diffs = find_resume_frame(video, resume_wall - ffmpeg_wall + 1.0, args.motion_threshold)
    except RuntimeError as exc:
        # A dead hero's feed is a static grey death screen: no colour step at
        # resume.  Estimate the resume frame from this capture's own timestamps
        # plus the ffmpeg start-up latency measured on the other cameras.
        if latency_hint is None:
            print(f"[finalize] {cam}: {exc}", file=sys.stderr)
            return cam, {"status": str(exc)}, False
        k_resume = max(1, int(round((resume_wall - (ffmpeg_wall - 1.0) + latency_hint) * FPS)))
        diffs = []
        estimated = True
        print(f"[finalize] {cam}: no resume step (static feed); estimated resume frame {k_resume} from timing", file=sys.stderr)

    # Piecewise-linear wall -> tick map anchored at the resume instant.
    pts = [(resume_wall, float(origin))] + [(float(m["wall"]), float(m["tick"])) for m in captures]
    pts.sort()
    walls = np.array([p[0] for p in pts])
    ticks = np.array([p[1] for p in pts])
    if np.any(np.diff(ticks) < 0):
        msg = "tick samples are not monotone (seek or clock problem)"
        print(f"[finalize] {cam}: {msg}", file=sys.stderr)
        return cam, {"status": msg}, False
    # Stall = how far behind real time the client fell between samples.
    nominal = origin + (walls - resume_wall) * TICK_RATE
    lag = nominal - ticks
    max_stall = float(np.max(np.abs(np.diff(lag)))) if len(lag) > 1 else 0.0
    max_lag = float(np.max(np.abs(lag)))

    # Wall time of every target tick by inverting the map (ticks are
    # non-decreasing; a flat segment means the client was stalled, and the
    # earliest wall time of that tick is used).
    target = np.arange(args.start_tick, args.start_tick + need_frames, dtype=np.float64)
    wall_of_target = np.interp(target, ticks, walls)
    frame_ids = np.rint((wall_of_target - resume_wall) * FPS + k_resume).astype(int)
    total = probe_frames(video)
    status = "ok"
    if target[0] < origin:
        status = f"origin tick {origin} is after start tick {args.start_tick}"
    elif target[-1] > ticks[-1]:
        status = f"capture ends at tick {int(ticks[-1])}, before target end {int(target[-1])}"
    elif frame_ids[-1] >= total:
        status = f"capture too short: need frame {int(frame_ids[-1])}, have {total}"
    elif max_stall > args.max_stall_ticks:
        status = f"client stalled {max_stall:.1f} ticks between samples (limit {args.max_stall_ticks})"
    row = {
        "origin_tick": origin, "resume_frame": k_resume, "resume_frame_estimated": estimated, "start_frame": int(frame_ids[0]),
        "frames": need_frames, "total_captured_frames": total, "tick_samples": len(captures), "missing_tick_samples": missing,
        "max_playback_lag_ticks": round(max_lag, 1), "max_stall_ticks": round(max_stall, 1),
        "repeated_frames": int(need_frames - len(np.unique(frame_ids))),
        "motion_diffs_head": [round(d, 2) for d in diffs[: k_resume + 3]],
        "status": status,
    }
    if status != "ok":
        print(f"[finalize] {cam}: {status}", file=sys.stderr)
        return cam, row, False
    out = out_dir / f"{cam}.mp4"
    frame_ids = np.maximum.accumulate(np.clip(frame_ids, 0, total - 1))  # monotone, in range
    written = write_selected(video, out, [int(x) for x in frame_ids], args.crf)
    if written != need_frames:
        row["status"] = f"wrote {written} frames, expected {need_frames}"
        print(f"[finalize] {cam}: {row['status']}", file=sys.stderr)
        return cam, row, False
    row["aligned"] = str(out.resolve())
    print(f"[finalize] {cam}: origin={origin} resume_frame={k_resume} start_frame={int(frame_ids[0])} "
          f"lag={max_lag:.1f} stall={max_stall:.1f} repeats={row['repeated_frames']} -> {out}")
    return cam, row, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-dir", type=Path, required=True)
    ap.add_argument("--start-tick", type=int, required=True)
    ap.add_argument("--duration", type=int, required=True, help="seconds")
    ap.add_argument("--cameras", nargs="+", required=True)
    ap.add_argument("--motion-threshold", type=float, default=2.0,
                    help="mean abs RGB difference (0-255) that marks the resume frame")
    ap.add_argument("--max-stall-ticks", type=float, default=45.0,
                    help="reject a camera whose client stalled more than this between two 1 Hz samples")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    out_dir = args.render_dir / "aligned"
    out_dir.mkdir(parents=True, exist_ok=True)
    need_frames = args.duration * FPS
    report: dict[str, dict] = {}
    ok = True
    with ThreadPoolExecutor(max_workers=min(args.workers, len(args.cameras))) as pool:
        lat = [x for x in pool.map(lambda c: resume_latency(c, args), args.cameras) if x is not None]
        hint = float(np.median(lat)) if len(lat) >= 3 else None
        for cam, row, cam_ok in pool.map(lambda c: process_camera(c, args, out_dir, need_frames, hint), args.cameras):
            report[cam] = row
            ok = ok and cam_ok
    summary = {
        "start_tick": args.start_tick, "duration_sec": args.duration, "fps": FPS,
        "tick_rate": TICK_RATE, "cameras": report, "all_ok": ok,
        "frame_to_tick": "tick = start_tick + frame_index (piecewise map from 1 Hz demo_marktick samples)",
    }
    (out_dir / "alignment.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_ok": ok, "alignment": str(out_dir / "alignment.json")}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
