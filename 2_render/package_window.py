#!/usr/bin/env python3
"""Package one aligned multi-camera window into streaming NPZ clips.

Bridges ``build_window_labels.py`` (one row per second) and
``package_true_multicamera_stream.py`` (one label row per 36 s / 18 s clip)
so that every clip carries complete ``camera_labels`` and the packager can
mark the result gold.  The per-clip ``split`` is assigned here from the
window's game clock so a match never leaks across splits by accident.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _observer_selection(window_dir: Path) -> dict | None:
    p = window_dir / "labels" / "observer_selection.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    return {"chosen": r.get("chosen_observer"), "agreement": r.get("agreement"), "margin": r.get("margin_over_second")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-dir", type=Path, required=True,
                    help="directory holding aligned/<cam>.mp4, aligned/alignment.json and labels/labels.jsonl")
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--window", type=int, default=36)
    ap.add_argument("--stride", type=int, default=18)
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--camera-config", type=Path, default=Path("configs/dota_hero_chase_cameras.json"))
    ap.add_argument("--clip-prefix", default=None,
                    help="clip id prefix; default dota_<video_id>_t<start_tick>")
    ap.add_argument("--manifest-only", action="store_true",
                    help="do not rewrite NPZ files; refresh label fields of the existing manifest from labels.jsonl")
    args = ap.parse_args()

    align = json.loads((args.window_dir / "aligned" / "alignment.json").read_text(encoding="utf-8"))
    if not align.get("all_ok"):
        raise SystemExit("alignment.json reports failures; refusing to package")
    cams = list(align["cameras"].keys())
    duration = int(align["duration_sec"])
    start_tick = int(align["start_tick"])
    labels = [json.loads(l) for l in (args.window_dir / "labels" / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(labels) != duration:
        raise SystemExit(f"labels cover {len(labels)} s but window is {duration} s")
    window_meta = json.loads((args.window_dir / "labels" / "window.json").read_text(encoding="utf-8"))
    cam_order = json.loads(args.camera_config.read_text(encoding="utf-8"))
    cam_ids = [c["camera_id"] for c in cam_order if c["camera_id"] in cams]
    if len(cam_ids) != len(cams):
        raise SystemExit(f"aligned cameras {cams} do not match {args.camera_config}")

    # Same window grid as the packager.
    starts = list(range(0, max(1, duration - args.window + 1), args.stride))
    last = max(0, duration - args.window)
    if not starts or starts[-1] != last:
        starts.append(last)
    video_tag = args.video_id
    prefix = args.clip_prefix or f"dota_{video_tag}_t{start_tick}"
    rows = []
    for wi, s in enumerate(starts):
        steps = min(args.window, duration - s)
        seg = labels[s: s + steps]
        rows.append({
            "clip_id": f"dota_{video_tag}_stream_{wi:05d}",
            "split": args.split,
            "camera_labels": [cam_ids.index(r["camera_id"]) for r in seg],
            "action_labels": [r["action"] for r in seg],
            "target_labels": [r["target_entity"] for r in seg],
            "hold_labels": [r["hold_duration_sec"] for r in seg],
            "speed_labels": [1.0] * steps,
            "vod_state_labels": [r.get("vod_state", "UNKNOWN") for r in seg],
            "label_quality": [r.get("label_quality") for r in seg],
            "visible_slots": [r.get("vod_screen_visible", []) for r in seg],
            "replay_tick_start": seg[0]["replay_tick_range"][0],
            "vod_time_start": seg[0]["vod_time_sec"],
            "game_clock_start": seg[0]["game_clock_sec"],
        })
    labels_path = args.window_dir / "package_labels.jsonl"
    labels_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out_dir = args.window_dir / "package"
    if args.manifest_only:
        manifest = out_dir / "manifest.jsonl"
        refreshed = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            wi = int(r["clip_id"].rsplit("_", 1)[1])
            lab = rows[wi]
            for k in ("camera_labels", "action_labels", "target_labels", "hold_labels", "vod_state_labels", "label_quality", "visible_slots"):
                r[k] = lab[k]
            r["provenance"]["primary_observer"] = window_meta["primary_observer"]
            r["provenance"]["camera_label_semantics"] = window_meta["camera_label_semantics"]
            r["provenance"]["observer_selection"] = _observer_selection(args.window_dir)
            r["provenance"]["vod_covered_seconds"] = window_meta.get("vod_covered_seconds")
            refreshed.append(r)
        manifest.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in refreshed), encoding="utf-8")
        print(json.dumps({"clips": len(refreshed), "manifest": str(manifest), "manifest_only": True}))
        return
    cmd = [sys.executable, "2_render/package_true_multicamera_stream.py",
           "--camera-dir", str(args.window_dir / "aligned"), "--camera-ids", *cam_ids,
           "--video-id", video_tag, "--duration", str(duration), "--output-dir", str(out_dir),
           "--labels", str(labels_path), "--width", str(args.width), "--height", str(args.height),
           "--window", str(args.window), "--stride", str(args.stride)]
    subprocess.run(cmd, check=True)
    # Enrich the packager manifest with provenance that only this layer knows.
    manifest = out_dir / "manifest.jsonl"
    enriched = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        lab = next(x for x in rows if x["clip_id"] == r["clip_id"])
        r["clip_id"] = f"{prefix}_{r['clip_id'].rsplit('_', 1)[1]}"
        r["vod_state_labels"] = lab["vod_state_labels"]
        r["label_quality"] = lab["label_quality"]
        r["visible_slots"] = lab["visible_slots"]
        r["replay_tick_start"] = lab["replay_tick_start"]
        r["vod_time_start"] = lab["vod_time_start"]
        r["game_clock_start"] = lab["game_clock_start"]
        r["provenance"].update({
            "render_source": "dota_client_hero_chase" if all(c.get("mode") == "hero" for c in cam_order) else "dota_client_free_camera",
            "camera_config": str(args.camera_config),
            "camera_label_semantics": window_meta["camera_label_semantics"],
            "primary_observer": window_meta["primary_observer"],
            "observer_selection": _observer_selection(args.window_dir),
            "vod_covered_seconds": window_meta.get("vod_covered_seconds"),
            "directed_gt_video": str((args.window_dir / "labels" / "directed_gt.mp4").resolve()),
            "commentary_audio": str((args.window_dir / "labels" / "commentary.wav").resolve()),
            "labels": str((args.window_dir / "labels" / "labels.jsonl").resolve()),
            "alignment": str((args.window_dir / "aligned" / "alignment.json").resolve()),
            "match_id": window_meta["match_id"],
            "gpu_constraint": "CUDA_VISIBLE_DEVICES=0,1",
        })
        enriched.append(r)
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in enriched), encoding="utf-8")
    print(json.dumps({"clips": len(enriched), "manifest": str(manifest)}))


if __name__ == "__main__":
    main()
