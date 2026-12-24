#!/usr/bin/env python3
"""Per-second director labels and broadcast ground truth for one replay window.

Inputs
  * the observer trace produced by ``dota_observer_extract -camera-state``
    (must contain ``game_clock`` rows, i.e. the 2026-09-14 build);
  * the PD alignment record (``data/meta/alignment/<match>.json``) giving
    ``vod_time = game_clock + offset``;
  * the broadcast VOD.

Outputs (in ``--out``)
  * ``labels.jsonl``  one row per second: replay tick range, game clock,
    VOD time, each human observer's focused unit and its world position, the
    nearest fixed camera to that unit, and the primary observer's label;
  * ``directed_gt.mp4`` / ``commentary.wav``  the real broadcast output for
    exactly the same seconds (video without audio, mono 16 kHz audio);
  * ``window.json``  provenance and the tick/clock/VOD arithmetic used.

Camera-choice labels: with a hero-chase camera set (``mode: hero`` entries in
``--cameras``) the label is the player slot of the hero the primary observer
focuses (``target_entity.m_iPlayerID / 2``; manta reports doubled ids), which
is exactly the feed a human director selected.  Non-hero targets (courier,
creep, ward) map to the nearest hero by world position from the ``hero_state``
rows.  With a fixed-camera set the label is the camera nearest to the focused
unit.  ``directed_gt.mp4`` is the only true human output.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

TICK_RATE = 30
FFMPEG = "/usr/bin/ffmpeg"


def world_xy(target: dict) -> tuple[float, float] | None:
    try:
        return (float(target["CBodyComponent.m_cellX"]) * 128.0 + float(target["CBodyComponent.m_vecX"]) - 16384.0,
                float(target["CBodyComponent.m_cellY"]) * 128.0 + float(target["CBodyComponent.m_vecY"]) - 16384.0)
    except (KeyError, TypeError):
        return None


def unit_name(target: dict) -> str:
    cls = str(target.get("class", ""))
    return cls.removeprefix("CDOTA_Unit_Hero_") if cls.startswith("CDOTA_Unit_Hero_") else cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--alignment", type=Path, required=True, help="PD data/meta/alignment/<match>.json")
    ap.add_argument("--vod", type=Path, required=True)
    ap.add_argument("--cameras", type=Path, default=Path("configs/dota_hero_chase_cameras.json"))
    ap.add_argument("--start-tick", type=int, required=True)
    ap.add_argument("--duration", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pauses", type=Path, default=None, help="dota_observer_extract -pause-state output (default outputs/pause_state/<match>.jsonl)")
    ap.add_argument("--primary-observer", type=int, default=None,
                    help="player id of the observer whose focus defines camera labels (default: most active)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cams = json.loads(args.cameras.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in args.trace.read_text(encoding="utf-8").splitlines() if l.strip()]
    clock = [r for r in rows if r["kind"] == "game_clock"]
    if not clock:
        raise SystemExit("trace has no game_clock rows; re-run dota_observer_extract (2026-09-14 build)")
    horn = next((r["tick"] for r in clock if r["payload"].get("m_pGameRules.m_nGameState") == 5), None)
    if horn is None:
        raise SystemExit("no GAME_IN_PROGRESS transition in trace")
    end = next((r["tick"] for r in clock if r["payload"].get("m_pGameRules.m_nGameState") == 6), None)
    align = json.loads(args.alignment.read_text(encoding="utf-8"))
    # Pause-aware clock (common/pause_clock.py): ticks and the broadcast run
    # in real time through a game pause, the game clock does not.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    import pause_clock
    pc = pause_clock.PauseClock(args.pauses) if args.pauses else pause_clock.for_match(align["match_id"])
    horn = pc.horn
    offset, offset_info = pc.offset_at_horn(align)
    seg = align.get("segment", {})
    # The VOD may cover only part of the game (stream started late, cut
    # early).  Seconds outside [clock_min, clock_max] have no broadcast GT.
    cov_lo = float(seg.get("clock_min", 0.0))
    cov_hi = float(seg.get("clock_max", 10**9))
    lo, hi = args.start_tick, args.start_tick + args.duration * TICK_RATE
    if lo < horn or (end is not None and hi > end):
        print(f"[labels] warning: window [{lo},{hi}) is not fully inside the in-progress game [{horn},{end})")

    hero_mode = all(c.get("mode") == "hero" for c in cams)
    slot_of_cam = {c["camera_id"]: int(c["slot"]) for c in cams if c.get("mode") == "hero"}
    cam_of_slot = {v: k for k, v in slot_of_cam.items()}
    # Hero positions (1 Hz rows) for slot naming and nearest-hero fallback.
    hero_rows = [r for r in rows if r["kind"] == "hero_state"]
    if hero_mode and not hero_rows:
        raise SystemExit("hero camera set needs hero_state rows; re-run dota_observer_extract (2026-09-15 build)")
    hero_name_of_slot: dict[int, str] = {}
    hero_pos: dict[int, list[tuple[int, tuple[float, float]]]] = defaultdict(list)
    for r in hero_rows:
        f = r["payload"]
        pid = f.get("m_iPlayerID")
        if pid is None or pid < 0:
            continue
        slot = int(pid) // 2
        hero_name_of_slot.setdefault(slot, unit_name(f))
        xy = world_xy(f)
        if xy is not None:
            hero_pos[slot].append((r["tick"], xy))
    def hero_xy_at(slot: int, tick: int) -> tuple[float, float] | None:
        seq = hero_pos.get(slot)
        if not seq:
            return None
        best = None
        for t, xy in seq:
            if t <= tick:
                best = xy
            else:
                break
        return best
    def nearest_slot(xy: tuple[float, float], tick: int) -> int | None:
        cand = [(math.hypot(xy[0] - h[0], xy[1] - h[1]), s) for s in cam_of_slot if (h := hero_xy_at(s, tick)) is not None]
        return min(cand)[1] if cand else None

    # Observer state: carry the latest focused unit per player forward.
    states = [r for r in rows if r["kind"] == "camera_state"]
    states.sort(key=lambda r: r["tick"])
    observers = defaultdict(int)
    for r in states:
        f = r["payload"]["fields"]
        if f.get("m_bUsingAssistedCameraOperator") and lo <= r["tick"] < hi:
            observers[int(f["m_nPlayerID"])] += 1
    if not observers:
        # Fall back to any player controller with focus updates in the window.
        for r in states:
            f = r["payload"]["fields"]
            if lo <= r["tick"] < hi and f.get("target_entity"):
                observers[int(f["m_nPlayerID"])] += 1
    primary = args.primary_observer if args.primary_observer is not None else max(observers, key=observers.get)

    latest: dict[int, dict] = {}
    cursor = 0
    labels = []
    prev_cam = None
    for sec in range(args.duration):
        a = lo + sec * TICK_RATE
        b = a + TICK_RATE
        while cursor < len(states) and states[cursor]["tick"] < b:
            f = states[cursor]["payload"]["fields"]
            latest[int(f["m_nPlayerID"])] = {"tick": states[cursor]["tick"], **f}
            cursor += 1
        obs_rows = {}
        for pid in sorted(observers):
            st = latest.get(pid)
            tgt = (st or {}).get("target_entity")
            xy = world_xy(tgt) if tgt else None
            nearest = None
            slot = None
            if tgt and str(tgt.get("class", "")).startswith("CDOTA_Unit_Hero_") and tgt.get("m_iPlayerID") is not None and int(tgt["m_iPlayerID"]) >= 0:
                slot = int(tgt["m_iPlayerID"]) // 2
                if slot not in cam_of_slot:
                    slot = None
            if hero_mode:
                if slot is None and xy is not None:
                    slot = nearest_slot(xy, b)
                nearest = cam_of_slot.get(slot) if slot is not None else None
            elif xy is not None:
                nearest = min(cams, key=lambda c: (xy[0] - c["lookat"][0]) ** 2 + (xy[1] - c["lookat"][1]) ** 2)["camera_id"]
            obs_rows[str(pid)] = {
                "unit": unit_name(tgt) if tgt else None,
                "unit_index": tgt.get("index") if tgt else None,
                "unit_slot": slot,
                "xy": [round(xy[0], 1), round(xy[1], 1)] if xy else None,
                "nearest_camera": nearest,
                "zoom": (st or {}).get("m_flCameraZoomAmount"),
                "state_tick": (st or {}).get("tick"),
            }
        prim = obs_rows.get(str(primary), {})
        cam = prim.get("nearest_camera") or prev_cam or cams[0]["camera_id"]
        game_clock = pc.clock(a)
        paused = pc.is_paused(a) or pc.is_paused(b - 1)
        covered = (cov_lo <= game_clock <= cov_hi - 1) and not paused
        labels.append({
            "vod_covered": covered,
            "game_paused": paused,
            "time_sec": sec,
            "replay_tick_range": [a, b],
            "game_clock_sec": round(game_clock, 3),
            "vod_time_sec": round(pc.vod_time(a, offset), 3),
            "camera_id": cam,
            "camera_index": next(i for i, c in enumerate(cams) if c["camera_id"] == cam),
            "action": "CUT_CAMERA" if (sec == 0 or cam != prev_cam) else "HOLD_LIVE",
            "target_entity": prim.get("unit"),
            "target_xy": prim.get("xy"),
            "observers": obs_rows,
            "label_quality": "observer_focused_hero" if (hero_mode and prim.get("unit_slot") is not None and prim.get("unit", "") and str(prim.get("unit")).lower() in (hero_name_of_slot.get(prim.get("unit_slot"), "").lower(),)) else ("derived_nearest_hero" if hero_mode else "derived_from_observer_focus"),
        })
        prev_cam = cam
    for i, row in enumerate(labels):
        j = i + 1
        while j < len(labels) and labels[j]["camera_id"] == row["camera_id"]:
            j += 1
        row["hold_duration_sec"] = j - i
    (args.out / "labels.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labels), encoding="utf-8")

    vod_start = pc.vod_time(lo, offset)
    n_cov = sum(r["vod_covered"] for r in labels)
    if n_cov == 0:
        print(f"[labels] window has no VOD coverage (clock {pc.clock(lo):.0f}-{pc.clock(hi):.0f}, covered {cov_lo:.0f}-{cov_hi:.0f}); no directed_gt cut")
        for f in ("directed_gt.mp4", "commentary.wav"):
            (args.out / f).unlink(missing_ok=True)
    else:
      # The cut depends only on (vod, vod_start, duration); reuse it when the
      # labels are rebuilt with another primary observer.
      prev = {}
      if (args.out / "window.json").exists():
          try:
              prev = json.loads((args.out / "window.json").read_text(encoding="utf-8"))
          except Exception:
              prev = {}
      cached = (prev.get("vod") == str(args.vod.resolve()) and abs(float(prev.get("vod_start_sec", -1)) - vod_start) < 1e-3
                and int(prev.get("duration_sec", -1)) == args.duration and (args.out / "directed_gt.mp4").exists()
                and (args.out / "commentary.wav").exists())
      if not cached:
          subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", f"{vod_start:.3f}", "-i", str(args.vod),
                          "-t", str(args.duration), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "8",
                          "-pix_fmt", "yuv420p", str(args.out / "directed_gt.mp4")], check=True)
          subprocess.run([FFMPEG, "-y", "-v", "error", "-ss", f"{vod_start:.3f}", "-i", str(args.vod),
                          "-t", str(args.duration), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                          str(args.out / "commentary.wav")], check=True)
    window = {
        "match_id": align["match_id"], "start_tick": lo, "end_tick": hi, "duration_sec": args.duration,
        "horn_tick": horn, "end_tick_of_game": end, "tick_rate": TICK_RATE,
        "game_clock_start_sec": pc.clock(lo), "vod_offset_sec": offset,
        "vod_offset_reference": "horn tick; vod_time = (tick - horn)/30 + offset (pause-aware)", "vod_offset_fit": offset_info,
        "pause_intervals_ticks": pc.intervals, "paused_seconds_in_window": sum(r["game_paused"] for r in labels),
        "vod_offset_std_sec": align.get("segment", {}).get("offset_std"),
        "vod_start_sec": vod_start, "vod": str(args.vod.resolve()),
        "vod_covered_seconds": n_cov, "vod_clock_coverage": [cov_lo, cov_hi],
        "primary_observer": primary, "observer_activity": dict(sorted(observers.items())),
        "trace": str(args.trace.resolve()),
        "camera_label_semantics": ("hero-chase feed of the hero the primary observer focused (slot = m_iPlayerID/2); non-hero targets -> nearest hero" if hero_mode else "fixed camera nearest to the primary observer's focused unit; not a recorded human camera"),
        "camera_set": str(args.cameras), "hero_of_slot": {str(k): v for k, v in sorted(hero_name_of_slot.items())},
    }
    (args.out / "window.json").write_text(json.dumps(window, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    cuts = sum(r["action"] == "CUT_CAMERA" for r in labels)
    print(json.dumps({"out": str(args.out), "seconds": len(labels), "cuts": cuts,
                      "primary_observer": primary, "vod_start_sec": round(vod_start, 3)}))


if __name__ == "__main__":
    main()
