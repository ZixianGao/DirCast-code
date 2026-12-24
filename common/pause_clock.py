#!/usr/bin/env python3
"""Tick <-> game clock <-> VOD time with game pauses.

Replay ticks keep running (30/s, real time) while the game is paused; the
game clock does not.  A live broadcast also keeps running through a pause.
So for a tick T after the horn:

    game_clock(T) = (T - horn - paused_ticks_in[horn, T)) / 30
    vod_time(T)   = (T - horn) / 30 + offset_at_horn

``offset_at_horn`` is fitted from clock-OCR samples (vod_time_i, ocr_clock_i):
``vod_time_i - ocr_clock_i - paused_seconds_before_clock(ocr_clock_i)``.
Before 2026-09-20 the pipeline used ``vod = clock + offset`` with
``clock = (T - horn)/30``, which misplaced every second after a pause by the
pause length (10-230 s in 17 of 27 matches).

Pause intervals come from ``dota_observer_extract -pause-state``
(``outputs/pause_state/<match>.jsonl``).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

TICK_RATE = 30
ROOT = Path(__file__).resolve().parents[1]


class PauseClock:
    def __init__(self, path: Path):
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if '"pause_state"' in l]
        if not rows:
            raise SystemExit(f"{path}: no pause_state rows; run dota_observer_extract -pause-state")
        g = "m_pGameRules."
        self.horn = next(r["tick"] for r in rows if r["payload"].get(g + "m_nGameState") == 5)
        self.end = next((r["tick"] for r in rows if r["payload"].get(g + "m_nGameState") == 6), None)
        iv, st = [], None
        for r in rows:
            p = bool(r["payload"].get(g + "m_bGamePaused"))
            if p and st is None:
                st = r["tick"]
            elif not p and st is not None:
                iv.append((st, r["tick"]))
                st = None
        if st is not None:
            iv.append((st, rows[-1]["tick"]))
        self.intervals = [(max(a, self.horn), b) for a, b in iv if b > self.horn]

    def paused_ticks(self, tick: int) -> int:
        return sum(max(0, min(b, tick) - a) for a, b in self.intervals if a < tick)

    def is_paused(self, tick: int) -> bool:
        return any(a <= tick < b for a, b in self.intervals)

    def clock(self, tick: int) -> float:
        return (tick - self.horn - self.paused_ticks(tick)) / TICK_RATE

    def paused_sec_before_clock(self, clock: float) -> float:
        """Paused seconds (after the horn) that precede game clock ``clock``."""
        tot = 0
        for a, b in self.intervals:
            if (a - self.horn - tot) / TICK_RATE <= clock:
                tot += b - a
        return tot / TICK_RATE

    def vod_time(self, tick: int, offset_at_horn: float) -> float:
        return (tick - self.horn) / TICK_RATE + offset_at_horn

    def offset_at_horn(self, align: dict) -> tuple[float, dict]:
        """Horn-referenced VOD offset from an alignment record (refined if possible)."""
        v = align["vod_time_of_game_time"]
        samples = [s for s in align.get("refine_samples", []) if s.get("ocr_clock") is not None]
        res = [s["vod_time"] - s["ocr_clock"] - self.paused_sec_before_clock(s["ocr_clock"]) for s in samples
               if abs(s["ocr_clock"] - s["expected_clock"]) <= 400]
        if len(res) >= 5:
            med = statistics.median(res)
            inl = [x for x in res if abs(x - med) <= 2.0]
            if len(inl) >= 5:
                # OCR clocks are whole seconds (floor): same convention as the old refinement.
                return statistics.median(inl), {"method": "refine_samples_pause_aware", "samples": len(res), "inliers": len(inl)}
        # Fallback: the clock-referenced offset was fitted around the middle of the covered range.
        seg = align.get("segment", {})
        mid = (float(seg.get("clock_min", 0)) + float(seg.get("clock_max", align.get("match_duration", 0)))) / 2
        return float(v["offset"]) - self.paused_sec_before_clock(mid), {"method": "fallback_mid_coverage"}


def for_match(match_id: int | str) -> PauseClock:
    return PauseClock(ROOT / "outputs" / "pause_state" / f"{match_id}.jsonl")


if __name__ == "__main__":
    import glob
    for f in sorted(glob.glob(str(ROOT / "outputs/real_herocam_[0-9]*/alignment_refined.json"))):
        if "stale" in f:
            continue
        a = json.loads(Path(f).read_text())
        pc = for_match(a["match_id"])
        off, info = pc.offset_at_horn(a)
        print(a["match_id"], "old clock offset", round(a["vod_time_of_game_time"]["offset"], 2), "-> horn offset", round(off, 2),
              "diff", round(a["vod_time_of_game_time"]["offset"] - off, 1), info, "pauses(s)", [round((b - x) / 30) for x, b in pc.intervals])
