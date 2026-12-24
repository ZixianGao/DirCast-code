#!/usr/bin/env python3
"""Verify / re-derive the replay <-> VOD alignment of every match from the
HUD scans (``1_collect/scan_vod_heroes.py``).

For a match, the evidence that a VOD stretch shows *this* game is that the
hero names read from the HUD belong to the match's ten heroes (OpenDota
match metadata) and that ``vod_time - game_clock`` is constant along the
stretch.  The largest consistent cluster gives the VOD file, the offset and
the covered clock range.  The result is compared with the PD record and
written to ``outputs/alignment_verified/<match>.json`` in the same schema
(``vod_file``, ``vod_time_of_game_time.offset``, ``segment.clock_min/max``)
plus a ``verification`` block, so the build scripts can consume it directly.

Statuses: ``confirmed`` (same VOD, |offset diff| <= 10 s), ``corrected``
(different VOD or offset), ``not_found`` (no consistent cluster), and
``ambiguous`` (two clusters of similar strength).
"""
from __future__ import annotations

import argparse
import difflib
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

PD = Path(os.environ.get("PD_ROOT", Path(__file__).resolve().parents[1]))


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def hero_names_of_match(mid: int, consts: dict) -> list[str]:
    meta = json.loads((PD / "data" / "meta" / "matches" / f"{mid}.json").read_text(encoding="utf-8"))
    out = []
    for p in meta["players"]:
        h = consts.get(str(p["hero_id"]))
        if h:
            out.append(h["localized_name"])
    return out


def match_name(text: str, names: list[str]) -> tuple[str | None, float]:
    t = norm(text)
    if len(t) < 3:
        return None, 0.0
    best, score = None, 0.0
    words = re.findall(r"[a-z]{3,}", text.lower())
    for n in names:
        c = norm(n)
        if len(c) >= 3 and c in t:
            s = 1.0
        else:
            s = max(difflib.SequenceMatcher(None, t, c).ratio(),
                    max((difflib.SequenceMatcher(None, w, c).ratio() for w in words), default=0.0))
        if s > score:
            best, score = n, s
    return best, score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-dir", type=Path, default=Path("outputs/vod_scan"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/alignment_verified"))
    ap.add_argument("--min-score", type=float, default=0.85)
    ap.add_argument("--offset-tol", type=float, default=6.0)
    ap.add_argument("--min-heroes", type=int, default=7, help="distinct heroes a cluster must contain")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    consts = json.loads((PD / "data" / "s4" / "hero_constants.json").read_text(encoding="utf-8"))
    scans: dict[str, list[dict]] = {}
    for p in sorted(args.scan_dir.glob("*.jsonl")):
        scans[p.stem] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    report = []
    for ap_ in sorted(glob.glob(str(PD / "data" / "meta" / "alignment" / "*.json"))):
        rec = json.loads(Path(ap_).read_text(encoding="utf-8"))
        mid = int(rec["match_id"])
        names = hero_names_of_match(mid, consts)
        best = None
        candidates = []
        for vod_stem, rows in scans.items():
            pts = []
            for r in rows:
                if r.get("hero") and r.get("clock") is not None and r["clock"] >= 0:
                    n, s = match_name(r["hero"], names)
                    if n and s >= args.min_score:
                        pts.append((float(r["t"]), int(r["clock"]), n))
            if len(pts) < 4:
                continue
            offs = np.array([t - c for t, c, _ in pts])
            # greedy clustering of offsets
            used = np.zeros(len(pts), bool)
            for i in np.argsort(offs):
                if used[i]:
                    continue
                sel = np.abs(offs - offs[i]) <= args.offset_tol
                sel &= ~used
                if sel.sum() < 4:
                    continue
                idx = np.where(sel)[0]
                heroes = {pts[j][2] for j in idx}
                if len(heroes) < 3:
                    continue
                used |= sel
                ts = [pts[j][0] for j in idx]
                clocks = [pts[j][1] for j in idx]
                candidates.append({"vod": vod_stem, "offset": float(np.median(offs[idx])), "n": int(len(idx)),
                                   "heroes": sorted(heroes), "vod_span": [min(ts), max(ts)],
                                   "clock_span": [min(clocks), max(clocks)]})
        # Teams reuse heroes across a tournament, so a cluster is only evidence
        # for *this* game when most of its ten heroes were read there.
        strong = [c for c in candidates if len(c["heroes"]) >= args.min_heroes
                  and c["clock_span"][1] <= float(rec.get("match_duration", 10**9)) + 90]
        strong.sort(key=lambda c: (-len(c["heroes"]), -c["n"]))
        status = "not_found"
        chosen = None
        if strong:
            chosen = strong[0]
            others = [c for c in strong[1:] if c["vod"] != chosen["vod"] or abs(c["offset"] - chosen["offset"]) > 60]
            pd_vod = Path(rec["vod_file"]).stem
            pd_off = float(rec["vod_time_of_game_time"]["offset"])
            same = (pd_vod == chosen["vod"]) and abs(pd_off - chosen["offset"]) <= 10.0
            if same:
                status = "confirmed"   # independent PD evidence agrees with the strongest cluster
            elif others and len(others[0]["heroes"]) >= len(chosen["heroes"]) - 1 and others[0]["n"] >= 0.7 * chosen["n"]:
                status = "ambiguous"
            else:
                status = "corrected"
        row = {"match_id": mid, "status": status, "pd_vod": Path(rec["vod_file"]).stem,
               "pd_offset": rec["vod_time_of_game_time"]["offset"], "pd_clock": [rec["segment"].get("clock_min"), rec["segment"].get("clock_max")],
               "found": chosen, "n_candidates": len(candidates), "duration": rec.get("match_duration")}
        report.append(row)
        if chosen and status in ("confirmed", "corrected"):
            out = dict(rec)
            vod_file = next((f for f in glob.glob(str(PD / "data" / "vods" / "*.mp4")) if Path(f).stem == chosen["vod"]), None)
            out["vod_file"] = f"vods/{Path(vod_file).name}" if vod_file else rec["vod_file"]
            out["vod_time_of_game_time"] = {"offset": chosen["offset"], "verified_by": "hud_hero_names+clock",
                                            "pd_offset": rec["vod_time_of_game_time"]["offset"]}
            seg = dict(rec.get("segment", {}))
            if status == "corrected":
                # Coverage from the cluster (60 s sampling, so pad by one step);
                # the per-second VOD state later marks NO_VOD/REPLAY exactly.
                step = 60.0
                lo = max(0, int(chosen["clock_span"][0] - step))
                hi = int(min(rec.get("match_duration", 10**9), chosen["clock_span"][1] + step))
                seg.update({"offset": chosen["offset"], "vod_start": chosen["vod_span"][0] - step, "vod_end": chosen["vod_span"][1] + step,
                            "clock_min": lo, "clock_max": hi, "offset_std": 1.0, "n_samples": chosen["n"]})
            else:
                # Confirmed: keep the PD coverage and offset (refined by clock OCR downstream).
                out["vod_time_of_game_time"]["offset"] = rec["vod_time_of_game_time"]["offset"]
            out["segment"] = seg
            out["verification"] = row
            (args.out_dir / f"{mid}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for r in report:
        f = r["found"] or {}
        print(f"{r['match_id']} {r['status']:10s} pd={r['pd_vod']}@{float(r['pd_offset']):.0f} clock{r['pd_clock']} "
              f"found={f.get('vod')}@{f.get('offset', 0):.0f} n={f.get('n')} clock{f.get('clock_span')} heroes={len(f.get('heroes', []))}")


if __name__ == "__main__":
    main()
