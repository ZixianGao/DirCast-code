#!/usr/bin/env python3
"""Global index of the real hero-cam director dataset.

Collects every per-match manifest under ``outputs/real_herocam_<match>/``,
assigns the match-level split from ``configs/herocam_split.json``, and writes
``outputs/real_herocam_dataset/{train,val,test}.jsonl`` plus ``summary.json``.

Per clip the index adds ``train_mask``: 1 for seconds that are valid director
decisions (broadcast state LIVE and a label that comes from the broadcast
itself: hud_visible / screen_nearest / screen_hold / screen_carry / hud_only),
0 otherwise (REPLAY, PRODUCTION, NO_VOD, observer-only fallbacks).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

GOOD = {"hud_visible", "screen_nearest", "screen_hold", "screen_carry"}   # hud_only dropped 2026-09-21: only 52% position-consistent
STRICT = {"hud_visible", "screen_nearest"}   # label observed on screen in that very second


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--split", type=Path, default=Path("configs/herocam_split.json"))
    ap.add_argument("--out", type=Path, default=Path("outputs/real_herocam_dataset"))
    args = ap.parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    of = {int(m): "test" for m in split.get("test", [])}
    of.update({int(m): "val" for m in split.get("val", [])})
    args.out.mkdir(parents=True, exist_ok=True)
    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    per_match = {}
    for man in sorted(glob.glob(str(args.root / "real_herocam_*" / "manifest.jsonl"))):
        if "stale" in man:
            continue
        rows = [json.loads(l) for l in Path(man).read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            continue
        mid = int(rows[0]["provenance"]["match_id"])
        sp = of.get(mid, "train")
        live = good = secs = cuts = 0
        for r in rows:
            r["split"] = sp
            states = r.get("vod_state_labels", ["UNKNOWN"] * len(r["camera_labels"]))
            quals = r.get("label_quality", [None] * len(r["camera_labels"]))
            r["train_mask"] = [int(s == "LIVE" and q in GOOD) for s, q in zip(states, quals)]
            r["strict_mask"] = [int(s == "LIVE" and q in STRICT) for s, q in zip(states, quals)]
            secs += len(states); live += sum(s == "LIVE" for s in states); good += sum(r["train_mask"])
            cuts += sum(a == "CUT_CAMERA" and m for a, m in zip(r["action_labels"], r["train_mask"]))
            buckets[sp].append(r)
        per_match[mid] = {"split": sp, "clips": len(rows), "clip_seconds": secs, "live_seconds": live,
                          "trainable_seconds": good, "cuts_on_trainable": cuts}
    summary = {"splits": {}, "matches": per_match,
               "label_semantics": "camera_labels[t] = hero slot (0-9) whose chase feed shows what the broadcast shows at second t; visible_slots[t] = all heroes on screen; use train_mask to select valid seconds",
               "frames": "[T=36, K=10, 288, 288, 3] uint8 at 1 fps; camera k = hero slot k (Hero Chase feed)"}
    for sp, rows in buckets.items():
        (args.out / f"{sp}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        summary["splits"][sp] = {"matches": sorted(m for m, v in per_match.items() if v["split"] == sp), "clips": len(rows),
                                 "trainable_clip_seconds": sum(sum(r["train_mask"]) for r in rows),
                                 "strict_clip_seconds": sum(sum(r["strict_mask"]) for r in rows)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["splits"], indent=1))


if __name__ == "__main__":
    main()
