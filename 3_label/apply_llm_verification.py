#!/usr/bin/env python3
"""Fold LLM verification verdicts into the dataset index.

Reads verify_labels_gpt.py outputs (per second: pass / fail / ERROR), maps
them to every clip that contains that window second (clips overlap) and
writes `llm_verdict` (per second: "pass", "fail", "error" or null = not
checked) and `verified_mask` = train_mask AND verdict != "fail" into the
index jsonl files.  Labels themselves are not changed.
"""
import glob, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDX = ROOT / "outputs" / "real_herocam_dataset"

def main():
    files = sys.argv[1:] or glob.glob(str(ROOT / "outputs/gpt_verify/verify_*.jsonl"))
    start = {}   # clip_id -> window second of the clip's first frame
    for sp in ("train", "val", "test"):
        for l in open(IDX / f"{sp}.jsonl"):
            r = json.loads(l); start[r["clip_id"]] = int(r["source_window_sec"][0])
    verdict = {}  # (video_id, window_start_tick, window_second) -> verdict
    for f in files:
        for l in open(f):
            r = json.loads(l)
            cid = r["clip_id"]; vid, win, idx = cid.split("_")[1], cid.split("_")[2], int(cid.split("_")[3])
            sec = start[cid] + r["t"]
            v = r["verdict"].lower()
            verdict[(vid, win, sec)] = v if v != "error" else "error"
    stats = {"checked": len(verdict), "fail": sum(v == "fail" for v in verdict.values()), "error": sum(v == "error" for v in verdict.values())}
    out = {}
    for sp in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(IDX / f"{sp}.jsonl")]
        tot = kept = 0
        for r in rows:
            cid = r["clip_id"]; vid, win, idx = cid.split("_")[1], cid.split("_")[2], int(cid.split("_")[3])
            r["llm_verdict"] = [verdict.get((vid, win, start[cid] + t)) for t in range(len(r["camera_labels"]))]
            r["verified_mask"] = [int(m and v != "fail") for m, v in zip(r["train_mask"], r["llm_verdict"])]
            tot += sum(r["train_mask"]); kept += sum(r["verified_mask"])
        (IDX / f"{sp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        out[sp] = {"trainable_clip_seconds": tot, "verified_clip_seconds": kept}
    s = json.loads((IDX / "summary.json").read_text()); s["llm_verification"] = {"source": files, **stats, "per_split": out}
    (IDX / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({**stats, "per_split": out}))

if __name__ == "__main__":
    main()
