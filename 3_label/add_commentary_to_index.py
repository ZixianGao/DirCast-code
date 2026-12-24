#!/usr/bin/env python3
"""Attach commentary text to every clip of the dataset index.

Adds per clip: `commentary_path` (labels/commentary.jsonl of the window) and
`commentary_by_second` (list of strings, one per clip second, words whose
start time falls in that second; "" when nobody speaks).  Labels untouched.
With --polished it reads the LLM-polished text (3_label/polish_commentary.py) and
writes a second index, outputs/real_herocam_dataset_polished/.
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; IDX = ROOT / "outputs/real_herocam_dataset"

def main():
    import sys
    polished = "--polished" in sys.argv          # LLM-polished transcripts (3_label/polish_commentary.py) -> outputs/real_herocam_dataset_polished
    out_dir = ROOT / "outputs/real_herocam_dataset_polished" if polished else IDX; out_dir.mkdir(exist_ok=True)
    cache = {}; stats = {}
    for sp in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(IDX / f"{sp}.jsonl")]; have = 0; spoken = 0; secs = 0
        for r in rows:
            lab = Path(r["frame_npz"]).parent.parent / "labels"
            p = lab / ("commentary_by_second_polished.jsonl" if polished else "commentary_by_second.jsonl")
            if p not in cache:
                cache[p] = [json.loads(l)["text"] for l in open(p)] if p.exists() else None
            by = cache[p]; t0 = int(r["source_window_sec"][0]); n = len(r["camera_labels"])
            if by is None:
                r["commentary_path"] = None; r["commentary_by_second"] = None; continue
            r["commentary_path"] = str(lab / "commentary.jsonl"); r["commentary_by_second"] = [by[t0 + t] if t0 + t < len(by) else "" for t in range(n)]
            have += 1; secs += n; spoken += sum(1 for x in r["commentary_by_second"] if x)
        (out_dir / f"{sp}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        stats[sp] = {"clips": len(rows), "clips_with_commentary": have, "speech_seconds_share": round(spoken / max(secs, 1), 3)}
    s = json.loads((IDX / "summary.json").read_text())
    s["commentary"] = {"model": "faster-whisper large-v3-turbo int8 CPU" + (" + gpt-5-mini polish (Proact-VL pipeline)" if polished else ""), **stats}
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1)); print(json.dumps(stats))

if __name__ == "__main__":
    main()
