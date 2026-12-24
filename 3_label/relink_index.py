#!/usr/bin/env python3
"""Rewrite absolute paths in the dataset index after moving the project.

  python 3_label/relink_index.py --old /old/data_pipeline --new /new/data_pipeline
Rewrites frame_npz / commentary_path in outputs/real_herocam_dataset/*.jsonl
(and any other string field starting with --old), verifies the files exist.
"""
import argparse, json, os
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--old", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--index", default=str(Path(__file__).resolve().parents[1] / "outputs/real_herocam_dataset"))
    a = ap.parse_args(); old, new = a.old.rstrip("/"), a.new.rstrip("/")
    def fix(v):
        if isinstance(v, str) and v.startswith(old): return new + v[len(old):]
        if isinstance(v, dict): return {k: fix(x) for k, x in v.items()}
        if isinstance(v, list): return [fix(x) for x in v]
        return v
    for sp in ("train", "val", "test"):
        p = Path(a.index) / f"{sp}.jsonl"; rows = [fix(json.loads(l)) for l in open(p)]
        missing = sum(1 for r in rows if not os.path.exists(r["frame_npz"]))
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); print(sp, len(rows), "clips, missing npz:", missing)
    s = Path(a.index) / "summary.json"; s.write_text(json.dumps(fix(json.loads(s.read_text())), indent=1))

if __name__ == "__main__":
    main()
