#!/usr/bin/env python3
"""Verify director labels with a vision LLM (Azure OpenAI, Responses API). CPU only.

For one second: a composite image with the broadcast frame on top and up to
four candidate feeds (A-D) below, one of which is the labelled feed; the
model answers which candidate shows the same scene as the broadcast (or
NONE).  Verdict per second: pass if the answer is the labelled feed.

  python 3_label/verify_labels_gpt.py --sample outputs/gpt_verify/calibration_sample.json --out outputs/gpt_verify/calib.jsonl
Set AZURE_OPENAI_BASE_URL (https://<resource>.services.ai.azure.com/openai/v1)
and AZURE_OPENAI_API_KEY.  This calls a paid API.
"""
from __future__ import annotations
import argparse, base64, io, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, cv2

ENDPOINT = os.environ.get("AZURE_OPENAI_BASE_URL", "")
FFMPEG = "/usr/bin/ffmpeg"
PROMPT = ("The top image is one frame of a live Dota 2 esports broadcast. Below it are candidate camera feeds A-D "
          "rendered from the same match at the same moment, each following one hero. Several candidates may show the "
          "same place and action as the broadcast (same heroes, terrain, spell effects) because several heroes can be "
          "in that scene; others show a different place. Ignore the HUD and differences in zoom or colour. Answer with "
          'JSON only: {"matching": [list of letters whose feed shows the same scene as the broadcast, may be empty], '
          '"best": "A"|"B"|"C"|"D"|"NONE" (the one whose framing is closest), "confidence": 0-1, "reason": "<10 words"}')

def key() -> str:
    if not ENDPOINT or not os.environ.get("AZURE_OPENAI_API_KEY"):
        sys.exit("set AZURE_OPENAI_BASE_URL and AZURE_OPENAI_API_KEY")
    return os.environ["AZURE_OPENAI_API_KEY"]

def grab(p, t, w, h):
    raw = subprocess.check_output([FFMPEG, "-v", "error", "-ss", f"{t+0.5}", "-i", p, "-frames:v", "1", "-vf", f"scale={w}:{h},format=rgb24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()

def composite(clip: dict, t: int, rng: random.Random):
    W = "/".join(clip["frame_npz"].split("/")[:-2]); t_abs = clip["source_window_sec"][0] + t
    lab = clip["camera_labels"][t]
    cands = [lab] + [s for s in clip["visible_slots"][t] if s != lab]
    others = [s for s in range(10) if s not in cands]; rng.shuffle(others)
    cands = (cands + others)[:4]; rng.shuffle(cands)
    vod = grab(W + "/labels/directed_gt.mp4", t_abs, 512, 288)
    tiles = []
    for L, s in zip("ABCD", cands):
        im = grab(f"{W}/aligned/hero_{s}.mp4", t_abs, 256, 256)
        cv2.rectangle(im, (0, 0), (255, 255), (255, 255, 255), 1); cv2.putText(im, L, (6, 28), 0, 1.0, (255, 255, 0), 2)
        tiles.append(im)
    top = np.full((288, 1024, 3), 0, np.uint8); top[:, 256:768] = vod
    img = np.vstack([top, np.hstack(tiles)])
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode(), cands, lab

def ask(client, model, b64, effort=None, retries=5):
    for i in range(retries):
        try:
            kw = {"reasoning": {"effort": effort}} if effort else {}
            r = client.responses.create(model=model, input=[{"role": "user", "content": [
                {"type": "input_text", "text": PROMPT},
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}", "detail": "high"}]}], **kw)
            txt = r.output_text.strip()
            if txt.startswith("```"): txt = txt.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0]
            u = r.usage
            return json.loads(txt), {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}
        except Exception as e:  # rate limit / transient / bad json
            if i == retries - 1: return {"best": "ERROR", "error": str(e)[:200]}, {}
            time.sleep(2 ** i + random.random())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True, help="json list of [clip_id, t, tag]")
    ap.add_argument("--out", required=True); ap.add_argument("--model", default="gpt-6-astra")
    ap.add_argument("--effort", default=None, help="reasoning effort (low/medium/high) for reasoning models")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=ENDPOINT, api_key=key())
    clips = {}
    for sp in ("train", "val", "test"):
        for l in open(f"outputs/real_herocam_dataset/{sp}.jsonl"):
            r = json.loads(l); clips[r["clip_id"]] = r
    sample = json.load(open(args.sample))
    if args.limit: sample = sample[:args.limit]
    done = set()
    if os.path.exists(args.out):
        done = {(json.loads(l)["clip_id"], json.loads(l)["t"]) for l in open(args.out)}
    todo = [s for s in sample if (s[0], s[1]) not in done]
    out = open(args.out, "a"); lock = __import__("threading").Lock()
    def work(s):
        cid, t, tag = s[0], s[1], s[2] if len(s) > 2 else ""
        rng = random.Random(f"{cid}:{t}")
        b64, cands, lab = composite(clips[cid], t, rng)
        ans, usage = ask(client, args.model, b64, args.effort)
        best = ans.get("best", "ERROR")
        chosen = cands["ABCD".index(best)] if best in ("A", "B", "C", "D") else None
        matching = [cands["ABCD".index(x)] for x in (ans.get("matching") or []) if x in ("A", "B", "C", "D")]
        if chosen is not None and chosen not in matching: matching.append(chosen)
        row = {"clip_id": cid, "t": t, "tag": tag, "label": lab, "candidates": cands, "answer": best, "chosen_slot": chosen,
               "matching_slots": matching,
               "verdict": "ERROR" if best == "ERROR" else ("pass" if lab in matching else "fail"),
               "confidence": ans.get("confidence"), "reason": ans.get("reason"), "quality": clips[cid]["label_quality"][t],
               "visible": clips[cid]["visible_slots"][t], "model": args.model, **usage}
        with lock: out.write(json.dumps(row) + "\n"); out.flush()
        return row
    t0 = time.time(); rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, row in enumerate(ex.map(work, todo)):
            rows.append(row)
            if (i + 1) % 25 == 0: print(f"{i+1}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    ti = sum(r.get("input_tokens", 0) for r in rows); to = sum(r.get("output_tokens", 0) for r in rows)
    print(json.dumps({"n": len(rows), "errors": sum(r["verdict"] == "ERROR" for r in rows), "input_tokens": ti, "output_tokens": to,
                      "seconds": round(time.time() - t0)}))

if __name__ == "__main__":
    main()
