#!/usr/bin/env python3
"""Transcribe a window's broadcast commentary (CPU, faster-whisper large-v3-turbo).

Writes labels/commentary.jsonl: one row per Whisper segment with word-level
timestamps (seconds on the window timeline, same as labels.jsonl time_sec),
plus labels/commentary_by_second.jsonl: the words spoken during each second.
A vocabulary prompt (the match's hero and player names) biases name
recognition.  Usage: transcribe_commentary.py --window-dir <dir> [--threads 12]
"""
import argparse, json, os, sys, wave
from pathlib import Path
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

PD = Path(os.environ.get("PD_ROOT", Path(__file__).resolve().parents[1]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--window-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--model", default="large-v3-turbo")
    a = ap.parse_args(); lab = a.window_dir / "labels"
    wav = lab / "commentary.wav"
    if not wav.exists(): print(json.dumps({"window": str(a.window_dir), "status": "no_audio"})); return
    meta = json.loads((lab / "window.json").read_text())
    heroes = [h.replace("_", " ") for h in meta["hero_of_slot"].values()]
    try:
        pd = json.loads((PD / "data/meta/matches" / f"{meta['match_id']}.json").read_text())
        players = [p.get("name") or p.get("personaname") or "" for p in pd["players"][:10]]
    except Exception:
        players = []
    prompt = "Dota 2 esports commentary. Heroes: " + ", ".join(heroes) + ". Players: " + ", ".join(p for p in players if p) + "."
    w = wave.open(str(wav)); assert w.getframerate() == 16000 and w.getnchannels() == 1
    audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    from faster_whisper import WhisperModel
    m = WhisperModel(a.model, device="cpu", compute_type="int8", cpu_threads=a.threads)
    segs, info = m.transcribe(audio, language="en", beam_size=5, vad_filter=True, initial_prompt=prompt, word_timestamps=True,
                              condition_on_previous_text=False)
    rows = []; n = int(meta.get("duration_sec", 300)); per_sec = [[] for _ in range(n)]
    for s in segs:
        words = [{"w": x.word.strip(), "start": round(x.start, 2), "end": round(x.end, 2), "p": round(x.probability, 2)} for x in (s.words or [])]
        rows.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(), "words": words, "no_speech_prob": round(s.no_speech_prob, 3)})
        for x in words:
            t = int(x["start"])
            if 0 <= t < n: per_sec[t].append(x["w"])
    (lab / "commentary.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (lab / "commentary_by_second.jsonl").write_text("".join(json.dumps({"time_sec": t, "text": " ".join(ws)}, ensure_ascii=False) + "\n" for t, ws in enumerate(per_sec)))
    print(json.dumps({"window": str(a.window_dir), "status": "ok", "segments": len(rows), "words": sum(len(r["words"]) for r in rows),
                      "seconds_with_speech": sum(1 for ws in per_sec if ws), "model": a.model, "prompt": prompt}))

if __name__ == "__main__":
    main()
