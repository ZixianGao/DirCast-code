#!/usr/bin/env python3
"""Find and download broadcast VODs matching crawled pro-match series.

Polls meta/index.jsonl (written by crawl_replays.py), groups matches into
series, searches YouTube via yt-dlp for the broadcast VOD, downloads the best
candidate at <=720p. Conservative sleeps to avoid YouTube throttling.

Outputs:
  meta/vod_candidates.jsonl  one line per series: query, candidates, choice, status
  vods/{series_key}_{video_id}.mp4
  meta/vods.log
"""
import json
import os
import random
import re
import subprocess
import sys
import time

DATA_ROOT = os.path.join(os.environ.get("PD_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INDEX = os.path.join(DATA_ROOT, "meta", "index.jsonl")
OUT = os.path.join(DATA_ROOT, "meta", "vod_candidates.jsonl")
LOG = os.path.join(DATA_ROOT, "meta", "vods.log")
CRAWL_LOG = os.path.join(DATA_ROOT, "meta", "crawl.log")
VOD_DIR = os.path.join(DATA_ROOT, "vods")
# yt-dlp with the bgutil PO-token plugin (provider on 127.0.0.1:4416)
YTDLP = os.environ.get("YTDLP", "yt-dlp")

MAX_DOWNLOADS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
MIN_DUR = 35 * 60          # ignore clips/highlights
MAX_DUR = 14 * 3600
RATE_LIMIT = "4M"          # cap download bandwidth to stay inconspicuous
BOT_PATTERNS = ("confirm you're not a bot", "confirm you are not a bot",
                "http error 429", "too many requests", "rate-limited",
                "sign in to confirm")


def search_sleep():
    time.sleep(random.uniform(15, 40))


def download_sleep():
    time.sleep(random.uniform(240, 480))


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def tokens(name):
    if not name:
        return set()
    stop = {"team", "esports", "gaming", "the", "club", "academy"}
    toks = {t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) >= 3 and t not in stop}
    return toks or {t for t in re.findall(r"[a-z0-9]+", name.lower())}


def read_series():
    """Group indexed ok-matches into series."""
    series = {}
    if not os.path.exists(INDEX):
        return series
    with open(INDEX) as f:
        for line in f:
            try:
                m = json.loads(line)
            except Exception:
                continue
            if m.get("status") != "ok":
                continue
            if not m.get("radiant_name") or not m.get("dire_name"):
                continue
            sid = m.get("series_id") or 0
            day = time.strftime("%Y-%m-%d", time.gmtime(m.get("start_time") or 0))
            key = f"s{sid}" if sid else f"m{m['match_id']}"
            series.setdefault(key, {"key": key, "matches": [], "day": day,
                                    "league": m.get("league_name") or "",
                                    "t1": m.get("radiant_name"), "t2": m.get("dire_name")})
            series[key]["matches"].append(m["match_id"])
    return series


def is_bot_block(text):
    t = (text or "").lower()
    return any(pat in t for pat in BOT_PATTERNS)


def backoff_if_blocked(stderr, state):
    """On YouTube bot-check / 429, back off exponentially (15min, 30min, 60min...)."""
    if not is_bot_block(stderr):
        state["blocks"] = 0
        return False
    state["blocks"] = state.get("blocks", 0) + 1
    wait = min(900 * (2 ** (state["blocks"] - 1)), 7200)
    log(f"  YouTube throttling detected (#{state['blocks']}), backing off {wait//60} min")
    time.sleep(wait)
    return True


def yt_search(query, n=6):
    cmd = [YTDLP, "--no-warnings", "--sleep-requests", "1.5",
           "--flat-playlist", "-j", f"ytsearch{n}:{query}"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0 and not p.stdout.strip():
        log(f"  search failed: {p.stderr.strip()[:200]}")
        if is_bot_block(p.stderr):
            return "BLOCKED"
        return None
    out = []
    for line in p.stdout.splitlines():
        try:
            d = json.loads(line)
            out.append({"id": d.get("id"), "title": d.get("title"),
                        "url": d.get("url"), "duration": d.get("duration"),
                        "channel": d.get("channel") or d.get("uploader")})
        except Exception:
            pass
    return out


def score(cand, t1toks, t2toks):
    title = (cand.get("title") or "").lower()
    ttoks = set(re.findall(r"[a-z0-9]+", title))
    dur = cand.get("duration") or 0
    if not (MIN_DUR <= dur <= MAX_DUR):
        return -1
    hit1 = len(t1toks & ttoks) > 0
    hit2 = len(t2toks & ttoks) > 0
    if not (hit1 and hit2):
        return -1
    s = 10
    if "dota" in ttoks:
        s += 2
    if "highlight" in title or "highlights" in title:
        s -= 8
    if 40 * 60 <= dur <= 6 * 3600:
        s += 3   # prefer per-series uploads over marathon streams
    return s


def crawler_finished():
    if not os.path.exists(CRAWL_LOG):
        return False
    with open(CRAWL_LOG) as f:
        return "finished:" in f.read()


def main():
    os.makedirs(VOD_DIR, exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass
    downloads = 0
    bot_state = {"blocks": 0}
    covered = {}   # (league, day) -> vod filename, to reuse marathon streams
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("status") == "ok" and r.get("chosen") and r.get("league"):
                    covered[(r["league"], r["day"])] = f"{r['key']}_{r['chosen']['id']}.mp4"
    out_f = open(OUT, "a")
    log(f"start: max_downloads={MAX_DOWNLOADS}, series already processed={len(done)}")
    idle_rounds = 0
    while downloads < MAX_DOWNLOADS:
        series = read_series()
        todo = [s for k, s in series.items() if k not in done]
        if not todo:
            if crawler_finished():
                log("crawler finished and no new series; exiting")
                break
            idle_rounds += 1
            if idle_rounds > 30:
                log("idle too long; exiting")
                break
            time.sleep(120)
            continue
        idle_rounds = 0
        for s in todo:
            if downloads >= MAX_DOWNLOADS:
                break
            q = f"{s['t1']} vs {s['t2']} {s['league']} dota 2"
            rec = {"key": s["key"], "query": q, "matches": s["matches"],
                   "day": s["day"], "league": s["league"]}
            ckey = (s["league"], s["day"])
            if s["league"] and ckey in covered:
                rec["status"] = "covered"
                rec["covered_by"] = covered[ckey]
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                done.add(s["key"])
                continue
            search_sleep()
            cands = yt_search(q)
            if cands == "BLOCKED":
                backoff_if_blocked("http error 429", bot_state)
                cands = yt_search(q)
                if cands == "BLOCKED" or cands is None:
                    rec["status"] = "search_failed"
                    cands = None
            if cands is None:
                rec.setdefault("status", "search_failed")
            else:
                t1t, t2t = tokens(s["t1"]), tokens(s["t2"])
                scored = sorted(((score(c, t1t, t2t), c) for c in cands),
                                key=lambda x: -x[0])
                rec["candidates"] = [c for _, c in scored]
                best = scored[0] if scored and scored[0][0] > 0 else None
                if not best:
                    rec["status"] = "no_match"
                else:
                    c = best[1]
                    rec["chosen"] = c
                    dest = os.path.join(VOD_DIR, f"{s['key']}_{c['id']}.mp4")
                    dup = [f for f in os.listdir(VOD_DIR)
                           if f.endswith(f"_{c['id']}.mp4")]
                    if dup:
                        rec["status"] = "ok"
                        rec["covered_by"] = dup[0]
                        rec["chosen"] = dict(c)
                        log(f"{s['key']}: video {c['id']} already downloaded as {dup[0]}, reusing")
                    elif os.path.exists(dest):
                        rec["status"] = "ok"
                    else:
                        log(f"downloading {s['key']}: {c['title'][:70]} ({(c['duration'] or 0)//60}min)")
                        cmd = [YTDLP, "--no-warnings",
                               "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/bv*[height<=720]",
                               "--limit-rate", RATE_LIMIT,
                               "--sleep-requests", "1.5",
                               "--retries", "5", "--fragment-retries", "10",
                               "--no-progress", "-o", dest,
                               f"https://www.youtube.com/watch?v={c['id']}"]
                        while True:
                            try:
                                p = subprocess.run(cmd, capture_output=True, text=True, timeout=10800)
                            except subprocess.TimeoutExpired:
                                rec["status"] = "download_timeout"
                                break
                            if p.returncode == 0 and os.path.exists(dest):
                                rec["status"] = "ok"
                                rec["vod_bytes"] = os.path.getsize(dest)
                                downloads += 1
                                bot_state["blocks"] = 0
                                if s["league"]:
                                    covered[(s["league"], s["day"])] = os.path.basename(dest)
                                log(f"  ok ({rec['vod_bytes']/1e9:.2f} GB), total downloads={downloads}")
                                break
                            if is_bot_block(p.stderr):
                                # IP-level bot flag: don't burn the series; wait and
                                # retry the same download until the flag clears
                                backoff_if_blocked(p.stderr, bot_state)
                                if bot_state["blocks"] >= 8:
                                    log("  persistent bot wall; giving up this run "
                                        "(consider YouTube cookies / PO-token provider)")
                                    rec["status"] = "blocked"
                                    break
                                continue
                            rec["status"] = "download_failed"
                            rec["err"] = (p.stderr or "")[-300:]
                            log(f"  download failed: {rec['err'][:200]}")
                            break
                        download_sleep()
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            done.add(s["key"])
    log(f"finished: downloads={downloads}, series processed={len(done)}")


if __name__ == "__main__":
    main()
