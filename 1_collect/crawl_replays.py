#!/usr/bin/env python3
"""Mass-download Dota 2 pro match replays via OpenDota + Valve replay servers.

Pure stdlib. Resumable: skips already-downloaded replays and cached metadata.

Layout (relative to DATA_ROOT):
  replays/{match_id}.dem.bz2   raw replay from Valve (may actually be zstd)
  meta/matches/{match_id}.json full OpenDota match details
  meta/index.jsonl             one line per processed match (status + key fields)
  meta/crawl.log               progress log
"""
import json
import os
import sys
import time
import urllib.request
import urllib.error

DATA_ROOT = os.path.join(os.environ.get("PD_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
REPLAY_DIR = os.path.join(DATA_ROOT, "replays")
META_DIR = os.path.join(DATA_ROOT, "meta", "matches")
INDEX = os.path.join(DATA_ROOT, "meta", "index.jsonl")
LOG = os.path.join(DATA_ROOT, "meta", "crawl.log")

TARGET_MATCHES = int(sys.argv[1]) if len(sys.argv) > 1 else 500
API_SLEEP = 1.2          # OpenDota free tier: 60 calls/min
UA = {"User-Agent": "research-replay-crawler/0.1"}


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def api_get(url, retries=4):
    for i in range(retries):
        try:
            time.sleep(API_SLEEP)
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except Exception as e:
            wait = 5 * (i + 1)
            log(f"  api retry {i+1} for {url}: {e} (sleep {wait}s)")
            time.sleep(wait)
    return None


def download(url, dest, retries=3):
    tmp = dest + ".part"
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, dest)
            return True
        except Exception as e:
            log(f"  download retry {i+1} for {url}: {e}")
            time.sleep(10 * (i + 1))
    if os.path.exists(tmp):
        os.remove(tmp)
    return False


def load_done():
    done = set()
    if os.path.exists(INDEX):
        with open(INDEX) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["match_id"])
                except Exception:
                    pass
    return done


def main():
    os.makedirs(REPLAY_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)
    done = load_done()
    got = sum(1 for r in done)  # already-indexed matches count toward target
    log(f"start: target={TARGET_MATCHES}, already indexed={len(done)}")

    less_than = None
    idx_f = open(INDEX, "a")
    ok_count = 0
    while len(done) < TARGET_MATCHES:
        url = "https://api.opendota.com/api/proMatches"
        if less_than:
            url += f"?less_than_match_id={less_than}"
        page = api_get(url)
        if not page:
            log("proMatches page failed repeatedly; stopping")
            break
        if not isinstance(page, list) or not page:
            log("no more matches from API")
            break
        less_than = page[-1]["match_id"]
        for m in page:
            if len(done) >= TARGET_MATCHES:
                break
            mid = m["match_id"]
            if mid in done:
                continue
            row = {
                "match_id": mid,
                "start_time": m.get("start_time"),
                "duration": m.get("duration"),
                "league_name": m.get("league_name"),
                "leagueid": m.get("leagueid"),
                "series_id": m.get("series_id"),
                "radiant_name": m.get("radiant_name"),
                "dire_name": m.get("dire_name"),
                "radiant_win": m.get("radiant_win"),
            }
            det = api_get(f"https://api.opendota.com/api/matches/{mid}")
            if det is None:
                row["status"] = "details_failed"
            else:
                with open(os.path.join(META_DIR, f"{mid}.json"), "w") as f:
                    json.dump(det, f)
                rurl = det.get("replay_url")
                row["replay_url"] = rurl
                if not rurl:
                    row["status"] = "no_replay_url"
                else:
                    dest = os.path.join(REPLAY_DIR, f"{mid}.dem.bz2")
                    if os.path.exists(dest):
                        row["status"] = "ok"
                    elif download(rurl, dest):
                        row["status"] = "ok"
                        row["replay_bytes"] = os.path.getsize(dest)
                    else:
                        row["status"] = "replay_download_failed"
            idx_f.write(json.dumps(row) + "\n")
            idx_f.flush()
            done.add(mid)
            if row["status"] == "ok":
                ok_count += 1
            if len(done) % 10 == 0:
                log(f"progress: indexed={len(done)}/{TARGET_MATCHES}, ok_this_run={ok_count}, last={row['league_name']} {row['radiant_name']} vs {row['dire_name']} [{row['status']}]")
    log(f"finished: indexed={len(done)}, ok_this_run={ok_count}")


if __name__ == "__main__":
    main()
