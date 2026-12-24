#!/usr/bin/env python3
"""Align broadcast VODs to replay/game timelines via in-game clock OCR.

For every downloaded VOD (vods/*.mp4):
  1. coarse-sample frames (every COARSE s), crop the top-center HUD clock,
     OCR it; a readable mm:ss clock == "in-game" frame
  2. fine-sample (every FINE s) inside in-game runs
  3. split samples into game segments (clock progresses ~1s/s, resets => new game)
  4. fit vod_time = game_time + offset per segment (median, robust)
  5. assign segments to crawled matches (same league, same day, duration match,
     chronological order) and write meta/alignment/{match_id}.json

Resumable: OCR samples cached in meta/ocr/{video_id}.jsonl, aligned VODs
recorded in meta/aligned_vods.txt. Run with --loop to poll for new VODs.
"""
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rapidocr_onnxruntime import RapidOCR

DATA_ROOT = os.path.join(os.environ.get("PD_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
VOD_DIR = os.path.join(DATA_ROOT, "vods")
CAND = os.path.join(DATA_ROOT, "meta", "vod_candidates.jsonl")
INDEX = os.path.join(DATA_ROOT, "meta", "index.jsonl")
META_DIR = os.path.join(DATA_ROOT, "meta", "matches")
OCR_DIR = os.path.join(DATA_ROOT, "meta", "ocr")
ALIGN_DIR = os.path.join(DATA_ROOT, "meta", "alignment")
DONE_LIST = os.path.join(DATA_ROOT, "meta", "aligned_vods.txt")
LOG = os.path.join(DATA_ROOT, "meta", "align.log")
CRAWL_LOG = os.path.join(DATA_ROOT, "meta", "crawl.log")
VODS_LOG = os.path.join(DATA_ROOT, "meta", "vods.log")

COARSE = 60          # s between samples in pass 1
FINE = 15            # s between samples in pass 2
CLOCK_CROP = "ih*0.30:ih*0.075:iw/2-ih*0.15:0"  # w:h:x:y top-center HUD block
DUR_TOL = 120        # max |segment duration - match duration| in s
FFMPEG_WORKERS = 4

_ocr = None
def ocr_engine():
    global _ocr
    if _ocr is None:
        _ocr = RapidOCR()
    return _ocr


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def vod_duration(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except Exception:
        return None


def grab_clock_crop(path, t, out_png):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", path,
           "-frames:v", "1", "-vf", f"crop={CLOCK_CROP},scale=iw*3:ih*3", out_png]
    p = subprocess.run(cmd, capture_output=True, timeout=60)
    return p.returncode == 0 and os.path.exists(out_png) and os.path.getsize(out_png) > 0


CLOCK_RE = re.compile(r"(-?)(\d{1,3})[:;.](\d{2})\b")

def parse_clock(texts):
    """Return game-clock seconds from OCR text list, or None."""
    for t in texts:
        m = CLOCK_RE.search(t.replace(" ", ""))
        if m:
            sign, mm, ss = m.groups()
            if int(ss) < 60 and int(mm) < 200:
                v = int(mm) * 60 + int(ss)
                return -v if sign else v
    return None


def ocr_samples(path, video_id, times, tmpdir, cache):
    """OCR the clock at given vod times; returns {t: clock_or_None}; caches."""
    todo = [t for t in times if str(t) not in cache]
    if not todo:
        return
    pngs = {}
    def grab(t):
        png = os.path.join(tmpdir, f"{video_id}_{t}.png")
        return (t, png if grab_clock_crop(path, t, png) else None)
    with ThreadPoolExecutor(FFMPEG_WORKERS) as ex:
        for t, png in ex.map(grab, todo):
            pngs[t] = png
    eng = ocr_engine()
    cache_f = open(os.path.join(OCR_DIR, f"{video_id}.jsonl"), "a")
    for t in todo:
        clock = None
        png = pngs.get(t)
        if png:
            try:
                res, _ = eng(png)
                texts = [r[1] for r in (res or [])]
                clock = parse_clock(texts)
            except Exception:
                clock = None
            os.remove(png)
        cache[str(t)] = clock
        cache_f.write(json.dumps({"t": t, "clock": clock}) + "\n")
    cache_f.close()


def load_cache(video_id):
    cache = {}
    p = os.path.join(OCR_DIR, f"{video_id}.jsonl")
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                try:
                    d = json.loads(line)
                    cache[str(d["t"])] = d["clock"]
                except Exception:
                    pass
    return cache


def segments_from_samples(samples):
    """samples: sorted list of (vod_t, clock). Split into game segments."""
    pts = [(t, c) for t, c in samples if c is not None]
    segs = []
    cur = []
    for t, c in pts:
        if cur:
            pt, pc = cur[-1]
            dv, dc = t - pt, c - pc
            # same game: clock moves forward roughly with vod time (pauses allowed),
            # tolerate OCR noise; a big clock drop = new game
            same = (-90 <= dc <= dv + 90) and dv <= 900
            if not same:
                segs.append(cur)
                cur = []
        cur.append((t, c))
    if cur:
        segs.append(cur)
    out = []
    for seg in segs:
        if len(seg) < 5:
            continue
        offs = np.array([t - c for t, c in seg], dtype=float)
        med = float(np.median(offs))
        good = [(t, c) for (t, c), o in zip(seg, offs) if abs(o - med) <= 120]
        if len(good) < 5:
            continue
        offs2 = np.array([t - c for t, c in good])
        med2 = float(np.median(offs2))
        tight = [(t, c) for (t, c), o in zip(good, offs2) if abs(o - med2) <= 15]
        if len(tight) >= 5:
            good = tight
            offs2 = np.array([t - c for t, c in good])
        tail = offs2[-min(15, len(offs2)):]
        out.append({
            "offset_end": float(np.median(tail)),
            "vod_start": good[0][0], "vod_end": good[-1][0],
            "clock_min": min(c for _, c in good), "clock_max": max(c for _, c in good),
            "offset": float(np.median(offs2)),          # vod_t ≈ clock + offset
            "offset_std": float(offs2.std()),
            "n_samples": len(good),
        })
    return out


def merge_segments(segs):
    """Fragments of one game (OCR gaps during pauses/replays) share ~the same
    offset; merge consecutive segments whose offsets agree within 45s."""
    segs = sorted(segs, key=lambda s: s["vod_start"])
    out = []
    for s in segs:
        if out and abs(s["offset"] - out[-1]["offset"]) <= 45:
            p = out[-1]
            n1, n2 = p["n_samples"], s["n_samples"]
            p["vod_end"] = max(p["vod_end"], s["vod_end"])
            p["vod_start"] = min(p["vod_start"], s["vod_start"])
            if s["clock_max"] > p["clock_max"]:
                p["clock_max"] = s["clock_max"]
                p["offset_end"] = s["offset_end"]
            p["clock_min"] = min(p["clock_min"], s["clock_min"])
            p["offset"] = (p["offset"] * n1 + s["offset"] * n2) / (n1 + n2)
            p["offset_std"] = max(p["offset_std"], s["offset_std"])
            p["n_samples"] = n1 + n2
        else:
            out.append(dict(s))
    return [s for s in out if s["clock_max"] >= 600]


TEAM_STOP = {"team", "esports", "gaming", "the", "club"}

def name_tokens(name):
    toks = {t for t in re.findall(r"[a-z0-9]+", (name or "").lower())
            if len(t) >= 3 and t not in TEAM_STOP}
    return toks or {t for t in re.findall(r"[a-z0-9]+", (name or "").lower())}


def segment_team_texts(path, seg, tmpdir):
    """OCR the two team-name corners of the HUD (left = Radiant, right = Dire).
    Returns (left_tokens, right_tokens)."""
    sides = [set(), set()]
    dur = seg["vod_end"] - seg["vod_start"]
    crops = ("crop=iw*0.24:ih*0.055:0:0,scale=iw*4:ih*4",       # left corner
             "crop=iw*0.24:ih*0.055:iw*0.76:0,scale=iw*4:ih*4") # right corner
    for frac in (0.3, 0.6, 0.85):
        t = int(seg["vod_start"] + frac * dur)
        for i, vf in enumerate(crops):
            png = os.path.join(tmpdir, f"teams_{t}_{i}.png")
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t), "-i", path,
                   "-frames:v", "1", "-vf", vf, png]
            try:
                subprocess.run(cmd, capture_output=True, timeout=60)
                if os.path.exists(png) and os.path.getsize(png) > 0:
                    res, _ = ocr_engine()(png)
                    for r in (res or []):
                        sides[i] |= set(re.findall(r"[a-z0-9]+", r[1].lower()))
                    os.remove(png)
            except Exception:
                pass
    return sides[0], sides[1]


def probe_scores(path, vod_t, tmpdir):
    """OCR the top-center HUD: returns (clock, radiant_kills, dire_kills) or None.
    Kill scores flank the clock; use OCR box x-positions to order them."""
    png = os.path.join(tmpdir, f"score_{int(vod_t)}.png")
    if not grab_clock_crop(path, int(vod_t), png):
        return None
    try:
        res, _ = ocr_engine()(png)
    except Exception:
        res = None
    finally:
        if os.path.exists(png):
            os.remove(png)
    clock, ints = None, []
    for r in (res or []):
        box, text = r[0], r[1].strip()
        x = min(p[0] for p in box)
        c = parse_clock([text])
        if c is not None and ":" in text.replace(";", ":"):
            clock = c
        elif re.fullmatch(r"\d{1,2}", text) and int(text) < 100:
            ints.append((x, int(text)))
    if clock is None or len(ints) < 2:
        return None
    ints.sort()
    return clock, ints[0][1], ints[-1][1]


def match_scores(match_id):
    try:
        d = json.load(open(os.path.join(META_DIR, f"{match_id}.json")))
        return d.get("radiant_score"), d.get("dire_score")
    except Exception:
        return None, None


def clock_running_at(path, vod_t, expect_clock, tmpdir):
    """True if the in-game clock at vod_t reads ~expect_clock (game in progress)."""
    png = os.path.join(tmpdir, f"probe_{int(vod_t)}.png")
    if not grab_clock_crop(path, int(vod_t), png):
        return False
    try:
        res, _ = ocr_engine()(png)
        clock = parse_clock([r[1] for r in (res or [])])
    except Exception:
        clock = None
    finally:
        if os.path.exists(png):
            os.remove(png)
    return clock is not None and abs(clock - expect_clock) <= 75


def load_matches():
    rows = []
    if not os.path.exists(INDEX):
        return rows
    with open(INDEX) as f:
        for line in f:
            try:
                m = json.loads(line)
            except Exception:
                continue
            if m.get("status") == "ok":
                rows.append(m)
    return rows


def assign(segments, matches, rec, vod_path, tmpdir):
    """Assign stream segments to league matches: duration must roughly agree,
    on-screen team names (OCR of HUD top strip) decide among candidates."""
    day_ts = time.mktime(time.strptime(rec.get("day", "1970-01-01"), "%Y-%m-%d"))
    leagueid = None
    for m in matches:
        if m["match_id"] in rec.get("matches", []):
            leagueid = m.get("leagueid")
            break
    cands = [m for m in matches
             if abs((m.get("start_time") or 0) - day_ts) < 36 * 3600
             and (leagueid is None or m.get("leagueid") == leagueid)]
    cands.sort(key=lambda m: m.get("start_time") or 0)
    pairs = []
    used = set()
    for seg in sorted(segments, key=lambda s: s["vod_start"]):
        seg_dur = seg["clock_max"]   # lower bound: OCR may miss the game's tail
        left, right = segment_team_texts(vod_path, seg, tmpdir)
        oend = seg.get("offset_end", seg["offset"])
        dur_ok = [m for m in cands if m["match_id"] not in used
                  # clock_max can undershoot the real end (OCR gaps), not overshoot
                  and seg_dur - 90 <= (m.get("duration") or 0) <= seg_dur + 900]
        passing = []
        for m in dur_ok:
            mdur = m.get("duration") or 0
            # left corner = Radiant, right corner = Dire; both must match
            if not (name_tokens(m.get("radiant_name")) & left):
                continue
            if not (name_tokens(m.get("dire_name")) & right):
                continue
            # end probes: at (duration+90) the game must be over; a longer real
            # game still shows a running clock there -> wrong (shorter) candidate
            if clock_running_at(vod_path, oend + mdur + 90, mdur + 90, tmpdir):
                continue
            passing.append((abs(mdur - seg_dur), m, 2, False))
        if not passing:
            # custom overlays (community casts) carry no corner team names;
            # fall back to matching the on-screen kill score near the game end
            probe = probe_scores(vod_path, oend + seg_dur - 45, tmpdir)
            if probe and probe[1] + probe[2] >= 8:
                pclock, pa, pb = probe
                for m in dur_ok:
                    mdur = m.get("duration") or 0
                    ra, db = match_scores(m["match_id"])
                    if ra is None:
                        continue
                    # score at (seg end - 45s) must be close to, not above, final
                    if not (-1 <= ra - pa <= 6 and -1 <= db - pb <= 6):
                        continue
                    if abs(pclock - (seg_dur - 45)) > 75:
                        continue
                    if clock_running_at(vod_path, oend + mdur + 90, mdur + 90, tmpdir):
                        continue
                    passing.append((abs(mdur - seg_dur), m, 0, True))
        if not passing:
            continue
        passing.sort(key=lambda x: x[0])
        d, best, hits, score_ver = passing[0]
        used.add(best["match_id"])
        pairs.append((seg, best, d, hits, score_ver))
    return pairs


def align_one(vod_path, rec, matches):
    video_id = rec["chosen"]["id"]
    dur = vod_duration(vod_path)
    if not dur:
        log(f"  cannot probe {vod_path}")
        return 0
    tmpdir = os.path.join(DATA_ROOT, "meta", "ocr", "tmp")
    os.makedirs(tmpdir, exist_ok=True)
    cache = load_cache(video_id)
    coarse = list(range(0, int(dur), COARSE))
    ocr_samples(vod_path, video_id, coarse, tmpdir, cache)
    ingame = [t for t in coarse if cache.get(str(t)) is not None]
    fine = set()
    for t in ingame:
        for ft in range(max(0, t - COARSE), min(int(dur), t + COARSE), FINE):
            fine.add(ft)
    ocr_samples(vod_path, video_id, sorted(fine), tmpdir, cache)
    samples = sorted((int(k), v) for k, v in cache.items())
    segs = merge_segments(segments_from_samples(samples))
    # drop stale alignments from an earlier pass over this video
    for f in os.listdir(ALIGN_DIR):
        p = os.path.join(ALIGN_DIR, f)
        try:
            if json.load(open(p)).get("video_id") == video_id:
                os.remove(p)
        except Exception:
            pass
    pairs = assign(segs, matches, rec, vod_path, tmpdir)
    n = 0
    for seg, m, ddur, team_hits, score_ver in pairs:
        out = {
            "match_id": m["match_id"],
            "video_id": video_id,
            "vod_file": os.path.relpath(vod_path, DATA_ROOT),
            "replay_file": f"replays/{m['match_id']}.dem.bz2",
            "league_name": m.get("league_name"),
            "teams": [m.get("radiant_name"), m.get("dire_name")],
            "match_duration": m.get("duration"),
            "segment": seg,
            "duration_diff": ddur,
            "team_name_hits": team_hits,
            "score_verified": score_ver,
            # game_time (s, 0=horn) -> vod_time: vod_t = game_time + offset
            "vod_time_of_game_time": {"offset": seg["offset"]},
        }
        with open(os.path.join(ALIGN_DIR, f"{m['match_id']}.json"), "w") as f:
            json.dump(out, f, indent=2)
        n += 1
        log(f"  aligned match {m['match_id']} ({m.get('radiant_name')} vs {m.get('dire_name')}, "
            f"dur {m.get('duration')}s vs seg {seg['clock_max']}s, offset {seg['offset']:.1f}s, "
            f"std {seg['offset_std']:.1f}s, n={seg['n_samples']}, team_hits={team_hits}, score_ver={score_ver})")
    log(f"  {os.path.basename(vod_path)}: {len(segs)} game segments, {n} matched")
    return n


def downloads_finished():
    done = 0
    for p in (CRAWL_LOG, VODS_LOG):
        if os.path.exists(p):
            with open(p) as f:
                if "finished:" in f.read():
                    done += 1
    return done == 2


def main():
    loop = "--loop" in sys.argv
    os.makedirs(OCR_DIR, exist_ok=True)
    os.makedirs(ALIGN_DIR, exist_ok=True)
    done = set()
    if os.path.exists(DONE_LIST):
        done = set(open(DONE_LIST).read().split())
    total = 0
    realigned = False
    while True:
        recs = []
        if os.path.exists(CAND):
            with open(CAND) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("status") == "ok" and r.get("chosen"):
                        recs.append(r)
        matches = load_matches()
        new = 0
        seen_files = set()
        for rec in recs:
            fname = rec.get("covered_by") or f"{rec['key']}_{rec['chosen']['id']}.mp4"
            vod_path = os.path.join(VOD_DIR, fname)
            if vod_path in seen_files or os.path.basename(vod_path) in done:
                continue
            seen_files.add(vod_path)
            if not os.path.exists(vod_path):
                continue
            log(f"aligning {os.path.basename(vod_path)} ({rec.get('query','')[:60]})")
            try:
                total += align_one(vod_path, rec, matches)
            except Exception as e:
                log(f"  ERROR aligning {vod_path}: {e!r}")
            done.add(os.path.basename(vod_path))
            with open(DONE_LIST, "a") as f:
                f.write(os.path.basename(vod_path) + "\n")
            new += 1
        if not loop:
            break
        if new == 0:
            if downloads_finished():
                if not realigned:
                    log("downloads finished; re-running assignment with the full index")
                    done.clear()
                    open(DONE_LIST, "w").close()
                    realigned = True
                    continue
                log("all downloads finished and all VODs aligned; exiting")
                break
            time.sleep(180)
    log(f"done: total aligned matches so far={total}")


if __name__ == "__main__":
    main()
