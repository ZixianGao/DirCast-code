#!/usr/bin/env python3
"""Acceptance test for feed <-> broadcast alignment (no GPU).

Heroes whose name tags are visible together on the broadcast at second t must
be close together in the replay at the tick the feeds show for second t.
Per match: share of co-visible hero pairs closer than 1600 units at shift 0
and the best time shift.  Aligned matches: 65-85% at shift 0 (random pairs:
~15%).  A best shift != 0 means feeds and labels are misaligned (see
common/pause_clock.py).  Usage: check_covisible_alignment.py [match ...]
"""
import json, glob, numpy as np, collections, itertools, sys
def wxy(f):
    try: return f["CBodyComponent.m_cellX"]*128+f["CBodyComponent.m_vecX"]-16384, f["CBodyComponent.m_cellY"]*128+f["CBodyComponent.m_vecY"]-16384
    except Exception: return None
SHIFTS=list(range(-90,91,5))
def run(R):
    raw=collections.defaultdict(dict); mx=0
    for l in open(R+"trace.jsonl"):
        if '"hero_state"' not in l: continue
        r=json.loads(l); f=r["payload"]; pid=f.get("m_iPlayerID")
        if pid is None or pid<0 or pid>18 or pid%2: continue
        xy=wxy(f)
        if xy: raw[pid//2][r["tick"]//30]=xy; mx=max(mx,r["tick"]//30)
    P=np.full((10,mx+200,2),np.nan)
    for s in range(10):
        last=None
        for t in range(mx+200):
            last=raw[s].get(t,last)
            if last: P[s,t]=last
    pairs=[]
    for w in glob.glob(R+"t*/labels/labels.jsonl"):
        for l in open(w):
            r=json.loads(l)
            if r.get("vod_state")!="LIVE": continue
            V=r.get("vod_screen_visible") or []
            if len(V)>=2:
                sec=r["replay_tick_range"][0]//30
                for a,b in itertools.combinations(V,2): pairs.append((sec,a,b))
    if not pairs: return R,None,0
    pr=np.array(pairs); res=[]
    for sh in SHIFTS:
        t=np.clip(pr[:,0]+sh,0,mx+199); d=np.linalg.norm(P[pr[:,1],t]-P[pr[:,2],t],axis=1)
        res.append(np.nanmean(d<1600))
    return R,np.array(res),len(pairs)
if __name__ == "__main__":
    import multiprocessing as mp
    want = set(sys.argv[1:])
    Rs = [r for r in sorted(glob.glob("outputs/real_herocam_[0-9]*/")) if "stale" not in r and glob.glob(r + "t*/labels/labels.jsonl")
          and (not want or r.rstrip("/").split("_")[-1] in want)]
    with mp.get_context("fork").Pool(14) as p:
        out = p.map(run, Rs)
    bad = 0
    for R, res, n in out:
        if res is None:
            print(R, "no co-visible pairs"); continue
        i = int(res.argmax()); z = res[SHIFTS.index(0)]
        flag = "" if (SHIFTS[i] == 0 or res[i] - z < 0.05) and z >= 0.55 else "  <-- CHECK"
        bad += bool(flag)
        print(f"{R.rstrip('/').split('_')[-1]}: pairs {n:5d} | close@0s {100*z:.0f}% | best shift {SHIFTS[i]:+d}s -> {100*res[i]:.0f}%{flag}")
    print("matches flagged:", bad)
