#!/usr/bin/env bash
# Render every camera of CAMERA_CONFIG (default configs/dota_hero_chase_cameras.json)
# for one replay window.
#
#   REPLAY=<abs .dem> START_TICK=<demo tick> CAPTURE_SEC=<sec> OUT_DIR=<dir> \
#   [PARALLEL=10] [GPUS=0,1] [CAMERAS=hero_0,hero_3] 2_render/render_multicamera_window.sh
#
# Config entries are either hero-chase feeds
#   {"camera_id": "hero_3", "mode": "hero", "slot": 3}
# or fixed free cameras
#   {"camera_id": "map_wide", "mode": "free", "lookat": [0, 0], "distance": 2400}.
#
# Each camera is one isolated Dota client (private Xvfb display, own netcon
# port).  Renders are distributed round-robin over GPUS with at most PARALLEL
# concurrent clients.  Every camera video gets a *.ticks.jsonl sidecar from
# render_dota_camera.sh; 2_render/finalize_camera_renders.py uses those to trim
# the captures to a common tick origin.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
REPLAY="${REPLAY:?}"; START_TICK="${START_TICK:?}"; CAPTURE_SEC="${CAPTURE_SEC:?}"; OUT_DIR="${OUT_DIR:?}"
PARALLEL="${PARALLEL:-10}"
CAMERA_CONFIG="${CAMERA_CONFIG:-$ROOT/configs/dota_hero_chase_cameras.json}"
IFS=',' read -r -a GPU_LIST <<<"${GPUS:-0,1}"
for g in "${GPU_LIST[@]}"; do case "$g" in 0|1) ;; *) echo "only physical GPU 0/1 allowed, got $g" >&2; exit 2;; esac; done
DISPLAY_BASE="${DISPLAY_BASE:-300}"
PORT_BASE="${PORT_BASE:-27000}"
mkdir -p "$OUT_DIR"

mapfile -t CAM_ROWS < <(python3 - "$CAMERA_CONFIG" "${CAMERAS:-}" <<'EOF_PY'
import json, sys
rows = json.load(open(sys.argv[1]))
want = [c for c in sys.argv[2].split(",") if c] if len(sys.argv) > 2 else []
for r in rows:
    if want and r["camera_id"] not in want:
        continue
    if r.get("mode", "free") == "hero":
        print(r["camera_id"], "hero", r["slot"], 0, 0, r.get("distance", ""))
    else:
        print(r["camera_id"], "free", -1, r["lookat"][0], r["lookat"][1], r.get("distance", 1800))
EOF_PY
)
[[ ${#CAM_ROWS[@]} -gt 0 ]] || { echo "no cameras selected" >&2; exit 2; }

pids=(); names=(); i=0
for row in "${CAM_ROWS[@]}"; do
  read -r cam mode slot lx ly dist <<<"$row"
  if [[ -s "$OUT_DIR/$cam.mp4" && "${FORCE:-0}" != 1 ]]; then
    echo "[multicam] skip existing $cam.mp4"; continue
  fi
  gpu="${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}"
  disp=$((DISPLAY_BASE + i)); port=$((PORT_BASE + i * 10))
  echo "[multicam] start $cam mode=$mode slot=$slot gpu=$gpu display=:$disp netcon=$port lookat=($lx,$ly) dist=${dist:-default}"
  ( REPLAY="$REPLAY" CAMERA_ID="$cam" CAMERA_MODE="$mode" HERO_SLOT="$slot" DISTANCE_OVERRIDE="${dist:-}" \
    LOOKAT_X="$lx" LOOKAT_Y="$ly" DISTANCE="${dist:-1800}" \
    START_TICK="$START_TICK" CAPTURE_SEC="$CAPTURE_SEC" PRE_ROLL_SEC="${PRE_ROLL_SEC:-3}" \
    LOAD_WAIT_SEC="${LOAD_WAIT_SEC:-150}" HIDE_HUD="${HIDE_HUD:-1}" OUT="$OUT_DIR/$cam.mp4" \
    DISPLAY_NUM="$disp" NETCON_PORT="$port" CUDA_VISIBLE_DEVICES="$gpu" \
    bash "$ROOT/2_render/run_isolated_render.sh" >"$OUT_DIR/$cam.render.log" 2>&1 ) &
  pids+=($!); names+=("$cam"); i=$((i + 1))
  # Stagger client start-up: simultaneous Vulkan/asset loads were unstable.
  sleep "${STAGGER_SEC:-15}"
  while (( $(jobs -rp | wc -l) >= PARALLEL )); do sleep 5; done
done
fail=0; failed=()
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then echo "[multicam] done ${names[$k]}"; else echo "[multicam] FAILED ${names[$k]} (see $OUT_DIR/${names[$k]}.render.log)"; failed+=("${names[$k]}"); fi
done
# The Source client occasionally aborts mid-capture ("pure virtual method
# called").  Re-render the failed cameras once, sequentially.
if (( ${#failed[@]} > 0 )) && [[ "${RETRY:-1}" == 1 ]]; then
  echo "[multicam] retrying: ${failed[*]}"
  for cam in "${failed[@]}"; do rm -f "$OUT_DIR/$cam.mp4" "$OUT_DIR/$cam.ticks.jsonl"; done
  if RETRY=0 CAMERAS="$(IFS=,; echo "${failed[*]}")" DISPLAY_BASE=$((DISPLAY_BASE + 20)) PORT_BASE=$((PORT_BASE + 500)) \
     PARALLEL="$PARALLEL" GPUS="${GPUS:-0,1}" bash "$0"; then :; else fail=1; fi
elif (( ${#failed[@]} > 0 )); then
  fail=1
fi
exit $fail
