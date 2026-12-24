#!/usr/bin/env bash
# End-to-end real multi-camera dataset build for one match.
#
#   MATCH=8969774562 2_render/build_real_multicam_match.sh
#
# Steps per match:
#   1. decompress the replay into the project-local Dota client (if needed);
#   2. extract the observer/game-clock trace with dota_observer_extract;
#   3. split the in-progress game into WINDOW_SEC windows (stride = window);
#   4. for every window: render every camera of CAMERA_CONFIG (default: ten
#      hero-chase feeds), align them to the
#      replay tick grid, build labels + broadcast ground truth, package NPZ.
# Windows that already have package/manifest.jsonl are skipped, so the script
# can be re-run after a crash.  Only physical GPU 0/1 are exposed to clients.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
MATCH="${MATCH:?set MATCH}"
export PD_ROOT="${PD_ROOT:-$ROOT}"
PY="${PYTHON_BIN:-python3}"
WINDOW_SEC="${WINDOW_SEC:-300}"
PARALLEL="${PARALLEL:-10}"
CAMERA_CONFIG="${CAMERA_CONFIG:-$ROOT/configs/dota_hero_chase_cameras.json}"
GPUS="${GPUS:-0,1}"
SPLIT="${SPLIT:-train}"
MAX_WINDOWS="${MAX_WINDOWS:-0}"          # 0 = whole game
SKIP_HEAD_SEC="${SKIP_HEAD_SEC:-0}"      # seconds after the horn to skip
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/real_herocam_$MATCH}"
CLIENT_REPLAYS="$ROOT/.conda/dota-render/opt/dota2/game/dota/replays"
ALIGN="$PD_ROOT/data/meta/alignment/$MATCH.json"
[[ -s "$ALIGN" ]] || { echo "no alignment record for $MATCH: $ALIGN" >&2; exit 2; }
# The PD record can point at the wrong VOD stretch (another game with a
# matching clock).  Prefer the record verified from HUD hero names
# (1_collect/reassign_alignment.py); with REQUIRE_VERIFIED=1 (queue default) a
# match without a verified record is not built at all.
VERIFIED="$ROOT/outputs/alignment_verified/$MATCH.json"
if [[ -s "$VERIFIED" ]]; then
  ALIGN="$VERIFIED"
  echo "[match $MATCH] using verified alignment ($($PY -c "import json,sys; r=json.load(open(sys.argv[1])); print(r['verification']['status'])" "$VERIFIED"))"
elif [[ "${REQUIRE_VERIFIED:-0}" == 1 ]]; then
  echo "[match $MATCH] no verified alignment (VOD stretch not confirmed by HUD hero names); skipped"
  echo "[match $MATCH] windows=0 failures=0 clips=0 unverified=1"
  exit 0
fi
VOD="$PD_ROOT/data/$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['vod_file'])" "$ALIGN")"
[[ -s "$VOD" ]] || { echo "VOD missing for $MATCH: $VOD" >&2; exit 2; }
mkdir -p "$OUT_ROOT"

# Replay parser: built from 1_collect/dota_observer_extract; needs go >= 1.23.
# If the system go is older, point GO at a newer one: GO=/path/to/go/bin/go
get_extractor() {
  local go="${GO:-go}" v
  v="$("$go" version 2>/dev/null | grep -oE 'go1\.[0-9]+' | head -1 | cut -d. -f2 || true)"
  if [[ -z "$v" ]] || (( v < 23 )); then
    echo "[match $MATCH] go >= 1.23 needed to build the replay parser (found: 1.${v:-none}); set GO=/path/to/go" >&2
    exit 3
  fi
  (cd "$ROOT/1_collect/dota_observer_extract" && GOCACHE="${GOCACHE:-/tmp/video_advice_go_cache}" GOFLAGS=-mod=mod "$go" build -buildvcs=false -o "$BIN" .)
}

# 1. replay inside the client
DEM="$CLIENT_REPLAYS/$MATCH.dem"
if [[ ! -s "$DEM" ]]; then
  SRC="$PD_ROOT/data/replays/$MATCH.dem.bz2"
  [[ -s "$SRC" ]] || { echo "replay missing: $SRC" >&2; exit 2; }
  magic="$(head -c 4 "$SRC" | od -An -tx1 | tr -d ' \n')"
  echo "[match $MATCH] decompressing replay ($magic)"
  if [[ "$magic" == "28b52ffd" ]]; then zstd -dc "$SRC" >"$DEM.partial"; else bzip2 -dc "$SRC" >"$DEM.partial"; fi
  mv -f "$DEM.partial" "$DEM"
fi

# 2. trace with game clock
TRACE="$OUT_ROOT/trace.jsonl"
BIN="$OUT_ROOT/dota_observer_extract"
if [[ ! -s "$TRACE" ]] || ! grep -a -q '"kind":"game_clock"' "$TRACE" || ! grep -a -q '"kind":"hero_state"' "$TRACE"; then
  get_extractor
  echo "[match $MATCH] extracting observer trace"
  "$BIN" -camera-state -replay "$PD_ROOT/data/replays/$MATCH.dem.bz2" -out "$TRACE.partial"
  mv -f "$TRACE.partial" "$TRACE"
fi
# Pause intervals (ticks run through a game pause, the game clock does not);
# common/pause_clock.py needs them for tick <-> clock <-> VOD time.
PAUSES="$ROOT/outputs/pause_state/$MATCH.jsonl"
if [[ ! -s "$PAUSES" ]]; then
  mkdir -p "$ROOT/outputs/pause_state"
  [[ -x "$BIN" ]] || get_extractor
  "$BIN" -pause-state -replay "$PD_ROOT/data/replays/$MATCH.dem.bz2" -out "$PAUSES.partial" && mv -f "$PAUSES.partial" "$PAUSES"
fi
# Refine the VOD offset once per match with clock OCR (PD offsets can be off
# by several seconds); everything downstream reads the refined record.
REFINED="$OUT_ROOT/alignment_refined.json"
if [[ ! -s "$REFINED" ]]; then
  if taskset -c "0-$(( ${OCR_THREADS:-16} - 1 ))" $PY 1_collect/refine_vod_offset.py --alignment "$ALIGN" --vod "$VOD" --out "$REFINED" --threads "${OCR_THREADS:-16}" >"$OUT_ROOT/refine_offset.log" 2>&1; then
    echo "[match $MATCH] $(grep -v -i warn "$OUT_ROOT/refine_offset.log" | tail -1)"
  else
    echo "[match $MATCH] offset refinement failed (see $OUT_ROOT/refine_offset.log); using PD offset"
  fi
fi
[[ -s "$REFINED" ]] && ALIGN="$REFINED"
read -r HORN END < <($PY - "$TRACE" <<'PY'
import json, sys
horn = end = None
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["kind"] != "game_clock":
        continue
    st = r["payload"].get("m_pGameRules.m_nGameState")
    if st == 5 and horn is None: horn = r["tick"]
    if st == 6 and end is None: end = r["tick"]
if horn is None: sys.exit("no horn in trace")
print(horn, end if end is not None else horn + 10**9)
PY
)
echo "[match $MATCH] horn_tick=$HORN end_tick=$END game_sec=$(( (END - HORN) / 30 ))"
# The broadcast VOD may cover only part of the game; windows without any
# covered second have no ground truth and are not rendered.
read -r COV_LO COV_HI < <($PY -c "import json,sys; s=json.load(open(sys.argv[1])).get('segment',{}); print(int(s.get('clock_min',0)), int(s.get('clock_max',10**9)))" "$ALIGN")
echo "[match $MATCH] vod covers game clock ${COV_LO}s-${COV_HI}s"

# 3./4. windows
CAMS="$($PY -c "import json,sys; print(' '.join(c['camera_id'] for c in json.load(open(sys.argv[1]))))" "$CAMERA_CONFIG")"
start=$((HORN + SKIP_HEAD_SEC * 30)); n=0; fails=0
while (( start + WINDOW_SEC * 30 <= END )); do
  if (( MAX_WINDOWS > 0 && n >= MAX_WINDOWS )); then break; fi
  W="$OUT_ROOT/t$start"
  read -r clk0 clk1 < <($PY -c "import sys; sys.path.insert(0,'common'); import pause_clock; pc=pause_clock.PauseClock(sys.argv[1]); t=int(sys.argv[2]); print(int(pc.clock(t)), int(pc.clock(t+int(sys.argv[3])*30)))" "$PAUSES" "$start" "$WINDOW_SEC")
  if (( clk1 <= COV_LO || clk0 >= COV_HI )); then echo "[match $MATCH] window t$start (clock ${clk0}s-${clk1}s) has no VOD coverage; skipped"; start=$((start + WINDOW_SEC * 30)); n=$((n + 1)); continue; fi
  if [[ -s "$W/package/manifest.jsonl" ]]; then echo "[match $MATCH] window t$start already packaged"; start=$((start + WINDOW_SEC * 30)); n=$((n + 1)); continue; fi
  mkdir -p "$W"
  echo "[match $MATCH] window $n start_tick=$start clock=$(( (start - HORN) / 30 ))s"
  if ! REPLAY="$DEM" START_TICK="$start" CAPTURE_SEC="$WINDOW_SEC" OUT_DIR="$W" PARALLEL="$PARALLEL" GPUS="$GPUS" CAMERA_CONFIG="$CAMERA_CONFIG" \
       STAGGER_SEC="${STAGGER_SEC:-8}" bash 2_render/render_multicamera_window.sh >"$W/driver.log" 2>&1; then
    echo "[match $MATCH] render FAILED for t$start (see $W/driver.log)"; fails=$((fails + 1)); start=$((start + WINDOW_SEC * 30)); n=$((n + 1)); continue
  fi
  if ! $PY 2_render/finalize_camera_renders.py --render-dir "$W" --start-tick "$start" --duration "$WINDOW_SEC" --cameras $CAMS >"$W/finalize.log" 2>&1; then
    echo "[match $MATCH] alignment FAILED for t$start (see $W/finalize.log)"; fails=$((fails + 1)); start=$((start + WINDOW_SEC * 30)); n=$((n + 1)); continue
  fi
  $PY 3_label/build_window_labels.py --trace "$TRACE" --alignment "$ALIGN" --vod "$VOD" --cameras "$CAMERA_CONFIG" --start-tick "$start" --duration "$WINDOW_SEC" --out "$W/labels" >"$W/labels.log" 2>&1
  # Director label from the broadcast HUD (selected hero name, OCR).  It also
  # picks the on-air observer for the fallback seconds.  If the HUD is not
  # readable in this broadcast layout, fall back to the colour-grid observer
  # selection and the observer's focused hero.
  OCR_CPUS="0-$(( ${OCR_THREADS:-16} - 1 ))"
  if ! taskset -c "$OCR_CPUS" $PY 3_label/label_vod_focus.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_focus.log" 2>&1; then
    echo "[match $MATCH] t$start: HUD name label unavailable ($(grep -v -i warn "$W/vod_focus.log" | tail -1 | cut -c1-100)); using observer focus"
    OBS="$($PY 3_label/select_primary_observer.py --window-dir "$W" 2>/dev/null | $PY -c "import json,sys; print(json.load(sys.stdin)['chosen_observer'])" 2>/dev/null || true)"
    DEFAULT_OBS="$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('primary_observer'))" "$W/labels/window.json")"
    if [[ -n "$OBS" && "$OBS" != None && "$OBS" != "$DEFAULT_OBS" ]]; then
      $PY 3_label/build_window_labels.py --trace "$TRACE" --alignment "$ALIGN" --vod "$VOD" --cameras "$CAMERA_CONFIG" --start-tick "$start" --duration "$WINDOW_SEC" --out "$W/labels" --primary-observer "$OBS" >>"$W/labels.log" 2>&1
    fi
  fi
  # Broadcast state per second (LIVE / REPLAY / PRODUCTION) from the VOD clip:
  # the label is only a director decision while the VOD is live.
  taskset -c "$OCR_CPUS" $PY 3_label/label_vod_state.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_state.log" 2>&1 || echo "[match $MATCH] vod_state failed for t$start (see $W/vod_state.log)"
  # On-screen heroes from the broadcast name tags: the HUD-selected hero is
  # on screen only ~25% of the time, so the final label is the visible hero
  # (HUD hero if visible, else the one nearest the frame centre).
  taskset -c "$OCR_CPUS" $PY 3_label/label_vod_screen.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_screen.log" 2>&1 || echo "[match $MATCH] t$start: on-screen label unavailable ($(grep -v -i warn "$W/vod_screen.log" | tail -1 | cut -c1-80))"
  $PY 2_render/package_window.py --window-dir "$W" --video-id "$MATCH" --split "$SPLIT" --camera-config "$CAMERA_CONFIG" >"$W/package.log" 2>&1
  # Raw captures are large; keep only the aligned videos once packaged, and
  # shrink those to 640x360 (still enough to re-package at 288x288).
  if [[ "${KEEP_RAW:-0}" != 1 ]]; then rm -f "$W"/*.mp4; fi
  if [[ "${SHRINK_ALIGNED:-1}" == 1 ]]; then
    for v in "$W"/aligned/*.mp4; do
      /usr/bin/ffmpeg -y -v error -i "$v" -vf scale=640:360 -c:v libx264 -preset fast -crf 23 -threads 4 -pix_fmt yuv420p "$v.small.mp4" && mv -f "$v.small.mp4" "$v" &
    done; wait
  fi
  echo "[match $MATCH] window t$start done: $(tail -1 "$W/package.log")"
  start=$((start + WINDOW_SEC * 30)); n=$((n + 1))
done
cat "$OUT_ROOT"/t*/package/manifest.jsonl >"$OUT_ROOT/manifest.jsonl" 2>/dev/null || true
echo "[match $MATCH] windows=$n failures=$fails clips=$(wc -l <"$OUT_ROOT/manifest.jsonl" 2>/dev/null || echo 0) manifest=$OUT_ROOT/manifest.jsonl"
exit $(( fails > 0 ))
