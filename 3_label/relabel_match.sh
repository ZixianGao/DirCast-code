#!/usr/bin/env bash
# Rebuild labels / broadcast GT / observer choice / VOD state / manifests of an
# already rendered match without touching the renders.  Used after the VOD
# offset was refined or a labelling script changed.
#   MATCH=<id> 3_label/relabel_match.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"; cd "$ROOT"
MATCH="${MATCH:?}"
export PD_ROOT="${PD_ROOT:-$ROOT}"
PY="${PYTHON_BIN:-python3}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/real_herocam_$MATCH}"
CAMERA_CONFIG="${CAMERA_CONFIG:-$ROOT/configs/dota_hero_chase_cameras.json}"
ALIGN="$PD_ROOT/data/meta/alignment/$MATCH.json"
[[ -s "$ROOT/outputs/alignment_verified/$MATCH.json" ]] && ALIGN="$ROOT/outputs/alignment_verified/$MATCH.json"
VOD="$PD_ROOT/data/$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['vod_file'])" "$ALIGN")"
TRACE="$OUT_ROOT/trace.jsonl"
REFINED="$OUT_ROOT/alignment_refined.json"
if [[ ! -s "$REFINED" ]]; then
  $PY 1_collect/refine_vod_offset.py --alignment "$ALIGN" --vod "$VOD" --out "$REFINED" --threads "${OCR_THREADS:-16}" >"$OUT_ROOT/refine_offset.log" 2>&1 \
    && echo "[relabel $MATCH] $(grep -v -i warn "$OUT_ROOT/refine_offset.log" | tail -1)" \
    || { echo "[relabel $MATCH] offset refinement failed; keeping PD offset"; }
fi
[[ -s "$REFINED" ]] && ALIGN="$REFINED"
WINDOW_SEC="${WINDOW_SEC:-300}"
for W in "$OUT_ROOT"/t[0-9]*; do
  [[ -s "$W/package/manifest.jsonl" ]] || continue
  # ONLY_WINDOWS="t123 t456" restricts the relabel to those windows.
  if [[ -n "${ONLY_WINDOWS:-}" && " $ONLY_WINDOWS " != *" $(basename "$W") "* ]]; then continue; fi
  start="$(basename "$W")"; start="${start#t}"
  $PY 3_label/build_window_labels.py --trace "$TRACE" --alignment "$ALIGN" --vod "$VOD" --cameras "$CAMERA_CONFIG" --start-tick "$start" --duration "$WINDOW_SEC" --out "$W/labels" >"$W/labels.log" 2>&1
  OCR_CPUS="${OCR_CPU_START:-16}-$(( ${OCR_CPU_START:-16} + ${OCR_THREADS:-16} - 1 ))"   # keep off the render queue's OCR cores (0-15)
  if [[ -s "$W/labels/directed_gt.mp4" ]]; then
    if ! taskset -c "$OCR_CPUS" $PY 3_label/label_vod_focus.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_focus.log" 2>&1; then
      echo "[relabel $MATCH] $(basename "$W"): HUD name label unavailable; using observer focus"
      OBS="$($PY 3_label/select_primary_observer.py --window-dir "$W" 2>/dev/null | $PY -c "import json,sys; print(json.load(sys.stdin)['chosen_observer'])" 2>/dev/null || true)"
      DEFAULT_OBS="$($PY -c "import json,sys; print(json.load(open(sys.argv[1])).get('primary_observer'))" "$W/labels/window.json")"
      if [[ -n "$OBS" && "$OBS" != None && "$OBS" != "$DEFAULT_OBS" ]]; then
        $PY 3_label/build_window_labels.py --trace "$TRACE" --alignment "$ALIGN" --vod "$VOD" --cameras "$CAMERA_CONFIG" --start-tick "$start" --duration "$WINDOW_SEC" --out "$W/labels" --primary-observer "$OBS" >>"$W/labels.log" 2>&1
      fi
    fi
  fi
  taskset -c "$OCR_CPUS" $PY 3_label/label_vod_state.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_state.log" 2>&1
  taskset -c "$OCR_CPUS" $PY 3_label/label_vod_screen.py --window-dir "$W" --threads "${OCR_THREADS:-16}" >"$W/vod_screen.log" 2>&1 || echo "[relabel $MATCH] $(basename "$W"): on-screen label unavailable"
  $PY 2_render/package_window.py --window-dir "$W" --video-id "$MATCH" --split "${SPLIT:-train}" --camera-config "$CAMERA_CONFIG" --manifest-only >"$W/package.log" 2>&1
  echo "[relabel $MATCH] $(basename "$W"): $(grep -v -i warn "$W/vod_screen.log" 2>/dev/null | tail -1 | cut -c1-200)"
done
cat "$OUT_ROOT"/t*/package/manifest.jsonl >"$OUT_ROOT/manifest.jsonl"
echo "[relabel $MATCH] clips=$(wc -l <"$OUT_ROOT/manifest.jsonl")"
