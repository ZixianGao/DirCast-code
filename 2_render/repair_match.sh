#!/usr/bin/env bash
# Repair a match build: for every window that is not packaged, drop the raw
# captures of cameras whose alignment failed (crash, missing tick samples,
# residual over the limit, capture too short) and re-run the match build,
# which re-renders only the missing cameras and then aligns/labels/packages.
#   MATCH=<id> 2_render/repair_match.sh   [REPAIR_ROUNDS=2]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"; cd "$ROOT"
MATCH="${MATCH:?}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/real_herocam_$MATCH}"
PY="${PYTHON_BIN:-python3}"
for round in $(seq 1 "${REPAIR_ROUNDS:-2}"); do
  todo=0
  for W in "$OUT_ROOT"/t[0-9]*; do
    [[ -d "$W" ]] || continue
    [[ -s "$W/package/manifest.jsonl" ]] && continue
    todo=$((todo + 1))
    if [[ -s "$W/aligned/alignment.json" ]]; then
      bad="$($PY -c "import json,sys; a=json.load(open(sys.argv[1])); print(' '.join(c for c,r in a['cameras'].items() if r.get('status')!='ok'))" "$W/aligned/alignment.json")"
    else
      bad=""
    fi
    # Cameras that never produced a capture are re-rendered anyway (no mp4).
    for cam in $bad; do
      echo "[repair $MATCH] $(basename "$W"): re-render $cam"
      rm -f "$W/$cam.mp4" "$W/$cam.ticks.jsonl" "$W/aligned/$cam.mp4"
    done
    rm -f "$W/aligned/alignment.json"
  done
  if (( todo == 0 )); then echo "[repair $MATCH] nothing to repair"; exit 0; fi
  echo "[repair $MATCH] round $round: $todo window(s)"
  MATCH="$MATCH" bash 2_render/build_real_multicam_match.sh >>"$OUT_ROOT/../real_herocam_$MATCH.build.log" 2>&1
  pkill -9 -f 'dota2 -vulkan' 2>/dev/null || true
done
grep -q 'failures=0' <(tail -1 "$OUT_ROOT/../real_herocam_$MATCH.build.log") && exit 0 || exit 1
