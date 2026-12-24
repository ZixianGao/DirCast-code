#!/usr/bin/env bash
# Sequentially build every aligned match that has no complete manifest yet,
# with one repair pass per match (re-render cameras whose alignment failed).
#   2_render/run_match_queue.sh            # all matches in PD alignment dir
#   MATCHES="8969831754 8969963179" 2_render/run_match_queue.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"; cd "$ROOT"
export PD_ROOT="${PD_ROOT:-$ROOT}"
LOG="$ROOT/outputs/match_queue.log"
if [[ -z "${MATCHES:-}" ]]; then
  MATCHES="$(ls "$PD_ROOT/data/meta/alignment" | sed 's/\.json$//' | sort)"
fi
for m in $MATCHES; do
  blog="$ROOT/outputs/real_herocam_$m.build.log"
  if [[ -s "$ROOT/outputs/real_herocam_$m/manifest.jsonl" ]] && tail -1 "$blog" 2>/dev/null | grep -q "failures=0"; then
    echo "[queue] $m already built" | tee -a "$LOG"; continue
  fi
  echo "[queue] $(date '+%F %T') start $m" | tee -a "$LOG"
  MATCH="$m" REQUIRE_VERIFIED="${REQUIRE_VERIFIED:-1}" bash 2_render/build_real_multicam_match.sh >>"$blog" 2>&1
  pkill -9 -f 'dota2 -vulkan' 2>/dev/null || true
  if ! tail -1 "$blog" | grep -q "failures=0"; then
    echo "[queue] $(date '+%F %T') repair $m: $(tail -1 "$blog")" | tee -a "$LOG"
    MATCH="$m" bash 2_render/repair_match.sh >>"$blog" 2>&1
  fi
  echo "[queue] $(date '+%F %T') done $m: $(tail -1 "$blog")" | tee -a "$LOG"
done
echo "[queue] $(date '+%F %T') queue finished" | tee -a "$LOG"
