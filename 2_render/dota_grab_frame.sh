#!/usr/bin/env bash
# Grab one frame from a private X display into a PNG (scaled for review).
# Usage: DISPLAY_NUM=290 2_render/dota_grab_frame.sh out.png [scale_width]
set -euo pipefail
DN="${DISPLAY_NUM:?set DISPLAY_NUM}"; OUT="${1:?out.png}"; W="${2:-640}"
env -u LD_LIBRARY_PATH DISPLAY=":$DN" /usr/bin/ffmpeg -y -v error -f x11grab -video_size 1280x720 -i ":$DN.0" -frames:v 1 -vf "scale=$W:-1" "$OUT"
echo "$OUT"
