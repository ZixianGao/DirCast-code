#!/usr/bin/env bash
set -euo pipefail

# Project-local SteamCMD launcher.  The stock SteamCMD bootstrap is 32-bit;
# runtime32 is unpacked under the project Conda prefix so no system packages
# or shared HOME/Steam state are touched.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PREFIX="${PROJECT_PREFIX:-$PROJECT_ROOT/.conda/dota-render}"
STEAMROOT="$PREFIX/opt/steamcmd/runtime32/root"
LOCAL_HOME="$PREFIX/opt/steamcmd/home"

test -x "$STEAMROOT/lib32/ld-linux.so.2"
test -x "$STEAMROOT/linux32/steamcmd"
mkdir -p "$LOCAL_HOME"

cd "$STEAMROOT"
export HOME="$LOCAL_HOME"
export XDG_CONFIG_HOME="$LOCAL_HOME/.config"
export LD_LIBRARY_PATH="$STEAMROOT/linux32:$STEAMROOT/lib32${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$STEAMROOT/lib32/ld-linux.so.2" \
  --library-path "$STEAMROOT/linux32:$STEAMROOT/lib32${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$STEAMROOT/linux32/steamcmd" "$@"
