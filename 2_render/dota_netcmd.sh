#!/usr/bin/env bash
# Send one or more console commands to a running Dota netconsole and print
# the reply.  Usage: NETCON_PORT=25000 2_render/dota_netcmd.sh 'cmd1' 'cmd2' ...
set -euo pipefail
PORT="${NETCON_PORT:?set NETCON_PORT}"
WAIT="${NETCON_WAIT:-3}"
{ printf 'PASS director\n'; for c in "$@"; do printf '%s\n' "$c"; done; } | nc -N -w "$WAIT" 127.0.0.1 "$PORT" 2>/dev/null \
  | grep -a -v 'AsyncLoadSpawnGroup\|GC connection\|Panel .* fill-parent\|vcs file\|material2.cpp\|Height map\|RequestUGCImage\|non-culled\|Audio device\|Not currently playing\|^$' || true
