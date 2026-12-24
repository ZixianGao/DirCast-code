#!/usr/bin/env bash
set -euo pipefail

# Run one render without touching the shared X0 or Source Engine singleton.
# Xvfb needs a root-owned socket directory; it runs in a tiny user namespace,
# while Dota itself stays in the normal user namespace for GPU compatibility.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DISPLAY_NUM="${DISPLAY_NUM:?set DISPLAY_NUM (use a unique value >= 270)}"
NETCON_PORT="${NETCON_PORT:?set NETCON_PORT (use a unique value)}"
VCON_PORT="${VCON_PORT:-$((NETCON_PORT + 1000))}"
case "$DISPLAY_NUM" in 0|[1-9]|[1-9][0-9]) echo 'refusing shared low display; choose >=270' >&2; exit 2;; esac
XDIR="$(mktemp -d /tmp/video_advice_x11.XXXXXX)"
SOCKET="/tmp/.X11-unix/X${DISPLAY_NUM}"
LOCK="/tmp/.X${DISPLAY_NUM}-lock"
LOCK_PREEXISTED=0
[[ -e "$LOCK" ]] && LOCK_PREEXISTED=1
chmod 1777 "$XDIR"
cleanup() {
  test -z "${DOTA_PID:-}" || kill "$DOTA_PID" 2>/dev/null || true
  test -z "${X_PID:-}" || kill "$X_PID" 2>/dev/null || true
  if [[ -L "$SOCKET" ]] && [[ "$(readlink "$SOCKET")" == "$XDIR/X${DISPLAY_NUM}" ]]; then
    rm -f "$SOCKET"
  fi
  # Xvfb creates its display lock in the shared /tmp.  Remove it only when it
  # did not exist before this invocation; never touch a pre-existing lock.
  if [[ "$LOCK_PREEXISTED" == 0 && -f "$LOCK" ]]; then
    rm -f "$LOCK"
  fi
  find "$XDIR" -mindepth 1 -maxdepth 1 -type s -delete 2>/dev/null || true
  rmdir "$XDIR" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# Start Xvfb against the private directory first.  Creating the public
# symlink only after Xvfb has bound its socket avoids Xtrans mistaking a
# pre-existing dangling path for a collision.
bwrap --die-with-parent --unshare-user --uid 0 --gid 0 \
  --ro-bind / / --bind /tmp /tmp --bind "$XDIR" /tmp/.X11-unix \
  --dev-bind /dev /dev --proc /proc \
  /bin/sh -c "id; ls -la /tmp/.X11-unix; mkdir -p /tmp/.X11-unix; chmod 1777 /tmp/.X11-unix; exec '$ROOT/.conda/dota-render/opt/xvfb/usr/bin/Xvfb' ':$DISPLAY_NUM' -screen 0 1280x720x24 -nolisten tcp" >/tmp/video_advice_xvfb_${DISPLAY_NUM}.log 2>&1 &
X_PID=$!
for _ in $(seq 1 20); do [[ -S "$XDIR/X${DISPLAY_NUM}" ]] && break; sleep 0.5; done
[[ -S "$XDIR/X${DISPLAY_NUM}" ]] || { echo 'private Xvfb failed' >&2; exit 1; }
ln -s "$XDIR/X${DISPLAY_NUM}" "$SOCKET"

# Dota remains in the normal GPU namespace.  The preload shim only makes its
# own Source Engine singleton lock call succeed; the shared lock file is never
# deleted or modified.  A project-local HOME isolates all writable game state.
SHIM="$ROOT/.conda/dota-render/opt/isolation/libsource_lock_shim.so"
[[ -s "$SHIM" ]] || { echo "missing isolation shim: $SHIM" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" EXTERNAL_XVFB=1 \
  DISPLAY_NUM="$DISPLAY_NUM" NETCON_PORT="$NETCON_PORT" VCON_PORT="$VCON_PORT" LD_PRELOAD="$SHIM" \
  DOTA_HOME="$ROOT/.conda/dota-render/opt/dota2/render-home" \
  "$ROOT/2_render/render_dota_camera.sh" &
DOTA_PID=$!
wait "$DOTA_PID"
