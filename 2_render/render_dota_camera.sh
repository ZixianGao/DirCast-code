#!/usr/bin/env bash
set -euo pipefail

# Render one fixed, real Dota camera from a replay.  Invoke this once per
# camera_id; all invocations use the same replay, start tick and duration and
# therefore form a synchronized K-camera set for the packager.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
case ",${CUDA_VISIBLE_DEVICES}," in
  *,0,*|*,1,*) : ;;
  *) echo "CUDA_VISIBLE_DEVICES must expose only physical GPU 0 and/or 1" >&2; exit 2;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
PFX="${PROJECT_PREFIX:-$ROOT/.conda/dota-render}"
REPLAY="${REPLAY:?set REPLAY to a .dem inside the Dota client}"
CAMERA_ID="${CAMERA_ID:?set CAMERA_ID}"
LOOKAT_X="${LOOKAT_X:-0}"
LOOKAT_Y="${LOOKAT_Y:-0}"
DISTANCE="${DISTANCE:-1800}"
CAMERA_PITCH="${CAMERA_PITCH:-55}"
CAMERA_YAW="${CAMERA_YAW:-135}"




CAMERA_MODE="${CAMERA_MODE:-free}"   # free | hero | directed
START_TICK="${START_TICK:-30000}"
CAPTURE_SEC="${CAPTURE_SEC:-36}"
PRE_ROLL_SEC="${PRE_ROLL_SEC:-2}"
DISPLAY_NUM="${DISPLAY_NUM:-110}"
NETCON_PORT="${NETCON_PORT:-21310}"
VCON_PORT="${VCON_PORT:-$((NETCON_PORT + 1000))}"
OUT="${OUT:?set OUT to camera mp4 path}"
if [[ "$OUT" != /* ]]; then
  OUT="$ROOT/$OUT"
fi

mkdir -p "$(dirname "$OUT")" "$ROOT/outputs/dota_render_pilot/x11"
SOCKET="/tmp/.X11-unix/X${DISPLAY_NUM}"
if [[ "${EXTERNAL_XVFB:-0}" != 1 && -e "$SOCKET" ]]; then
  echo "display :$DISPLAY_NUM is already in use; refusing to touch shared socket $SOCKET" >&2
  exit 3
fi
TMP_OUT="${OUT%.*}.partial.$$.${OUT##*.}"
rm -f "$TMP_OUT"
XLOG="$ROOT/outputs/dota_render_pilot/x11/xvfb_${CAMERA_ID}.log"
DLOG="$ROOT/outputs/dota_render_pilot/dota_${CAMERA_ID}.log"
REPLY_LOG="$ROOT/outputs/dota_render_pilot/netcon_${CAMERA_ID}.log"
DOTA_STDIO_LOG="$ROOT/outputs/dota_render_pilot/dota_stdio_${CAMERA_ID}.log"
: >"$XLOG"
: >"$DLOG"
: >"$REPLY_LOG"
: >"$DOTA_STDIO_LOG"
XPID=""
if [[ "${EXTERNAL_XVFB:-0}" == 1 ]]; then
  if [[ ! -S "$SOCKET" ]]; then
    echo "EXTERNAL_XVFB=1 but display :$DISPLAY_NUM is unavailable" >&2
    exit 1
  fi
else
  setsid "$PFX/opt/xvfb/usr/bin/Xvfb" ":$DISPLAY_NUM" -screen 0 1280x720x24 -nolisten tcp >"$XLOG" 2>&1 &
  XPID=$!
fi
DPID=""
FPID=""
cleanup() {
  test -z "$FPID" || kill "$FPID" 2>/dev/null || true
  if test -n "$DPID"; then
    # The Source client ignores SIGTERM while a demo is loaded; escalate.
    kill -TERM -- -"$DPID" 2>/dev/null || kill "$DPID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6; do kill -0 "$DPID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- -"$DPID" 2>/dev/null || kill -KILL "$DPID" 2>/dev/null || true
  fi
  test -z "$XPID" || kill -TERM -- -"$XPID" 2>/dev/null || kill "$XPID" 2>/dev/null || true
  rm -f "$TMP_OUT"
}
trap cleanup INT TERM EXIT
if [[ "${EXTERNAL_XVFB:-0}" != 1 ]]; then
  for _ in $(seq 1 20); do
    [[ -S "$SOCKET" ]] && break
    kill -0 "$XPID" 2>/dev/null || break
    sleep 0.5
  done
  if ! kill -0 "$XPID" 2>/dev/null || [[ ! -S "$SOCKET" ]]; then
    echo "Xvfb failed to acquire private display :$DISPLAY_NUM; see $XLOG" >&2
    exit 1
  fi
fi

cd "$PFX/opt/dota2"
export HOME="${DOTA_HOME:-$PFX/opt/dota2/home}"
export XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$HOME" "$XDG_CONFIG_HOME"
# A fresh HOME is useful for isolation, but SteamAPI still needs the client
# library shipped by the project-local authenticated home.
if [[ "$HOME" != "$PFX/opt/dota2/home" && ! -e "$HOME/.steam" ]]; then
  ln -s "$PFX/opt/dota2/home/.steam" "$HOME/.steam"
fi
export DISPLAY=":$DISPLAY_NUM"
export PATH="$ROOT/2_render/diagnostic-bin:$PATH"
export LD_LIBRARY_PATH="$PFX/opt/nvidia-driver-580.65.06:$PFX/opt/dota2/game/bin/linuxsteamrt64:$PFX/opt/dota2/game/dota/bin/linuxsteamrt64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
setsid "$PFX/opt/dota2/game/bin/linuxsteamrt64/dota2" -vulkan -novid -console -nobrowser \
  -insecure -windowed -w 1280 -h 720 -netconport "$NETCON_PORT" \
  -vconport "$VCON_PORT" -netconpassword director ${STEAM_DATA_PATH:+-steamdatapath "$STEAM_DATA_PATH"} \
  -con_logfile "$DLOG" +playdemo "$REPLAY" >"$DOTA_STDIO_LOG" 2>&1 &
DPID=$!

# Loading the map takes 15--30 seconds.  Pause immediately after playback is
# active so the replay cannot run into a client-incompatible packet before the
# requested seek.  ``+demo_goto`` is ignored before playback starts.
deadline=$((SECONDS + ${LOAD_WAIT_SEC:-60}))
while ! grep -a -q 'Host activate: Playing Demo' "$DLOG" 2>/dev/null; do
  (( SECONDS >= deadline )) && { echo "timed out waiting for demo" >&2; exit 1; }
  if test -n "$DPID" && ! kill -0 "$DPID" 2>/dev/null; then
    echo "Dota exited before replay activation; see $DLOG" >&2
    exit 1
  fi
  sleep 1
done
# Host activation precedes completion of the first full entity update by a few
# seconds on this client.  Do not inject netconsole commands during that
# window; doing so can race CopyNewEntity initialization.
sleep "${POST_LOAD_WAIT_SEC:-20}"
netcmd() {
  # Keep the netconsole response: it exposes rejected/unknown spectator
  # commands and is essential for validating that a camera actually changed.
  printf 'PASS director\n%s\n' "$1" | nc -N -w 5 127.0.0.1 "$NETCON_PORT" 2>/dev/null | tee -a "$REPLY_LOG" >/dev/null || true
}
netcmd 'demo_pause 1'
# Diagnostic session mode: keep the paused client alive so an operator can
# send netconsole commands and grab frames from the private display.  No
# camera placement or capture happens here; nothing is written to OUT.
if [[ "${SESSION_HOLD_SEC:-0}" != 0 ]]; then
  echo "session ready display=:$DISPLAY_NUM netcon=$NETCON_PORT hold=${SESSION_HOLD_SEC}s replay=$REPLAY"
  sleep "$SESSION_HOLD_SEC"
  echo "session hold elapsed; exiting"
  exit 0
fi

# ---------------------------------------------------------------------------
# Validated camera protocol (2026-09-14, current Source 2 client):
#   * The replay HUD spectator mode is a Panorama dropdown.  Netconsole has no
#     working spectator-mode command, so the mode is selected with xdotool on
#     the private display at fixed 1280x720 coordinates.
#   * Only "Free Camera" honours dota_camera_set_lookatpos during playback;
#     the directed camera interpolates back to its own target within seconds.
#   * dota_camera_distance / fog cvars are cheat-flagged; sv_cheats 1 is
#     accepted during demo playback.
#   * r_drawpanorama 0 removes the entire HUD and the PLAYBACK PAUSED overlay.
#   * demo_marktick prints the current demo tick and is used for alignment.
# ---------------------------------------------------------------------------
MARK_LOG="${OUT%.*}.ticks.jsonl"
: >"$MARK_LOG"
current_tick() {
  printf 'PASS director\ndemo_marktick\n' | nc -N -w 3 127.0.0.1 "$NETCON_PORT" 2>/dev/null \
    | grep -a -o 'Marked tick [0-9]*' | tail -1 | grep -o '[0-9]*$' || true
}
mark() {  # mark <phase>: append {wall,tick,phase}
  local t; t="$(current_tick)"
  printf '{"wall":%s,"tick":%s,"phase":"%s"}\n' "$(date +%s.%N)" "${t:-null}" "$1" >>"$MARK_LOG"
}
wait_tick_at_least() {  # wait_tick_at_least <tick> <timeout_sec>
  local deadline=$((SECONDS + $2)) t
  while (( SECONDS < deadline )); do
    t="$(current_tick)"
    if [[ -n "$t" ]] && (( t >= $1 )); then echo "$t"; return 0; fi
    sleep 1
  done
  echo "timed out waiting for demo tick >= $1 (last=${t:-none})" >&2
  return 1
}
wait_tick_stable() {  # wait_tick_stable <timeout_sec>: returns once two reads agree
  local deadline=$((SECONDS + $1)) a b
  while (( SECONDS < deadline )); do
    a="$(current_tick)"; sleep 1; b="$(current_tick)"
    if [[ -n "$a" && "$a" == "$b" ]]; then echo "$a"; return 0; fi
  done
  echo "demo tick never settled" >&2
  return 1
}
click() { DISPLAY=":$DISPLAY_NUM" xdotool mousemove "$1" "$2" click 1 2>/dev/null || true; sleep "${3:-1.2}"; }

netcmd 'demo_pause'
# The client opens a "SELECT A BROADCASTER" dialog on every replay.  Free
# cameras must not follow a broadcaster; choose "No Broadcaster".
click 640 301 1.5
mark 'after_dialog'

PRE_ROLL_TICKS=$((PRE_ROLL_SEC * 30))
SEEK_TICK=$((START_TICK > PRE_ROLL_TICKS ? START_TICK - PRE_ROLL_TICKS : 0))
netcmd "demo_gototick $SEEK_TICK"
wait_tick_at_least "$((SEEK_TICK - 5))" "${GOTO_WAIT_SEC:-90}" >/dev/null
netcmd 'demo_pause'
wait_tick_stable 20 >/dev/null
mark 'after_seek'

if [[ "$CAMERA_MODE" == hero ]]; then
  # Hero Chase feed: expand the spectator panel, open the mode dropdown,
  # choose Hero Chase, then pick the chased hero by player slot (0-9).
  # dota_camera_focus_player is the only command that switches the chased
  # hero; spec_player is ignored in this mode.
  click 1184 48 1.5
  click 1185 82 1.5
  click 1166 167 1.5
  netcmd 'sv_cheats 1'
  netcmd "dota_camera_focus_player ${HERO_SLOT:?set HERO_SLOT for CAMERA_MODE=hero}"
  if [[ -n "${DISTANCE_OVERRIDE:-}" ]]; then netcmd "dota_camera_distance $DISTANCE_OVERRIDE"; fi
  netcmd 'dota_camera_get_lookatpos'
elif [[ "$CAMERA_MODE" == free ]]; then
  # Expand the spectator panel, open the mode dropdown, choose Free Camera.
  click 1184 48 1.5
  click 1185 82 1.5
  click 1167 125 1.5
  netcmd 'sv_cheats 1'
  netcmd "dota_camera_set_lookatpos $LOOKAT_X $LOOKAT_Y"
  netcmd "dota_camera_distance $DISTANCE"
  netcmd "dota_camera_fog_start_zoomed_out ${FOG_START:-20000}"
  netcmd "dota_camera_fog_end_zoomed_out ${FOG_END:-40000}"
  netcmd "dota_camera_fog_start_zoomed_in ${FOG_START:-20000}"
  netcmd "dota_camera_fog_end_zoomed_in ${FOG_END:-40000}"
  netcmd 'dota_camera_zfar_zoomed_out 20000'
  netcmd 'dota_camera_zfar_zoomed_in 20000'
  netcmd 'dota_camera_get_lookatpos'
elif [[ "$CAMERA_MODE" == directed ]]; then
  : # auto-director view: leave the default mode untouched
else
  echo "unsupported CAMERA_MODE=$CAMERA_MODE" >&2; exit 2
fi
if [[ "${HIDE_HUD:-1}" == 1 ]]; then
  netcmd 'sv_cheats 1'
  netcmd 'r_drawpanorama 0'
fi
netcmd 'demo_timescale 1'

# Advance to just before START_TICK and pause.  demo_pauseatservertick
# overshoots by up to ~20 ticks under load, so aim 45 ticks early; the paused tick is
# recorded as the capture origin and finalize_camera_renders.py trims to
# START_TICK exactly.
netcmd "demo_pauseatservertick $((START_TICK - 45))"
netcmd 'demo_resume'
wait_tick_at_least "$((START_TICK - 47))" "$((PRE_ROLL_SEC + 20))" >/dev/null
netcmd 'demo_pause'
wait_tick_stable 15 >/dev/null
# Let asset streaming settle on the paused frame (the horn window in
# particular stalls badly when ten clients load hero assets at once).
sleep "${WARMUP_SEC:-8}"
mark 'at_start_tick'

# Capture starts on the paused frame; playback resumes ~1 s later.  The
# sidecar records both wall-clock instants so the leading frames can be
# trimmed exactly, and the tick marks during capture give a frame<->tick fit.
# The capture is bounded by replay ticks, not wall time: a game pause or a
# stalling client stops the tick clock while frames keep coming, so ffmpeg is
# stopped once the client has passed the target end tick (hard cap
# CAPTURE_SEC + CAPTURE_MAX_EXTRA_SEC wall seconds).
END_TICK=$((START_TICK + CAPTURE_SEC * 30 + 30))
env -u LD_LIBRARY_PATH DISPLAY=":$DISPLAY_NUM" "${X11GRAB_FFMPEG:-/usr/bin/ffmpeg}" -y -v error -f x11grab -video_size 1280x720 \
  -framerate 30 -i ":$DISPLAY_NUM.0" -t "$((CAPTURE_SEC + ${CAPTURE_MAX_EXTRA_SEC:-600}))" \
  -c:v libx264 -preset ultrafast -pix_fmt yuv420p "$TMP_OUT" &
FPID=$!
sleep 1.0
printf '{"wall":%s,"tick":%s,"phase":"ffmpeg_started"}\n' "$(date +%s.%N)" "$START_TICK" >>"$MARK_LOG"
netcmd 'demo_resume'
printf '{"wall":%s,"tick":%s,"phase":"resume_sent"}\n' "$(date +%s.%N)" "$START_TICK" >>"$MARK_LOG"
# Sample the tick once per second for as long as ffmpeg captures (the
# capture runs CAPTURE_MARGIN_SEC beyond CAPTURE_SEC so lagging clients
# still reach the target end tick; the samples must cover that tail too).
past_end=0
while kill -0 "$FPID" 2>/dev/null; do
  sleep 1
  mark 'capture'
  if ! kill -0 "$DPID" 2>/dev/null; then
    echo "Dota client died during capture of $CAMERA_ID (see $DLOG / $DOTA_STDIO_LOG)" >&2
    kill "$FPID" 2>/dev/null || true; FPID=""
    exit 4
  fi
  t="$(tail -1 "$MARK_LOG" | grep -o '"tick":[0-9]*' | grep -o '[0-9]*$' || true)"
  if [[ -n "$t" ]] && (( t >= END_TICK )); then
    past_end=$((past_end + 1))
    # a few extra seconds past the end tick, then a clean stop (SIGINT lets
    # ffmpeg finalize the mp4)
    if (( past_end >= ${CAPTURE_TAIL_SEC:-4} )); then kill -INT "$FPID" 2>/dev/null || true; fi
  fi
done
wait "$FPID" || true
FPID=""
if ! kill -0 "$DPID" 2>/dev/null; then
  echo "Dota client died before capture of $CAMERA_ID finished" >&2
  exit 4
fi
netcmd 'demo_pause'
test -s "$TMP_OUT"
mv -f "$TMP_OUT" "$OUT"
echo "rendered $CAMERA_ID mode=$CAMERA_MODE start_tick=$START_TICK -> $OUT (marks: $MARK_LOG)"
