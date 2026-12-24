#!/usr/bin/env bash
# Run a command so that only the GPUs listed in RENDER_GPUS (default "5,6,7")
# exist for it.  Game clients pick Vulkan devices by enumeration and ignore
# CUDA_VISIBLE_DEVICES; binding only the chosen /dev/nvidiaN nodes into a
# bubblewrap sandbox makes the other cards invisible (verified 2026-10-16 with
# vulkaninfo: PCI bus ids of the visible devices == nvidia-smi ids 5,6,7).
#   RENDER_GPUS=5 2_render/gpu_sandbox.sh <command...>
set -euo pipefail
GPUS="${RENDER_GPUS:-5,6,7}"
args=(--die-with-parent --unshare-user --uid 0 --gid 0 --ro-bind / / --bind /tmp /tmp --proc /proc --dev /dev
      --dev-bind /dev/nvidiactl /dev/nvidiactl --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm
      --dev-bind /dev/nvidia-modeset /dev/nvidia-modeset)
[[ -e /dev/nvidia-uvm-tools ]] && args+=(--dev-bind /dev/nvidia-uvm-tools /dev/nvidia-uvm-tools)
[[ -d /dev/dri ]] && args+=(--dev-bind /dev/dri /dev/dri)
[[ -e /dev/shm ]] && args+=(--dev-bind /dev/shm /dev/shm)
IFS=',' read -ra ids <<<"$GPUS"
for g in "${ids[@]}"; do args+=(--dev-bind "/dev/nvidia$g" "/dev/nvidia$g"); done
# writable locations the game needs (home + any extra dirs in SANDBOX_RW, colon separated)
for d in "$HOME" ${SANDBOX_RW:+${SANDBOX_RW//:/ }}; do [[ -d "$d" ]] && args+=(--bind "$d" "$d"); done
exec bwrap "${args[@]}" "$@"
