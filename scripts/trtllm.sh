#!/usr/bin/env bash
# Run a command inside the TensorRT-LLM NGC container with the repo and D:/llm mounted.
#
# Why a wrapper: every TRT-LLM step (quantise, serve, benchmark) needs the same ten
# docker flags, and getting one wrong fails in confusing ways. --ipc=host and the two
# ulimits are NVIDIA's recommended settings for the container (shared-memory transport
# and pinned memory need them). --rm keeps the container disposable: nothing is installed
# in it, and anything that must survive goes to the mounted /llm (D:/llm) directory.
#
# Mounts:   D:/llm -> /llm     (checkpoints, quantised models, HF cache; large, off C:)
#           repo   -> /workspace/repo   (workdir; code is read from the working tree)
# Env:      HF_HOME=/llm/hf-cache, TRTLLM_IMAGE overrides the image tag.
#
# Usage (from the repo root, Git Bash):
#   bash scripts/trtllm.sh python3 src/trtllm/quantize.py --calib-size 4 --calib-seq-len 64 \
#       --out /llm/quant/smoke-fp8
#   bash scripts/trtllm.sh bash        # interactive-ish shell needs -it: set TRTLLM_DOCKER_ARGS=-it
set -euo pipefail

IMAGE="${TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc4}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Git Bash rewrites arguments that look like POSIX paths ("/llm:..." -> "C:/Program
# Files/Git/llm:...") before docker sees them. Turn that off for the docker call only.
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL="*"

# Docker Desktop wants a Windows-style path for the bind mount of the repo (C:/...), which
# `pwd -W` gives under Git Bash; on Linux/WSL plain `pwd` is already right.
if REPO_WIN="$(cd "$REPO" && pwd -W 2>/dev/null)"; then REPO="$REPO_WIN"; fi
LLM_DIR="${TRTLLM_LLM_DIR:-D:/llm}"

# shellcheck disable=SC2086  # TRTLLM_DOCKER_ARGS is intentionally word-split (e.g. "-it")
exec docker run --rm --gpus all --ipc=host \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    ${TRTLLM_DOCKER_ARGS:-} \
    -v "${LLM_DIR}:/llm" \
    -v "${REPO}:/workspace/repo" \
    -w /workspace/repo \
    -e HF_HOME=/llm/hf-cache \
    "$IMAGE" "$@"
