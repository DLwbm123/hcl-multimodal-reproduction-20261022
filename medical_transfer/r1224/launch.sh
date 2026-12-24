#!/usr/bin/env bash
# Run from a private working directory under the original experiment root.
# Select the authorized GPU outside this script.
set -eu
umask 077
: "${CUDA_VISIBLE_DEVICES:?provide one authorized device}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
export TMPDIR="$PWD/tmp" HF_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp"
test -f start || date +%s > start
left=$((10800+$(cat start)-$(date +%s)))
test "$left" -gt 60
ulimit -f 131072
timeout -k 15 "$left" python -u run.py
