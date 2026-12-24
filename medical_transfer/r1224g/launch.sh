#!/usr/bin/env bash
set -euo pipefail
umask 077
test ! -f result.json
test -f start || date +%s > start
left=$((870+$(cat start)-$(date +%s)))
test "$left" -gt 10
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -f 8192
du -sk ../r1224* | awk '{s+=$1} END{exit s>=43000000}'
test "$(du -sk .|cut -f1)" -lt 48000
timeout -k 10 "$left" bash -c 'python -B fit.py && python -B score.py'
