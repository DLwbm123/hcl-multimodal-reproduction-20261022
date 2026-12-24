#!/usr/bin/env bash
set -eu
umask 077
: "${CUDA_VISIBLE_DEVICES:?one authorized device required}"
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]]
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "available MiB $free"
test "$free" -ge 32000
exec 8>probe/lock
flock -n 8
test -f done.json && test ! -e probe/check.json
test -f start
left=$((21540+$(cat start)-$(date +%s)))
test "$left" -gt 120
if (( left>540 )); then left=540; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
export TMPDIR="$PWD/tmp" HF_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" TRITON_CACHE_DIR="$PWD/tmp" TORCH_HOME="$PWD/tmp"
ulimit -f 131072
timeout -k 20 "$left" python -u capture.py &
pid=$!
echo "$pid" > probe/handle
while kill -0 "$pid" 2>/dev/null; do
    if ! du -sk ../r1224* | awk '{s+=$1} END{exit s>=43000000}' || [ "$(du -sk . | cut -f1)" -ge 2800000 ]; then
        echo "write limit" > probe/guard
        kill -TERM "$pid" || true
        break
    fi
    sleep 15
done
status=0
wait "$pid" || status=$?
echo "$status" > probe/exit
exit "$status"
