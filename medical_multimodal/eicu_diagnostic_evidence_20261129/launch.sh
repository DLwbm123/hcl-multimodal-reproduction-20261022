#!/usr/bin/env bash
set -euo pipefail
umask 077
. ./env
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits |
    awk '$1 < 40000 { bad = 1 } END { exit bad || NR != 1 }'
mkdir -p cache/{hf,tmp,cuda} checkpoints
export HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/cache/tmp" CUDA_CACHE_PATH="$PWD/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
parent=$$
worker=
cleanup() {
    kill -TERM "$watch" 2>/dev/null || true
    if [[ -n "$worker" ]]; then kill -TERM "$worker" 2>/dev/null || true; fi
}
(
    while kill -0 "$parent" 2>/dev/null; do
        bytes=$(du -sB1 . | cut -f1)
        if (( bytes >= 2000000000 )); then
            printf '%s\n' 'Storage ceiling reached'
            kill -TERM "$parent"
            break
        fi
        sleep 8
    done
) &
watch=$!
trap cleanup EXIT
trap 'printf "143\n" > exit; exit 143' TERM
"$PYTHON" -u t.py &
worker=$!
code=0
wait "$worker" || code=$?
printf '%s\n' "$code" > exit
exit "$code"
