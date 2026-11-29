#!/usr/bin/env bash
set -u
umask 077
export BUDGET_ROOT="$PWD"
owner=$$
(
    while kill -0 "$owner" 2>/dev/null; do
        bytes=$(du -sB1 "$BUDGET_ROOT" | cut -f1)
        if (( bytes >= 2000000000 )); then
            printf '%s\n' 'Storage ceiling reached'
            kill -TERM "$owner"
            break
        fi
        sleep 20
    done
) &
watch=$!
worker=
cleanup() {
    if [[ -n "$worker" ]]; then kill -TERM "$worker" 2>/dev/null || true; fi
    kill -TERM "$watch" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
status=0
for stage in a b c; do
    if [[ -f "$stage/exit" ]] && [[ $(cat "$stage/exit") == 0 ]]; then
        continue
    fi
    (
        set -e
        cd "$stage"
        . ./env
        export HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/cache/tmp" CUDA_CACHE_PATH="$PWD/cache/cuda"
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
        export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
        mkdir -p cache/{hf,tmp,cuda}
        nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits |
            awk '$1 >= 40000 {ok=1} END {exit !ok}'
        exec "$PYTHON" -u t.py
    ) > "$stage/run.log" 2>&1 &
    worker=$!
    code=0
    wait "$worker" || code=$?
    worker=
    printf '%s\n' "$code" > "$stage/exit"
    printf '%s %s\n' "$stage" "$code"
    (( code == 0 )) || status=1
done
exit "$status"
