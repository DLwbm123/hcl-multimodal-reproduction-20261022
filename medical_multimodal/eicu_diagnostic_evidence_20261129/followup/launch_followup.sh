#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ -n "${PREVIOUS_RUN:-}" && -f "$PREVIOUS_RUN/pid" ]]; then
    previous_pid=$(cat "$PREVIOUS_RUN/pid")
    while [[ ! -f "$PREVIOUS_RUN/exit" ]] && kill -0 "$previous_pid" 2>/dev/null; do
        sleep 20
    done
fi
if [[ ! -f started ]]; then date +%s > started; fi
remaining=$((86390 - ($(date +%s) - $(cat started))))
(( remaining > 0 ))
code=0
timeout --kill-after=10s "$remaining" bash u.sh || code=$?
printf '%s\n' "$code" > exit
exit "$code"
