#!/usr/bin/env bash
set -u
r=/workspace/gsa-1808-20261203-r2
p="$r/forward-allocation-20261211-legacy"
bash "$p/run_forward_full_gate.sh" "$r" "$p" "$r/env-task/bin/python" \
    "$r/env-task/lib/python3.12/site-packages" "$r/triton-cache" legacy
printf '%s\n' "$?" > "$p/controller.exit"
p="$r/forward-allocation-20261211-pinned"
bash "$p/run_forward_full_gate.sh" "$r" "$p" "$r/review-1986-completion-20261210/env-ci/bin/python" \
    "$r/review-1986-20261210/current/compiler-3.6.0" "$r/review-1986-completion-20261210/triton-cache" pinned
printf '%s\n' "$?" > "$p/controller.exit"
