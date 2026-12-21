#!/usr/bin/env bash
# Runs one config per model, in order, on a remote LM Studio host.
# Usage: PRISM_LMS_HOST=<ip> scripts/run_supplement.sh <pilot|run> <config>...
# Setup once: mkdir -p artifacts/lms && cp scripts/load_separate_slots.mjs artifacts/lms/load.mjs &&
#   (cd artifacts/lms && npm install @lmstudio/sdk)
# Each config is named <anything>-<model key>.yaml; results go to artifacts/supp.db.
set -uo pipefail
: "${PRISM_LMS_HOST:?set PRISM_LMS_HOST to the Windows Tailscale address}"
command="$1"; shift
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p artifacts/supp
lms() { "${LMS_BIN:-$HOME/.lmstudio/bin/lms}" "$@" --host "$PRISM_LMS_HOST"; }

for config in "$@"; do
    name="$(basename -- "$config" .yaml)"
    model=""
    for key in qwen3-8b exaone-deep-7.8b qwen3-swallow-8b-rl-v0.2 olmo-3-7b-think; do
        [[ "$name" == *-"$key" ]] && model="$key"
    done
    [[ -n "$model" ]] || { echo "$name: unknown model" >&2; exit 64; }
    lms unload --all >/dev/null 2>&1
    if ! node artifacts/lms/load.mjs "$PRISM_LMS_HOST" "$model" >"artifacts/supp/$name.log" 2>&1 </dev/null; then
        echo "$name load failed"; continue
    fi
    lms ps >>"artifacts/supp/$name.log" 2>&1
    caffeinate -is .venv/bin/prism --db artifacts/supp.db "$command" --config "$config" \
        >>"artifacts/supp/$name.log" 2>&1 </dev/null
    echo "$name exit $? $(date +%H:%M)"
done
