#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 <config> <model-id>" >&2
    exit 64
fi

config_dir="$(cd -- "$(dirname -- "$1")" && pwd)"
config="$config_dir/$(basename -- "$1")"
model_id="$2"
name="$(basename -- "$config" .yaml)"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mkdir -p artifacts/main
exec >>"artifacts/main/$name.log" 2>&1 </dev/null

lms="${LMS_BIN:-$HOME/.lmstudio/bin/lms}"
prism=.venv/bin/prism

# Validate the frozen inputs before changing the loaded model.
"$prism" plan --config "$config"
"$lms" unload --all
"$lms" load "$model_id" -c "${PRISM_CONTEXT:-36864}" --parallel "${PRISM_PARALLEL:-4}" -y
loaded="$("$lms" ps)"
printf '%s\n' "$loaded"
if ! printf '%s\n' "$loaded" | awk -v id="$model_id" '
    { for (i = 1; i <= NF; i++) if ($i == id) found = 1 }
    END { exit !found }
'; then
    printf 'Model not listed by lms ps: %s\n' "$model_id" >&2
    exit 1
fi

# A halt exits with status 2. After correcting its cause, keep the same model loaded and
# use caffeinate -is .venv/bin/prism resume --run <run-id> from the repository root.
status=0
caffeinate -is "$prism" run --config "$config" || status=$?
printf 'prism run exit %s\n' "$status"
exit "$status"
