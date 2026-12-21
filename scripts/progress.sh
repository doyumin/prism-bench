#!/usr/bin/env bash
# Show the last progress line of every main run log. Read-only.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
date '+%H:%M:%S'
for log in artifacts/main/*.log; do
    printf '%s\n   %s\n' "$(basename "$log" .log)" "$(grep -E '^\[[0-9]+/[0-9]+\]' "$log" | tail -n 1)"
done
