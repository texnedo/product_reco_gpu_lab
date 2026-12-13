#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
SEED=${SEED:-10}
OUTPUT_JSONL=${OUTPUT_JSONL:-"artifacts/serving/client-$(date -u +%Y%m%dT%H%M%SZ)-$$.jsonl"}

if [[ ${GIT_PULL:-1} == 1 ]]; then
    git pull --ff-only
fi

args=(--base-url "$BASE_URL" --seed "$SEED" --output-jsonl "$OUTPUT_JSONL")
if [[ -n ${QUERY_LIMIT:-} ]]; then
    args+=(--query-limit "$QUERY_LIMIT")
fi

printf 'Client results: %s\n' "$OUTPUT_JSONL" >&2
exec ./.venv/bin/python src/serve_esci_load_simulator.py "${args[@]}" "$@"
