#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

: "${DATA_DIR:?Set DATA_DIR to the ESCI dataset directory}"
: "${MODEL_DIR:?Set MODEL_DIR to the exported model directory}"
QUERY_COUNT=${QUERY_COUNT:-10000}
BATCH_SIZE=${BATCH_SIZE:-16}
SEED=${SEED:-10}
LOG_FILE=${LOG_FILE:-"artifacts/serving/server-$(date -u +%Y%m%dT%H%M%SZ)-$$.jsonl"}

if [[ ${GIT_PULL:-1} == 1 ]]; then
    git pull --ff-only
fi

printf 'Server diagnostics: %s\n' "$LOG_FILE" >&2
exec ./.venv/bin/python src/serve_esci.py \
    --data-dir "$DATA_DIR" \
    --model-dir "$MODEL_DIR" \
    --query-count "$QUERY_COUNT" \
    --batch-size "$BATCH_SIZE" \
    --seed "$SEED" \
    --diagnostics-jsonl "$LOG_FILE" \
    "$@"
