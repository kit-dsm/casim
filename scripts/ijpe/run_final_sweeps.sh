#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.." || exit 1
report=scenarios/ijpe/outputs/final_provenance
mkdir -p "$report"
export TQDM_DISABLE=1

(
    uv run --frozen --offline python -m casim run scenarios/ijpe \
        sweep=final_rq1 --workers 6 --resume > "$report/rq1.log" 2>&1
    echo $? > "$report/rq1.exit"
) &
rq1_pid=$!
(
    uv run --frozen --offline python -m casim run scenarios/ijpe \
        sweep=final_rq2 --workers 6 --resume > "$report/rq2.log" 2>&1
    echo $? > "$report/rq2.exit"
) &
rq2_pid=$!
printf 'rq1_pid=%s rq2_pid=%s\n' "$rq1_pid" "$rq2_pid" > "$report/worker_pids.txt"
wait "$rq1_pid"
wait "$rq2_pid"
