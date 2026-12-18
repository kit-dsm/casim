#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.." || exit 1
root=scenarios/ijpe/outputs
provenance="$root/final_provenance"
report="$root/final_report"

for name in rq1 rq2 nogaps_s4 pilot_s4 configs; do
    while [[ ! -f "$provenance/$name.exit" ]]; do
        sleep 30
    done
    status=$(cat "$provenance/$name.exit")
    if [[ "$status" != 0 ]]; then
        echo "$name exited with status $status" >&2
        exit 1
    fi
done

uv run --frozen --offline python -m scripts.ijpe.final_exports rq1
uv run --frozen --offline python -m scripts.ijpe.final_exports rq2
uv run --frozen --offline python -m scripts.ijpe.final_rq2_report
for mode in rq1 rq2; do
    uv run --frozen --offline python -m scripts.ijpe.departure_readiness "$mode" \
        --runs "$report/${mode}_run_index.csv" --outputs "$root" \
        --out "$report/${mode}_departures"
    uv run --frozen --offline python -m scripts.ijpe.final_s4_service \
        --index "$report/${mode}_run_index.csv" --outputs "$root" \
        --out "$report/${mode}_s4_service"
done
uv run --frozen --offline python -m scripts.ijpe.final_pilot_report
uv run --frozen --offline python -m scripts.ijpe.final_sensitivity_report
uv run --frozen --offline python -m scripts.ijpe.final_verify
uv run --frozen --offline python -m scripts.ijpe.final_selection_timing
uv run --frozen --offline python -m scripts.ijpe.final_package
