#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.." || exit 1
report=scenarios/ijpe/outputs/final_provenance
export TQDM_DISABLE=1

uv run --frozen --offline python -m casim run scenarios/ijpe \
    sweep=final_nogaps_s4 --workers 2 --resume > "$report/nogaps_s4.log" 2>&1
echo $? > "$report/nogaps_s4.exit"
uv run --frozen --offline python -m casim run scenarios/ijpe \
    sweep=final_pilot_s4 --workers 2 --resume > "$report/pilot_s4.log" 2>&1
echo $? > "$report/pilot_s4.exit"
