# OOBP: online order batching benchmark

## Question

Does CASIM, running a simple FCFS rule on the instances of the online order batching benchmark of
Gil-Borrás et al. (2020), stay above the published best-known values, as a simpler method must?

## Data source

The 128 instances of the OOBP archive (grafo.etsii.urjc.es/optsicom/oobp.html): 64 Henn instances
of warehouse W5 and 64 Albareda-Sambola instances of warehouses W1 to W4, read by the library
source `oobp`, one file named by `source.filepath`. `python scripts/fetch_data.py oobp` restores
them. For the Henn instances, `source.depot` is `corner` (bottom left, as on the benchmark page)
or `centre` (as in Table 3 of the paper); the sources conflict, so both are run. The Albareda
instances take the depot from their layout file. The archive numbers storage locations from 0;
CASIM places location l in cell l + 1, as the protocol's cell distances require. The stream
closes at the last arrival.

## Decisions

One OBRSP decision (`decisions/oobp.yaml`, repository `cosy_repo/oobp_baseline.yaml`): FCFS
batching, selection of the batch with the oldest order, S-shape routing, no waiting, under the
protocol of Table 4 (48 length units per minute, 6 items per minute, 3 min setup, capacity by
weight).

## How to run

```bash
python scripts/fetch_data.py oobp
python -m casim run scenarios/oobp
python -m casim run scenarios/oobp +sweep=henn
python -m casim run scenarios/oobp variants=albareda +sweep=albareda --output-dir scenarios/oobp/outputs/albareda
python scenarios/oobp/plots.py scenarios/oobp/outputs/run scenarios/oobp/outputs/albareda
```

## Expected outputs

The standard outputs per run. `metrics.py` gives the maximum completion and turnover times;
`plots.py` builds the table against `reference.csv`, which holds the published best-known and
GRASP+VND values per instance (from the benchmark's `experiments.xlsx`; the run list is
`benchmarks/oobp_instances.csv`).

## Check

The comparison is a bound: a simple FCFS rule must not beat a best-known value. `plots.py`
counts the runs that do; `benchmarks/oobp_results.csv` holds the per-instance results. The
recorded traces are in `tests/baseline/benchmarks/oobp`
(`python scripts/baseline.py compare-benchmark --benchmark oobp`).

## Source

S. Gil-Borrás, E. G. Pardo, A. Alonso-Ayuso, A. Duarte (2020), GRASP with variable neighborhood
descent for the online order batching problem, Journal of Global Optimization 78, 295-325.
