# Tutorial study: how much of a plan to fix

## Question

Does it pay to fix only the next tour, and keep the rest of the plan open, while orders are still
arriving? `docs/tutorial.md` builds this package step by step from `scenarios/minimal`.

## Data source

None. The package's own `source.py` reads the orders from `scenario.yaml`: 8 aisles with 16
locations each, one picker, a cart for two orders, three orders at 0 s and one at 20 s.

## Decisions

Two decisions that differ only in their commitment policy:
`decisions/commit_all.yaml` fixes every tour of a plan, and `decisions/commit_next.yaml` fixes only
the tour that the picker starts next. Both plan with `cosy_repo/fifo_sshape.yaml`.

## How to run

```bash
uv run python -m casim run scenarios/tutorial sweep=release
```

## Check

`tests/test_tutorial.py` checks the tables of `docs/tutorial.md`: `commit_all` needs three tours,
and `commit_next` needs two.
