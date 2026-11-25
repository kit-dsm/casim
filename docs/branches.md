# Branches and folders

One folder, one active branch. Work happens in `Documents/Projekte/casim` on
`codex/ijpe-revision`; it contains everything of `revision-scopes`,
`parked-configs`, `ijpe-review-integration`, `ijpe-next` and the old `ijpe`
branch, which were deleted on 2026-11-19.

## Active

| Branch | What |
|---|---|
| `codex/ijpe-revision` | the IJPE revision and all CASIM development since July; pushed |
| `main` | last merge, July 2026; behind `codex/ijpe-revision` |

## Saved, not merged (uncommitted work found in old worktrees on 2026-11-19)

Each is one commit on top of the commit that worktree had checked out.
Look with `git show wip/save-<name>`; take what is still wanted with
`git cherry-pick` or `git checkout wip/save-<name> -- <file>`.

| Branch | From | Content |
|---|---|---|
| `wip/save-revision-scopes-cli` | the main folder on `revision-scopes` | CLI explanations (`cli.py`, `config/schema.py`, README, `docs/scenarios.md`); its test `tests/test_cli_explanations.py` is still untracked in the main folder |
| `wip/save-review-integration` | `.worktrees/ijpe-review-integration` | status notes, `run.py`, trackers, order manager |
| `wip/save-waiting-foundation` | `.worktrees/waiting-intervention-foundation` (September) | about 20 one-line edits |
| `wip/save-absence` | `casim-ijpe` | the absence rework, also committed on `codex/ijpe-revision` (`a2e1746`) |

## Older branches, kept as they are

| Branch | Note |
|---|---|
| `wip/ijpe-replay-r1` | IJPE R1 replay work from before the freeze; local only |
| `wip/s3-s4-docs`, `wip/s4-henn2012` | S.3/S.4 work in progress from October |
| `codex/playground`, `codex/henn-waiting-tour-insertion` | August/September; on origin, never merged |
| `paper-wsc26` | the WSC paper; 6 commits not in `main` |
| `analysis/agentic-casim-emulation` | August analysis |

## Other folders

- `.worktrees/ware_ops_pipes_time_model` is a worktree of the
  `ware_ops_pipes` repository (branch `codex/revision-scopes-time-model`),
  not of casim.
- `.worktrees/revision-scopes-phase1` holds only logs and a uv cache.
- `Documents/Projekte/casim-ijpe` is empty (Windows kept the folder locked);
  delete it when nothing has it open.
