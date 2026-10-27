# ROADEF/EURO 2020 RTE maintenance planning

Status: package, run config and checker wrapper tested with synthetic instances
(`tests/test_cpu_solver_tasks.py`); official data not prepared, task image not built, no run launched.

Evaluation plugin: `solver-checker` (`rsiplat.task_evaluations.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Only aggregate metrics reach the
Agent; feedback (validation) and final (test) instances stay Host-private.

- Baseline: `baseline/greedy.py`: cheapest-mean-risk start per intervention under resource maxima and exclusions, then local moves.
- Checker: `checker/score.py` runs the official checker; any `ERROR` line, a crash or a missing objective is infeasible; the objective is the official total.
- Splits: dev = set A, validation = set B, test = set X (15 instances each, as named in the archives)
- References: baseline run (`references` below), or published best-known objectives passed to `finalize`

## Prepare the source (once, outside any run)

Official files: [rte-france/challenge-roadef-2020](https://github.com/rte-france/challenge-roadef-2020) (Apache-2.0, head `052def4d`): `A_set.7z` (15,970,700 B), `B_set.7z` (87,039,633 B), `X_compact_1_1.7z` (70,110,208 B), `X_compact_1_2.7z` (63,969,009 B), `RTE_ChallengeROADEF2020_checker.py` (14,565 B). Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/roadef2020_rte_maintenance
7z x A_set.7z; 7z x B_set.7z; 7z x X_compact_1_1.7z; 7z x X_compact_1_2.7z  # into extracted/
python3 prepare_source.py --instances extracted/ --checker RTE_ChallengeROADEF2020_checker.py --out $SRC
# references from the baseline (run inside the task image; only for trusted solvers):
python -m rsiplat.task_evaluations.solver_checker references \
  --config examples/run_configs/roadef2020_rte_maintenance_configured.json --source $SRC \
  --solver examples/task_packages/roadef2020_rte_maintenance/baseline --work /tmp/rte20-refs --jobs 8 > refs.json
python -m rsiplat.task_evaluations.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every listed
file before the run starts.

## Image and launch

Build `docker/cpu_tasks/rte20.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_RTE20_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json roadef2020_rte_maintenance_configured <run_id>
```

## Open items

- Instance file names inside the archives (`A_01.json` ...) are assumed by `prepare_source.py`.
