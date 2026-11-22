# MIPLIB 2017 benchmark set: primal gap

Status: package, run config and checker wrapper tested with synthetic instances
(`tests/test_cpu_solver_tasks.py`); official data not prepared, task image not built, no run launched.

Evaluation plugin: `solver-checker` (`multivac_rsi_evals_solvers.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Only aggregate metrics reach the
Agent; feedback (validation) and final (test) instances stay Host-private.

- Baseline: `baseline/highs_primal.py`: HiGHS under the time limit, incumbent written in .sol format.
- Checker: `checker/score.py`: HiGHS only reads the model; bounds, rows and integrality are checked with tolerance 1e-6 scaled by max(1, |bound|); the objective is recomputed.
- Splits: whole instance families per split, 20 / 40 / 80 instances by default (`--sizes`)
- References: `=opt=` / `=best=` values of the `.solu` file (written by `prepare_source.py`)

## Prepare the source (once, outside any run)

Official files: [miplib.zib.de](https://miplib.zib.de/download.html): `benchmark.zip` (332,664,623 B) and `miplib2017-v37.solu` (65,931 B); instance licences are per instance. Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/miplib2017_primal
unzip benchmark.zip -d benchmark/
python3 prepare_source.py --benchmark benchmark/ --solu miplib2017-v37.solu --out $SRC
# references from the baseline (run inside the task image; only for trusted solvers):
python -m multivac_rsi_evals_solvers.solver_checker references \
  --config examples/run_configs/miplib2017_primal_configured.json --source $SRC \
  --solver examples/task_packages/miplib2017_primal/baseline --work /tmp/mip17-refs --jobs 8 > refs.json
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every listed
file before the run starts.

## Image and launch

Build `docker/cpu_tasks/mip17.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_MIP17_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json miplib2017_primal_configured <run_id>
```

## Open items

- The official MIPLIB solution checker (in `miplib2017-testscript`) is not used; its tolerances may differ.
- Per-instance licences are not reviewed.
