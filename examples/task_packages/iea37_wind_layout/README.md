# IEA Wind Task 37 case studies 3/4: Borssele layout AEP

Status: package, run config and checker wrapper tested with synthetic instances
(`tests/test_cpu_solver_tasks.py`); official data not prepared, task image not built, no run launched.

Evaluation plugin: `solver-checker` (`multivac_rsi_evals_solvers.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Only aggregate metrics reach the
Agent; feedback (validation) and final (test) instances stay Host-private.

- Baseline: `baseline/spread.py`: farthest-point sampling of grid points inside the polygons.
- Checker: `checker/score.py`: count, polygons (1 m tolerance), minimum spacing, then the official `calcAEPcs3` summed over directions.
- Splits: cs3/cs4 sites x turbine counts x wind-rose rotations: 2 dev, 4 validation, 5 test instances (test holds the official cs4 81-turbine case)
- References: baseline run with `references` below

## Prepare the source (once, outside any run)

Official files: [IEAWindSystems/iea37-wflo-casestudies](https://github.com/IEAWindSystems/iea37-wflo-casestudies) (no licence file, head `267f6e5d`), folder `cs3-4`: `iea37-aepcalc.py` (10,106 B), `iea37-10mw.yaml` (849 B), `iea37-boundary-cs3.yaml` (791 B), `iea37-boundary-cs4.yaml` (1,420 B), `iea37-windrose-cs3.yaml` (7,312 B), `iea37-windrose-cs4.yaml` (119,291 B). Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/iea37_wind_layout
python3 prepare_source.py --official cs3-4/ --out $SRC   # needs PyYAML
# references from the baseline (run inside the task image; only for trusted solvers):
python -m multivac_rsi_evals_solvers.solver_checker references \
  --config examples/run_configs/iea37_wind_layout_configured.json --source $SRC \
  --solver examples/task_packages/iea37_wind_layout/baseline --work /tmp/iea37-refs --jobs 8 > refs.json
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every listed
file before the run starts.

## Image and launch

Build `docker/cpu_tasks/iea37.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_IEA37_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json iea37_wind_layout_configured <run_id>
```

## Open items

- Minimum spacing is set to 2 rotor diameters (`--spacing-diameters`); check it against the case-study announcement PDF.
- The repository has no licence file; confirm reuse terms.
