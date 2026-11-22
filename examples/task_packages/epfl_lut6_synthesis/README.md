# EPFL combinational benchmarks: LUT-6 count

Status: package, run config and checker wrapper tested with synthetic instances
(`tests/test_cpu_solver_tasks.py`); official data not prepared, task image not built, no run launched.

Evaluation plugin: `solver-checker` (`multivac_rsi_evals_solvers.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Only aggregate metrics reach the
Agent; feedback (validation) and final (test) instances stay Host-private.

- Baseline: `baseline/run.sh`: ABC `strash; dch -f; if -K 6 -a; mfs2; strash; dch -f; if -K 6 -a`.
- Checker: `checker/score.py`: single-model combinational BLIF, every `.names` at most 6 inputs, ABC `cec` against `circuit.aig`; LUTs are `.names` with at least one input.
- Splits: dev = ctrl, cavlc, dec, int2float, router, adder, bar; validation = i2c, priority, max, sin, square; test = arbiter, mem_ctrl, voter, multiplier, sqrt, log2, div (hyp and MtM left out)
- References: LUT counts of `best_results/size/*.blif` counted by this checker (written by `prepare_source.py`); the published table is printed as a cross-check

## Prepare the source (once, outside any run)

Official files: [lsils/benchmarks](https://github.com/lsils/benchmarks) (MIT, head `82d8cc69`): `arithmetic/*.aig`, `random_control/*.aig` and `best_results/size/*.blif` (about 15 MB without `hyp`; the full clone is about 150 MB). Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/epfl_lut6_synthesis
python3 prepare_source.py --benchmarks benchmarks/ --out $SRC
# references from the baseline (run inside the task image; only for trusted solvers):
python -m multivac_rsi_evals_solvers.solver_checker references \
  --config examples/run_configs/epfl_lut6_synthesis_configured.json --source $SRC \
  --solver examples/task_packages/epfl_lut6_synthesis/baseline --work /tmp/epfl6-refs --jobs 8 > refs.json
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every listed
file before the run starts.

## Image and launch

Build `docker/cpu_tasks/epfl6.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_EPFL6_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json epfl_lut6_synthesis_configured <run_id>
```

## Open items

- The checker counts only nodes with two or more inputs: constants, buffers and inverters are free, as in the published table (the best result files add a buffer or inverter per output). `prepare_source.py` reports any difference from the published table.
