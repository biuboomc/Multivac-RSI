# ROADEF/EURO 2026 Orange: T-Adaptive Segment Routing

Status: package, run config and checker wrapper tested with synthetic instances
(`tests/test_cpu_solver_tasks.py`); official data not prepared, task image not built, no run launched.

Evaluation plugin: `solver-checker` (`multivac_rsi_evals_solvers.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Only aggregate metrics reach the
Agent; feedback (validation) and final (test) instances stay Host-private.

- Baseline: `baseline/igp.py`: no segment-routing path, so every demand follows IGP shortest paths.
- Checker: `checker/score.py` runs the official checker; an invalid report is infeasible; the objective is the largest link utilisation over all time slots.
- Scored metric: `worst_instance_mlu` -- that objective's maximum over the instances of the split (`metric.aggregate: max`), absolute, lower better, infeasible or unanswered instances 2.0. `mean_instance_mlu` is reported beside it and never optimised. The sibling package `roadef2026_segment_routing` scores the same benchmark by the mean relative gap instead; the frozen source, the checker and the baseline are identical, so a number from one is not comparable with a number from the other.
- Splits: dev = setA, validation = setB, test = setX
- References: baseline run (plain IGP routing) with `references` below

## Prepare the source (once, outside any run)

Official files: [Orange-OpenSource/.../challenge-roadef-2026](https://gitlab.com/Orange-OpenSource/network-optimization-tools/challenge-roadef-2026) (MIT, head `533033d6`): repository with `instances/setA` (20), `setB` (12), `setX` (12); checker release `checker-v1.2.4-x86-64_linux` (2,599,952 B, statically linked). Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/roadef2026_segment_routing
python3 prepare_source.py --official challenge-roadef-2026/ --checker-binary checker-v1.2.4-x86-64_linux --out $SRC
# references from the baseline (run inside the task image; only for trusted solvers):
python -m multivac_rsi_evals_solvers.solver_checker references \
  --config examples/run_configs/roadef2026_segment_routing_configured.json --source $SRC \
  --solver examples/task_packages/roadef2026_segment_routing/baseline --work /tmp/tasr26-refs --jobs 8 > refs.json
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every listed
file before the run starts.

## Image and launch

Build `docker/cpu_tasks/tasr26.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_TASR26_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json roadef2026_segment_routing_configured <run_id>
```

## Open items

- The challenge ranks solutions by comparing sorted load vectors lexicographically (qualification log); this package scores only the first entry. The Subject PDF has not been read; check the scalarisation against it.
- setB and setX share topologies with different traffic; held-out generalisation is across traffic, not networks.
