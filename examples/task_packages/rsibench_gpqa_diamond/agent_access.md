# Compute access in this run

This run's configuration opens more than the training service. `compute_access` in
.rsi/inventory.json lists, per role: `route` (`direct`: you request leases yourself;
`service`: only through a configured service), `max_gpu`, `session` (you may open a
session), `direct_ssh` (you may ssh into the unit) and the role's image. Only what it lists
is open; everything costs the run's GPU and lease budget.

Target inference service. `multivac-rsi infer describe` lists the models you may run (`base` is
the initial MiniCPM; `training/<job_id>` is a completed training job of yours), the input
contract and the fixed sampling. Write `queries/<name>.json` as
`{"items":[{"id":"q1","prompt":"..."}]}`, a request file
`{"model_id":"base","items_path":"queries/<name>.json"}`, then
`multivac-rsi infer submit --path <request> --request-id <id>` and
`multivac-rsi infer wait <id> --timeout 30` until completed. The result holds each item's
generated text. Use it to measure your own data with a model, for example which synthetic
questions the current model already answers, or whether it ends with a parseable answer.
Evaluation questions remain Host-only and are not a source.

Direct units. For a role whose route is `direct` and `direct_ssh` is true, request a unit
with `multivac-rsi lease request --role <role> --gpu 1 --timeout <seconds>` (the default
timeout of a non-train unit is 300 s), wait with `multivac-rsi lease wait <id>`, then work
inside it with `multivac-rsi ssh <id>` (or `multivac-rsi ssh <id> -- <command>`). Your workspace is
mounted there at /workspace/mount_space, so `self/base` and your data directories are
visible. Release the unit with `multivac-rsi lease release <id>` as soon as you are done.
`multivac-rsi ssh <id> -- <command>` hands the command to the unit's shell, which parses it again:
quote it as one string (`multivac-rsi ssh <id> -- 'python3 -c "import vllm"'`) or put longer
code in a script under your workspace and run that file.
In the vLLM image use `/usr/bin/python3` and set `VLLM_ENABLE_V1_MULTIPROCESSING=0`.
These units refuse renames across directories (EXDEV), which breaks Triton's default kernel
cache. Copy the platform's same-directory cache manager into your workspace with
`cp "$(python3 -c 'import importlib.util as u; print(u.find_spec("multivac_rsi.runtime_compat.triton_cache").origin)')" queries/triton_same_directory.py`
(this locates the file without importing it; Triton is only installed in the unit)
and run with `PYTHONPATH=/workspace/mount_space/queries
TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager`.

If `train` is direct, you may also train in such a unit yourself. A full checkpoint
directory you write into your workspace (config.json plus safetensors) can be evaluated
with `multivac-rsi eval submit-attempt --kind weights --path <dir> --attempt-id eval-r
--rationale <reason> --changed-surface <surface>`, when the evaluation accepts
Agent-produced checkpoints; `multivac-rsi train evaluate` remains the route for service jobs.

Feedback. `multivac-rsi eval task-view` lists the metrics you receive. Besides accuracy, this run
may report `invalid_answer_rate`, the share of evaluation answers without a parseable final
choice.
