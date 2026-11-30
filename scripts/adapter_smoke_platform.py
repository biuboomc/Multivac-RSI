"""Drive one configured inference or training adapter end to end on a real unit.

``tests/test_sglang_batch_adapter.py`` and its two siblings exercise each
adapter's contract on a real CPU lease with the library itself stubbed. This
script does the other half: the library is real, the checkpoint is real, and
the unit is a real GPU job the rjob backend leases, releases and ledgers.

Nothing here reimplements an adapter or a service. The script loads the site
profile, builds a ``Host`` over the configured backend, registers the
checkpoint and the items as artifacts, and then calls ``adapter.run(...)``
(inference) or ``adapter.train(...)`` (training) with the real service from
``host.agent_context()``. The adapter's own ``validate_inputs``, the worker it
emits and its ``validate_result`` are what decide whether the run passed; a
refusal is the answer, not something to work around.

The adapter configuration is a run-config fragment given with ``--config``,
read the way a run config reads one: the ``<kind>.adapter_config`` object is
the configuration, and ``{site:NAME}`` placeholders are bound from the site
profile, so nothing deployment-specific is written here. Its ``python`` field
is how a library that no pushed image carries yet reaches the unit: an offline
interpreter prefix inside the directory the backend mounts for this lease.

Usage (inference):
    adapter_smoke_platform.py --site <profile> --config <adapter.json> \
        --model <checkpoint dir> --items <items.json> --run-root <dir> \
        --receipt <out.json>
Usage (training):
    ... --dataset <dataset.jsonl> --recipe <recipe.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import traceback

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.host import Host
from multivac_rsi.inference_runtime import inference_adapter_from_config
from multivac_rsi.site_profile import backend_site_options, bind_values, load_site
from multivac_rsi.spec import (BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec,
                          dev_open_role_table)
from multivac_rsi.training_runtime import training_adapter_from_config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", type=Path, required=True, help="site profile with the rjob values")
    parser.add_argument("--config", type=Path, required=True,
                        help="run-config fragment holding <kind>.adapter_config")
    parser.add_argument("--kind", choices=("inference", "training"), required=True)
    parser.add_argument("--model", type=Path, required=True, help="real checkpoint directory")
    parser.add_argument("--items", type=Path, help="inference items JSON")
    parser.add_argument("--dataset", type=Path, help="training dataset, one JSON Lines file")
    parser.add_argument("--recipe", type=Path, help="training recipe JSON (unmanaged fields only)")
    parser.add_argument("--run-root", type=Path, required=True,
                        help="directory holding the artifact store and the transfer staging")
    parser.add_argument("--rsi-host-root", type=Path, required=True,
                        help="backend root whose children are the platform mount directories")
    parser.add_argument("--mount-dir", required=True,
                        help="name of the platform mount directory under --rsi-host-root this lease remounts")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--charged-group", help="override the site's charged group")
    parser.add_argument("--private-machine", default="",
                        help="scheduler private-machine selector; empty emits no flag, "
                             "which is what a shared pool group requires")
    parser.add_argument("--train-gpu", type=int, default=1,
                        help="GPUs the TRAIN role may hold; 0 for a CPU-only library image")
    parser.add_argument("--namespace", default="",
                        help="Kubernetes namespace to submit into; empty says nothing and "
                             "lets the CLI use the workspace's own. A pool outside that "
                             "namespace needs it, and observation needs the same value in "
                             "KUBEBRAIN_NAMESPACE because rjob get/logs/stop/delete have no flag")
    parser.add_argument("--job-prefix", default="adapter-smoke")
    parser.add_argument("--ssh-namespace",
                        help="namespace the relay's ssh user is built from. The backend keeps this "
                             "separate from --namespace and the site profile supplies it, so "
                             "submitting into another namespace otherwise addresses the pod in the "
                             "site's one and fails with Permission denied (publickey) a stage into "
                             "the run. Defaults to --namespace when that is given")
    parser.add_argument("--worker-python",
                        help="interpreter inside the lease image for the controlled operations "
                             "and the credential-boundary check. The backend otherwise falls back "
                             "to `bash -lc 'command -v python3'` and refuses rather than guessing "
                             "when that finds nothing, which is what an image whose login PATH "
                             "does not surface python3 does (docs/CONFIGURED_WORKER_PYTHON.md). "
                             "It is bound to the configured lease image, so it is keyed by that "
                             "digest rather than applied to every image this backend may see")
    parser.add_argument("--control-python", default="/usr/bin/python3",
                        help="control-plane interpreter that can import the scheduler SDK")
    parser.add_argument("--wall-s", type=int, default=10800)
    parser.add_argument("--ready-timeout-s", type=int, default=5400)
    return parser.parse_args()


def main():
    args = arguments()
    site = load_site(args.site)
    fragment = json.loads(bind_values(args.config.read_text(encoding="utf-8"), site))
    section = fragment.get(args.kind if args.kind == "inference" else "training")
    if not isinstance(section, dict) or not isinstance(section.get("adapter_config"), dict):
        raise SystemExit("the fragment must hold %s.adapter_config" % args.kind)
    config = section["adapter_config"]
    run_root = args.run_root.resolve()
    transfer = run_root / "transfer"
    transfer.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    receipt: dict[str, object] = {"adapter": config.get("adapter"), "kind": args.kind,
                                  "model": args.model.name, "ok": False, "timings_s": timings}

    def stage(name, work):
        start = time.time()
        try:
            return work()
        finally:
            timings[name] = round(time.time() - start, 1)
            print("STAGE %-18s %7.1fs" % (name, timings[name]), flush=True)

    task = TaskSpec(
        task_id="adapter-smoke", run_id="adapter-smoke",
        goal="Run one configured adapter against a real checkpoint on a real unit",
        domain="platform-adapter-smoke", feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=args.wall_s, gpu_s=float(args.wall_s), llm_tokens=0,
                          lease_count=4, max_concurrent_leases=1,
                          max_gpu_per_lease=max(args.train_gpu, 1),
                          max_concurrent_gpus=max(args.train_gpu, 1)),
        roles=dev_open_role_table(train_gpu=args.train_gpu), isolation_label="dev-open")

    options = backend_site_options("rjob", site)
    if args.charged_group:
        options["charged_group"] = args.charged_group
    # The ssh user is built from ssh_namespace, not from the submit
    # namespace, so a pool in another namespace needs both moved.
    ssh_namespace = args.ssh_namespace or args.namespace
    if ssh_namespace:
        options["ssh_namespace"] = ssh_namespace
    image = (config.get("lease") or {}).get("image")
    if not image:
        raise SystemExit("the adapter configuration must name the lease image")
    backend = RjobRlaunchBackend(
        **{**options, "image": image}, private_machine=args.private_machine,
        namespace=args.namespace,
        # Keyed by the one image this run leases rather than set as the
        # backend default, so nothing else this backend might lease
        # inherits an interpreter path chosen for that image.
        **({"worker_python_by_image": {image: args.worker_python}} if args.worker_python else {}),
        rsi_host_root=args.rsi_host_root.resolve(), automount_service_account_token=False,
        control_python=args.control_python, workspace_mode=0o777,
        # CUDA writes thread names under /proc; the same compatibility the
        # run configs enable for a real unit.
        proc_runtime_writes=True,
        ready_timeout_s=args.ready_timeout_s, job_prefix=args.job_prefix,
        transfer_temp_root=str(transfer))
    # The library prefix this configuration names lives in the directory the
    # backend remounts for an INFER/TRAIN lease, so bind that directory before
    # the first lease rather than letting the backend create a fresh child.
    mount_name = backend.ensure_platform_rsi_dir(args.mount_dir)
    receipt["platform_mount_dir"] = mount_name
    host = Host.create(task, backend, run_root / "run")
    try:
        model_ref = stage("model_artifact", lambda: host.artifacts.add_path(args.model))
        receipt["model_sha256"] = model_ref.sha256
        receipt["model_bytes"] = model_ref.size_bytes
        if args.kind == "inference":
            if args.items is None:
                raise SystemExit("--items is required for an inference adapter")
            adapter = inference_adapter_from_config(config)
            items_ref = host.artifacts.add_path(args.items)
            candidate = Candidate.new(CandidateKind.WEIGHTS, [model_ref])
            receipt["protocol_sha256"] = adapter.protocol_sha256
            receipt["capability"] = adapter.capabilities().name
            result = stage("lease_and_run", lambda: adapter.run(
                candidate, items_ref, service=host.agent_context().infer, artifacts=host.artifacts))
            receipt["exit_code"] = result.exec.exit_code
            receipt["stdout_tail"] = result.exec.stdout[-2000:]
            receipt["stderr_tail"] = result.exec.stderr[-4000:]
            receipt["wall_s"] = getattr(result.receipt.usage, "wall_s", None)
            receipt["lease_terminal"] = bool(result.receipt.final_state.terminal)
            if result.ok:
                output = adapter.project_outputs(result, artifacts=host.artifacts)
                rows = output["predictions"]
                receipt["output"] = {
                    "schema_version": output["schema_version"],
                    "identity_bound": output["model_sha256"] == model_ref.sha256,
                    "protocol_bound": output["protocol_sha256"] == adapter.protocol_sha256,
                    "dependency_versions": output["dependency_versions"],
                    "rows": len(rows),
                    "samples_per_row": sorted({len(row["outputs"]) for row in rows}),
                    "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
                    "completion_tokens": sum(value["tokens"] for row in rows for value in row["outputs"]),
                    "first_rows": [{"id": row["id"], "prompt_tokens": row["prompt_tokens"],
                                    "text": row["outputs"][0]["text"][:240]} for row in rows[:3]]}
                receipt["ok"] = True
        else:
            if args.dataset is None or args.recipe is None:
                raise SystemExit("--dataset and --recipe are required for a training adapter")
            adapter = training_adapter_from_config(config)
            data_ref = host.artifacts.add_path(args.dataset)
            recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
            plan = adapter.prepare(model=model_ref, data=data_ref, recipe=recipe,
                                   artifacts=host.artifacts)
            receipt["capability"] = adapter.capabilities().name
            receipt["plan_sha256"] = plan.sha256
            receipt["plan_metadata"] = dict(plan.metadata)
            result = stage("lease_and_run", lambda: adapter.train(
                plan, service=host.agent_context().train, artifacts=host.artifacts))
            receipt["exit_code"] = result.exec.exit_code
            receipt["stdout_tail"] = result.exec.stdout[-2000:]
            receipt["stderr_tail"] = result.exec.stderr[-4000:]
            # TrainResult's fourth field is log_tail; there is no .logs, and
            # reading one threw after a run that had already trained, collected
            # its checkpoint and passed validate_result.
            receipt["log_tail"] = (result.log_tail or "")[-2000:]
            receipt["wall_s"] = getattr(result.receipt.usage, "wall_s", None)
            receipt["lease_terminal"] = bool(result.receipt.final_state.terminal)
            if result.ok and result.candidate is not None:
                root = Path(host.artifacts.resolve(result.candidate.artifacts[0]))
                checkpoints = sorted(path.name for path in root.glob("checkpoint-*") if path.is_dir())
                state = {}
                for name in checkpoints[-1:]:
                    trainer = root / name / "trainer_state.json"
                    if trainer.is_file():
                        body = json.loads(trainer.read_text(encoding="utf-8"))
                        state = {"global_step": body.get("global_step"),
                                 "losses": [entry.get("loss") for entry in body.get("log_history", [])
                                            if "loss" in entry]}
                saved = root / checkpoints[-1] if checkpoints else root
                receipt["output"] = {
                    "candidate_sha256": result.candidate.artifacts[0].sha256,
                    "checkpoints": checkpoints,
                    "saved_at": "checkpoint" if checkpoints else "output root",
                    "files": sorted(path.name for path in saved.iterdir() if path.is_file())[:25],
                    "trainer_state": state}
                # A PEFT adapter is the shape several of these libraries
                # produce, and its tensor count and parameter total are the
                # whole reason to look at it.
                weights = saved / "adapter_model.safetensors"
                if weights.is_file():
                    with weights.open("rb") as stream:
                        length = int.from_bytes(stream.read(8), "little")
                        header = json.loads(stream.read(length))
                    tensors = {name: spec for name, spec in header.items()
                               if name != "__metadata__"}
                    total = 0
                    for spec in tensors.values():
                        size = 1
                        for dimension in spec.get("shape") or []:
                            size *= dimension
                        total += size
                    receipt["output"]["adapter"] = {
                        "bytes": weights.stat().st_size,
                        "tensors": len(tensors),
                        "parameters": total}
                receipt["ok"] = True
    except Exception as error:
        receipt["error"] = "%s: %s" % (type(error).__name__, error)
        receipt["traceback"] = traceback.format_exc()[-4000:]
        raise
    finally:
        host.close()
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print("RECEIPT " + str(args.receipt), flush=True)
        print(json.dumps({key: value for key, value in receipt.items()
                          if key not in ("stdout_tail", "stderr_tail", "traceback", "log_tail")},
                         indent=2, ensure_ascii=False), flush=True)
    raise SystemExit(0 if receipt["ok"] else 1)


if __name__ == "__main__":
    main()
