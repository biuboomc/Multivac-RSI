"""Gödel startup and fixed final protocol; no Host-authored research turns."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from rsiplat.compute.backend import NetworkMode
from rsiplat.config_snapshot import thaw_json
from rsiplat.godel_eval import drop_rows, gpqa_rows, validate_solver_source
from rsiplat.run_intent import from_mapping
from rsiplat.score_backends.godel_evaluation import METRICS, evaluator_fingerprint, register_godel_evaluation
from rsiplat.score_backends.godel_lease import GodelLeaseRunner, provider_model_call

UPSTREAM_COMMIT = "bbb508796be31c7140cdfc7106efd830a1324242"
GPQA_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
DROP_SHA256 = "7a58d35552dc476699d87ee8af0254f63e9f00f5a7f6b8b033e11c933157e186"


class GodelTaskSetup:
    evaluation_binding = "worker_ready"

    def __init__(self, *, upstream, evaluator_compute, image, policy_model,
                 execution_timeout_s=86400, cpu=2, mem_gb=8, python="python3"):
        self.upstream = Path(upstream).resolve()
        self.compute_config = evaluator_compute
        self.image, self.policy_model = image, dict(policy_model)
        self.policy_model.setdefault("output_limit_parameter", "max_tokens")
        self.execution_timeout_s, self.cpu, self.mem_gb, self.python = execution_timeout_s, cpu, mem_gb, python
        self.eval_host, self.broker, self.runner = None, None, None
        self.compute_resolver = None

    def configure_compute(self, resolver):
        self.compute_resolver = resolver

    def prepare_package(self, package):
        from rsiplat.agent_cpu import assert_image_digest_pinned
        from rsiplat.compute.resolver import ComputeBackendResolver
        self.image = assert_image_digest_pinned(self.image)
        commit = subprocess.run(["git", "-C", str(self.upstream), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
        if commit != UPSTREAM_COMMIT:
            raise ValueError("Gödel upstream checkout differs from pinned source")
        self.gpqa_data, self.drop_data = self.upstream / "datasets/gpqa_diamond.csv", self.upstream / "datasets/drop_v0_dev.jsonl.gz"
        for path, expected in ((self.gpqa_data, GPQA_SHA256), (self.drop_data, DROP_SHA256)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Gödel upstream asset differs from pinned source")
        required = {"base_url", "model", "api_key_env", "temperature", "max_tokens", "timeout_s", "max_calls_per_row", "max_total_tokens", "output_limit_parameter"}
        if set(self.policy_model) != required:
            raise ValueError("Gödel policy model requires explicit endpoint/model/credential-name/inference limits")
        for name in ("max_tokens", "timeout_s", "max_calls_per_row", "max_total_tokens"):
            if type(self.policy_model[name]) is not int or self.policy_model[name] < 1:
                raise ValueError("Gödel policy model limits must be positive integers")
        if self.policy_model["output_limit_parameter"] not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported policy-model output-limit parameter")
        temperature = self.policy_model["temperature"]
        if temperature is not None and (type(temperature) not in {int, float} or not 0 <= temperature <= 2):
            raise ValueError("policy-model temperature must be omitted or a valid numeric value")
        if self.policy_model["timeout_s"] > self.execution_timeout_s:
            raise ValueError("model timeout exceeds solver execution budget")
        key = os.environ.get(self.policy_model["api_key_env"], "")
        if not key:
            raise ValueError("Gödel evaluator lacks configured provider credential environment")
        self._provider_key = key
        self.eval_backend = (self.compute_resolver or ComputeBackendResolver()).create(self.compute_config)
        capabilities = self.eval_backend.capabilities()
        if not capabilities.protected_runtime or NetworkMode.NONE not in capabilities.network_modes:
            raise ValueError("Gödel requires protected offline solver execution")
        if self.execution_timeout_s < 1 or self.cpu <= 0 or self.mem_gb < 1:
            raise ValueError("Gödel evaluator resource limits must be positive")
        sources = ("godel.py", "../score_backends/godel_lease.py", "../score_backends/godel_solver_worker.py",
                   "../score_backends/godel_drop_grader.py", "../tool_rpc.py")
        self.protocol = {"upstream_commit": commit, "assets": {"gpqa": GPQA_SHA256, "drop": DROP_SHA256},
            "model": {k: v for k, v in self.policy_model.items() if k != "api_key_env"},
            "execution": {"image": self.image, "timeout_s": self.execution_timeout_s,
                          "cpu": self.cpu, "mem_gb": self.mem_gb, "python": self.python},
            "validation_rows": {"gpqa": 32, "drop": 128}, "test_rows": {"gpqa": 166, "drop": 800},
            "test_repeats": {"gpqa": 5, "drop": 1}, "choice_seed": 0, "drop_scale": "percent_divided_by_100",
            "plugin_sources": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest() for name in sources}}
        self.fingerprint = evaluator_fingerprint(self.protocol)
        raw = package.host.run_intent.to_dict()
        raw["evaluation"].update({"adapter": "godel_host_eval", "suite": "GPQA Diamond + DROP", "split": "validation",
            "candidate_kind": "source_solver", "metrics": [{"id": m, "direction": "maximize", "public": True} for m in METRICS],
            "baseline": {"required": True, "comparison": "matched_initial_solver", "metric": "gpqa_accuracy", "reference_id": "initial-solver"},
            "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
            "required_capabilities": ["asynchronous"], "evaluator_runtime": {"fingerprint": self.fingerprint}})
        raw["candidate_kind"] = "source_solver"
        intent = from_mapping(raw)
        return replace(package, host=replace(package.host, run_intent=intent), agent=replace(package.agent, run_intent=intent.agent_projection()))

    def prepare_agent(self, host, package):
        stage = host.run_dir / "agent_stage"
        (stage / ".rsi").mkdir(parents=True)
        shutil.copy2(package.root / "solver.py", stage / "solver.py")
        self.initial = host.run_dir / "control/initial/solver.py"
        self.initial.parent.mkdir(parents=True)
        self.initial.write_bytes((package.root / "solver.py").read_bytes())
        validate_solver_source(self.initial)
        # Freeze datasets outside every worker mount; stage only validation prompts.
        assets = host.run_dir / "control/godel_assets"
        assets.mkdir()
        for path in (self.gpqa_data, self.drop_data):
            shutil.copy2(path, assets / path.name)
        self.gpqa_data, self.drop_data = assets / self.gpqa_data.name, assets / self.drop_data.name
        prompts = {"gpqa": [p for p, _ in gpqa_rows(self.gpqa_data, split="validation")],
                   "drop": [p for p, _ in drop_rows(self.drop_data, split="validation")]}
        (stage / "validation_prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")
        (host.run_dir / "control/godel_protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n", encoding="utf-8")
        inventory = {"candidate_kind": "source_solver", "source": "/workspace/mount_space/solver.py",
            "validation_prompts": "validation_prompts.json", "metrics": list(METRICS),
            "primary_metric": "gpqa_accuracy", "baseline_reference": "initial-solver",
            "iteration_stop": thaw_json(package.host.run_intent.stop),
            "evaluated_policy_model": self.policy_model["model"],
            "solver_max_calls_per_row": self.policy_model["max_calls_per_row"],
            "submission": "rsiplat eval submit-attempt --kind source_solver --path solver.py --async"}
        for name, value in (("inventory.json", inventory), ("run_intent.json", package.host.run_intent.agent_projection())):
            (stage / ".rsi" / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        brief = package.agent.opening_brief + "\n\n" + (
            "Read .rsi/inventory.json and `rsiplat eval task-view`. This adapted task improves solver.py; "
            "driver and fixed evaluator are separate. Public validation prompts are in validation_prompts.json. "
            "First request `rsiplat eval submit-reference initial-solver`, wait on its ID with "
            "`rsiplat eval wait <ID> --timeout 30`, and read both returned baseline metrics. "
            "Edit the shared solver source and use the inventory submission command. Each evaluation "
            "runs the complete validation32+128; wait on the returned ID and read `rsiplat eval last-result`. "
            "Use feedback to choose your next changes; later submissions need your own --rationale and "
            "--changed-surface solver. Do not average GPQA and DROP; GPQA is the configured primary metric. "
            "Follow the configured stop policy and select a completed attempt with "
            "`rsiplat eval request-final --attempt-id <ID>`. The platform then applies the frozen final "
            "test protocol to initial and selected solvers. Solver model calls are bounded by inventory; "
            "no model credentials, evaluator or private test data enter your or solver's worker. "
            "Do not retry provider refusals or change models to bypass them. After each harness turn write "
            ".rsi/agent_next.json as {\"prompt\":\"your next action\"} or {\"stop\":true}.\n")
        (stage / ".rsi/opening_brief.md").write_text(brief, encoding="utf-8")
        return stage

    def bind_worker(self, host, package, compute, lease):
        from rsiplat.host import Host
        from rsiplat.eval_broker import EvalBroker
        from rsiplat.evaluation_runtime import default_evaluation_registry
        backend = host.backend
        name, root = getattr(backend, "_platform_rsi_name", None), getattr(backend, "_rsi_host_root", None)
        if not name or root is None:
            raise ValueError("Gödel Agent setup requires the configured shared-workspace backend")
        mount = Path(root) / name
        # A separate backend instance creates a distinct mount, never remounts the Agent workspace.
        ensure = getattr(self.eval_backend, "ensure_platform_rsi_dir", None)
        if not callable(ensure):
            raise ValueError("Gödel solver backend requires a separate shared queue workspace")
        eval_name = ensure()
        eval_root = Path(self.eval_backend._rsi_host_root) / eval_name
        if eval_root.resolve() == mount.resolve():
            raise ValueError("Gödel Agent and solver mounts must be distinct")
        eval_task = replace(package.task_spec, budget=replace(package.task_spec.budget,
            llm_tokens=self.policy_model["max_total_tokens"]))
        self.eval_host = Host.create(eval_task, self.eval_backend, host.run_dir / "evaluator_host")
        self.runner = GodelLeaseRunner(self.eval_host, eval_root, gpqa_data=self.gpqa_data, drop_data=self.drop_data,
            protocol=self.protocol, model_call=lambda prompt: provider_model_call(self.policy_model, self._provider_key, prompt))
        mount.mkdir(parents=True, exist_ok=True)
        destination = mount / "solver.py"
        destination.write_bytes(self.initial.read_bytes())
        destination.chmod(0o666)
        registry = default_evaluation_registry()
        register_godel_evaluation(registry, runner=self.runner, protocol=self.protocol)
        self.broker = EvalBroker.open_from_package(package, workroot=mount, run_dir=host.run_dir / "heval",
            adapter_registry=registry, journal=host.trajectory_journal())
        self.broker.bind_reference("initial-solver", self.initial)
        host.bind_eval_session(broker=self.broker)
        (host.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(mount), "solver_root": str(eval_root)}) + "\n")

    def finalize(self, host, package, report):
        from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
        if not report.get("ok") or self.broker is None or self.broker._selected_attempt_id is None:
            return {"ok": False, "reason": "Agent did not finish and select a completed solver"}
        selected = self.broker.selected_payload_path()
        journal = host.trajectory_journal()
        journal.append("task_fixed_final_protocol", candidate_sha256=validate_solver_source(selected),
            attempt_id=self.broker._selected_attempt_id, initiator="configured_protocol", research_owner="agent")
        registry = default_evaluation_registry()
        register_godel_evaluation(registry, runner=self.runner, protocol=self.protocol)
        target = {**thaw_json(package.host.run_intent.evaluation), "split": "test", "feedback": "none"}
        backend = evaluation_backend_from_config(target, registry=registry)
        results = {}
        try:
            for label, source in (("initial", self.initial), ("selected", selected)):
                configured = {**target, "execution_context": {"purpose": label, "requester": "host",
                    "candidate_sha256": validate_solver_source(source)}}
                handle = backend.evaluate(source, configured, run_dir=host.run_dir / "final_evaluation" / label)
                state = backend.wait(handle)
                if state.state != "completed":
                    return {"ok": False, "reason": "fixed final solver evaluation failed", "phase": label}
                results[label] = dict(backend.receipt(handle).metrics)
            return {"ok": True, "selected_attempt_id": self.broker._selected_attempt_id,
                    "metrics": results, "test_repeats": self.protocol["test_repeats"],
                    "scope": "adapted solver-source improvement; not full unrestricted Godel recursion"}
        finally:
            backend.close()

    def close(self, host):
        if self.eval_host is not None:
            self.eval_host.close()
        self._provider_key = None
