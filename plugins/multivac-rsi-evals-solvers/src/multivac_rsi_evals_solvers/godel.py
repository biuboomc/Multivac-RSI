"""Gödel GPQA+DROP solver-source evaluation as a registered plugin."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil

_PLUGIN_SOURCES = ("multivac_rsi_evals_solvers/godel.py", "multivac_rsi_evals_solvers/godel_lease.py",
                   "multivac_rsi_evals_solvers/godel_solver_worker.py", "multivac_rsi_evals_solvers/godel_drop_grader.py",
                   "multivac_rsi/tool_rpc.py")
_POLICY_FIELDS = {"base_url", "model", "api_key_env", "temperature", "max_tokens", "timeout_s",
                  "max_calls_per_row", "max_total_tokens", "output_limit_parameter"}
# Optional protocol fields; absent fields keep earlier evaluator fingerprints unchanged.
_OPTIONAL_POLICY_FIELDS = {"transport_retries", "blocked_prompts", "transport_backoff_cap_s", "rpc_margin_s",
                           "budget_scope", "max_run_tokens"}


class GodelSolverEvaluation:
    """Fixed solver evaluation: offline solver lease plus Host-side model calls."""

    @classmethod
    def evaluation_shape(cls):
        return ('godel_host_eval', ('llm',), ('source_solver',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'godel_host_eval', 'multivac_rsi', 'score a submitted solver on GPQA and DROP',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:godel-solver',
            notes='runs a submitted solver against GPQA and DROP on the Host side, so the solver never sees the private rows. Run px9-godel-20261015-1052b, split test, evaluator godel@sha256:b67c9d1c: the initial solver scored gpqa_accuracy 0.9289156626506024 and drop_f1 0.9312762499999998, the selected solver 0.9481927710843372 and 0.9583052499999997, over 166 GPQA rows at 5 repeats and 800 DROP rows at 1 (drop_scale upstream_percent_divided_by_100). Two receipts from one run, one seed each, so the pair shows the adapter scoring two solvers and not that the second solver is better',
        )


    def __init__(self, *, evaluator_compute, image, policy_model, datasets, reference_id, source="upstream",
                 execution_timeout_s=86400, cpu=2, mem_gb=8, python="python3",
                 validation_rows=None, test_rows=None, test_repeats=None, choice_seed=0, row_concurrency=1):
        self.compute_config, self.image = evaluator_compute, image
        self.policy_model = dict(policy_model)
        self.policy_model.setdefault("output_limit_parameter", "max_tokens")
        self.datasets, self.source, self.reference_id = dict(datasets), source, reference_id
        self.execution = {"image": image, "timeout_s": execution_timeout_s, "cpu": cpu, "mem_gb": mem_gb, "python": python}
        if row_concurrency != 1:
            self.execution["row_concurrency"] = row_concurrency
        self.rows = {"validation_rows": dict(validation_rows or {"gpqa": 32, "drop": 128}),
                     "test_rows": dict(test_rows or {"gpqa": 166, "drop": 800}),
                     "test_repeats": dict(test_repeats or {"gpqa": 5, "drop": 1})}
        self.choice_seed = choice_seed
        self.resolver = self.eval_host = self.runner = None
        self._provider_key = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def _validate_policy(self):
        policy = self.policy_model
        if not _POLICY_FIELDS <= set(policy) <= _POLICY_FIELDS | _OPTIONAL_POLICY_FIELDS:
            raise ValueError("Gödel policy model requires explicit endpoint/model/credential-name/inference limits")
        retries = policy.get("transport_retries", 0)
        if type(retries) is not int or not 0 <= retries <= 10:
            raise ValueError("Gödel transport_retries must be an integer from 0 to 10")
        if policy.get("blocked_prompts", "fail") not in {"fail", "score_wrong"}:
            raise ValueError("Gödel blocked_prompts must be fail or score_wrong")
        for name in ("transport_backoff_cap_s", "rpc_margin_s"):
            value = policy.get(name, 1)
            if type(value) is not int or not 1 <= value <= 3600:
                raise ValueError("Gödel " + name + " must be an integer from 1 to 3600 seconds")
        for name in ("max_tokens", "timeout_s", "max_calls_per_row", "max_total_tokens"):
            if type(policy[name]) is not int or policy[name] < 1:
                raise ValueError("Gödel policy model limits must be positive integers")
        if policy["output_limit_parameter"] not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("unsupported policy-model output-limit parameter")
        scope = policy.get("budget_scope", "run")
        if scope not in {"run", "evaluation"}:
            raise ValueError("Gödel budget_scope must be run or evaluation")
        if "max_run_tokens" in policy:
            cap = policy["max_run_tokens"]
            if scope != "evaluation" or type(cap) is not int or cap < policy["max_total_tokens"]:
                raise ValueError("Gödel max_run_tokens needs budget_scope evaluation and at least max_total_tokens")
        temperature = policy["temperature"]
        if temperature is not None and (type(temperature) not in {int, float} or not 0 <= temperature <= 2):
            raise ValueError("policy-model temperature must be omitted or a valid numeric value")
        if policy["timeout_s"] > self.execution["timeout_s"]:
            raise ValueError("model timeout exceeds solver execution budget")
        if self.execution["timeout_s"] < 1 or self.execution["cpu"] <= 0 or self.execution["mem_gb"] < 1:
            raise ValueError("Gödel evaluator resource limits must be positive")
        concurrency = self.execution.get("row_concurrency", 1)
        if type(concurrency) is not int or not 1 <= concurrency <= 64:
            raise ValueError("Gödel row_concurrency must be an integer from 1 to 64")

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi.compute.resolver import ComputeBackendResolver
        from multivac_rsi_evals_solvers.godel_evaluation import METRICS, evaluator_fingerprint
        self.image = self.execution["image"] = assert_image_digest_pinned(self.image)
        self._validate_policy()
        if set(self.datasets) != {"gpqa", "drop"}:
            raise ValueError("Gödel requires gpqa and drop datasets")
        root = context.sources[self.source]
        self.data = {name: root / rel for name, rel in self.datasets.items()}
        key = os.environ.get(self.policy_model["api_key_env"], "")
        if not key:
            raise ValueError("Gödel evaluator lacks configured provider credential environment")
        self._provider_key = key
        self.backend = (self.resolver or ComputeBackendResolver()).create(self.compute_config)
        capabilities = self.backend.capabilities()
        if not capabilities.protected_runtime or NetworkMode.NONE not in capabilities.network_modes:
            raise ValueError("Gödel requires protected offline solver execution")
        from multivac_rsi.plugin_trees import package_file
        self.protocol = {
            "assets": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in self.data.items()},
            "model": {k: v for k, v in self.policy_model.items() if k != "api_key_env"},
            "execution": dict(self.execution), **self.rows, "choice_seed": self.choice_seed,
            "drop_scale": "percent_divided_by_100",
            "source_pin": {k: v for k, v in context.source_pins.get(self.source, {}).items() if k != "path"},
            "plugin_sources": {name: hashlib.sha256(package_file(name).read_bytes()).hexdigest()
                               for name in _PLUGIN_SOURCES}}
        self.metrics = list(METRICS)
        return {"adapter": "godel_host_eval", "suite": "GPQA Diamond + DROP", "split": "validation",
                "candidate_kind": "source_solver",
                "metrics": [{"id": m, "direction": "maximize", "public": True} for m in METRICS],
                "baseline": {"required": True, "comparison": "matched_initial_solver", "metric": "gpqa_accuracy",
                             "reference_id": self.reference_id},
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "evaluator_runtime": {"fingerprint": evaluator_fingerprint(self.protocol)}}

    def freeze(self, context):
        assets = context.private_dir / "godel_assets"
        assets.mkdir()
        for name, path in list(self.data.items()):
            shutil.copy2(path, assets / path.name)
            self.data[name] = assets / path.name
        (context.private_dir / "godel_protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n")
        return {"metrics": self.metrics, "primary_metric": "gpqa_accuracy", "baseline_reference": self.reference_id,
                "evaluated_policy_model": self.policy_model["model"],
                "solver_max_calls_per_row": self.policy_model["max_calls_per_row"]}

    def stage(self, context, stage):
        from multivac_rsi_evals_solvers.godel_eval import drop_rows, gpqa_rows
        prompts = {"gpqa": [p for p, _ in gpqa_rows(self.data["gpqa"], split="validation")],
                   "drop": [p for p, _ in drop_rows(self.data["drop"], split="validation")]}
        (stage / "validation_prompts.json").write_text(json.dumps(prompts, indent=2) + "\n", encoding="utf-8")

    def bind(self, context, registry, workspace):
        from multivac_rsi.host import Host
        from multivac_rsi_evals_solvers.godel_evaluation import register_godel_evaluation
        from multivac_rsi_evals_solvers.godel_lease import GodelLeaseRunner, provider_model_call
        package, host = context.package, context.host
        # "run" (default): one cap for every evaluation of the run. "evaluation":
        # max_total_tokens per evaluation, optionally under a max_run_tokens cap.
        if self.policy_model.get("budget_scope", "run") == "evaluation":
            run_cap = self.policy_model.get("max_run_tokens")
        else:
            run_cap = self.policy_model["max_total_tokens"]
        task = replace(package.task_spec, budget=replace(package.task_spec.budget, llm_tokens=run_cap))
        eval_dir = host.run_dir / "evaluator_host"
        eval_control = eval_dir / "control"
        eval_auth = eval_control / "authority.json"
        eval_resume = (
            bool(getattr(host, "resumed", False))
            and not eval_dir.is_symlink()
            and not eval_control.is_symlink()
            and eval_auth.is_file()
            and not eval_auth.is_symlink()
        )
        self.eval_host = Host.create(task, self.backend, eval_dir, resume=eval_resume)
        from multivac_rsi.execution_accounting import record_private_scope
        # Its own budget, so its leases are in its ledger; the root's says where.
        record_private_scope(host, self.eval_host, purpose="evaluator_host")
        self.runner = GodelLeaseRunner(self.eval_host, None, gpqa_data=self.data["gpqa"], drop_data=self.data["drop"],
            protocol=self.protocol, forbidden_agent_root=workspace,
            model_call=lambda prompt: provider_model_call(self.policy_model, self._provider_key, prompt))
        register_godel_evaluation(registry, runner=self.runner, protocol=self.protocol)

    def candidate_digest(self, path):
        from multivac_rsi_evals_solvers.godel_eval import validate_solver_source
        return validate_solver_source(path)

    def close(self, context):
        if self.eval_host is not None:
            self.eval_host.close()
        self._provider_key = None
