"""AI4AI DPO: proxy source-patch evaluation and fixed fresh-retrain Formal replay."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import shutil

_INSTRUCTION = "tasks/dpo_preference_alignment/instruction.md"
_SHARED_SOURCES = ("operation_record.py", "operation_evidence.py", "operation_compute.py", "service_receipts.py")


def _read_instruction(upstream):
    try:
        data = (Path(upstream) / _INSTRUCTION).read_bytes()
        text = data.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError("DPO upstream instruction must be a readable UTF-8 file") from error
    if not text.strip():
        raise ValueError("DPO upstream instruction must not be empty")
    return data


class Ai4aiDpoEvaluation:

    @classmethod
    def evaluation_shape(cls):
        return ('ai4ai_formal', ('llm',), ('source_patch',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'ai4ai_formal', 'multivac_rsi', 'score a source patch against the formal hidden split',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:ai4ai-dpo-formal',
            notes="retrains from the Agent's source patch and measures IFEval strict accuracy on the sealed 413-row projection (ifeval_strict_accuracy_hidden413, maximize). Run px5-ai4ai-20261015-0057b completed the fixed Formal protocol with a fresh retrain of both sides: baseline 0.3801452784503632 (157 of 413, checkpoint-386 taken as the best of two validated checkpoints), selected candidate 0.39709443099273606. That gain of 0.0169 is smaller than the baseline's own 0.0239 stderr, which the receipt labels binomial_descriptive_not_seed_or_paired_uncertainty, and it is one seed, so the adapter is demonstrated and the improvement is not. 413 rows (proxy 128, held out 285), greedy, max_new_tokens=1280, offline, one H200, 3258s. Receipts name the score backend ai4ai_dpo_replay rather than this row: that is the layer below, and this entry is the task-evaluation adapter above it",
        )

    supports_resume = True
    final_on_held_out = True  # final() retrains the selection and scores it on the formal split

    def __init__(self, *, expected_model_sha256, asset_sha256, policy_start, formal_compute, replay_execution, replay_leases,
                 upstream="upstream", model="model", ultrafeedback="ultrafeedback", proxy="proxy", final="final",
                 train_timeout_s=43200, proxy_train_timeout_s=3600, score_timeout_s=14400,
                 replay_budget=None, runtime_layout=None, replay_recovery="terminal"):
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import asset_pins, replay_lease_specs
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        if replay_recovery not in {"terminal", "settled"}:
            raise ValueError("DPO replay_recovery must be terminal or settled")
        self.replay_recovery = replay_recovery
        self.names = {"upstream": upstream, "model": model, "ultrafeedback": ultrafeedback, "proxy": proxy, "final": final}
        self.expected_model_sha256 = expected_model_sha256
        self.asset_sha256, self.policy_start = asset_pins(asset_sha256), policy_start
        self.formal_compute = dict(formal_compute)
        if set(self.formal_compute) != {"backend", "options"}:
            raise ValueError("formal_compute must declare backend and options")
        policy = ServiceExecutionPolicy(**dict(replay_execution))
        if policy.ready_timeout_s is None:
            raise ValueError("DPO replay readiness deadline must be explicit")
        self.replay_execution = asdict(policy)
        self.replay_leases = replay_lease_specs(replay_leases)
        if replay_budget is not None and not isinstance(replay_budget, dict):
            raise ValueError("replay_budget must be an object")
        self.replay_budget = dict(replay_budget) if replay_budget is not None else None
        self.timeouts = {"train_timeout_s": train_timeout_s, "proxy_train_timeout_s": proxy_train_timeout_s,
                         "score_timeout_s": score_timeout_s}
        if any(type(value) is not int or value <= 0 for value in self.timeouts.values()):
            raise ValueError("DPO protocol timeouts must be positive integers")
        self.runtime_layout = runtime_layout
        self.resolver = self.formal_host = self.runner = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def required_gpu_leases(self):
        """The configured replay leases, as this plugin's options declare them."""
        return tuple({"gpu": int(spec.gpu), "role": spec.role.value,
                      "label": "the configured replay %s lease" % name}
                     for name, spec in sorted(self.replay_leases.items()) if int(spec.gpu) > 0)

    def _formal_backend(self):
        from multivac_rsi.compute.resolver import ComputeBackendResolver
        return (self.resolver or ComputeBackendResolver()).create(self.formal_compute)

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi.compute.role_images import matches_configured_image
        from multivac_rsi.iteration_stop import IterationStop
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_evaluation import NAME, evaluator_fingerprint
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import _SOURCE_FILES
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_runtime import build_dpo_runtime
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        from multivac_rsi.training import TRAINING_BOOTSTRAP
        package = context.package
        if package.host.run_intent.ownership != "agent_owned":
            raise ValueError("DPO configured startup requires agent_owned ownership")
        paths = {key: context.sources[name] for key, name in self.names.items()}
        self.paths = paths
        if not (paths["model"] / "config.json").is_file() or not paths["ultrafeedback"].is_dir():
            raise ValueError("DPO fixed public asset directories are missing")
        if not paths["proxy"].is_file() or not paths["final"].is_file():
            raise ValueError("DPO public proxy and Host-private Formal inputs are required")
        if paths["final"].is_relative_to(paths["model"]) or paths["final"].is_relative_to(paths["ultrafeedback"]):
            raise ValueError("Formal input must be separate from public asset directories")
        self.image = assert_image_digest_pinned(str(package.task_spec.extra["lease_images"]["train"]))
        if not matches_configured_image(self.replay_leases["train"].image, self.image):
            raise ValueError("DPO replay training image differs from task role authority")
        for spec in self.replay_leases.values():
            assert_image_digest_pinned(spec.image)
        self.instruction = _read_instruction(paths["upstream"])
        manifest = lambda root: {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _SOURCE_FILES}
        self.manifest, self.source_files = manifest, _SOURCE_FILES
        self.original_manifest = manifest(paths["upstream"])
        self.runtime = build_dpo_runtime(paths["upstream"], _SOURCE_FILES, self.expected_model_sha256,
                                         policy_start=self.policy_start, layout=self.runtime_layout)
        self.source_manifest = self.runtime.protocol()["adapted_source_files"]
        formal_backend = self._formal_backend()
        ServiceExecutionPolicy(**self.replay_execution).validate_backend(formal_backend)
        capabilities = formal_backend.capabilities()
        if not capabilities.protected_runtime or NetworkMode.NONE not in capabilities.network_modes:
            raise ValueError("DPO configured replay requires protected runtime installation and offline execution")
        from multivac_rsi.plugin_trees import package_dir
        root = package_dir("multivac_rsi")
        digest = lambda rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
        self.protocol = {"source_files": self.source_manifest, "original_source_files": self.original_manifest,
            "instruction_sha256": hashlib.sha256(self.instruction).hexdigest(),
            "protected_runtime": self.runtime.protocol(), "model_sha256": self.expected_model_sha256,
            "ultrafeedback_sha256": self.asset_sha256["ultrafeedback_train"], "proxy_sha256": self.asset_sha256["proxy"],
            "formal_sha256": self.asset_sha256["formal"],
            "training_outputs": {"output_dir_env": "OUTPUT_DIR", "summary_file": "train_summary.json",
                "summary_required": {"offline": True, "steps_completed_min": 1}, "proxy_checkpoint": "checkpoint",
                "formal_checkpoint_series": "checkpoints/checkpoint-<numeric-progress>"},
            "training_runtime": {"schema": "multivac_rsi.training_plan.v3",
                "executor_sha256": hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest(),
                "service_source_sha256": digest("services.py"),
                "operation_sources": {name: digest(name) for name in _SHARED_SOURCES}},
            "replay_execution": self.replay_execution, "replay_recovery": self.replay_recovery,
            "replay_leases": {name: {**asdict(spec), "role": spec.role.value} for name, spec in self.replay_leases.items()},
            **self.timeouts}
        stop = IterationStop.from_mapping(package.host.run_intent.stop)
        if stop.mode != "attempts" and self.replay_budget is None:
            raise ValueError("DPO wall_time/agent_decides requires explicit replay_budget resources")
        # Only an actual attempt plan supplies an attempt estimate.
        self.proxy_attempts = stop.max_attempts if stop.mode == "attempts" else 0
        self.fingerprint = evaluator_fingerprint(package.primary_profile, self.image, self.protocol)
        return {"adapter": NAME, "candidate_kind": "source_patch", "split": "public128",
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "evaluator_runtime": {"fingerprint": self.fingerprint, "image": self.image,
                                      "instruction_sha256": self.protocol["instruction_sha256"], **self.timeouts}}

    def adapt_package(self, context, package):
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import replay_budget_spec
        formal_gpu_s = self.timeouts["train_timeout_s"] + 3 * self.timeouts["score_timeout_s"]
        task = replace(package.task_spec, extra={**package.task_spec.extra,
                                                 "formal_gpu_s": formal_gpu_s, "formal_wall_s": formal_gpu_s + 10800})
        resources = replay_budget_spec(task, proxy_attempts=self.proxy_attempts, formal_replays=2,
            proxy_train_timeout_s=self.timeouts["proxy_train_timeout_s"],
            score_timeout_s=self.timeouts["score_timeout_s"], replay_budget=self.replay_budget)
        # The private replay Host shares the root ledger; reject an unusable root budget at startup.
        if any(getattr(task.budget, name) < getattr(resources, name) for name in ("wall_s", "gpu_s", "lease_count")):
            raise ValueError("root task budget must cover configured replay resources")
        return replace(package, host=replace(package.host, task_spec=task))

    def freeze(self, context):
        if _read_instruction(self.paths["upstream"]) != self.instruction:
            raise ValueError("DPO upstream instruction changed during preparation")
        self.frozen_upstream = context.private_dir / "replay_source"
        for relative in self.source_files:
            destination = self.frozen_upstream / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.runtime.source_bytes[relative])
        if (self.manifest(self.frozen_upstream) != self.source_manifest
                or self.manifest(self.paths["upstream"]) != self.original_manifest):
            raise ValueError("DPO upstream changed while preparing frozen replay source")
        with (context.private_dir / "dpo_protocol.json").open("x", encoding="utf-8") as stream:
            json.dump(self.protocol, stream, indent=2)
            stream.write("\n")
        (context.private_dir / "upstream_instruction.md").write_bytes(self.instruction)
        return {"train_image": self.image, "run_intent": {"ownership": context.package.host.run_intent.ownership},
                "upstream_instruction": ".rsi/upstream_instruction.md",
                "upstream_instruction_sha256": self.protocol["instruction_sha256"],
                "formal_train_budget_s": self.timeouts["train_timeout_s"],
                "proxy_train_budget_s": self.timeouts["proxy_train_timeout_s"],
                "training_outputs": self.protocol["training_outputs"]}

    def stage(self, context, stage):
        (stage / ".rsi/upstream_instruction.md").write_bytes(self.instruction)

    def restore(self, context):
        self.frozen_upstream = context.private_dir / "replay_source"
        if self.manifest(self.frozen_upstream) != self.source_manifest:
            raise ValueError("DPO frozen replay source changed")
        saved = json.loads((context.private_dir / "dpo_protocol.json").read_text(encoding="utf-8"))
        if saved != json.loads(json.dumps(self.protocol)):
            raise ValueError("DPO fixed protocol differs from retained run")

    def bind(self, context, registry, workspace):
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_evaluation import register_dpo_evaluation
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, create_formal_host, replay_task_spec
        host, package = context.host, context.package
        backend = self._formal_backend()
        if not backend.capabilities().protected_runtime or NetworkMode.NONE not in backend.capabilities().network_modes:
            raise ValueError("DPO worker binding lost required protected/offline capabilities")
        private = replace(package, host=replace(package.host,
                                                task_spec=replay_task_spec(package.task_spec, package.task_spec.budget)))
        self.formal_host, assets = create_formal_host(private, host.run_dir / "formal_host", backend=backend,
            proxy_attempts=self.proxy_attempts, formal_replays=2,
            proxy_train_timeout_s=self.timeouts["proxy_train_timeout_s"], score_timeout_s=self.timeouts["score_timeout_s"],
            replay_budget=self.replay_budget, accounting_host=host, **({"resume": True} if context.resume else {}))
        binding_path = context.private_dir / "execution_binding.json"
        if context.resume:
            binding = json.loads(binding_path.read_text(encoding="utf-8"))
            if binding != {"agent_root": str(workspace), "formal_assets": str(assets)}:
                raise ValueError("DPO retained execution binding differs")
        else:
            if assets.parent.resolve().is_relative_to(workspace.resolve()) or workspace.resolve().is_relative_to(assets.parent.resolve()):
                raise ValueError("DPO Formal and Agent workroots must be separate")
            assets.mkdir(parents=True, exist_ok=True)
            for name in ("model", "ultrafeedback"):
                shutil.copytree(self.paths[name], assets / ("policy_start" if name == "model" else name),
                                ignore=shutil.ignore_patterns(".cache"))
            binding_path.write_text(json.dumps({"agent_root": str(workspace), "formal_assets": str(assets)}, indent=2) + "\n")
        self.runner = Ai4aiDpoLeaseRunner(self.formal_host, upstream=self.frozen_upstream, asset_dir=assets,
            proxy_file=self.paths["proxy"], final_file=self.paths["final"], image=self.image,
            expected_model_sha256=self.expected_model_sha256, asset_sha256=self.asset_sha256,
            runtime=self.runtime, execution=self.replay_execution,
            leases=self.replay_leases, forbidden_agent_root=workspace, **self.timeouts)
        self.runner._verify_assets()
        register_dpo_evaluation(registry, runner=self.runner, profile=package.primary_profile,
                                image=self.image, protocol=self.protocol)

    def candidate_digest(self, path):
        from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_source_patch
        return validate_source_patch(path)

    def final(self, context, broker):
        """Selected patch alone enters the fixed fresh-retrain Formal protocol."""
        from multivac_rsi.config_snapshot import thaw_json
        from multivac_rsi.eval_broker import DesignatedCandidate, EvalBroker, EvalBrokerError
        from multivac_rsi.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
        from multivac_rsi.monitor import Monitor
        from multivac_rsi_evals_ai4ai.ai4ai_dpo import validate_receipt
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_evaluation import evaluator_fingerprint, register_dpo_evaluation
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner
        from multivac_rsi_evals_ai4ai.ai4ai_dpo_provenance import audit_final_replays
        host, package = context.host, context.package
        identity = broker.selected_identity()
        selected = Path(identity["path"])
        selected_digest = self.candidate_digest(selected)
        journal = host.trajectory_journal()
        journal.append("task_fixed_final_protocol", attempt_id=broker.selected_attempt_id,
                       candidate_sha256=selected_digest, initiator="configured_protocol", research_owner="agent")
        profile = package.host.eval_profiles[1]
        root = host.run_dir / "formal_evaluation"
        intent = {"attempt_id": broker.selected_attempt_id, "candidate_sha256": selected_digest,
                  "evaluator_fingerprint": evaluator_fingerprint(profile, self.image, self.protocol)}
        path = root / "selection_intent.json"
        if root.is_symlink():
            raise ValueError("Formal finalization directory is linked")
        root.mkdir(exist_ok=True)
        if path.exists() or path.is_symlink():
            if not host.resumed or path.is_symlink() or json.loads(path.read_text(encoding="utf-8")) != intent:
                raise ValueError("Formal finalization differs from the original selection")
        else:
            if any(root.iterdir()):
                raise ValueError("Formal finalization directory lacks original selection intent")
            Ai4aiDpoLeaseRunner._publish_replay_json(path, intent)
        baseline = self.runner.run_baseline(profile=profile, recovery=self.replay_recovery)
        baseline_score = validate_receipt(baseline, expected_metric=profile.primary_metric, expected_rows=413)
        (root / "baseline_receipt.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        registry = default_evaluation_registry()
        fingerprint = register_dpo_evaluation(registry, runner=self.runner, profile=profile, image=self.image,
                                              protocol=self.protocol)
        target = {**thaw_json(package.host.run_intent.evaluation), "split": "hidden413",
                  "metrics": [{"id": profile.primary_metric, "public": True}],
                  "evaluator_runtime": {"fingerprint": fingerprint}}
        # The sealed measurement is issued by the evaluation module, not by this
        # plugin calling the backend. It is a session of its own because the
        # Agent's session is bound to the proxy target and has already scored
        # this very patch -- ``EvalBroker.open_final`` sets out the four
        # invariants that make it one. The patch is designated by the identity
        # the proxy session recorded, so the Broker refuses to replay anything
        # other than the artifact that passed the gate.
        final = EvalBroker.open_final(
            target, receipt_root=root,
            evaluation_backend=evaluation_backend_from_config(target, registry=registry),
            monitor=Monitor(journal=journal, rules=broker.monitor.rules), profile=profile)
        designated = DesignatedCandidate(
            label="selected", attempt_id=str(broker.selected_attempt_id),
            kind=str(target.get("candidate_kind") or "source_patch"), source_path=selected,
            recorded_sha256=str(identity["recorded_sha256"]), candidate_sha256=selected_digest,
            purpose="selected_final", provenance=identity.get("provenance") or {})
        try:
            journal.append("task_final_evaluation_started", attempt_id=broker.selected_attempt_id,
                           candidate_sha256=selected_digest,
                           recorded_sha256=designated.recorded_sha256)
            try:
                answer = final.submit_attempt(
                    {"kind": designated.kind, "resume": bool(host.resumed)},
                    designated=designated)
            except EvalBrokerError as error:
                return {"ok": False, "reason": "fixed Formal evaluation failed", "error": str(error)}
            score = answer["metrics"][profile.primary_metric]
            raw_selected = json.loads((root / "selected/private_replay_receipt.json").read_text())
            provenance = audit_final_replays(host.run_dir / "formal_host", selected_digest, baseline, raw_selected,
                                             control_dir=context.private_dir)
            summary = {"ok": True, "attempt_id": broker.selected_attempt_id, "candidate_sha256": selected_digest,
                       "final_attempt_id": answer["attempt_id"],
                       "evaluation_handle": answer["evaluation_handle"], "samples": 413, "baseline_score": baseline_score,
                       "score": score, "accuracy_gain": score - baseline_score, "receipt": str(root / "selected/receipt.json"),
                       "artifact_provenance": provenance}
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            journal.append("task_final_evaluation_completed", **summary)
            return summary
        finally:
            final.close()

    def close(self, context):
        if self.formal_host is not None:
            self.formal_host.close()
