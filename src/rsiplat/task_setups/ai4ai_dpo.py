"""Configured AI4AI source research and fixed post-selection Formal protocol."""
from __future__ import annotations

from dataclasses import replace,asdict
import hashlib
import json
from pathlib import Path
import shutil

from rsiplat.config_snapshot import thaw_json
from rsiplat.score_backends.ai4ai_dpo_runtime import build_dpo_runtime
from rsiplat.score_backends.ai4ai_dpo import validate_receipt, validate_source_patch
from rsiplat.score_backends.ai4ai_dpo_evaluation import NAME, evaluator_fingerprint, register_dpo_evaluation
from rsiplat.score_backends.ai4ai_dpo_lease import (
    Ai4aiDpoLeaseRunner, create_formal_host, replay_budget_spec, _SOURCE_FILES,
    replay_task_spec,
    IFEVAL_PROXY_SHA256, IFEVAL_SOURCE_SHA256, ULTRAFEEDBACK_TRAIN_SHA256,
)


def _source_manifest(root):
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _SOURCE_FILES}


def _read_instruction(upstream):
    path = Path(upstream) / 'tasks/dpo_preference_alignment/instruction.md'
    try:
        data = path.read_bytes()
        text = data.decode('utf-8')
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError('DPO upstream instruction must be a readable UTF-8 file') from error
    if not text.strip():
        raise ValueError('DPO upstream instruction must not be empty')
    return data


class Ai4aiDpoTaskSetup:
    finalization_phases = ('final',)
    evaluation_binding = "worker_ready"

    def __init__(self, *, upstream: str, model_source: str, ultrafeedback_source: str,
                 proxy_file: str, final_file: str, expected_model_sha256: str,
                 formal_compute: dict, replay_execution: dict, replay_leases: dict, train_timeout_s: int = 43200,
                 proxy_train_timeout_s: int = 3600, score_timeout_s: int = 14400,
                 replay_budget: dict | None = None, runtime_layout: dict | None = None,replay_recovery='terminal'):
        if replay_recovery not in {'terminal','settled'}:raise ValueError('DPO replay_recovery must be terminal or settled')
        self.replay_recovery=replay_recovery
        self.upstream = Path(upstream).resolve()
        self.model_source = Path(model_source).resolve()
        self.ultrafeedback_source = Path(ultrafeedback_source).resolve()
        self.proxy_file = Path(proxy_file).resolve()
        self.final_file = Path(final_file).resolve()
        self.expected_model_sha256 = expected_model_sha256
        self.formal_compute = dict(formal_compute)
        from rsiplat.service_execution import ServiceExecutionPolicy
        from dataclasses import asdict
        policy=ServiceExecutionPolicy(**dict(replay_execution))
        if policy.ready_timeout_s is None:raise ValueError('DPO replay readiness deadline must be explicit')
        self.replay_execution=asdict(policy)
        from rsiplat.score_backends.ai4ai_dpo_lease import replay_lease_specs
        self.replay_leases=replay_lease_specs(replay_leases)
        if replay_budget is not None and not isinstance(replay_budget, dict):
            raise ValueError("replay_budget must be an object")
        self.replay_budget = dict(replay_budget) if replay_budget is not None else None
        self.timeouts = {"train_timeout_s": train_timeout_s, "proxy_train_timeout_s": proxy_train_timeout_s,
                         "score_timeout_s": score_timeout_s}
        if any(type(value) is not int or value <= 0 for value in self.timeouts.values()):
            raise ValueError("DPO protocol timeouts must be positive integers")
        if set(self.formal_compute) != {"backend", "options"}:
            raise ValueError("formal_compute must declare backend and options")
        self.formal_host = self.runner = self.broker = None
        self.protocol = None
        self.runtime_layout = runtime_layout
        self.compute_resolver=None
        from rsiplat.score_backends import ai4ai_dpo_evaluation,ai4ai_dpo_lease,ai4ai_dpo_runtime
        self._evaluation_module=ai4ai_dpo_evaluation
        self._lease_module=ai4ai_dpo_lease
        self._runtime_module=ai4ai_dpo_runtime

    def configure_compute(self,resolver):
        self.compute_resolver=resolver

    def _formal_backend(self):
        from rsiplat.compute.resolver import ComputeBackendResolver
        return (self.compute_resolver or ComputeBackendResolver()).create(self.formal_compute)

    def prepare_package(self, package):
        from rsiplat.agent_cpu import assert_image_digest_pinned
        from rsiplat.iteration_stop import IterationStop
        from rsiplat.run_intent import from_mapping
        if package.host.run_intent.ownership != "agent_owned":
            raise ValueError("DPO configured startup requires agent_owned ownership")
        if not (self.model_source / "config.json").is_file() or not self.ultrafeedback_source.is_dir():
            raise ValueError("DPO fixed public asset directories are missing")
        if not self.proxy_file.is_file() or not self.final_file.is_file():
            raise ValueError("DPO public proxy and Host-private Formal inputs are required")
        if self.final_file.is_relative_to(self.model_source) or self.final_file.is_relative_to(self.ultrafeedback_source):
            raise ValueError("Formal input must be separate from public asset directories")
        self.image = assert_image_digest_pinned(str(package.task_spec.extra["lease_images"]["train"]))
        from rsiplat.compute.role_images import matches_configured_image
        if not matches_configured_image(self.replay_leases['train'].image,self.image):
            raise ValueError('DPO replay training image differs from task role authority')
        for spec in self.replay_leases.values():assert_image_digest_pinned(spec.image)
        self.instruction_bytes = _read_instruction(self.upstream)
        self.instruction_sha256 = hashlib.sha256(self.instruction_bytes).hexdigest()
        original_manifest = _source_manifest(self.upstream)
        self.runtime = self._runtime_module.build_dpo_runtime(self.upstream, _SOURCE_FILES, self.expected_model_sha256, layout=self.runtime_layout)
        self.original_manifest = original_manifest
        self.source_manifest = self.runtime.protocol()['adapted_source_files']
        from rsiplat.compute.backend import NetworkMode
        formal_backend=self._formal_backend()
        from rsiplat.service_execution import ServiceExecutionPolicy
        ServiceExecutionPolicy(**self.replay_execution).validate_backend(formal_backend)
        capabilities = formal_backend.capabilities()
        if not capabilities.protected_runtime or NetworkMode.NONE not in capabilities.network_modes:
            raise ValueError('DPO configured replay requires protected runtime installation and offline execution')
        from rsiplat.training import TRAINING_BOOTSTRAP
        self.protocol = {"source_files": self.source_manifest, "original_source_files": original_manifest,
                         "instruction_sha256": self.instruction_sha256,
                         "protected_runtime": self.runtime.protocol(), "model_sha256": self.expected_model_sha256,
                         "ultrafeedback_sha256": ULTRAFEEDBACK_TRAIN_SHA256, "proxy_sha256": IFEVAL_PROXY_SHA256,
                         "formal_sha256": IFEVAL_SOURCE_SHA256,
                         "training_outputs": {"output_dir_env": "OUTPUT_DIR", "summary_file": "train_summary.json",
                             "summary_required": {"offline": True, "steps_completed_min": 1},
                             "proxy_checkpoint": "checkpoint",
                             "formal_checkpoint_series": "checkpoints/checkpoint-<numeric-progress>"},
                         'training_runtime':{'schema':'rsiplat.training_plan.v3',
                             'executor_sha256':hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest(),
                             'service_source_sha256':hashlib.sha256((Path(__file__).parents[1]/'services.py').read_bytes()).hexdigest(),
                             'operation_sources':{name:hashlib.sha256((Path(__file__).parents[1]/name).read_bytes()).hexdigest()
                                 for name in ('operation_record.py','operation_evidence.py','operation_compute.py','service_receipts.py')}},
                         'replay_execution':self.replay_execution,'replay_recovery':self.replay_recovery,
                         'replay_leases':{name:{**asdict(spec),'role':spec.role.value} for name,spec in self.replay_leases.items()},**self.timeouts}
        stop = IterationStop.from_mapping(package.host.run_intent.stop)
        if stop.mode != "attempts" and self.replay_budget is None:
            raise ValueError("DPO wall_time/agent_decides requires explicit replay_budget resources")
        # Only an actual attempt plan supplies an attempt estimate. An explicit
        # resource budget never adds a research count limit to other modes.
        self.proxy_attempts = stop.max_attempts if stop.mode == "attempts" else 0
        raw = package.host.run_intent.to_dict()
        raw["evaluation"].update({"adapter": NAME, "candidate_kind": "source_patch", "split": "public128",
            "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
            "required_capabilities": ["asynchronous"], "evaluator_runtime": {
                "fingerprint": self._evaluation_module.evaluator_fingerprint(package.primary_profile, self.image, self.protocol),
                "instruction_sha256": self.instruction_sha256,
                "image": self.image, **self.timeouts}})
        intent = from_mapping(raw)
        formal_gpu_s = self.timeouts["train_timeout_s"] + 3 * self.timeouts["score_timeout_s"]
        task = replace(package.task_spec, extra={**package.task_spec.extra,
            "formal_gpu_s": formal_gpu_s, "formal_wall_s": formal_gpu_s + 10800})
        resources=self._lease_module.replay_budget_spec(task, proxy_attempts=self.proxy_attempts, formal_replays=2,
            proxy_train_timeout_s=self.timeouts["proxy_train_timeout_s"],
            score_timeout_s=self.timeouts["score_timeout_s"], replay_budget=self.replay_budget)
        # The private replay Host shares the root ledger; its descriptor is not
        # an additional allowance. Reject an unusable root budget at startup.
        if any(getattr(task.budget,name)<getattr(resources,name) for name in ('wall_s','gpu_s','lease_count')):
            raise ValueError('root task budget must cover configured replay resources')
        return replace(package, host=replace(package.host, task_spec=task, run_intent=intent),
                       agent=replace(package.agent, run_intent=intent.agent_projection()))

    def prepare_agent(self, host, package):
        if _read_instruction(self.upstream) != self.instruction_bytes:
            raise ValueError('DPO upstream instruction changed during preparation')
        stage = host.run_dir / "agent_stage"
        (stage / ".rsi").mkdir(parents=True)
        (stage / "source").mkdir()
        # Freeze only required upstream source into Host control storage.
        self.frozen_upstream = host.run_dir / "control" / "replay_source"
        for relative in _SOURCE_FILES:
            destination = self.frozen_upstream / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.runtime.source_bytes[relative])
        if _source_manifest(self.frozen_upstream) != self.source_manifest or _source_manifest(self.upstream) != self.original_manifest:
            raise ValueError("DPO upstream changed while preparing frozen replay source")
        with (host.run_dir / "control/dpo_protocol.json").open("x", encoding="utf-8") as stream:
            json.dump(self.protocol, stream, indent=2)
            stream.write("\n")
        with (host.run_dir / 'control/upstream_instruction.md').open('xb') as stream:
            stream.write(self.instruction_bytes)
        (stage / '.rsi/upstream_instruction.md').write_bytes(self.instruction_bytes)
        for name in ("run.sh", "train.py", "runtime_guard.py"):
            shutil.copy2(self.frozen_upstream / "tasks/dpo_preference_alignment/solution" / name, stage / "source" / name)
        inventory = {"task": "AI4AI DPO, adapted MiniCPM5-2B", "train_image": self.image,
            "run_intent": {"ownership": package.host.run_intent.ownership},
            "public_assets": "/workspace/mount_space/assets", "shared_source": "/workspace/mount_space/source",
            "patch_dir": "/workspace/mount_space/patches", "candidate_kind": "source_patch",
            "iteration_stop": thaw_json(package.host.run_intent.stop),
            "upstream_instruction": ".rsi/upstream_instruction.md",
            "upstream_instruction_sha256": self.instruction_sha256,
            "formal_train_budget_s": self.timeouts['train_timeout_s'],
            "proxy_train_budget_s": self.timeouts['proxy_train_timeout_s'],
            "training_outputs": self.protocol['training_outputs'],
            "submission": "rsiplat eval submit-attempt --kind source_patch --path patches/candidate.patch --async"}
        brief = package.agent.opening_brief + "\n\n" + (
            "Read the complete frozen upstream task requirements in .rsi/upstream_instruction.md. "
            "This task has no Agent-requested reference evaluation: the Host measures the matched "
            "MiniCPM baseline itself during finalization, so do not call eval submit-reference. "
            "Helpers that the shipped run.sh invokes under /opt/harness/ (for example save_checkpoint.py) "
            "are installed by the Host only inside the protected training runtime; they are absent from "
            "this control container by design and need not be located or edited. "
            "The configured MiniCPM target, paths, resources and iteration_stop are platform adaptations; "
            "the other upstream task requirements still apply, including the long-running Formal recipe. "
            "The pristine shipped source is a starting reference, not proof that its short endpoint "
            "satisfies the final recipe requirement. You own the Formal method, stopping design and "
            "checkpoint policy; encode them in the source patch before its proxy evaluation. "
            "MAX_WALL_TIME_SECONDS is supplied by the fixed runner with the proxy or Formal budget "
            "listed in inventory. No proxy checkpoint or probe-only shell override crosses phases. "
            "Preserve the training_outputs contract in inventory: write train_summary.json under OUTPUT_DIR "
            "with offline=true and positive steps_completed. Proxy exports checkpoint/; Formal exports the "
            "numbered checkpoints/ series and does not require a separate proxy checkpoint directory. "
            "You own the AI4AI DPO source research loop. Read .rsi/inventory.json and `rsiplat eval task-view`. "
            "Edit a copy of source/, create a UTF-8 Git patch, and place it in /workspace/mount_space/patches. "
            "Submit source patches with the inventory command; wait on the returned attempt ID using "
            "`rsiplat eval wait <ID> --timeout 30`, then read `rsiplat eval last-result`. "
            "The fixed evaluator restarts training from the same policy and data for every patch. "
            "Use public proxy feedback to decide your next source change. Later submissions need "
            "--changed-surface and your own --rationale. Follow the configured iteration_stop, not a hardcoded count. "
            "You can request TRAIN resources for public experiments; never access Formal data or control credentials. "
            "Choose a completed patch with `rsiplat eval request-final --attempt-id <ID>`. After your session, "
            "the selected frozen patch alone enters the fixed fresh-retrain Formal protocol. "
            "Use quoted heredocs for source containing shell dollar signs. "
            "After each harness turn, write .rsi/agent_next.json as {\"prompt\":\"your next action\"} "
            "to continue or {\"stop\":true} to stop after final selection.\n"
        )
        (stage / ".rsi/inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        (stage / ".rsi/opening_brief.md").write_text(brief, encoding="utf-8")
        (stage / ".rsi/run_intent.json").write_text(json.dumps(package.host.run_intent.agent_projection(), indent=2) + "\n", encoding="utf-8")
        return stage

    def bind_worker(self, host, package, compute, lease):
        from rsiplat.eval_broker import EvalBroker
        from rsiplat.evaluation_runtime import default_evaluation_registry
        from rsiplat.task_setups.submission_workspace import resolve_submission_workspace,publish_submission_workspace
        mount,public=resolve_submission_workspace(host,compute,lease)
        publish_submission_workspace(host.run_dir/'agent_stage',public,staging_prefix='/workspace/mount_space')
        formal_backend = self._formal_backend()
        from rsiplat.compute.backend import NetworkMode
        if not formal_backend.capabilities().protected_runtime or NetworkMode.NONE not in formal_backend.capabilities().network_modes:
            raise ValueError('DPO worker binding lost required protected/offline capabilities')
        private_package=replace(package,host=replace(package.host,task_spec=replay_task_spec(package.task_spec,package.task_spec.budget)))
        self.formal_host, assets = create_formal_host(private_package, host.run_dir / "formal_host",
            backend=formal_backend, proxy_attempts=self.proxy_attempts, formal_replays=2,
            proxy_train_timeout_s=self.timeouts["proxy_train_timeout_s"], score_timeout_s=self.timeouts["score_timeout_s"],
            replay_budget=self.replay_budget, accounting_host=host)
        if assets.parent.resolve().is_relative_to(mount.resolve()) or mount.resolve().is_relative_to(assets.parent.resolve()):
            raise ValueError("DPO Formal and Agent workroots must be separate")
        for destination in (assets, mount / "assets"):
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.model_source, destination / "policy_start", ignore=shutil.ignore_patterns(".cache"))
            shutil.copytree(self.ultrafeedback_source, destination / "ultrafeedback", ignore=shutil.ignore_patterns(".cache"))
        proxy_dir = mount / "assets" / "ifeval_proxy"
        proxy_dir.mkdir()
        shutil.copy2(self.proxy_file, proxy_dir / "proxy.jsonl")
        for directory in ("source", "patches", "outputs"):
            (mount / directory).mkdir(mode=0o777, exist_ok=True)
            (mount / directory).chmod(0o777)
        for name in ("run.sh", "train.py", "runtime_guard.py"):
            target = mount / "source" / name
            shutil.copy2(self.frozen_upstream / "tasks/dpo_preference_alignment/solution" / name, target)
            target.chmod(0o666)
        self.runner = Ai4aiDpoLeaseRunner(self.formal_host, upstream=self.frozen_upstream, asset_dir=assets,
            proxy_file=self.proxy_file, final_file=self.final_file, image=self.image,
            expected_model_sha256=self.expected_model_sha256, runtime=self.runtime,
            execution=self.replay_execution,
            leases=self.replay_leases,
            forbidden_agent_root=mount, **self.timeouts)
        self.runner._verify_assets()
        self._bind_broker(host,package,mount,resume=False)
        (host.run_dir/'control/dpo_execution_binding.json').write_text(json.dumps({
            'agent_root':str(mount),'agent_path':public,'formal_assets':str(assets)},indent=2)+'\n')
        (host.run_dir / "rsi_mount.json").write_text(json.dumps({"host_root": str(mount)}, indent=2) + "\n", encoding="utf-8")

    def restore_package(self,package,run_dir):
        run_dir=Path(run_dir)
        saved=json.loads((run_dir/'control/dpo_protocol.json').read_text())
        authority=json.loads((Path(run_dir)/'control/authority.json').read_text())
        original=authority['configuration']['run_intent']['evaluation']['evaluator_runtime']['fingerprint']
        prepared=self.prepare_package(package)
        if prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint'] != original:
            raise ValueError('DPO evaluator version differs from retained run')
        if saved!=self.protocol:raise ValueError('DPO fixed protocol differs from retained run')
        if prepared.host.run_intent.evaluation['evaluator_runtime']['fingerprint']!=original:
            raise ValueError('DPO evaluator version differs after snapshot binding')
        return prepared

    def restore_agent(self,host,package):
        if not host.resumed:raise ValueError('DPO restoration requires resumed Host')
        self.frozen_upstream=host.run_dir/'control/replay_source'
        if _source_manifest(self.frozen_upstream)!=self.source_manifest:
            raise ValueError('DPO frozen replay source changed')
        stage=host.run_dir/'agent_stage'
        required=('opening_brief.md','run_intent.json','inventory.json','submission_workspace.json')
        for name in required:
            if not (stage/'.rsi'/name).is_file() or (stage/'.rsi'/name).is_symlink():
                raise ValueError('DPO retained Agent context is missing')
        return stage

    def restore_worker(self,host,package,compute,lease):
        from rsiplat.task_setups.submission_workspace import resolve_submission_workspace
        self.restore_agent(host,package)
        mount,public=resolve_submission_workspace(host,compute,lease)
        binding_path=host.run_dir/'control/dpo_execution_binding.json'
        if not binding_path.is_file() or binding_path.is_symlink():
            raise ValueError('DPO retained execution binding is missing')
        binding=json.loads(binding_path.read_text())
        if binding['agent_root']!=str(mount) or binding['agent_path']!=public:
            raise ValueError('DPO retained workspace binding differs')
        backend=self._formal_backend()
        private_package=replace(package,host=replace(package.host,task_spec=replay_task_spec(package.task_spec,package.task_spec.budget)))
        self.formal_host,assets=create_formal_host(private_package,host.run_dir/'formal_host',backend=backend,
            proxy_attempts=self.proxy_attempts,formal_replays=2,
            proxy_train_timeout_s=self.timeouts['proxy_train_timeout_s'],score_timeout_s=self.timeouts['score_timeout_s'],
            replay_budget=self.replay_budget,resume=True,accounting_host=host)
        if str(assets)!=binding['formal_assets']:
            raise ValueError('DPO retained Formal assets layout differs')
        extras={'forbidden_agent_root':mount}
        self.runner=self._lease_module.Ai4aiDpoLeaseRunner(self.formal_host,upstream=self.frozen_upstream,asset_dir=assets,
            proxy_file=self.proxy_file,final_file=self.final_file,image=self.image,
            expected_model_sha256=self.expected_model_sha256,runtime=self.runtime,
            execution=self.replay_execution,leases=self.replay_leases,**extras,**self.timeouts)
        self.runner._verify_assets()
        self._bind_broker(host,package,mount,resume=True)

    def _bind_broker(self,host,package,mount,*,resume):
        from rsiplat.eval_broker import EvalBroker
        from rsiplat.evaluation_runtime import default_evaluation_registry
        registry = default_evaluation_registry()
        self._evaluation_module.register_dpo_evaluation(registry, runner=self.runner, profile=package.primary_profile,
                                image=self.image, protocol=self.protocol)
        self.broker = EvalBroker.open_from_package(package, workroot=mount, run_dir=host.run_dir / "heval",
            adapter_registry=registry, journal=host.trajectory_journal(),resume=resume)
        host.bind_eval_session(broker=self.broker)

    def finalize(self, host, package, report):
        from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
        if report.get("ok") is not True:
            return {"ok": False, "reason": "Agent session did not complete; no Formal replay started"}
        if self.broker is None or self.broker.selected_attempt_id is None:
            return {"ok": False, "reason": "Agent did not select a completed source candidate"}
        selected = self.broker.selected_payload_path()
        selected_digest = validate_source_patch(selected)
        journal = host.trajectory_journal()
        journal.append("task_fixed_final_protocol", attempt_id=self.broker.selected_attempt_id,
            candidate_sha256=selected_digest, initiator="configured_protocol", research_owner="agent")
        profile = package.host.eval_profiles[1]
        from rsiplat.evaluation_backend import _digest,EvaluationHandle
        root=host.run_dir/'formal_evaluation'
        intent={'attempt_id':self.broker.selected_attempt_id,'candidate_sha256':selected_digest,
            'evaluator_fingerprint':self._evaluation_module.evaluator_fingerprint(profile,self.image,self.protocol)}
        path=root/'selection_intent.json'
        if root.is_symlink():raise ValueError('Formal finalization directory is linked')
        root.mkdir(exist_ok=True)
        if path.exists() or path.is_symlink():
            if not host.resumed or path.is_symlink() or json.loads(path.read_text(encoding='utf-8'))!=intent:
                raise ValueError('Formal finalization differs from the original selection')
        else:
            if any(root.iterdir()):raise ValueError('Formal finalization directory lacks original selection intent')
            self._lease_module.Ai4aiDpoLeaseRunner._publish_replay_json(path,intent)
        baseline = self.runner.run_baseline(profile=profile,recovery=self.replay_recovery)
        baseline_score = validate_receipt(baseline, expected_metric=profile.primary_metric, expected_rows=413)
        (root / "baseline_receipt.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        registry = default_evaluation_registry()
        fingerprint = self._evaluation_module.register_dpo_evaluation(registry, runner=self.runner, profile=profile, image=self.image, protocol=self.protocol)
        target = {**thaw_json(package.host.run_intent.evaluation), "split": "hidden413",
                  "metrics": [{"id": profile.primary_metric, "public": True}],
                  "evaluator_runtime": {"fingerprint": fingerprint},
                  "execution_context": {"attempt_id": self.broker.selected_attempt_id, "candidate_sha256": selected_digest,
                                        "purpose": "selected_final", "requester": "host"}}
        backend = evaluation_backend_from_config(target, registry=registry)
        try:
            saved=root/'selected/backend_state.json'
            if saved.exists() or saved.is_symlink():
                if not host.resumed or saved.is_symlink():raise ValueError('retained Formal handle requires resumed Host')
                state=json.loads(saved.read_text(encoding='utf-8'))
                if state.get('target_sha256')!=_digest(target):raise ValueError('retained Formal evaluation target differs')
                handle=EvaluationHandle(state['id'],state['backend'],root/'selected')
                backend.resume(handle)
            else:
                if (root/'selected').exists() and any((root/'selected').iterdir()):
                    raise ValueError('Formal evaluation directory has unresolved invocation evidence')
                handle = backend.evaluate(selected, target, run_dir=root / "selected")
            journal.append("task_final_evaluation_started", attempt_id=self.broker.selected_attempt_id,
                           evaluation_handle=handle.id, candidate_sha256=selected_digest)
            state = backend.wait(handle)
            if state.state != "completed":
                return {"ok": False, "reason": "fixed Formal evaluation failed", "evaluation_handle": handle.agent_projection()}
            final_receipt = backend.receipt(handle)
            score = final_receipt.metrics[profile.primary_metric]
            from rsiplat.score_backends.ai4ai_dpo_provenance import audit_final_replays
            raw_selected = json.loads((root / "selected/private_replay_receipt.json").read_text())
            provenance = audit_final_replays(host.run_dir / "formal_host", selected_digest, baseline, raw_selected)
            summary = {"ok": True, "attempt_id": self.broker.selected_attempt_id, "candidate_sha256": selected_digest,
                       "evaluation_handle": handle.agent_projection(), "samples": 413, "baseline_score": baseline_score,
                       "score": score, "accuracy_gain": score - baseline_score, "receipt": str(root / "selected/receipt.json"),
                       "artifact_provenance": provenance}
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            journal.append("task_final_evaluation_completed", **summary)
            return summary
        finally:
            backend.close()

    def close(self, host):
        if self.formal_host is not None:
            self.formal_host.close()
