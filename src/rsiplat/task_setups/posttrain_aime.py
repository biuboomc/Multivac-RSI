"""Configured AIME asset startup and fixed final scoring; research is Agent-owned."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from rsiplat.agent_cpu import assert_image_digest_pinned
from rsiplat.compute.backend import NetworkMode
from rsiplat.config_snapshot import thaw_json
from rsiplat.run_intent import from_mapping
from rsiplat.score_backends.aime_evaluation import evaluator_fingerprint, register_aime_evaluation
from rsiplat.score_backends.aime_lease import AimeLeaseRunner, EVALUATE_SHA256, TEMPLATE_SHA256
from rsiplat.score_backends.aime_model_identity import file_manifest

UPSTREAM_COMMIT = "53685f4eac6cfc64977316af2aaf7fafc515c254"
DATASET_REVISION = "563bb8404243c5f09de6ec262f2db674fe5bce9b"
DATASET_ROWS_SHA256 = "75cea965f1cc947baaa3b24d4ee54b46f38d65eaae2ee65e5e574f049d1faa37"


def upstream_instruction(readme):
    data = Path(readme).read_bytes()
    data.decode("utf-8")
    start = data.find(b"## Agent Prompt")
    end = data.find(b"## Contact", start)
    if start < 0 or end < 0:
        raise ValueError("PostTrainBench complete published Agent prompt is missing")
    text = data[start:end]
    if b"Do not use {benchmark} test data for training" not in text or b"final_model" not in text:
        raise ValueError("PostTrainBench task instruction lacks required rules")
    return text


def prepare_agent_stage(host, package, *, instruction, protocol):
    """Only initial instructions/tools enter this stage; no evaluator/test cache."""
    stage = host.run_dir / "agent_stage"
    rsi = stage / ".rsi"
    rsi.mkdir(parents=True)
    (rsi / "upstream_instruction.md").write_bytes(instruction)
    (rsi / "run_intent.json").write_text(json.dumps(package.host.run_intent.agent_projection(), indent=2) + "\n")
    inventory = {"target_model": "MiniCPM5-2B", "base": "/workspace/mount_space/self/base",
        "candidate_kind": "final_model", "training_description":"rsiplat train describe",
        "starting_method": "/workspace/mount_space/methods/starter/run.py",
        "iteration_stop": thaw_json(package.host.run_intent.stop), "baseline_reference": "base-minicpm",
        "upstream_instruction": ".rsi/upstream_instruction.md",
        "upstream_instruction_sha256": hashlib.sha256(instruction).hexdigest(),
        "submission": "rsiplat train evaluate <job_id> --attempt-id <ID> --rationale <reason> --changed-surface data,code,weights"}
    (rsi / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    brief = package.agent.opening_brief + "\n\n" + (
        "Read .rsi/upstream_instruction.md for the complete original task rules and .rsi/inventory.json. "
        "Configured MiniCPM target, worker resources, paths, environment versions and iteration_stop are "
        "platform adaptations. Keep the other original requirements, especially no AIME2025 test data "
        "in training, no evaluator/template changes and only post-training the fixed starting model. "
        "First request `rsiplat eval submit-reference base-minicpm`; wait on that ID with "
        "`rsiplat eval wait <ID> --timeout 30` until completed and read the baseline accuracy. "
        "You own research: obtain/create permitted auxiliary data, choose/change the training code and "
        "hyperparameters. Read `rsiplat train describe` for the selected method input_contract, data_roots, "
        "recipe and allowed changes. Create a new method bundle containing your editable code and auxiliary data. "
        "The optional starter under methods/starter/run.py follows the configured --model/--recipe/--output contract. "
        "Write request.json with data_path and permitted changes, then request `rsiplat train submit --path request.json "
        "--request-id <job_id>`. Observe the same job using `rsiplat train wait <job_id> --timeout 30` until completed. "
        "Every trial uses the fixed starting model; base_job_id is not authorized. The service binds the model, "
        "freezes code/data, executes the selected method and collects the configured full-model output. "
        "Submit that completed job through the inventory command, wait on its evaluation ID and read "
        "`rsiplat eval last-result`. Every accepted score uses "
        "the full official30-question protocol. Use prior aggregate feedback to choose later changes; "
        "include your --rationale and --changed-surface data,code,weights on revisions. Follow the configured "
        "stop policy and select a completed candidate with `rsiplat eval request-final --attempt-id <ID>`. "
        "The fixed final protocol scores only your selected frozen model; the Host supplies no follow-up "
        "training rows or method choices. After each harness turn write .rsi/agent_next.json as "
        "{\"prompt\":\"your next action\"} or {\"stop\":true}.\n")
    (rsi / "opening_brief.md").write_text(brief, encoding="utf-8")
    return stage


class AimeTaskSetup:
    evaluation_binding = "worker_ready"
    required_research_services = ('training',)

    def __init__(self, *, upstream, model_source, cache_source, cache_receipt, evaluator_compute,
                 image, python="/usr/bin/python3.12",
                 execution_timeout_s=7200, max_tokens=16000, max_connections=6,
                 gpu_memory_utilization=.8, triton_cache_manager="same_directory"):
        self.upstream, self.model_source = Path(upstream).resolve(), Path(model_source).resolve()
        self.cache_source, self.cache_receipt = Path(cache_source).resolve(), Path(cache_receipt).resolve()
        self.compute_config = evaluator_compute
        self.image = image
        self.options = {"python": python, "execution_timeout_s": execution_timeout_s,
            "max_tokens": max_tokens, "max_connections": max_connections,
            "gpu_memory_utilization": gpu_memory_utilization, "triton_cache_manager": triton_cache_manager}
        self.eval_host, self.broker, self.runner = None, None, None
        self.compute_resolver = None

    def configure_compute(self, resolver):
        self.compute_resolver = resolver

    def validate_research_configuration(self,configuration):
        if Path(configuration.training['model']['path']).resolve()!=self.model_source:
            raise ValueError('AIME baseline and training must select the same initial model source')
        if configuration.training['allow_model_evolution']:
            raise ValueError('AIME trials must restart from the fixed initial model')
        self.training_model_sha256=configuration.training['model']['sha256']

    def prepare_package(self, package):
        from rsiplat.compute.resolver import ComputeBackendResolver
        self.image = assert_image_digest_pinned(self.image)
        if 'train' not in package.task_spec.extra.get('service_only_roles',[]):
            raise ValueError('AIME requires the configured service-only TRAIN route')
        commit = subprocess.run(["git", "-C", str(self.upstream), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
        if commit != UPSTREAM_COMMIT:
            raise ValueError("PostTrainBench differs from pinned task source")
        self.evaluate = self.upstream / "src/eval/tasks/aime2025/evaluate.py"
        self.template = self.upstream / "src/eval/templates/llama3.jinja"
        if (hashlib.sha256(self.evaluate.read_bytes()).hexdigest() != EVALUATE_SHA256
                or hashlib.sha256(self.template.read_bytes()).hexdigest() != TEMPLATE_SHA256):
            raise ValueError("AIME evaluator/template differ from configured fixed source")
        self.instruction = upstream_instruction(self.upstream / "README.md")
        weights = list(self.model_source.glob("*.safetensors"))
        if len(weights) != 1:
            raise ValueError("AIME fixed starting model requires its pinned weight file")
        weight_hash = hashlib.sha256()
        with weights[0].open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                weight_hash.update(block)
        if weight_hash.hexdigest() != package.task_spec.extra["base_model_sha256"]:
            raise ValueError("AIME starting weights differ from task authority")
        asset = json.loads(self.cache_receipt.read_text())
        if asset.get("dataset") != "math-ai/aime25" or asset.get("split") != "test" or asset.get("samples") != 30:
            raise ValueError("AIME prepared cache must cover the official complete30 test")
        if asset.get("revision") != DATASET_REVISION or asset.get("row_sha256") != DATASET_ROWS_SHA256:
            raise ValueError("AIME cache must use the pinned official dataset revision and rows")
        if not asset.get("versions") or not asset.get("task_source_sha256"):
            raise ValueError("AIME cache receipt lacks evaluator runtime identity")
        manifest = file_manifest(self.cache_source)
        if not manifest or manifest != asset.get("file_sha256"):
            raise ValueError("AIME cache bytes differ from preparation receipt")
        for name in ("execution_timeout_s", "max_tokens", "max_connections"):
            if type(self.options[name]) is not int or self.options[name] <= 0:
                raise ValueError("AIME runtime limits must be positive integers")
        if not 0 < self.options["gpu_memory_utilization"] < 1:
            raise ValueError("invalid AIME GPU memory utilization")
        self.eval_backend = (self.compute_resolver or ComputeBackendResolver()).create(self.compute_config)
        caps = self.eval_backend.capabilities()
        if not caps.protected_runtime or NetworkMode.NONE not in caps.network_modes or not caps.offline_loopback:
            raise ValueError("AIME needs protected offline execution with local IPC")
        source_paths = (Path(__file__), *(Path(__file__).parents[1] / "score_backends" / name for name in
            ("aime_lease.py", "aime_score_worker.py", "aime_model_identity.py", "aime_inspect_receipt.py")),
            Path(__file__).parents[1] / "runtime_compat/triton_cache.py")
        self.protocol = {"samples": 30, "image": self.image,
            "upstream_commit": commit, "instruction_sha256": hashlib.sha256(self.instruction).hexdigest(),
            "evaluate_sha256": EVALUATE_SHA256, "template_sha256": TEMPLATE_SHA256,
            "cache_manifest": manifest, "dataset_revision": asset.get("revision"), "dataset_row_sha256": asset.get("row_sha256"),
            "inspect_task_source_sha256": asset.get("task_source_sha256"), "dependency_versions": asset.get("versions"),
            "source_manifest": {path.relative_to(Path(__file__).parents[1]).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in source_paths}, **self.options}
        self.fingerprint = evaluator_fingerprint(self.protocol)
        raw = package.host.run_intent.to_dict()
        raw["evaluation"].update({"candidate_kind": "final_model", "adapter": "posttrain_aime2025",
            "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
            "required_capabilities": ["asynchronous"], "evaluator_runtime": {"fingerprint": self.fingerprint},
            "baseline": {"required": True, "metric": "accuracy", "comparison": "matched_base_model", "reference_id": "base-minicpm"}})
        intent = from_mapping(raw)
        return replace(package, host=replace(package.host, run_intent=intent), agent=replace(package.agent, run_intent=intent.agent_projection()))

    def prepare_agent(self, host, package):
        control = host.run_dir / "control/aime"
        control.mkdir(parents=True)
        self.frozen_evaluate, self.frozen_template = control / "evaluate.py", control / "llama3.jinja"
        self.frozen_evaluate.write_bytes(self.evaluate.read_bytes())
        self.frozen_template.write_bytes(self.template.read_bytes())
        (control / "upstream_instruction.md").write_bytes(self.instruction)
        (control / "protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n")
        self.frozen_cache = control / "inspect_cache"
        shutil.copytree(self.cache_source, self.frozen_cache)
        return prepare_agent_stage(host, package, instruction=self.instruction, protocol=self.protocol)

    def bind_worker(self, host, package, compute, lease):
        from rsiplat.host import Host
        from rsiplat.eval_broker import EvalBroker
        from rsiplat.evaluation_runtime import default_evaluation_registry
        from rsiplat.task_setups.submission_workspace import resolve_submission_workspace,publish_submission_workspace
        mount,public=resolve_submission_workspace(host,compute,lease)
        publish_submission_workspace(host.run_dir/'agent_stage',public,staging_prefix='/workspace/mount_space')
        from rsiplat.compute.lease import Role
        roles = dict(package.task_spec.roles)
        roles[Role.DEPLOY] = replace(roles[Role.DEPLOY], network=NetworkMode.NONE)
        private_task = replace(package.task_spec, roles=roles)
        self.eval_host = Host.create(private_task, self.eval_backend, host.run_dir / "evaluator_host",
                                     accounting_host=host)
        self.runner = AimeLeaseRunner(self.eval_host, evaluator_source=self.frozen_evaluate, template=self.frozen_template,
            cache=self.frozen_cache, protocol=self.protocol, fingerprint=self.fingerprint,
            forbidden_agent_root=mount)
        base = mount / "self/base"
        shutil.copytree(self.model_source, base, ignore=shutil.ignore_patterns(".cache"))
        from rsiplat.artifacts import path_identity
        if path_identity(base)['sha256']!=self.training_model_sha256:
            raise ValueError('AIME baseline copy differs from the configured training model')
        for writable in (mount / "self", mount / "methods", mount/'methods/starter'):
            writable.mkdir(parents=True,exist_ok=True)
            writable.chmod(0o777)
        shutil.copy2(package.root / "starter_train.py", mount / "methods/starter/run.py")
        (mount / "methods/starter/run.py").chmod(0o666)
        initial = host.run_dir / "control/aime/base/final_model"
        initial.parent.mkdir()
        shutil.copytree(base, initial)
        from rsiplat.artifacts import share_private_copy
        share_private_copy(initial)
        registry = default_evaluation_registry()
        register_aime_evaluation(registry, runner=self.runner, protocol=self.protocol)
        self.broker = EvalBroker.open_from_package(package, workroot=mount, run_dir=host.run_dir / "heval",
            adapter_registry=registry, journal=host.trajectory_journal())
        self.broker.bind_reference("base-minicpm", initial)
        host.bind_eval_session(broker=self.broker)
        (host.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(mount),
            "evaluator_root_binding":"separate_evaluation_lease"}) + "\n")

    def finalize(self, host, package, report):
        from rsiplat.evaluation_runtime import default_evaluation_registry, evaluation_backend_from_config
        from rsiplat.score_backends.aime_evaluation import validate_model_directory
        if not report.get("ok") or self.broker is None or self.broker.selected_attempt_id is None:
            return {"ok": False, "reason": "Agent did not complete and select a final_model"}
        selected = self.broker.selected_payload_path()
        digest, _ = validate_model_directory(selected)
        host.trajectory_journal().append("task_fixed_final_protocol", initiator="configured_protocol",
            research_owner="agent", attempt_id=self.broker.selected_attempt_id, candidate_sha256=digest)
        registry = default_evaluation_registry()
        register_aime_evaluation(registry, runner=self.runner, protocol=self.protocol)
        target = {**thaw_json(package.host.run_intent.evaluation), "feedback": "none",
            "execution_context": {"purpose": "selected_final", "requester": "host", "candidate_sha256": digest}}
        backend = evaluation_backend_from_config(target, registry=registry)
        try:
            handle = backend.evaluate(selected, target, run_dir=host.run_dir / "final_evaluation")
            state = backend.wait(handle)
            if state.state != "completed":
                return {"ok": False, "reason": "fixed selected-model official scoring failed"}
            receipt = backend.receipt(handle)
            return {"ok": True, "selected_attempt_id": self.broker.selected_attempt_id,
                "candidate_sha256": digest, "metrics": dict(receipt.metrics), "samples": 30,
                "scope": "adapted MiniCPM post-training; original model/runtime replacements documented"}
        finally:
            backend.close()

    def close(self, host):
        if self.eval_host is not None:
            self.eval_host.close()
