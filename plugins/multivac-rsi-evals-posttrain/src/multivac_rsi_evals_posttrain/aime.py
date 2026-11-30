"""PostTrainBench AIME2025 official scoring as a registered plugin."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

_PLUGIN_SOURCES = ("multivac_rsi_evals_posttrain/aime.py", "multivac_rsi_evals_posttrain/aime_lease.py",
                   "multivac_rsi_evals_posttrain/aime_score_worker.py", "multivac_rsi_evals_posttrain/aime_model_identity.py",
                   "multivac_rsi_evals_posttrain/aime_inspect_receipt.py", "multivac_rsi/runtime_compat/triton_cache.py")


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


class AimeOfficialEvaluation:
    """Fixed upstream evaluate.py/template over a frozen offline Inspect cache.

    The run config pins the upstream evaluator and chat template by digest and
    the prepared dataset by revision and row digest.
    """

    @classmethod
    def evaluation_shape(cls):
        return ('posttrain_aime2025', ('llm',), ('final_model',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'posttrain_aime2025', 'multivac_rsi', 'hand a final model to the upstream AIME2025 official runner',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:posttrain-aime-official',
            notes='the catalog pointed at score_backends.posttrain_aime, which does not exist. 675 lines over seven in-tree files; belongs in the task package',
        )


    def __init__(self, *, evaluator_compute, image, reference_id, evaluate_sha256, template_sha256,
                 dataset_revision, dataset_rows_sha256, upstream="upstream", model="model", cache="cache",
                 cache_receipt="cache_receipt", fixed_starting_model=True,
                 python="/usr/bin/python3.12", execution_timeout_s=7200, max_tokens=16000, max_connections=6,
                 gpu_memory_utilization=.8, triton_cache_manager="same_directory"):
        self.compute_config, self.image = evaluator_compute, image
        self.names = {"upstream": upstream, "model": model, "cache": cache, "cache_receipt": cache_receipt}
        self.reference_id, self.fixed_starting_model = reference_id, fixed_starting_model
        self.pins = {"evaluate_sha256": evaluate_sha256, "template_sha256": template_sha256,
                     "dataset_revision": dataset_revision, "dataset_rows_sha256": dataset_rows_sha256}
        if any(not isinstance(value, str) or not value for value in self.pins.values()):
            raise ValueError("AIME evaluator, template and dataset pins must be non-empty strings")
        self.options = {"python": python, "execution_timeout_s": execution_timeout_s, "max_tokens": max_tokens,
                        "max_connections": max_connections, "gpu_memory_utilization": gpu_memory_utilization,
                        "triton_cache_manager": triton_cache_manager}
        self.resolver = self.eval_host = self.runner = None

    def configure_compute(self, resolver):
        self.resolver = resolver

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi.compute.resolver import ComputeBackendResolver
        from multivac_rsi_evals_posttrain.aime_evaluation import evaluator_fingerprint
        from multivac_rsi_evals_posttrain.aime_model_identity import file_manifest
        package = context.package
        self.image = assert_image_digest_pinned(self.image)
        if "train" not in package.task_spec.extra.get("service_only_roles", []):
            raise ValueError("AIME requires the configured service-only TRAIN route")
        if self.fixed_starting_model and (not context.training or context.training.get("allow_model_evolution")):
            raise ValueError("AIME trials must restart from the fixed initial model")
        sources = {key: context.sources[name] for key, name in self.names.items()}
        self.evaluate = sources["upstream"] / "src/eval/tasks/aime2025/evaluate.py"
        self.template = sources["upstream"] / "src/eval/templates/llama3.jinja"
        if (hashlib.sha256(self.evaluate.read_bytes()).hexdigest() != self.pins["evaluate_sha256"]
                or hashlib.sha256(self.template.read_bytes()).hexdigest() != self.pins["template_sha256"]):
            raise ValueError("AIME evaluator/template differ from configured fixed source")
        self.instruction = upstream_instruction(sources["upstream"] / "README.md")
        from multivac_rsi.model_architecture import declared_architecture
        architecture = declared_architecture(sources["model"])
        weights = list(sources["model"].glob("*.safetensors"))
        if len(weights) != 1:
            raise ValueError("AIME fixed starting model requires its pinned weight file")
        digest = hashlib.sha256()
        with weights[0].open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != package.task_spec.extra["base_model_sha256"]:
            raise ValueError("AIME starting weights differ from task authority")
        asset = json.loads(sources["cache_receipt"].read_text())
        if asset.get("dataset") != "math-ai/aime25" or asset.get("split") != "test" or asset.get("samples") != 30:
            raise ValueError("AIME prepared cache must cover the official complete30 test")
        if (asset.get("revision") != self.pins["dataset_revision"]
                or asset.get("row_sha256") != self.pins["dataset_rows_sha256"]):
            raise ValueError("AIME cache must use the pinned official dataset revision and rows")
        if not asset.get("versions") or not asset.get("task_source_sha256"):
            raise ValueError("AIME cache receipt lacks evaluator runtime identity")
        self.cache = sources["cache"]
        manifest = file_manifest(self.cache)
        if not manifest or manifest != asset.get("file_sha256"):
            raise ValueError("AIME cache bytes differ from preparation receipt")
        for name in ("execution_timeout_s", "max_tokens", "max_connections"):
            if type(self.options[name]) is not int or self.options[name] <= 0:
                raise ValueError("AIME runtime limits must be positive integers")
        if not 0 < self.options["gpu_memory_utilization"] < 1:
            raise ValueError("invalid AIME GPU memory utilization")
        self.backend = (self.resolver or ComputeBackendResolver()).create(self.compute_config)
        caps = self.backend.capabilities()
        if not caps.protected_runtime or NetworkMode.NONE not in caps.network_modes or not caps.offline_loopback:
            raise ValueError("AIME needs protected offline execution with local IPC")
        from multivac_rsi.plugin_trees import package_file
        self.protocol = {"samples": 30, "image": self.image, "model_architecture": architecture,
            "source_pin": {k: v for k, v in context.source_pins.get(self.names["upstream"], {}).items() if k != "path"},
            "instruction_sha256": hashlib.sha256(self.instruction).hexdigest(),
            "evaluate_sha256": self.pins["evaluate_sha256"], "template_sha256": self.pins["template_sha256"],
            "cache_manifest": manifest, "dataset_revision": asset.get("revision"),
            "dataset_row_sha256": asset.get("row_sha256"), "inspect_task_source_sha256": asset.get("task_source_sha256"),
            "dependency_versions": asset.get("versions"),
            "source_manifest": {name: hashlib.sha256(package_file(name).read_bytes()).hexdigest() for name in _PLUGIN_SOURCES},
            **self.options}
        self.fingerprint = evaluator_fingerprint(self.protocol)
        return {"candidate_kind": "final_model", "adapter": "posttrain_aime2025",
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"], "evaluator_runtime": {"fingerprint": self.fingerprint},
                "baseline": {"required": True, "metric": "accuracy", "comparison": "matched_base_model",
                             "reference_id": self.reference_id}}

    def freeze(self, context):
        private = context.private_dir
        self.evaluate = Path(shutil.copy2(self.evaluate, private / "evaluate.py"))
        self.template = Path(shutil.copy2(self.template, private / "llama3.jinja"))
        (private / "upstream_instruction.md").write_bytes(self.instruction)
        (private / "protocol.json").write_text(json.dumps(self.protocol, indent=2) + "\n")
        shutil.copytree(self.cache, private / "inspect_cache")
        self.cache = private / "inspect_cache"
        return {"upstream_instruction": ".rsi/upstream_instruction.md", "baseline_reference": self.reference_id,
                "upstream_instruction_sha256": self.protocol["instruction_sha256"]}

    def stage(self, context, stage):
        (stage / ".rsi/upstream_instruction.md").write_bytes(self.instruction)

    def bind(self, context, registry, workspace):
        from multivac_rsi.compute.backend import NetworkMode
        from multivac_rsi.compute.lease import Role
        from multivac_rsi.host import Host
        from multivac_rsi_evals_posttrain.aime_evaluation import register_aime_evaluation
        from multivac_rsi_evals_posttrain.aime_lease import AimeLeaseRunner
        package, host = context.package, context.host
        roles = dict(package.task_spec.roles)
        roles[Role.DEPLOY] = replace(roles[Role.DEPLOY], network=NetworkMode.NONE)
        self.eval_host = Host.create(replace(package.task_spec, roles=roles), self.backend,
                                     host.run_dir / "evaluator_host", accounting_host=host)
        self.runner = AimeLeaseRunner(self.eval_host, evaluator_source=self.evaluate, template=self.template,
            cache=self.cache, protocol=self.protocol, fingerprint=self.fingerprint, forbidden_agent_root=workspace)
        register_aime_evaluation(registry, runner=self.runner, protocol=self.protocol)

    def candidate_digest(self, path):
        from multivac_rsi_evals_posttrain.aime_evaluation import validate_model_directory
        return validate_model_directory(path)[0]

    def close(self, context):
        if self.eval_host is not None:
            self.eval_host.close()
