"""Configured task lifecycle; shared platform mechanisms execute each round."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from multivac_rsi.evaluation_backend import EvaluationCapabilities
from multivac_rsi.evaluation_execution import execution_config, runtime_source_identity
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.artifacts import path_identity
from multivac_rsi.monitor import payload_digest
from .runner import DEFAULT_SCORE_POLICY, validate_score_policy

NAME = "mu_bench_minicpmo45"
REVISION = "920cb49d016aca727f4c6fe24fe17f82a8bcdf99"
PACKAGE = Path(__file__).resolve().parents[1]


def identity(path):
    return path_identity(Path(path))["sha256"]


def capabilities():
    return EvaluationCapabilities(name=NAME, modalities=frozenset({"audio"}),
                                  candidate_kinds=frozenset({"weights"}),
                                  feedback_modes=frozenset({"aggregate", "none"}))


class MuBenchWeightsEvaluation:
    supports_resume = True

    def __init__(self, *, image, source="upstream", model="model", split="validation",
                 subsets=("tool_free", "tool_augmented"), python="python3", native_python="python3",
                 benchmark_root="/opt/mu-bench", tts_endpoint=None, asr_base_url=None,
                 tts_key_env="RSI_MUBENCH_TTS_TOKEN", asr_key_env="RSI_MUBENCH_ASR_TOKEN",
                 text_driver=None, driver_transport=None, lease=None, timeout_s=604800,
                 ready_timeout_s=172800, case_timeout_s=6000, score_policy=DEFAULT_SCORE_POLICY,
                 visible_development_cases=()):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import validate_transport

        self.image = assert_image_digest_pinned(image)
        if not subsets or len(set(subsets)) != len(subsets) or set(subsets) - {"tool_free", "tool_augmented"}:
            raise ValueError("subsets must select distinct mu-Bench audio tracks")
        if split not in {"dev", "validation", "test"}:
            raise ValueError("unknown mu-Bench split")
        if not tts_endpoint or not asr_base_url:
            raise ValueError("mu-Bench needs TTS discovery and an ASR endpoint")
        if not text_driver or not driver_transport:
            raise ValueError("mu-Bench simulator/judge must use a metered text provider")
        AgentDriverSpec(**text_driver)
        if text_driver.get("api_protocol", "chat_completions") != "chat_completions":
            raise ValueError("mu-Bench text bridge uses chat_completions")
        self.transport = validate_transport(driver_transport)
        if self.transport.get("delivery", "tcp") != "tcp":
            raise ValueError("mu-Bench requires TCP delivery")
        self.provider = dict(text_driver)
        self.source, self.model, self.split, self.subsets = source, model, split, tuple(subsets)
        self.score_policy = validate_score_policy(score_policy)
        if not isinstance(visible_development_cases, (tuple, list)) or not all(
                isinstance(case, str) and case for case in visible_development_cases):
            raise ValueError("visible_development_cases must be a list of development case IDs")
        self.visible_development_cases = frozenset(visible_development_cases)
        if len(self.visible_development_cases) != len(visible_development_cases):
            raise ValueError("duplicate visible development case")
        self.python, self.native_python, self.benchmark_root = python, native_python, benchmark_root
        self.tts_endpoint, self.asr_base_url = tts_endpoint, asr_base_url
        self.tts_key_env, self.asr_key_env = tts_key_env, asr_key_env
        self.timeout_s, self.ready_timeout_s, self.case_timeout_s = timeout_s, ready_timeout_s, case_timeout_s
        if any(type(v) is not int or v <= 0 for v in (timeout_s, ready_timeout_s, case_timeout_s)):
            raise ValueError("timeouts must be positive integers")
        self.lease = {"role": "heval", "image": self.image, "gpu": 1, "cpu": 8,
                      "mem_gb": 128, "disk_gb": 160, "timeout_s": timeout_s + 1800, **dict(lease or {})}
        if self.lease["gpu"] < 1 or self.lease["timeout_s"] < timeout_s:
            raise ValueError("mu-Bench requires a GPU and a lease covering the evaluation")
        self.catalog = json.loads((PACKAGE / "eval/catalog.json").read_text(encoding="utf-8"))
        self.base = self.root = self.fingerprint = None
        self.bound_reference = None

    @staticmethod
    def evaluation_fields():
        return {"adapter": NAME, "modality": "audio", "candidate_kind": "weights",
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"]}

    evaluation_capabilities = staticmethod(capabilities)

    @staticmethod
    def required_candidate_producer():
        return "training_service"

    def required_gpu_leases(self):
        return [{"role": "heval", "gpu": self.lease["gpu"],
                 "label": "MiniCPM-o voice evaluation"}]

    @staticmethod
    def validate_backend(backend):
        if backend.capabilities().env_out_of_band is not True:
            raise ValueError("mu-Bench requires private environment delivery outside command argv")

    def prepare(self, context):
        self.root, self.base = Path(context.sources[self.source]), Path(context.sources[self.model])
        if context.source_pins[self.source].get("git_commit") != REVISION:
            raise ValueError("mu-Bench source must match the pinned task catalog")
        from .runner import validate_checkpoint, verify_cases
        validate_checkpoint(self.base)
        verify_cases(self.root, self.catalog["cases"])
        available = {c["id"] for c in self.catalog["cases"] if c["split"] == "dev" and c["subset"] in self.subsets}
        if self.visible_development_cases - available:
            raise ValueError("visible_development_cases must belong to a configured development track")
        assets = {name: {"source": str(PACKAGE / "adapters" / (name + ".py")),
                         "sha256": identity(PACKAGE / "adapters" / (name + ".py"))}
                  for name in ("runner", "overlay", "native_tools")}
        # Compute execution checks directory assets with payload_digest. The
        # training artifact store's path_identity is a different hash domain.
        assets["base"] = {"source": str(self.base), "sha256": payload_digest(
            kind="code", answers={}, path=self.base)}
        tts = json.loads(Path(self.tts_endpoint).read_text(encoding="utf-8"))
        tts.pop("api_key_file", None)
        if not tts.get("ready") or not tts.get("base_url"):
            raise ValueError("TTS discovery must describe a ready service")
        protocol = {"revision": REVISION, "catalog": self.catalog, "subsets": self.subsets,
                    "score_policy": self.score_policy,
                    "image": self.image, "base_sha256": assets["base"]["sha256"],
                    "adapter_sha256": {name: asset["sha256"] for name, asset in assets.items() if name != "base"},
                    "lifecycle_sha256": identity(__file__), "python": self.python,
                    "native_python": self.native_python, "case_timeout_s": self.case_timeout_s,
                    "text_driver": self.provider, "tts_endpoint": tts,
                    "asr_base_url": self.asr_base_url, "benchmark_root": self.benchmark_root,
                    "lease": self.lease, "timeout_s": self.timeout_s, "driver_transport": self.transport,
                    "tool_transport": "minicpmo-native-text-tool-v1"}
        self.fingerprint = NAME + "@sha256:" + hashlib.sha256(
            json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        execution = thaw_json(execution_config({"transport": "compute", "lease": self.lease,
            "python": self.python, "ready_timeout_s": self.ready_timeout_s, "assets": assets,
            "runtime_packages": [], "runtime_source_sha256": runtime_source_identity()}))
        return {**self.evaluation_fields(), "split": self.split,
                "evaluator_runtime": {"image": self.image, "fingerprint": self.fingerprint,
                    "command": [self.python, "{asset:runner}", "--candidate", "{candidate}",
                                "--target", "{target}", "--receipt", "{receipt}", "--run-dir", "{run_dir}"],
                    "timeout_s": self.timeout_s, "execution": execution,
                    "mu_bench": {**protocol, "base": "{asset:base}", "overlay": "{asset:overlay}",
                                 "native_tools": "{asset:native_tools}"}}}

    def freeze(self, context):
        from multivac_rsi.heldout_guard import record_fingerprints

        private = Path(context.private_dir)
        development = private / "development"
        development.mkdir(parents=True, exist_ok=True)
        visible_paths = {Path(c["subset"]) / Path(c["path"]).name for c in self.catalog["cases"]
                         if c["split"] == "dev" and c["id"] in self.visible_development_cases}
        allowed_paths = visible_paths | {path.parent for path in visible_paths}
        if development.is_symlink() or any(p.is_symlink() or p.relative_to(development) not in allowed_paths
                                           for p in development.rglob("*")):
            raise ValueError("development workspace contains files outside the configured examples")
        held = []
        for case in self.catalog["cases"]:
            source = self.root / case["path"]
            if case["split"] == "dev":
                if case["id"] not in self.visible_development_cases:
                    continue
                destination = development / case["subset"] / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            else:
                held.append({"id": case["id"], "split": case["split"],
                             "strings": [case["id"], case["scenario"]],
                             "files": [{"sha256": case["sha256"]}]})
        record_fingerprints(context.host.run_dir, held, source="mu-bench")
        return {"candidate_kind": "weights", "target_model": "MiniCPM-o-4.5",
                "subsets": list(self.subsets), "upstream_commit": REVISION,
                "visible_development_cases": sorted(self.visible_development_cases),
                "tool_augmented_protocol": "minicpmo-native-text-tool-v1"}

    def bind(self, context, registry, workspace):
        from multivac_rsi_evals_harness_support.leased_command import register_leased_command

        def authorize(candidate, target):
            execution = target.get("execution_context", {})
            if execution.get("purpose") == "reference":
                if self.bound_reference is None or Path(candidate).resolve() != self.bound_reference:
                    raise ValueError("mu-Bench reference differs from the Host binding")
            else:
                action = context.host.training_action()
                if action is None:
                    raise ValueError("mu-Bench weights need the training service")
                action.authorize_artifact(execution.get("artifact_source") or {}, candidate, require_gpu=True)

        register_leased_command(registry, name=NAME, capabilities=capabilities(), host=context.host,
                                providers={"text": self.provider}, transport=self.transport, authorize=authorize,
                                credential_env={"MULTIVAC_TTS_TOKEN": self.tts_key_env,
                                                "MULTIVAC_ASR_TOKEN": self.asr_key_env})

    def reference_bound(self, reference_id, path):
        if reference_id != "pristine_model" or identity(path) != identity(self.base):
            raise ValueError("mu-Bench reference must be the initial MiniCPM-o checkpoint")
        self.bound_reference = Path(path).resolve()
