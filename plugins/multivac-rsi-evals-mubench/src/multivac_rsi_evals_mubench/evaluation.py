"""Configured task lifecycle; shared platform mechanisms execute each round."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

from multivac_rsi.evaluation_backend import EvaluationCapabilities
from multivac_rsi.evaluation_execution import execution_config, runtime_source_identity
#: The digest the platform re-reads a fixed asset with, imported rather than
#: reimplemented: ``EvaluationExecution.score`` recomputes every asset with this
#: exact function and refuses the evaluation when a pin differs, so a second
#: implementation here could only drift away from it. It is not the same tree
#: digest as ``identity`` below -- they agree on a file and disagree on a
#: directory, which is how the model directory came to be pinned one way and
#: read another.
from multivac_rsi.evaluation_execution import _identity as asset_identity
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.artifacts import path_identity

NAME = "mu_bench_minicpmo45"
#: Frozen with ``agent_tool_protocol.md``. An attempt may submit this
#: one file beside its weights; the three functions in it are the whole of the
#: harness surface, and the interface version is in the protocol so a score
#: measured against one version is never read as another's.
TOOL_PROTOCOL_INTERFACE = "mu-bench.tool-protocol.v1"
TOOL_PROTOCOL_PATH = "harness/tool_protocol.py"
REVISION = "920cb49d016aca727f4c6fe24fe17f82a8bcdf99"
PLUGIN_DIR = Path(__file__).resolve().parent


def identity(path):
    """This package's own source identity, for everything that is not an asset.

    A fixed execution asset is pinned with :func:`asset_identity` instead,
    because the platform re-reads those with its own digest.
    """
    return path_identity(Path(path))["sha256"]


def capabilities():
    return EvaluationCapabilities(name=NAME, modalities=frozenset({"audio"}),
                                  candidate_kinds=frozenset({"weights"}),
                                  feedback_modes=frozenset({"aggregate", "none"}))


def case_limits(declared):
    """``{split: cases per subset}``, the gate subset a run may ask to score.

    A run that scores every case of its split says nothing and gets ``{}``,
    which leaves the evaluation protocol -- and therefore the fingerprint --
    byte-identical to one written before this option existed. A run that does
    name a limit changes the fingerprint, so a score measured on a subset is
    not comparable with one measured on the whole split by the platform own
    reading and not by a reader remembering to check.
    """
    limits = thaw_json(declared or {})
    if not isinstance(limits, dict) or set(limits) - {"dev", "validation", "unseen", "all"}:
        raise ValueError("max_cases_per_subset maps mu-Bench splits to a per-subset case limit")
    if any(type(value) is not int or value <= 0 for value in limits.values()):
        raise ValueError("each max_cases_per_subset limit must be a positive integer")
    return dict(sorted(limits.items()))


def protocol_extras(limits, workers=1, *, bilateral_silence_seconds=None, logical_max_seconds=None):
    """What these options add to the protocol: nothing at all at the defaults.

    ``workers`` and bounded episode timing overrides (``bilateral_silence_seconds``,
    ``logical_max_seconds``) are in the protocol for the same reason the case
    limits are: they change what was measured, so the evaluator fingerprint
    records them whenever non-default.
    """
    extras = {"max_cases_per_subset": dict(limits)} if limits else {}
    if workers != 1:
        extras["workers"] = workers
    if bilateral_silence_seconds is not None:
        extras["bilateral_silence_seconds"] = bilateral_silence_seconds
    if logical_max_seconds is not None:
        extras["logical_max_seconds"] = logical_max_seconds
    return extras


class MuBenchWeightsEvaluation:
    supports_resume = True

    def __init__(self, *, image, source="upstream", model="model", split="validation",
                 subsets=("tool_free", "tool_augmented"), python="python3", native_python="python3",
                 benchmark_root="/opt/mu-bench", tts_endpoint=None, asr_base_url=None,
                 tts_key_env="RSI_MUBENCH_TTS_TOKEN", asr_key_env="RSI_MUBENCH_ASR_TOKEN",
                 text_driver=None, driver_transport=None, lease=None, timeout_s=604800,
                 ready_timeout_s=172800, case_timeout_s=6000, max_cases_per_subset=None,
                 workers=1, bilateral_silence_seconds=None, logical_max_seconds=None,
                 require_side_process_cover=True, require_mount_mask=None,
                 package_root=None):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import validate_transport

        self.image = assert_image_digest_pinned(image)
        if not subsets or len(set(subsets)) != len(subsets) or set(subsets) - {"tool_free", "tool_augmented"}:
            raise ValueError("subsets must select distinct mu-Bench audio tracks")
        # ``all`` is a final target, never a gate: scoring attempts on every
        # case would score the Agent on the cases it designed its data from.
        if split not in {"dev", "validation", "unseen"}:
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
        self._package_root = Path(package_root) if package_root is not None else None
        self.catalog = (
            json.loads((self._package_root / "eval/catalog.json").read_text(encoding="utf-8"))
            if self._package_root is not None
            else None
        )
        self.case_limits = case_limits(max_cases_per_subset)
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("workers must be an integer from 1 to 16")
        self.workers = workers
        if bilateral_silence_seconds is not None and (
                type(bilateral_silence_seconds) is not int or not 10 <= bilateral_silence_seconds <= 3600):
            raise ValueError("bilateral_silence_seconds must be an integer from 10 to 3600")
        if logical_max_seconds is not None and (
                type(logical_max_seconds) is not int or not 60 <= logical_max_seconds <= 7200):
            raise ValueError("logical_max_seconds must be an integer from 60 to 7200")
        self.bilateral_silence_seconds = bilateral_silence_seconds
        self.logical_max_seconds = logical_max_seconds
        # The candidate tool protocol's side process gets its own mount
        # namespace with the case tree masked out. Without one, a hard-coded
        # absolute path reads a case file -- measured, not assumed -- so the
        # default is to refuse the evaluation rather than to measure a weaker
        # isolation by accident. A host that cannot provide one says so here,
        # and the fingerprint carries it.
        # The old name said "mount mask", and this platform cannot give an
        # evaluation worker a mount namespace at all: it has no capabilities
        # by the time it runs. Refused with a pointer rather than accepted
        # quietly, because a run that still declares the old key is a run
        # whose author believes something about its isolation that is not so.
        if require_mount_mask is not None:
            raise ValueError("require_mount_mask named a mount namespace this platform cannot "
                             "give an evaluation worker; the option is "
                             "require_side_process_cover")
        if require_side_process_cover is not True and require_side_process_cover is not False:
            raise ValueError("require_side_process_cover is a boolean")
        self.require_side_process_cover = require_side_process_cover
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
        if self.catalog is None:
            pkg_root = self._package_root or Path(context.package.root)
            self.catalog = json.loads((pkg_root / "eval/catalog.json").read_text(encoding="utf-8"))
        self.root, self.base = Path(context.sources[self.source]), Path(context.sources[self.model])
        from .runner import validate_checkpoint, verify_cases
        validate_checkpoint(self.base)
        verify_cases(self.root, self.catalog["cases"])
        # ``tool_protocol_default`` is the one asset an attempt may replace;
        # the rest are the instruments, and they are pinned here so a changed
        # instrument changes the fingerprint rather than the score.
        assets = {name: {"source": str(PLUGIN_DIR / (name + ".py")),
                         "sha256": asset_identity(PLUGIN_DIR / (name + ".py"))}
                  for name in ("runner", "overlay", "native_tools", "sage_duplex",
                               "candidate_bridge", "candidate_sidecar", "tool_protocol_default")}
        assets["base"] = {"source": str(self.base), "sha256": asset_identity(self.base)}
        tts = json.loads(Path(self.tts_endpoint).read_text(encoding="utf-8"))
        tts.pop("api_key_file", None)
        if not tts.get("ready") or not tts.get("base_url"):
            raise ValueError("TTS discovery must describe a ready service")
        protocol = {"revision": REVISION, "catalog": self.catalog, "subsets": self.subsets,
                    "image": self.image, "base_sha256": assets["base"]["sha256"],
                    "adapter_sha256": {name: asset["sha256"] for name, asset in assets.items() if name != "base"},
                    "lifecycle_sha256": identity(__file__), "python": self.python,
                    "native_python": self.native_python, "case_timeout_s": self.case_timeout_s,
                    "text_driver": self.provider, "tts_endpoint": tts,
                    "asr_base_url": self.asr_base_url, "benchmark_root": self.benchmark_root,
                    "lease": self.lease, "timeout_s": self.timeout_s, "driver_transport": self.transport,
                    "tool_transport": "minicpmo-native-text-tool-v1",
                    "candidate_surface": {"interface_version": TOOL_PROTOCOL_INTERFACE,
                                          "path": TOOL_PROTOCOL_PATH,
                                          "functions": ["instructions", "parse", "format_result"],
                                          "require_side_process_cover":
                                              self.require_side_process_cover,
                                          "isolation": "side process, scrubbed environment, "
                                                       "a Landlock read cover over the case "
                                                       "tree and the scored evidence, and the "
                                                       "parent's environment closed"},
                    **protocol_extras(
                        self.case_limits, self.workers,
                        bilateral_silence_seconds=self.bilateral_silence_seconds,
                        logical_max_seconds=self.logical_max_seconds)}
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
                                 "native_tools": "{asset:native_tools}",
                                 "sage_duplex": "{asset:sage_duplex}",
                                 "candidate_bridge": "{asset:candidate_bridge}",
                                 "candidate_sidecar": "{asset:candidate_sidecar}",
                                 "tool_protocol_default": "{asset:tool_protocol_default}",
                                 "require_side_process_cover":
                                     self.require_side_process_cover}}}

    def freeze(self, context):
        from multivac_rsi.heldout_guard import record_fingerprints

        private = Path(context.private_dir)
        development = private / "development"
        development.mkdir(parents=True, exist_ok=True)
        held = []
        for case in self.catalog["cases"]:
            source = self.root / case["path"]
            if case["split"] == "dev":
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
                "tool_augmented_protocol": "minicpmo-native-text-tool-v1",
                "candidate_harness_path": TOOL_PROTOCOL_PATH,
                "tool_protocol_interface": TOOL_PROTOCOL_INTERFACE}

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
