"""Private official AIME evaluator through the pluggable Compute interface."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import uuid

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi.protected_runtime import build_protected_runtime
from multivac_rsi_evals_posttrain.aime_evaluation import validate_model_directory
from multivac_rsi_evals_posttrain.aime_model_identity import file_manifest, require_configured_model


#: Where this plugin's worker programs sit in the protected runtime bundle: its own package under src/.
PROGRAMS = "src/" + __name__.partition(".")[0]

class AimeLeaseRunner:
    def __init__(self, host, *, evaluator_source, template, cache, protocol, fingerprint,
                 forbidden_agent_root=None):
        self.host, self.cache = host, Path(cache)
        self.forbidden_agent_root=Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.evaluator_source, self.template = Path(evaluator_source), Path(template)
        self.protocol, self.fingerprint = dict(protocol), fingerprint
        if (hashlib.sha256(self.evaluator_source.read_bytes()).hexdigest() != self.protocol["evaluate_sha256"]
                or hashlib.sha256(self.template.read_bytes()).hexdigest() != self.protocol["template_sha256"]):
            raise ValueError("AIME runner requires the configured evaluator source and template")
        self.cache_manifest = file_manifest(self.cache)
        if self.cache_manifest != self.protocol["cache_manifest"]:
            raise ValueError("AIME cache differs from frozen preparation receipt")
        self._lock = threading.RLock()

    def __call__(self, candidate, *, run_dir):
        with self._lock:
            return self._run(Path(candidate), run_dir=Path(run_dir))

    def _run(self, candidate, *, run_dir):
        digest, weight_digest = validate_model_directory(candidate)
        model_manifest = require_configured_model(candidate, self.protocol["model_architecture"])
        if file_manifest(self.cache) != self.cache_manifest:
            raise ValueError("AIME offline dataset changed after configuration freeze")
        worker_protocol = {**self.protocol, "model_manifest": model_manifest, "evaluator_fingerprint": self.fingerprint}
        # This plugin's worker programs, in its own package; only the one
        # compatibility module comes from the platform.
        files = {PROGRAMS + "/__init__.py": b"",
            PROGRAMS + "/aime_runtime/evaluate.py": self.evaluator_source.read_bytes(),
            PROGRAMS + "/aime_runtime/templates/llama3.jinja": self.template.read_bytes(),
            PROGRAMS + "/aime_runtime/protocol.json": json.dumps(worker_protocol, sort_keys=True).encode()}
        for name in ("aime_score_worker.py", "aime_model_identity.py", "aime_inspect_receipt.py"):
            files[PROGRAMS + "/" + name] = Path(__file__).with_name(name).read_bytes()
        if self.protocol.get("triton_cache_manager", "native") == "same_directory":
            from multivac_rsi.plugin_trees import package_file
            files["src/multivac_rsi/__init__.py"] = b""
            files["src/multivac_rsi/runtime_compat/__init__.py"] = b""
            files["src/multivac_rsi/runtime_compat/triton_cache.py"] = package_file("multivac_rsi/runtime_compat/triton_cache.py").read_bytes()
        elif self.protocol.get("triton_cache_manager", "native") != "native":
            raise ValueError("unsupported configured Triton cache manager")
        bundle = build_protected_runtime(files)
        compute = self.host.host_compute()
        timeout = int(self.protocol["execution_timeout_s"])
        lease = compute.request(LeaseSpec(Role.INFER, self.protocol["image"], timeout + 900,
            gpu=1, cpu=8, mem_gb=128, label="official-aime-" + uuid.uuid4().hex[:10]))
        output_artifact = None
        try:
            state = compute.wait(lease, timeout_s=7200)
            if state not in {LeaseState.READY, LeaseState.RUNNING}:
                raise BackendError("AIME evaluation worker did not become ready")
            if self.forbidden_agent_root is not None:
                evaluator_root=Path(compute.host_mount_path(lease)).resolve(strict=True)
                if (evaluator_root.is_relative_to(self.forbidden_agent_root)
                    or self.forbidden_agent_root.is_relative_to(evaluator_root)):
                    raise BackendError('AIME scorer and Agent/TRAIN must have separate mounts')
            root = bundle.stage(compute, lease, directory=run_dir / "protected_programs")
            compute.put(lease, candidate, "/job/final_model")
            compute.put(lease, self.cache, "/job/runtime-cache/inspect_ai")
            self.host.trajectory_journal().append("official_evaluator_started", lease_id=str(lease),
                candidate_sha256=digest, evaluator_fingerprint=self.fingerprint,
                protected_runtime_sha256=bundle.sha256, initiator="evaluation_plugin")
            result = compute.exec(lease, [self.protocol["python"], "-I",
                root + "/" + PROGRAMS + "/aime_score_worker.py", "--model", "/job/final_model",
                "--output", "/job/out", "--protocol", root + "/" + PROGRAMS + "/aime_runtime/protocol.json"],
                timeout_s=timeout + 120)
            (run_dir / "worker_stdout.log").write_text(result.stdout, encoding="utf-8")
            (run_dir / "worker_stderr.log").write_text(result.stderr, encoding="utf-8")
            # Retain private raw output even when the official evaluator fails.
            try:
                output_artifact = compute.get(lease, "/job/out")
            except BackendError:
                if result.ok:
                    raise
            if not result.ok:
                raise EvaluationExecutionError("official AIME worker failed; private diagnostics retained", kind="evaluator")
            if output_artifact is None:
                raise BackendError("official AIME output was not collected")
            output = self.host.artifacts.resolve(output_artifact)
            raw = json.loads((output / "worker_receipt.json").read_text())
            if raw.get("model_manifest") != model_manifest or raw.get("evaluator_fingerprint") != self.fingerprint:
                raise ValueError("AIME worker receipt differs from frozen model or evaluator")
            return {**raw, "model_sha256": digest, "weight_fingerprint": weight_digest,
                "private_output_artifact": output_artifact.__dict__, "lease_id": str(lease),
                "protected_runtime_sha256": bundle.sha256}
        finally:
            compute.release(lease)
