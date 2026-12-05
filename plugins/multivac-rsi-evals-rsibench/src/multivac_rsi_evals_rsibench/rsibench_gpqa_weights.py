"""Host-only GPQA scoring of a submitted MiniCPM checkpoint.

The candidate path is a full model directory in the run's isolated RSI mount.
Questions are sent only to a Host-owned DEPLOY lease; responses and gold stay
under the Host run directory. The agent receives EvalBroker's projection.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import time
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Iterator

from multivac_rsi.eval_contract import EvalProfile
from multivac_rsi.compute.lease import MachineEntry
from multivac_rsi.generation import PLATFORM_MOUNT_ROOT
from multivac_rsi.serve import serve_log_path, wait_serve_healthy
from multivac_rsi_serving_builtin.vllm import build_vllm_serve_argv

if TYPE_CHECKING:
    from multivac_rsi.host import Host


_FINAL = re.compile(r"(?:^|\n)\s*FINAL\s*:\s*([ABCD])\b", re.IGNORECASE)
_ANSWER = re.compile(r"\b(?:answer|final)\s*(?:is|:)\s*([ABCD])\b", re.IGNORECASE)


@contextmanager
def _local_forward(entry: MachineEntry, identity_file: Path, remote_port: int) -> Iterator[str]:
    """Keep a Host-only SSH tunnel to a deploy replica during scoring."""
    if entry.protocol != "ssh":
        raise RuntimeError("GPQA weight scoring needs an SSH deploy entry")
    identity = Path(identity_file)
    if not identity.is_file():
        raise FileNotFoundError(f"Host SSH identity missing: {identity}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        local_port = int(sock.getsockname()[1])
    proc = subprocess.Popen(
        [
            "ssh", "-N", "-p", str(entry.port),
            "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "LogLevel=ERROR",
            "-i", str(identity),
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{int(remote_port)}",
            f"{entry.user}@{entry.host}",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        time.sleep(0.2)
        if proc.poll() is not None:
            raise RuntimeError("SSH forward to GPQA deploy replica exited before scoring")
        yield f"http://127.0.0.1:{local_port}"
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def extract_letter(text: str) -> str:
    for pattern in (_FINAL, _ANSWER):
        hits = pattern.findall(text or "")
        if hits:
            return hits[-1].upper()
    tail = (text or "").strip().splitlines()
    if tail and tail[-1].strip().upper() in {"A", "B", "C", "D"}:
        return tail[-1].strip().upper()
    return ""


class GpqaWeightsScorer:
    """Callable passed to EvalBroker as its Host-only weights_scorer."""

    def __init__(self, host: Host, rsi_root: Path, *, image: str, port: int = 8000, serve_timeout_s: float = 7200,
                 triton_cache_manager: str = "native", candidate_authorizer=None,
                 queue_timeout_s: float = 172800, execution_timeout_s: float = 7200,
                 adapter_base=None):
        if "@sha256:" not in image:
            raise ValueError("GPQA evaluation image must be digest-pinned")
        # The base model a LoRA candidate is scored over. Without it this
        # evaluation scores checkpoints only, exactly as it did before.
        self.adapter_base = None
        if adapter_base:
            self.adapter_base = Path(adapter_base).resolve()
            if not (self.adapter_base / "config.json").is_file():
                raise ValueError("the adapter base model must be a model directory")
        self.host = host
        self.rsi_root = Path(rsi_root).resolve()
        self.image = image
        self.port = int(port)
        import math
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0
               for v in (queue_timeout_s,execution_timeout_s)):
            raise ValueError('GPQA queue and execution deadlines must be finite and positive')
        self.queue_timeout_s=float(queue_timeout_s)
        self.execution_timeout_s=float(execution_timeout_s)
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError('candidate_authorizer must be callable')
        self.candidate_authorizer=candidate_authorizer
        if serve_timeout_s <= 0:
            raise ValueError("serve_timeout_s must be positive")
        self.serve_timeout_s = float(serve_timeout_s)
        if triton_cache_manager not in {"native", "same_directory"}:
            raise ValueError("unsupported triton_cache_manager")
        self.triton_cache_manager = triton_cache_manager
        self.runtime_fingerprint_options = {"serve_timeout_s":self.serve_timeout_s,"triton_cache_manager":triton_cache_manager,
            'queue_timeout_s':self.queue_timeout_s,'execution_timeout_s':self.execution_timeout_s}
        if self.adapter_base is not None:
            # Scoring an adapter over a base is not the same measurement as
            # scoring a checkpoint, so it does not share its fingerprint.
            self.runtime_fingerprint_options['adapter_base'] = str(self.adapter_base)
        self.last_meta: dict[str, object] = {}
        self.baseline_reference: Path | None = None

    def _candidate(self, path: Path, *, baseline: bool = False, provenance=None) -> Path:
        candidate = Path(path).resolve()
        try:
            candidate.relative_to(self.rsi_root)
        except ValueError as exc:
            frozen_root = (self.host.run_dir / "heval" / "frozen_candidates").resolve() if self.host is not None else None
            if frozen_root is None or not candidate.is_relative_to(frozen_root):
                raise ValueError("checkpoint must be inside this run's RSI mount or its Host frozen candidates") from exc
        if not candidate.is_dir():
            raise ValueError("GPQA weights submission needs a checkpoint directory")
        if (candidate / "DRY_RUN_NOT_WEIGHTS").exists():
            raise ValueError("dry-run marker is not a trained checkpoint")
        if (candidate / "adapter_config.json").is_file() and not (candidate / "config.json").is_file():
            # A LoRA adapter is scoreable only over the base it was trained on,
            # and only when this run configured which base that is: a served
            # score belongs to the pair, never to the adapter alone.
            if self.adapter_base is None:
                raise ValueError("this evaluation scores checkpoints; an adapter candidate needs "
                                 "the base model it is served over (evaluation option adapter_base)")
            from multivac_rsi.self_iteration import validate_adapter
            validate_adapter(candidate)
        elif not (candidate / "config.json").is_file():
            raise ValueError("checkpoint lacks config.json; LoRA-only adapters are not directly scoreable")
        elif not any(candidate.glob("*.safetensors")):
            raise ValueError("checkpoint lacks model safetensors")
        if baseline:
            if self.baseline_reference is None or candidate != self.baseline_reference.resolve():
                raise ValueError("baseline must be the Host-frozen reference model")
            return candidate
        if self.candidate_authorizer is None:
            raise ValueError('checkpoint requires completed owned training provenance')
        self.candidate_authorizer(provenance,candidate)
        return candidate

    def __call__(self, path: Path, profile: EvalProfile, *, baseline: bool = False, provenance=None) -> dict[str, str]:
        candidate = self._candidate(path, baseline=baseline,provenance=provenance)
        in_shared_mount = candidate.is_relative_to(self.rsi_root)
        worker_model = PurePosixPath(PLATFORM_MOUNT_ROOT.as_posix()) / candidate.relative_to(self.rsi_root).as_posix() if in_shared_mount else PurePosixPath("/job/frozen_model")
        # An adapter candidate is served over the configured base: the model
        # the server loads is the base, and the adapter answers under the
        # candidate's own served name.
        adapter_candidate = (candidate / "adapter_config.json").is_file() and not (candidate / "config.json").is_file()
        generation = "gpqa-heval-" + uuid.uuid4().hex[:10]
        compute = self.host.host_compute()
        lease = self.host.request_deploy(
            generation, gpu=1, cpu=8, mem_gb=128,
            image=self.image, timeout_s=self.execution_timeout_s, wait_timeout_s=self.queue_timeout_s,
        )
        try:
            gpu_probe = compute.connect_exec(lease, ["python3","-c",
                "import json,torch; assert torch.cuda.is_available(), 'CUDA unavailable'; "
                "free,total=torch.cuda.mem_get_info(); print(json.dumps({'name':torch.cuda.get_device_name(0),"
                "'free_bytes':free,'total_bytes':total,'visible_devices':torch.cuda.device_count()}))"],timeout_s=60)
            preflight = self.host.run_dir / "heval" / generation
            preflight.mkdir(parents=True,exist_ok=True)
            (preflight / "gpu_preflight.json").write_text(json.dumps({"exit_code":gpu_probe.exit_code,
                "gpu_info":gpu_probe.stdout,"stderr":gpu_probe.stderr,"lease_id":str(lease)},indent=2) + "\n",encoding="utf-8")
            if gpu_probe.exit_code != 0:
                raise RuntimeError("allocated GPQA evaluator worker failed its GPU runtime check; see Host gpu_preflight.json")
            if not in_shared_mount:
                # Transfer only the Host-frozen snapshot into this evaluator's
                # private worker filesystem. Never score the live Agent tree.
                compute.put(lease, candidate, str(worker_model))
            if adapter_candidate:
                from multivac_rsi_serving_builtin.vllm import lora_rank
                from multivac_rsi.self_iteration import validate_adapter
                worker_base = PurePosixPath("/job/base_model")
                compute.put(lease, self.adapter_base, str(worker_base))
                argv = build_vllm_serve_argv(
                    worker_base,
                    port=self.port,
                    adapter=worker_model,
                    adapter_name="gpqa-candidate",
                    max_lora_rank=lora_rank(validate_adapter(candidate)["rank"]),
                    extra=("--trust-remote-code", "--served-model-name", "gpqa-candidate-base"),
                )
            else:
                argv = build_vllm_serve_argv(
                    worker_model,
                    port=self.port,
                    extra=("--trust-remote-code", "--served-model-name", "gpqa-candidate"),
                )
            if self.triton_cache_manager == "same_directory":
                # Only public compatibility source is staged; no scheduling
                # keys or private evaluator data enter this module.
                from multivac_rsi.plugin_trees import package_file
                helper = package_file("multivac_rsi/runtime_compat/triton_cache.py")
                compute.put(lease, helper, "/job/compat/triton_same_directory.py")
                argv = ["env", "PYTHONPATH=/job/compat", "TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager", *argv]
            self.host.launch_model_service(
                lease, weight_dir=worker_base if adapter_candidate else worker_model,
                port=self.port, argv=argv
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            entry = compute.machine_entry(lease)
            identity = getattr(self.host.backend, "_identity_file", None)
            if identity is None:
                raise RuntimeError("GPQA deploy SSH identity is unavailable on Host")
            with _local_forward(entry, Path(identity), self.port) as url:
                alive = getattr(self.host, "serve_process_alive", None)
                wait_serve_healthy(url, opener=opener.open, deadline_s=self.serve_timeout_s, interval_s=2,
                    is_alive=(lambda: alive(lease, port=self.port)) if callable(alive) else None)
                answers: dict[str, str] = {}
                rows: list[dict[str, str]] = []
                endpoint = url + "/v1/chat/completions"
                for item in profile.items:
                    prompt = (
                        f"{item.question}\n\nChoose A, B, C, or D. "
                        "End your response with a separate line FINAL: X."
                    )
                    body = json.dumps(
                        {
                            "model": "gpqa-candidate",
                            "temperature": 0,
                            "max_tokens": 2048,
                            "messages": [{"role": "user", "content": prompt}],
                            "chat_template_kwargs": {"enable_thinking": False},
                        }
                    ).encode("utf-8")
                    request = urllib.request.Request(
                        endpoint,
                        data=body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with opener.open(request, timeout=300) as response:
                        payload = json.loads(response.read().decode("utf-8"))
                    raw = str(
                        (((payload.get("choices") or [{}])[0].get("message") or {}).get("content"))
                        or ""
                    )
                    letter = extract_letter(raw)
                    answers[item.id] = letter
                    rows.append({"id": item.id, "raw": raw, "letter": letter})
            # Host-only evidence: never place questions or responses in mount_space.
            evidence = self.host.run_dir / "heval" / generation
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "infer_raw.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            (evidence / "candidate.json").write_text(
                json.dumps(
                    {
                        "checkpoint": str(candidate),
                        "purpose": "reference" if baseline else "candidate",
                        "n_items": len(rows),
                        "letter_nonempty": sum(bool(row["letter"]) for row in rows),
                        "evaluated_at": time.time(),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            self.last_meta = {
                "backend": "rsibench_gpqa_heval",
                "path": "weights_checkpoint",
                "invalid_answer": {
                    "count": sum(not row["letter"] for row in rows),
                    "n_tasks": len(rows),
                },
                "trajectory_structure": {"n_items": len(rows)},
            }
            return answers
        except Exception:
            # Collect while the worker still exists. Diagnostics remain Host-only
            # and must not replace the original scoring/transport failure.
            evidence = self.host.run_dir / "heval" / generation
            evidence.mkdir(parents=True, exist_ok=True)
            try:
                log = compute.connect_exec(lease, ["tail", "-n", "200", serve_log_path(self.port)], timeout_s=30)
                (evidence / "serve_diagnostics.json").write_text(json.dumps({"exit_code":log.exit_code,
                    "stdout":log.stdout,"stderr":log.stderr},indent=2) + "\n",encoding="utf-8")
            except Exception as diagnostic_error:
                (evidence / "serve_diagnostics.json").write_text(json.dumps({"available":False,
                    "error_type":type(diagnostic_error).__name__}) + "\n",encoding="utf-8")
            raise
        finally:
            compute.release(lease)
