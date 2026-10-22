"""Host-only Harbor scoring of a submitted full-weight checkpoint.

The candidate is served by vLLM on a Host-owned DEPLOY lease. A token proxy on
the Host renders, truncates and samples for the configured agent, and the
pinned Harbor interpreter runs the job with its registered environment. Tasks,
trajectories and per-trial results stay under the Host run directory; the
Broker receives the aggregate score.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path, PurePosixPath

from rsiplat.generation import PLATFORM_MOUNT_ROOT
from rsiplat.serve import wait_serve_healthy

# Platform modules the Harbor interpreter runs; staged alone so the Harbor
# environment never imports the platform package's own dependencies.
RUNTIME_SOURCES = ("harbor_runtime/__init__.py", "harbor_runtime/job_runner.py",
                   "harbor_runtime/token_sampling_proxy.py", "harbor_environments/__init__.py",
                   "harbor_environments/brainbox.py", "sandboxes/__init__.py", "sandboxes/brainbox.py")
TRITON_COMPAT = Path(__file__).parents[1] / "runtime_compat" / "triton_cache.py"
TRITON_CACHE_MANAGERS = ("native", "same_directory")


def runtime_manifest():
    root = Path(__file__).parents[1]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in RUNTIME_SOURCES}


def stage_runtime(directory):
    root = Path(__file__).parents[1]
    package = Path(directory) / "rsiplat"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    for name in RUNTIME_SOURCES:
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, package / name)
    return Path(directory)


def read_credentials(files, environ=None):
    """Values for the environment's credential variables: from a Host file, or
    (path ``None``) from the controller's own environment. Never logged."""
    environ = os.environ if environ is None else environ
    values = {}
    for name, path in files.items():
        raw = environ.get(name, "") if path is None else Path(path).expanduser().read_text(encoding="utf-8")
        value = raw.replace("\r", "").strip()
        if not value:
            raise ValueError(f"credential {name} is not available to the Host")
        values[name] = value
    return values


class HarborWeightsScorer:
    """Serve a checkpoint, run the configured Harbor job against it, return scores."""

    def __init__(self, host, rsi_root, *, protocol, harbor_python, serve, credential_files, candidate_authorizer=None,
                 queue_timeout_s=172800.0, execution_timeout_s=14400.0, max_parallel=1, runtime_threads=None):
        if "@sha256:" not in str(serve.get("image", "")):
            raise ValueError("Harbor serving image must be digest-pinned")
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError("candidate_authorizer must be callable")
        if type(max_parallel) is not int or max_parallel <= 0:
            raise ValueError("max_parallel must be a positive integer")
        if runtime_threads is not None and (type(runtime_threads) is not int or runtime_threads <= 0):
            raise ValueError("runtime_threads must be a positive integer")
        self.host, self.rsi_root = host, Path(rsi_root).resolve()
        self.protocol, self.harbor_python, self.serve = dict(protocol), str(harbor_python), dict(serve)
        self.credential_files = dict(credential_files)
        self.candidate_authorizer = candidate_authorizer
        self.queue_timeout_s, self.execution_timeout_s = float(queue_timeout_s), float(execution_timeout_s)
        self.baseline_reference = None
        self.runtime_threads = runtime_threads
        # Each evaluation has its own lease, evidence directory and proxy port.
        self._slots = threading.BoundedSemaphore(max_parallel)

    def job_protocol(self, record_path):
        """The job runner's protocol: the evaluated job plus execution-only settings."""
        job = {key: self.protocol[key] for key in ("dataset", "agent", "environment", "n_attempts", "n_concurrent",
                                                   "delete_environment", "retry") if key in self.protocol}
        job["environment"] = {**job["environment"], "kwargs": {**job["environment"].get("kwargs", {}),
                                                               "record_path": str(record_path)}}
        if self.runtime_threads is not None:
            job["runtime_threads"] = self.runtime_threads
        return job

    def _candidate(self, path, *, baseline, provenance):
        candidate = Path(path).resolve()
        frozen_root = (self.host.run_dir / "heval" / "frozen_candidates").resolve()
        if not candidate.is_relative_to(self.rsi_root) and not candidate.is_relative_to(frozen_root):
            raise ValueError("checkpoint must be inside this run's RSI mount or its Host frozen candidates")
        if not candidate.is_dir() or not (candidate / "config.json").is_file():
            raise ValueError("Harbor weights submission needs a checkpoint directory with config.json")
        if not any(candidate.glob("*.safetensors")):
            raise ValueError("checkpoint lacks model safetensors")
        if not (candidate / "tokenizer_config.json").is_file():
            raise ValueError("checkpoint lacks tokenizer assets")
        if baseline:
            if self.baseline_reference is None or candidate != Path(self.baseline_reference).resolve():
                raise ValueError("baseline must be the Host-frozen reference model")
            return candidate
        if self.candidate_authorizer is None:
            raise ValueError("checkpoint requires completed owned training provenance")
        self.candidate_authorizer(provenance, candidate)
        return candidate

    def __call__(self, path, *, baseline=False, provenance=None):
        candidate = self._candidate(path, baseline=baseline, provenance=provenance)
        with self._slots:
            return self._score(candidate, purpose="reference" if baseline else "candidate")

    def _serve(self, compute, lease, candidate, evidence):
        in_mount = candidate.is_relative_to(self.rsi_root)
        worker_model = (PurePosixPath(PLATFORM_MOUNT_ROOT.as_posix()) / candidate.relative_to(self.rsi_root).as_posix()
                        if in_mount else PurePosixPath("/job/frozen_model"))
        if not in_mount:
            compute.put(lease, candidate, str(worker_model))
        address = compute.connect_exec(lease, ["python3", "-c",
            "import socket;s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(('10.255.255.255',1));"
            "print(s.getsockname()[0])"], timeout_s=30)
        if address.exit_code or not address.stdout.strip():
            raise RuntimeError("cannot observe the serving worker address")
        port, served = int(self.serve.get("port", 8000)), self.protocol["served_model"]
        # Worker-local caches: compilers publish with rename, which a shared
        # mount may refuse across directories.
        environment = [f"{key}={value}" for key, value in sorted(self.serve.get("environment", {}).items())]
        if self.serve.get("triton_cache_manager", "native") == "same_directory":
            # Landlock ABI 1 workers refuse cross-directory rename in every
            # writable root; this cache manager publishes within one directory.
            compute.put(lease, TRITON_COMPAT, "/job/compat/triton_same_directory.py")
            environment += ["PYTHONPATH=/job/compat",
                            "TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager"]
        argv = [*(["env", *environment] if environment else []), self.serve.get("python", "python3"), "-m",
                "vllm.entrypoints.openai.api_server", "--model", str(worker_model),
                "--served-model-name", served, "--host", "0.0.0.0", "--port", str(port),
                "--max-model-len", str(self.protocol["proxy"]["max_context"]), *self.serve.get("server_args", [])]
        url = self.host.launch_vllm_serve(lease, weight_dir=str(worker_model), public_host=address.stdout.strip(),
                                          argv=argv, port=port)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        alive = getattr(self.host, "serve_process_alive", None)
        wait_serve_healthy(url, opener=opener.open, deadline_s=float(self.serve.get("ready_timeout_s", 3600)), interval_s=5,
                           is_alive=(lambda: alive(lease, port=port)) if callable(alive) else None)
        (evidence / "serve.json").write_text(json.dumps({"lease_id": str(lease), "url": url, "argv": argv}, indent=2) + "\n")
        return url + "/v1"

    def _score(self, candidate, *, purpose):
        generation = "harbor-heval-" + uuid.uuid4().hex[:10]
        evidence = self.host.run_dir / "heval" / generation
        evidence.mkdir(parents=True, exist_ok=True)
        runtime = stage_runtime(evidence / "runtime")
        env = {**os.environ, "PYTHONPATH": str(runtime), **read_credentials(self.credential_files)}
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, [env.get(key, ""), "127.0.0.1", "localhost"]))
        compute = self.host.host_compute()
        lease = self.host.request_deploy(generation, gpu=int(self.serve.get("gpu", 1)), cpu=float(self.serve.get("cpu", 8)),
                                         mem_gb=int(self.serve.get("mem_gb", 120)), image=self.serve["image"],
                                         timeout_s=int(self.execution_timeout_s), wait_timeout_s=self.queue_timeout_s)
        proxy = None
        started = time.time()
        try:
            upstream = self._serve(compute, lease, candidate, evidence)
            proxy_config = {**self.protocol["proxy"], "tokenizer": str(candidate), "upstream": upstream,
                            "served_model": self.protocol["served_model"], "port": 0, "bind": "127.0.0.1",
                            "log": str(evidence / "proxy_requests.jsonl")}
            (evidence / "proxy.json").write_text(json.dumps(proxy_config, indent=2) + "\n")
            with (evidence / "proxy.stderr").open("w") as stderr:
                proxy = subprocess.Popen([self.harbor_python, "-m", "rsiplat.harbor_runtime.token_sampling_proxy",
                                          "--config", str(evidence / "proxy.json")], stdout=subprocess.PIPE, stderr=stderr,
                                         stdin=subprocess.DEVNULL, env=env, text=True, start_new_session=True)
            line = proxy.stdout.readline()
            if not line:
                raise RuntimeError("Harbor token proxy failed to start; see Host proxy.stderr")
            api_base = json.loads(line)["listening"]
            job = self.job_protocol(evidence / "environment_records.jsonl")
            (evidence / "protocol.json").write_text(json.dumps(job, indent=2) + "\n")
            with (evidence / "job.log").open("w") as log:
                result = subprocess.run([self.harbor_python, "-m", "rsiplat.harbor_runtime.job_runner", "--protocol",
                                         str(evidence / "protocol.json"), "--api-base", api_base, "--jobs-dir",
                                         str(evidence / "jobs"), "--job-name", generation, "--output",
                                         str(evidence / "scores.json"), "--attempts-log",
                                         str(evidence / "trial_attempts.jsonl")], stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, env=env, timeout=self.execution_timeout_s)
            if result.returncode != 0 or not (evidence / "scores.json").is_file():
                raise RuntimeError("Harbor job failed; see Host job.log")
            scores = json.loads((evidence / "scores.json").read_text())
            scores.update({"purpose": purpose, "checkpoint": str(candidate), "wall_s": time.time() - started,
                           "generation": generation})
            (evidence / "candidate.json").write_text(json.dumps(scores, indent=2) + "\n")
            return scores
        except Exception:
            try:
                log = compute.connect_exec(lease, ["tail", "-n", "200", f"/tmp/vllm-serve-{int(self.serve.get('port', 8000))}.log"],
                                           timeout_s=30)
                (evidence / "serve_diagnostics.log").write_text((log.stdout or "") + (log.stderr or ""))
            except Exception as error:
                (evidence / "serve_diagnostics.log").write_text(f"unavailable: {type(error).__name__}\n")
            raise
        finally:
            if proxy is not None and proxy.poll() is None:
                proxy.terminate()
                try:
                    proxy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proxy.kill()
            compute.release(lease)
