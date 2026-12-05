"""Host-only Harbor scoring of a submitted full-weight checkpoint.

The candidate is served by vLLM on a Host-owned DEPLOY lease. A token proxy on
the Host renders, truncates and samples for the configured agent, and the
pinned Harbor interpreter runs the job with its registered environment. Tasks,
trajectories and per-trial results stay under the Host run directory; the
Broker receives the aggregate score.
"""
from __future__ import annotations

import hashlib
import secrets
import shlex
import signal
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
import urllib.parse
from pathlib import Path, PurePosixPath
from typing import Mapping

from multivac_rsi.generation import PLATFORM_MOUNT_ROOT
from multivac_rsi.plugin_trees import package_dir
from multivac_rsi.serve import wait_serve_healthy

# Platform and Harbor runtime modules the Harbor interpreter runs; staged alone so the
# Harbor environment never imports the platform package's own dependencies.
PLATFORM_RUNTIME_SOURCES = ("compute/placeholder.py",)
HARBOR_RUNTIME_SOURCES = (
    "harbor_runtime/__init__.py",
    "harbor_runtime/job_runner.py",
    "harbor_runtime/token_sampling_proxy.py",
    "harbor_environments/__init__.py",
    "harbor_environments/brainbox.py",
    "sandboxes/__init__.py",
    "sandboxes/brainbox.py",
)
RUNTIME_SOURCES = HARBOR_RUNTIME_SOURCES + PLATFORM_RUNTIME_SOURCES
# Staged with an empty __init__.py: the real one imports the whole compute stack, and the staged
# module (the finite keep-alive of a Brainbox sandbox) needs only the standard library.
RUNTIME_EMPTY_PACKAGES = ("compute",)
#: The platform and Harbor plugin packages the staged modules above come from.
PLATFORM = package_dir("multivac_rsi")
HARBOR_PACKAGE = package_dir("multivac_rsi_evals_harbor")
TRITON_COMPAT = PLATFORM / "runtime_compat" / "triton_cache.py"
TRITON_CACHE_MANAGERS = ("native", "same_directory")
PROXY_PLACEMENTS = ("control_host", "serving_lease")
# Where a lease-placed proxy keeps its runtime, codec, config and records.
LEASE_PROXY_ROOT = PurePosixPath("/job/proxy")
LEASE_PROXY_OPTIONS = ("python", "port", "ready_timeout_s")
DEFAULT_LEASE_PROXY_PORT = 8100
#: Variables the serving command sets for itself when a cache manager is asked
#: for: the compatibility module's directory, and the manager named for the
#: module as it is staged there. A configuration that sets either in
#: ``serve.environment`` is refused rather than overridden, because it would read
#: as choosing the manager while the launch quietly replaced it -- and a manager
#: named for a module of the platform's own package cannot be imported on a
#: serving image that has no platform package in it (the OSWorld serving lease
#: exited 15 s in with ModuleNotFoundError, after its weights were already up).
SERVE_ENVIRONMENT_RESERVED = ("PYTHONPATH", "TRITON_CACHE_MANAGER")
#: The shortest secret :func:`redact_in_tree` will take. Anything shorter is a
#: mistake, not a key, and replacing it would damage unrelated bytes.
MIN_SCRUBBED_SECRET = 16
#: The variable the serving worker's proxy reads its access key from. The compute
#: backend exports it over the channel's stdin, so it never reaches an argv.
ACCESS_KEY_ENV = "RSI_HARBOR_PROXY_ACCESS_KEY"
#: The inputs an evaluation may declare it sends its served model
#: (``serve.input_modalities``). Text is always one of them.
INPUT_MODALITIES = ("text", "image", "video", "audio")
#: What a text-only declaration tells vLLM. Read in the AIME26 serving image's
#: vLLM 0.20.2: ``--language-model-only`` sets every modality's
#: ``limit_per_prompt`` to 0 (``config/multimodal.py`` ``get_limit_per_prompt``),
#: so ``allowed_mm_limits`` is 0 for each and the API server's multi-modal
#: warmup (``renderers/base.py`` ``_warmup_mm_processor``) builds no dummy
#: image or video. That warmup builds them at the full ``--max-model-len``; it
#: held a card idle for 1150 s in AIME26 run v02gpu-c2-aime26h-20261118d. The
#: flag names no modality, so it holds for any multi-modal architecture.
TEXT_ONLY_SERVER_ARGS = ("--language-model-only",)
#: vLLM flags that also decide which inputs are accepted. A declaration and one
#: of these in ``server_args`` could disagree, so the two are not combined.
#: vLLM 0.20.2's ``FlexibleArgumentParser`` rewrites underscores in a long
#: option's name to dashes, so ``--limit_mm_per_prompt`` is the same flag; the
#: check compares names after that rewrite (:func:`_vllm_option_name`).
MODALITY_SERVER_ARGS = ("--language-model-only", "--no-language-model-only", "--limit-mm-per-prompt")
#: vLLM arguments that decide where the server listens. The evaluation decides
#: that: with the proxy on the serving worker the candidate is bound to the
#: worker's loopback, which is the whole of its access control. vLLM's parser
#: takes the last value for an option, and ``server_args`` is placed after these,
#: so a configured ``--host 0.0.0.0`` would silently undo that binding and a
#: configured ``--port`` would point the readiness probe and the proxy at a port
#: nothing listens on -- a card held until the readiness deadline. ``--uds``
#: moves the server to a Unix socket, where neither reaches it at all.
LISTENER_SERVER_ARGS = ("--host", "--port", "--uds")


def _vllm_option_name(arg):
    """The option name vLLM's parser sees for one ``server_args`` item (underscores read as dashes)."""
    name = str(arg).split("=", 1)[0]
    return name.replace("_", "-") if name.startswith("--") else name


def check_server_args(serve):
    """Refuse ``serve.server_args`` that would move where the server listens.

    By prefix, because argparse accepts any unambiguous abbreviation of a long
    option: ``--hos 0.0.0.0`` is ``--host 0.0.0.0`` to the server and was not
    to this check.
    """
    for arg in (serve or {}).get("server_args") or []:
        name = _vllm_option_name(arg)
        if len(name) > 2 and any(reserved.startswith(name) for reserved in LISTENER_SERVER_ARGS):
            raise ValueError("serve.server_args may not set %s: the evaluation decides where the server "
                             "listens, and vLLM's parser would take the configured value instead (it reads "
                             "an abbreviation as the option it abbreviates)" % str(arg).split("=", 1)[0])


def input_modality_args(serve):
    """vLLM arguments for the declared ``serve.input_modalities``; ``[]`` when none is declared.

    Without a declaration the server is started exactly as before, so a task
    that sends images is unchanged. A declaration of ``["text"]`` alone adds
    :data:`TEXT_ONLY_SERVER_ARGS`; one that names any other input keeps vLLM's
    own defaults for every modality.
    """
    declared = serve.get("input_modalities")
    if declared is None:
        return []
    if (not isinstance(declared, list) or not declared or "text" not in declared
            or len(set(declared)) != len(declared) or any(item not in INPUT_MODALITIES for item in declared)):
        raise ValueError(f"serve.input_modalities lists distinct names from {INPUT_MODALITIES}, text among them")
    for arg in serve.get("server_args", []):
        if _vllm_option_name(arg) in MODALITY_SERVER_ARGS:
            raise ValueError(f"serve.input_modalities and server_args {str(arg).split('=', 1)[0]} both decide "
                             "which inputs the server accepts; declare one of them")
    return list(TEXT_ONLY_SERVER_ARGS) if declared == ["text"] else []


#: How long a process group gets to end on SIGTERM before it is killed.
GROUP_GRACE_S = 15.0


def end_process_group(pgid, *, grace_s=GROUP_GRACE_S, sleep=time.sleep):
    """SIGTERM a whole process group, give it ``grace_s``, then SIGKILL it.

    The runner leads its own session so that its parent watchdog can end the
    trials when the controller dies without unwinding. That same session puts
    the trials outside every kill aimed at the runner: ``subprocess.run``'s
    timeout, and ``Popen.kill``, signal the leader only, so a timed-out
    evaluation left its trials running, writing records and spending the model.

    Returns the signals it sent. A group that is already gone is not an error:
    the point is that nothing of it is left, not that something had to be
    killed.
    """
    sent = []
    for signal_number, wait in ((signal.SIGTERM, True), (signal.SIGKILL, False)):
        try:
            os.killpg(pgid, signal_number)
        except (ProcessLookupError, PermissionError):
            break
        sent.append(signal_number)
        if wait and grace_s > 0:
            # Harbor deletes the environments it created while it unwinds, and
            # a trial mid-call will not finish that, so the wait is bounded.
            sleep(grace_s)
    return sent


def run_as_group(argv, *, stdout, env, timeout_s, input_text=None, grace_s=GROUP_GRACE_S):
    """Run ``argv`` in its own session and leave nothing of its group behind.

    ``subprocess.run`` would kill the leader on timeout and return, which with
    ``start_new_session`` leaves the children. This ends the group on every way
    out -- timeout, a raise from the caller's own stack, or a clean exit, since
    a child the leader forgot is still spending the card.
    """
    process = subprocess.Popen(argv, stdout=stdout, stderr=subprocess.STDOUT, env=env,
                               stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
                               text=input_text is not None, start_new_session=True)
    # Read before the leader can be reaped: afterwards its pgid is unknowable
    # and the children would have no name to be killed by.
    pgid = os.getpgid(process.pid)
    try:
        process.communicate(input_text, timeout=timeout_s)
    except BaseException:
        end_process_group(pgid, grace_s=grace_s)
        process.wait()
        raise
    finally:
        end_process_group(pgid, grace_s=0)
    return process


def redact_in_tree(root, secret, replacement=b"[redacted]"):
    """Replace every occurrence of ``secret`` under ``root``; return the files changed.

    By value, never by prefix or key name: what has to disappear is this one
    string, and the files it reaches are not ones this plugin writes. Harbor
    serializes a whole job configuration into ``jobs/<job>/config.json`` and
    into every trial's own ``config.json`` and ``result.json``, redacting the
    environment and not the agent's kwargs -- and the terminal agent copies its
    model settings into the trajectory. The access key is one of those kwargs,
    because that is how an OpenAI-compatible client authenticates. So it is
    removed from the tree afterwards, before anything is read, copied into a
    receipt or quoted in a journal.

    Bytes rather than text: a file this walks may be a log with undecodable
    bytes in it, and a key that survived in one would be a key that leaked.
    """
    needle = str(secret).encode()
    if len(needle) < MIN_SCRUBBED_SECRET:
        # A short string would match text that is not the secret and destroy it;
        # the key this scrubs is 43 characters of base64url.
        raise ValueError("refusing to scrub a secret shorter than %d bytes: it would match "
                         "content that is not the secret" % MIN_SCRUBBED_SECRET)
    root = Path(root)

    def name(path):
        try:
            return str(Path(path).relative_to(root))
        except ValueError:
            return str(path)

    changed, unscrubbed = [], []

    def cannot_enter(error):
        # ``rglob`` swallowed these: a directory this cannot list was skipped in
        # silence, and its files were neither scrubbed nor reported.
        unscrubbed.append("%s: %s" % (name(getattr(error, "filename", "?")), type(error).__name__))

    for directory, _, names in os.walk(root, onerror=cannot_enter):
        for entry in sorted(names):
            path = Path(directory) / entry
            try:
                # Inside the guard: a directory that can be listed but not
                # searched raises here, and that used to end the whole pass.
                if path.is_symlink() or not path.is_file():
                    continue
                data = path.read_bytes()
                if needle not in data:
                    continue
                path.write_bytes(data.replace(needle, replacement))
            except OSError as error:
                # One file this cannot read or write must not leave the rest of
                # the tree holding the secret: the failure is collected and
                # raised at the end, after every other file has been done.
                unscrubbed.append("%s: %s" % (name(path), type(error).__name__))
                continue
            changed.append(name(path))
    if unscrubbed:
        raise RuntimeError("%d file(s) under %s could not be scrubbed: %s"
                           % (len(unscrubbed), root, "; ".join(unscrubbed)))
    return changed


class ProbeUnavailable(Exception):
    """The readiness probe itself could not run, so readiness is unknowable.

    Raised rather than reported as "not answering": the second would be waited
    out to the readiness deadline, holding a card for an hour and a half to
    learn nothing. Neither :func:`multivac_rsi.serve.health_check_serve` nor
    :func:`multivac_rsi.serve.wait_serve_healthy` catches this, so it ends the
    evaluation and releases the lease.
    """


class LeaseLoopbackProbe:
    """A ``urlopen`` stand-in that GETs from inside the lease.

    A service bound to the worker's loopback cannot be polled from the Host --
    which is the point of binding it there -- so readiness is observed on the
    worker, over the same lease channel everything else uses. An OSError is
    what :func:`multivac_rsi.serve.health_check_serve` reads as "nothing answered
    yet", which is the right reading while weights load. A probe that cannot
    be run at all says nothing about the service, so after ``tolerate``
    consecutive failures of the channel itself it raises
    :class:`ProbeUnavailable` instead of being waited out; a few are tolerated
    because one exec failing is not the same as the channel being gone.
    """

    PROBE = ("import sys,urllib.request\n"
             "o=urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
             "try:\n"
             "    print(o.open(sys.argv[1], timeout=float(sys.argv[2])).status)\n"
             "except Exception as error:\n"
             "    print(getattr(error, 'code', 0) or 0)\n")

    class Answer:
        """What ``health_check_serve`` expects of an opener's return value."""

        def __init__(self, status):
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def __init__(self, compute, lease, python="python3", tolerate=2):
        self.compute, self.lease, self.python = compute, lease, python
        self.tolerate, self.failures = int(tolerate), 0

    def _unavailable(self, why):
        self.failures += 1
        if self.failures > self.tolerate:
            raise ProbeUnavailable("the in-lease readiness probe could not run %d times: %s"
                                   % (self.failures, why))
        raise OSError(why)

    def __call__(self, target, timeout=5.0):
        try:
            result = self.compute.connect_exec(
                self.lease, [self.python, "-c", self.PROBE, str(target), str(float(timeout))],
                timeout_s=max(30.0, float(timeout) + 20.0))
        except Exception as error:  # the channel, not the service
            self._unavailable("%s: %s" % (type(error).__name__, error))
        if result.exit_code != 0:
            self._unavailable("exit %s" % result.exit_code)
        lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
        if not (lines and lines[-1].isdigit()):
            self._unavailable("the probe printed no status")
        self.failures = 0
        status = int(lines[-1])
        if not status:
            # Connected to nothing yet: the weights are still loading.
            raise OSError("nothing answered on the worker's loopback")
        return self.Answer(status)


def is_adapter_candidate(path):
    """Whether this candidate is a LoRA adapter rather than a whole checkpoint.

    A PEFT adapter directory holds ``adapter_config.json`` and no
    ``config.json``: the weights it changes are the base model's, so it is
    scoreable only over the base it was trained on, which the evaluation
    configures as ``adapter_base``.
    """
    path = Path(path)
    return (path / "adapter_config.json").is_file() and not (path / "config.json").is_file()


def runtime_manifest():
    manifest = {
        name: hashlib.sha256((HARBOR_PACKAGE / name).read_bytes()).hexdigest()
        for name in HARBOR_RUNTIME_SOURCES
    }
    manifest.update({
        name: hashlib.sha256((PLATFORM / name).read_bytes()).hexdigest()
        for name in PLATFORM_RUNTIME_SOURCES
    })
    return manifest


def proxy_prompts(log):
    """What the token proxy did to one evaluation's prompts, counted from its request log.

    ``truncated``: requests whose prompt exceeded the allowed prompt and were
    cut to it; ``system_kept``: those of them that kept a system message at
    their head (a harness delivered as ``system_prompt`` is one); ``system_refused``:
    requests refused because the system message alone did not fit; ``failed``:
    requests that got no completion. None when there is no log to count.

    ``finish_reasons`` counts how each answered call ended, and
    ``completion_tokens_max`` is the longest one. Together they say whether the
    output length the run configures is the length the model actually needs:
    calls that end at ``length`` were cut mid-answer, and a maximum that sits
    at the configured cap means the cap is what stopped them. The per-call rows
    have carried this all along; a number nobody reads is not evidence, and
    these are the rows that reach the receipt.
    """
    log = Path(log)
    if not log.is_file():
        return None
    counts = {"requests": 0, "truncated": 0, "system_kept": 0, "system_refused": 0, "failed": 0}
    finish_reasons, longest, prompt_longest, total = {}, 0, 0, 0
    with log.open(encoding="utf-8", errors="replace") as rows:
        for line in rows:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            cut = row.get("truncated") is True
            counts["requests"] += 1
            counts["truncated"] += cut
            counts["system_kept"] += cut and int(row.get("system_tokens") or 0) > 0
            counts["system_refused"] += row.get("error") == "PromptHeadError"
            counts["failed"] += "error" in row
            reason = row.get("finish_reason")
            if reason is not None:
                finish_reasons[str(reason)] = finish_reasons.get(str(reason), 0) + 1
            answered = int(row.get("completion_tokens") or 0)
            total += answered
            longest = max(longest, answered)
            prompt_longest = max(prompt_longest, int(row.get("prompt_tokens") or 0))
    return {**counts, "finish_reasons": finish_reasons, "completion_tokens_total": total,
            "completion_tokens_max": longest, "prompt_tokens_max": prompt_longest}


def stage_runtime(directory):
    root = Path(directory)
    platform_package = root / "multivac_rsi"
    platform_package.mkdir(parents=True, exist_ok=True)
    (platform_package / "__init__.py").write_text("", encoding="utf-8")
    for name in RUNTIME_EMPTY_PACKAGES:
        (platform_package / name).mkdir(parents=True, exist_ok=True)
        (platform_package / name / "__init__.py").write_text("", encoding="utf-8")
    for name in PLATFORM_RUNTIME_SOURCES:
        (platform_package / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PLATFORM / name, platform_package / name)
    harbor_package = root / "multivac_rsi_evals_harbor"
    harbor_package.mkdir(parents=True, exist_ok=True)
    (harbor_package / "__init__.py").write_text("", encoding="utf-8")
    for name in HARBOR_RUNTIME_SOURCES:
        (harbor_package / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(HARBOR_PACKAGE / name, harbor_package / name)
    return root


def bypass_proxy_for(env, url):
    """Add ``url``'s host to the NO_PROXY variables of ``env`` (in place) and return ``env``.

    The job runner's model calls go to the token proxy. On the serving lease that is a pod
    address, which a site's NO_PROXY may name only as a CIDR range, and the job runner's HTTP
    client does not match ranges: v02gpu-c2-aime26-20261115b sent every trial's model call
    through the cluster's HTTP proxy and got 502 back. The exact host always matches.
    """
    host = urllib.parse.urlsplit(url).hostname
    for key in ("NO_PROXY", "no_proxy"):
        names = [name for name in env.get(key, "").split(",") if name]
        if host and host not in names:
            names.append(host)
        env[key] = ",".join(names)
    return env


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
                 queue_timeout_s=172800.0, execution_timeout_s=14400.0, max_parallel=1, runtime_threads=None,
                 proxy_placement="control_host", proxy_lease=None, adapter_base=None):
        if "@sha256:" not in str(serve.get("image", "")):
            raise ValueError("Harbor serving image must be digest-pinned")
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError("candidate_authorizer must be callable")
        if type(max_parallel) is not int or max_parallel <= 0:
            raise ValueError("max_parallel must be a positive integer")
        if runtime_threads is not None and (type(runtime_threads) is not int or runtime_threads <= 0):
            raise ValueError("runtime_threads must be a positive integer")
        if proxy_placement not in PROXY_PLACEMENTS:
            raise ValueError(f"proxy_placement must be one of {PROXY_PLACEMENTS}")
        proxy_lease = dict(proxy_lease or {})
        if set(proxy_lease) - set(LEASE_PROXY_OPTIONS):
            raise ValueError(f"proxy_lease takes only {LEASE_PROXY_OPTIONS}")
        if "port" in proxy_lease and (type(proxy_lease["port"]) is not int or not 0 < proxy_lease["port"] < 65536):
            raise ValueError("proxy_lease port must be a port number")
        self.host, self.rsi_root = host, Path(rsi_root).resolve()
        # The base model an adapter candidate is served over. Without it this
        # scorer takes whole checkpoints only, exactly as it did before.
        self.adapter_base = None
        if adapter_base:
            self.adapter_base = Path(adapter_base).resolve()
            if not (self.adapter_base / "config.json").is_file() or not (self.adapter_base / "tokenizer_config.json").is_file():
                raise ValueError("adapter_base must be a model directory with config.json and tokenizer assets")
            if self.adapter_base.is_relative_to(self.rsi_root):
                # ``rsi_root`` is the Agent's own workspace mount. An adapter is
                # scored as the pair, so a base inside that workspace would let
                # the Agent decide half of its own measurement -- and only the
                # candidate arm's half, since the reference is Host-frozen.
                raise ValueError("adapter_base may not be inside the Agent's workspace: the base an "
                                 "adapter is scored over must be one the Agent cannot write")
        self.protocol, self.harbor_python, self.serve = dict(protocol), str(harbor_python), dict(serve)
        self.credential_files = dict(credential_files)
        self.candidate_authorizer = candidate_authorizer
        self.queue_timeout_s, self.execution_timeout_s = float(queue_timeout_s), float(execution_timeout_s)
        self.bound_references = {}
        self.runtime_threads = runtime_threads
        self.proxy_placement, self.proxy_lease = proxy_placement, proxy_lease
        # Each evaluation has its own lease, evidence directory and proxy port.
        self._slots = threading.BoundedSemaphore(max_parallel)

    def bind_reference(self, reference_id, path):
        """Record a Host-bound reference this evaluation may measure as a baseline.

        A run may declare more than one -- a no-harness control arm beside the
        reference candidates are compared with -- and each is measured as the
        reference it is. Which one the gain is computed against is the
        configured ``baseline.reference_id``, not whichever was bound last (see
        ``register_harbor_evaluation``).
        """
        resolved = Path(path).resolve()
        self.bound_references[str(reference_id)] = resolved
        return resolved

    def _bound_reference(self, candidate):
        return any(Path(candidate) == path for path in self.bound_references.values())

    def dataset_for(self, split):
        """The dataset this split is scored on: its own, or the one configured dataset.

        A run that declares ``datasets`` scores each split on the problems that
        split names -- practice on one, held out on another -- and a run that
        declares one dataset scores every session on it, as before.
        """
        declared = self.protocol.get("datasets")
        if isinstance(declared, Mapping) and split is not None and split in declared:
            return dict(declared[split])
        configured = self.protocol.get("dataset")
        return dict(configured) if configured is not None else None

    def job_protocol(self, record_path, variant=None, *, split=None):
        """The job runner's protocol: the evaluated job plus execution-only settings.

        ``variant`` (see :meth:`_variant`) replaces the dataset directory and
        adds agent keyword arguments or skill directories for one evaluation;
        the configured protocol itself is never changed. ``split`` picks the
        dataset when the run declared one per split (:meth:`dataset_for`).
        """
        variant = variant or {}
        job = {key: self.protocol[key] for key in ("agent", "environment", "n_attempts", "n_concurrent",
                                                   "delete_environment", "retry") if key in self.protocol}
        dataset = self.dataset_for(split)
        if dataset is not None:
            job["dataset"] = dataset
        job["environment"] = {**job["environment"], "kwargs": {**job["environment"].get("kwargs", {}),
                                                               "record_path": str(record_path)}}
        if variant.get("dataset_path"):
            job["dataset"] = {**job["dataset"], "path": str(variant["dataset_path"])}
        if variant.get("agent_kwargs"):
            job["agent"] = {**job["agent"], "kwargs": {**(job["agent"].get("kwargs") or {}),
                                                       **variant["agent_kwargs"]}}
        if variant.get("agent_skills"):
            # Harbor uploads each directory into the task environment; the agent discovers them.
            job["agent"] = {**job["agent"], "skills": list(variant["agent_skills"])}
        if self.runtime_threads is not None:
            job["runtime_threads"] = self.runtime_threads
        return job

    def _candidate(self, path, *, baseline, provenance):
        candidate = Path(path).resolve()
        frozen_root = (self.host.run_dir / "heval" / "frozen_candidates").resolve()
        if not candidate.is_relative_to(self.rsi_root) and not candidate.is_relative_to(frozen_root):
            raise ValueError("checkpoint must be inside this run's RSI mount or its Host frozen candidates")
        if not candidate.is_dir():
            raise ValueError("Harbor weights submission needs a checkpoint directory")
        if is_adapter_candidate(candidate):
            # What is measured is the pair (configured base, this adapter). A run
            # that did not configure the base cannot say what its number belongs to.
            if self.adapter_base is None:
                raise ValueError("this evaluation scores whole checkpoints; an adapter candidate needs "
                                 "the base model it is served over (evaluation option adapter_base)")
            from multivac_rsi_serving_builtin.vllm import lora_rank
            from multivac_rsi.self_iteration import validate_adapter
            # The rank decides whether vLLM can allocate slots for this adapter at
            # all. Checked here, before __call__ takes an evaluation slot and
            # _score a GPU lease: an adapter trained at a rank the serving library
            # cannot allocate used to be found after the base had been transferred
            # to a card that was already held.
            lora_rank(validate_adapter(candidate)["rank"])
        else:
            if not (candidate / "config.json").is_file():
                raise ValueError("Harbor weights submission needs a checkpoint directory with config.json")
            if not any(candidate.glob("*.safetensors")):
                raise ValueError("checkpoint lacks model safetensors")
            if not (candidate / "tokenizer_config.json").is_file():
                raise ValueError("checkpoint lacks tokenizer assets")
        if baseline:
            if not self._bound_reference(candidate):
                raise ValueError("baseline must be a Host-frozen reference model")
            return candidate
        if self.candidate_authorizer is None:
            raise ValueError("checkpoint requires completed owned training provenance")
        self.candidate_authorizer(provenance, candidate)
        return candidate

    def __call__(self, path, *, baseline=False, provenance=None, split=None):
        candidate = self._candidate(path, baseline=baseline, provenance=provenance)
        with self._slots:
            return self._score(candidate, purpose="reference" if baseline else "candidate", split=split)

    def _worker_path(self, compute, lease, tree, fallback):
        """Where the serving worker reads ``tree``: its place in the Agent's mount, or a copy put there.

        ``rsi_root`` is the Agent's workspace mount, which every lease sees at
        :data:`PLATFORM_MOUNT_ROOT`, so a tree inside it is read in place. A
        Host-frozen candidate and the shared asset store are both outside it
        and are transferred once per evaluation, as the candidate always was:
        for a 52 GB base that is the ~700 s a 27B serving lease has measured
        between its budget start and its first billed request.
        """
        tree = Path(tree)
        if tree.is_relative_to(self.rsi_root):
            return PurePosixPath(PLATFORM_MOUNT_ROOT.as_posix()) / tree.relative_to(self.rsi_root).as_posix()
        worker = PurePosixPath(fallback)
        compute.put(lease, tree, str(worker))
        return worker

    def _serve(self, compute, lease, candidate, evidence):
        """Serve the candidate; return its api_base, the served tree on the worker and its tokenizer.

        A whole checkpoint is served as itself. An adapter candidate is served
        as the pair: vLLM loads the configured ``adapter_base`` and applies the
        adapter, which answers under the protocol's served name while the base
        answers under that name plus ``-base``. That argv is the one proved on
        this cluster in ``docs/evidence/2026-11-16-vllm-0-32-0-image.json``, and
        nothing is merged or copied.
        """
        port, served = int(self.serve.get("port", 8000)), self.protocol["served_model"]
        adapter = is_adapter_candidate(candidate)
        worker_candidate = self._worker_path(compute, lease, candidate, "/job/frozen_model")
        if adapter:
            from multivac_rsi_serving_builtin.vllm import lora_rank
            from multivac_rsi.self_iteration import validate_adapter
            worker_model = self._worker_path(compute, lease, self.adapter_base, "/job/base_model")
            served_name = served + "-base"
            lora = ["--enable-lora", "--lora-modules", f"{served}={worker_candidate}",
                    "--max-lora-rank", str(lora_rank(validate_adapter(candidate)["rank"]))]
            # An adapter carries no tokenizer; the pair's tokenizer is the base's.
            tokenizer = self.adapter_base
        else:
            worker_model, served_name, lora, tokenizer = worker_candidate, served, [], Path(candidate)
        address = compute.connect_exec(lease, ["python3", "-c",
            "import socket;s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.connect(('10.255.255.255',1));"
            "print(s.getsockname()[0])"], timeout_s=30)
        if address.exit_code or not address.stdout.strip():
            raise RuntimeError("cannot observe the serving worker address")
        # Worker-local caches: compilers publish with rename, which a shared
        # mount may refuse across directories.
        environment = [f"{key}={value}" for key, value in sorted(self.serve.get("environment", {}).items())]
        if self.serve.get("triton_cache_manager", "native") == "same_directory":
            # Landlock ABI 1 workers refuse cross-directory rename in every
            # writable root; this cache manager publishes within one directory.
            compute.put(lease, TRITON_COMPAT, "/job/compat/triton_same_directory.py")
            environment += ["PYTHONPATH=/job/compat",
                            "TRITON_CACHE_MANAGER=triton_same_directory:SameDirectoryFileCacheManager"]
        # vLLM takes no credential here, so where it listens is the whole of
        # its access control. With the proxy on the worker, the only client is
        # on the same machine and the server binds that machine's loopback: a
        # candidate on 0.0.0.0 would be samplable by anything on the cluster,
        # which would make the key the proxy asks for decorative. The
        # control-host placement still needs a reachable address, because the
        # Host's proxy is not on the worker.
        bind = "127.0.0.1" if self.proxy_placement == "serving_lease" else "0.0.0.0"
        argv = [*(["env", *environment] if environment else []), self.serve.get("python", "python3"), "-m",
                "vllm.entrypoints.openai.api_server", "--model", str(worker_model),
                "--served-model-name", served_name, "--host", bind, "--port", str(port),
                "--max-model-len", str(self.protocol["proxy"]["max_context"]), *self.serve.get("server_args", []),
                *input_modality_args(self.serve), *lora]
        url = self.host.launch_model_service(lease, weight_dir=str(worker_model), public_host=address.stdout.strip(),
                                          argv=argv, port=port)
        alive = getattr(self.host, "serve_process_alive", None)
        is_alive = (lambda: alive(lease, port=port)) if callable(alive) else None
        deadline_s = float(self.serve.get("ready_timeout_s", 3600))
        if bind == "127.0.0.1":
            served = "http://127.0.0.1:%d" % int(port)
            wait_serve_healthy(served, opener=LeaseLoopbackProbe(compute, lease, self.serve.get("python", "python3")),
                               deadline_s=deadline_s, interval_s=5, is_alive=is_alive)
        else:
            served = url
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            wait_serve_healthy(served, opener=opener.open, deadline_s=deadline_s, interval_s=5, is_alive=is_alive)
        (evidence / "serve.json").write_text(json.dumps(
            {"lease_id": str(lease), "url": url, "bind": bind, "upstream": served + "/v1", "argv": argv,
             **({"adapter": str(worker_candidate), "adapter_base": str(worker_model)} if adapter else {})},
            indent=2) + "\n")
        return served + "/v1", worker_model, tokenizer, url

    def _proxy_settings(self, fixed=None, system=None):
        """The proxy's configured parameters, with what this evaluation sets for itself.

        ``fixed`` is its sampling and ``system`` the system message every
        conversation is headed with -- how a candidate harness reaches the model
        when the evaluation does not write the task statement. An empty or
        absent ``system`` leaves the proxy's conversations as the agent built
        them.
        """
        return {**self.protocol["proxy"], **({"fixed": dict(fixed)} if fixed is not None else {}),
                **({"system": str(system)} if system else {})}

    def _host_proxy(self, tokenizer, *, upstream, evidence, env, fixed=None, system=None):
        """Start the token proxy on the control host; return the process and its api_base.

        ``tokenizer`` is the model whose tokenizer renders and counts a
        conversation: the candidate checkpoint, or, for an adapter candidate,
        the base it is served over.
        """
        config = {**self._proxy_settings(fixed, system), "tokenizer": str(tokenizer), "upstream": upstream,
                  "served_model": self.protocol["served_model"], "port": 0, "bind": "127.0.0.1",
                  "log": str(evidence / "proxy_requests.jsonl")}
        (evidence / "proxy.json").write_text(json.dumps(config, indent=2) + "\n")
        with (evidence / "proxy.stderr").open("w") as stderr:
            proxy = subprocess.Popen([self.harbor_python, "-m", "multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy",
                                      "--config", str(evidence / "proxy.json")], stdout=subprocess.PIPE, stderr=stderr,
                                     stdin=subprocess.DEVNULL, env=env, text=True, start_new_session=True)
        line = proxy.stdout.readline()
        if not line:
            raise RuntimeError("Harbor token proxy failed to start; see Host proxy.stderr")
        return proxy, json.loads(line)["listening"]

    def _lease_proxy(self, compute, lease, *, worker_model, upstream, public_host, evidence,
                     fixed=None, system=None):
        """Start the token proxy on the serving worker; return its api_base and access key.

        The proxy is the same pinned code wherever it runs, so this does not
        change what the model is asked: it changes whose memory renders and
        tokenizes a conversation, which grows with the trials in flight. On the
        serving worker that is the lease, not the control host every run shares.

        The endpoint is reachable from the cluster, as the serving worker's own
        endpoint already is; the trials reach the model through the Host's job
        runner, never from their sandboxes. Reachable means reachable by anything
        on the cluster, so this placement generates an access key the proxy
        requires of every completion. The key is generated here, handed to the
        worker through the exec environment -- which the compute backend sends
        over the channel's stdin rather than in a command line -- and from there
        into the proxy's own stdin. It is never written to the proxy
        configuration, the evidence, a log or an argument vector, and the Host
        keeps it only in memory, for this evaluation's job runner.
        """
        # The key travels in the exec environment, so a backend whose transport
        # writes that environment into a command line (``-e NAME=value``) would
        # publish it to every process listing on the unit. Refused rather than
        # assumed: the control-host placement needs no key and is the way out.
        out_of_band = getattr(compute, "env_out_of_band", None)
        if not callable(out_of_band) or not out_of_band():
            raise RuntimeError("proxy_placement=serving_lease hands the proxy an access key through the exec "
                               "environment, and this compute backend does not declare env_out_of_band: its "
                               "transport could put the key in a command line. Place the proxy on the control host.")
        root = LEASE_PROXY_ROOT
        staged_runtime = stage_runtime(evidence / "lease_runtime")
        compute.put(lease, staged_runtime / "multivac_rsi", str(root / "multivac_rsi"))
        compute.put(lease, staged_runtime / "multivac_rsi_evals_harbor", str(root / "multivac_rsi_evals_harbor"))
        compute.put(lease, Path(self.protocol["proxy"]["codec"]), str(root / "codec.py"))
        port = int(self.proxy_lease.get("port", DEFAULT_LEASE_PROXY_PORT))
        config = {**self._proxy_settings(fixed, system), "codec": str(root / "codec.py"), "tokenizer": str(worker_model),
                  "upstream": upstream, "served_model": self.protocol["served_model"], "port": port,
                  "bind": "0.0.0.0", "log": str(root / "proxy_requests.jsonl")}
        (evidence / "proxy.json").write_text(json.dumps(config, indent=2) + "\n")
        compute.put(lease, evidence / "proxy.json", str(root / "proxy.json"))
        access_key = secrets.token_urlsafe(32)
        argv = [self.proxy_lease.get("python") or self.serve.get("python", "python3"), "-m",
                "multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy", "--config", str(root / "proxy.json"),
                "--access-key-stdin"]
        # Background it so the exec returns; the health check gates the job.
        #
        # The exec environment is only the transport: the backend exports it into
        # the one shell it starts, and that shell copies the value into a
        # variable it does not export, unsets the exported one, and pipes the
        # copy into the proxy's stdin. So the key is in no argv and in no
        # /proc/<pid>/environ of the proxy -- only in the shell that dies with
        # the launch.
        shell = (f'k="${ACCESS_KEY_ENV}"; unset {ACCESS_KEY_ENV}; '
                 + 'printf "%s\\n" "$k" | '
                 + f"PYTHONPATH={root} nohup "
                 + " ".join(shlex.quote(part) for part in argv)
                 + f" > {root}/proxy.log 2>&1 & echo $! > {root}/proxy.pid")
        result = compute.exec(lease, ["bash", "-lc", shell], 60, env={ACCESS_KEY_ENV: access_key})
        if result.exit_code != 0:
            raise RuntimeError("Harbor token proxy launch on the serving worker failed")
        # The Host reaches the proxy across the cluster; ``upstream`` is the
        # worker's own loopback and names nothing this process can connect to.
        url = f"http://{public_host}:{port}"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        wait_serve_healthy(url, opener=opener.open, interval_s=5,
                           deadline_s=float(self.proxy_lease.get("ready_timeout_s", 600)))
        return url + "/v1", access_key

    def _collect_lease_proxy(self, compute, lease, evidence):
        """Keep the worker proxy's records and output with the rest of the evidence."""
        for name in ("proxy_requests.jsonl", "proxy.log"):
            try:
                read = compute.connect_exec(lease, ["cat", str(LEASE_PROXY_ROOT / name)], timeout_s=120)
                (evidence / name).write_text(read.stdout or "", encoding="utf-8")
            except Exception as error:  # diagnostics must not mask the result
                (evidence / (name + ".unavailable")).write_text(f"{type(error).__name__}\n", encoding="utf-8")

    def _variant(self, evidence, subject, split=None):
        """What this evaluation changes in the configured job: nothing, for weights.

        ``subject`` is what the evaluation scores when it is not the served
        weights (``None`` for weights). A subclass that scores such a subject returns
        ``{"fixed"?: proxy sampling, "system"?: proxy system message,
        "agent_kwargs"?: {...}, "agent_skills"?: [dir], "dataset_path"?: dir,
        "record"?: {...}}`` -- built in ``evidence`` before any lease is
        requested. A ``record`` is merged into the scores, so what it names
        (the delivery mechanism, for one) travels with the number.
        """
        return {}

    def _score(self, candidate, *, purpose, subject=None, split=None):
        generation = "harbor-heval-" + uuid.uuid4().hex[:10]
        evidence = self.host.run_dir / "heval" / generation
        evidence.mkdir(parents=True, exist_ok=True)
        variant = dict(self._variant(evidence, subject, split) or {})
        runtime = stage_runtime(evidence / "runtime")
        env = {**os.environ, "PYTHONPATH": str(runtime), **read_credentials(self.credential_files)}
        for key in ("NO_PROXY", "no_proxy"):
            env[key] = ",".join(filter(None, [env.get(key, ""), "127.0.0.1", "localhost"]))
        compute = self.host.host_compute()
        lease = self.host.request_deploy(generation, gpu=int(self.serve.get("gpu", 1)), cpu=float(self.serve.get("cpu", 8)),
                                         mem_gb=int(self.serve.get("mem_gb", 120)), image=self.serve["image"],
                                         timeout_s=int(self.execution_timeout_s), wait_timeout_s=self.queue_timeout_s)
        proxy, collected, access_key = None, False, None
        started = time.time()
        try:
            upstream, worker_model, tokenizer, serve_url = self._serve(compute, lease, candidate, evidence)
            if self.proxy_placement == "serving_lease":
                api_base, access_key = self._lease_proxy(compute, lease, worker_model=worker_model,
                                                         upstream=upstream, evidence=evidence,
                                                         public_host=urllib.parse.urlsplit(serve_url).hostname,
                                                         fixed=variant.get("fixed"),
                                                         system=variant.get("system"))
            else:
                proxy, api_base = self._host_proxy(tokenizer, upstream=upstream, evidence=evidence, env=env,
                                                   fixed=variant.get("fixed"), system=variant.get("system"))
            bypass_proxy_for(env, api_base)
            job = self.job_protocol(evidence / "environment_records.jsonl", variant, split=split)
            (evidence / "protocol.json").write_text(json.dumps(job, indent=2) + "\n")
            with (evidence / "job.log").open("w") as log:
                runner = [self.harbor_python, "-m", "multivac_rsi_evals_harbor.harbor_runtime.job_runner", "--protocol",
                          str(evidence / "protocol.json"), "--api-base", api_base, "--jobs-dir",
                          str(evidence / "jobs"), "--job-name", generation, "--output",
                          str(evidence / "scores.json"), "--attempts-log",
                          str(evidence / "trial_attempts.jsonl"),
                          # Its own session leaves it no way to recognise this
                          # process later, and a controller that exits before it
                          # reads this would already have been reparented.
                          "--parent-pid", str(os.getpid())]
                # The key goes to the runner the same way it went to the proxy:
                # on stdin, so the protocol it writes beside the scores does not
                # carry it and neither does its command line.
                try:
                    # Its own session, so the runner leads a process group: the
                    # controller's stop path can ``os._exit`` without unwinding,
                    # and the runner's own parent watchdog then ends the group
                    # rather than leave trials running and writing. The same
                    # session is why this cannot be ``subprocess.run``, whose
                    # timeout kills the leader and leaves the trials.
                    result = run_as_group(runner + (["--access-key-stdin"] if access_key else []),
                                          stdout=log, env=env, timeout_s=self.execution_timeout_s,
                                          input_text=(access_key + "\n") if access_key else None)
                finally:
                    # Before the scores, the trial records or the log are read:
                    # a failed scrub fails the evaluation rather than leave the
                    # key in a file something else will copy.
                    if access_key:
                        redacted = redact_in_tree(evidence, access_key)
                        (evidence / "redacted_files.json").write_text(
                            json.dumps(sorted(redacted), indent=2) + "\n", encoding="utf-8")
            if result.returncode != 0 or not (evidence / "scores.json").is_file():
                raise RuntimeError("Harbor job failed; see Host job.log")
            scores = json.loads((evidence / "scores.json").read_text())
            # Each trial's exception and reward, for the receipt's outcome classes only.
            from multivac_rsi_evals_harbor.harbor_evaluation import trial_results
            trials = trial_results(evidence / "jobs" / generation)
            if trials is not None:
                scores["trial_results"] = trials
            if self.proxy_placement == "serving_lease":
                # Now, not at release: the prompt counts below are read from these records.
                self._collect_lease_proxy(compute, lease, evidence)
                collected = True
            prompts = proxy_prompts(evidence / "proxy_requests.jsonl")
            scores.update({"purpose": purpose, "checkpoint": str(candidate), "wall_s": time.time() - started,
                           "generation": generation, "split": split, **dict(variant.get("record") or {}),
                           # An adapter's number belongs to the pair, so the base is on the record.
                           **({"adapter_base": str(self.adapter_base)} if is_adapter_candidate(candidate) else {}),
                           # Always present, so "not counted" never reads as "nothing was cut".
                           "proxy_prompts": prompts if prompts is not None else {"unavailable": True}})
            (evidence / "candidate.json").write_text(json.dumps(scores, indent=2) + "\n")
            return scores
        except Exception:
            try:
                from multivac_rsi.serve import serve_log_path
                log = compute.connect_exec(lease, ["tail", "-n", "200", serve_log_path(int(self.serve.get('port', 8000)))],
                                           timeout_s=30)
                (evidence / "serve_diagnostics.log").write_text((log.stdout or "") + (log.stderr or ""))
            except Exception as error:
                (evidence / "serve_diagnostics.log").write_text(f"unavailable: {type(error).__name__}\n")
            raise
        finally:
            # The release is last and in its own ``finally``: a scrub that
            # cannot finish, or diagnostics that cannot be read, must not hold
            # a card until the execution wall. Both failures still propagate.
            try:
                try:
                    if self.proxy_placement == "serving_lease" and not collected:
                        # Before the release takes the worker, and with it the proxy.
                        self._collect_lease_proxy(compute, lease, evidence)
                    if access_key:
                        # Again: the worker proxy's own output arrives after the
                        # first pass, and a path that raised before that pass
                        # still must not leave the key in a file.
                        redact_in_tree(evidence, access_key)
                finally:
                    if proxy is not None and proxy.poll() is None:
                        proxy.terminate()
                        try:
                            proxy.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            proxy.kill()
            finally:
                compute.release(lease)
