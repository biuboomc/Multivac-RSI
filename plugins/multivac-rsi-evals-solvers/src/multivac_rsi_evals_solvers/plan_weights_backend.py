"""Host-side scoring of a Driver's own weights on a task whose checker scores a JSON plan.

``checked-plan-weights`` is ``checked-plan-harness`` with the two roles
swapped. There the candidate is the harness and the model is the run's own
Driver; here the candidate is the model -- a LoRA adapter the run's training
service produced -- and the harness the sessions run under is this
generation's, fixed and Host-frozen. Everything between the sessions and the
score is the harness plugin's, unchanged and inherited: one DSH session per
instance under that harness, each ending in one fenced JSON plan, the plans
packed as the fixed plan program, and the task's own checker scoring them in
the evaluator Host's protected offline leases.

What is new is where the sessions' model comes from:

* the candidate is served on a ``deploy`` lease of this evaluation's own, which
  it declares before anything is leased (``required_gpu_leases``). vLLM loads
  the configured base and answers for the adapter under one served name
  (:func:`multivac_rsi_serving_builtin.vllm.build_vllm_serve_argv`) -- the serving shape the
  11-17 adapter chain was accepted with, never a merged checkpoint;
* the Host reaches that server through an SSH forward to the replica, and the
  evaluated sessions reach *the forward* through the same Host-side metered
  proxy the harness plugin puts in front of the run's Driver, so a candidate's
  tokens are charged to the run budget exactly like the Agent's own. The
  transport is the candidate's **own** (``candidate_transport``), never the run
  Driver's: a Driver transport's request bound is tied to that Driver's
  reviewed deployment evidence -- the receipt names its base_url and model and
  requires ``kind: local_serve``
  (:mod:`multivac_rsi.driver_services.reviewed_bounds`) -- so borrowing it for an
  endpoint this evaluation has just brought up is refused by the bound itself,
  *after* the GPU lease was taken, and the pristine arm fails with it. A
  candidate endpoint has no reviewed deployment evidence and this plugin will
  not fabricate any, so the configuration declares a bound that meters what can
  actually be seen: request bytes plus a declared output cap
  (``declared-api-limits``). The bound is built before any lease is requested,
  and again at ``prepare``, so a transport whose bound cannot admit the
  candidate is refused by ``--check-only`` rather than by the first evaluation;
* a candidate must come from the run's own training service: the adapter's
  provenance is checked against a completed owned job with a released GPU
  receipt (``training_action.authorize_artifact``), exactly as Harbor and the
  GPQA profile check theirs. An adapter the Agent wrote by hand in its
  workspace is refused, so the reviewed recipe, its ``mutable_fields`` and the
  held-out data scan cannot be stepped around by submitting a path;
* the comparison arm is the pristine base: a candidate that is the configured
  base model directory, or the Host-frozen reference copy of it, is served with
  no adapter at all and needs no training provenance. "The same harness, the
  weights as they were before this generation trained them" is then one
  evaluation of this same plugin, not a second configuration.

Nothing here names a task.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path, PurePosixPath
import socket
import subprocess
import time
import uuid

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi_evals_solvers.plan_harness_backend import (PlanHarnessAdapter, PlanHarnessScorer,
                                                        PlanHarnessError, network_instructions)
from multivac_rsi_evals_solvers.solver_checker_backend import FEEDBACK_MODES

NAME = "checked_plan_weights"
#: What the Agent submits: weights, which only training produces
#: (``multivac_rsi.launch_readiness.TRAINED_KINDS``).
CANDIDATE_KIND = "weights"
#: What the candidate is measured through: Driver sessions, not a program.
MODALITY = "llm"

#: Triton's cache manager, shipped into the serving lease as a file under the
#: module name the inferencers and ``multivac_rsi.trainers.trl`` use. A Landlock ABI
#: 1 worker refuses a rename between two directories inside one writable root,
#: which is how Triton publishes a compiled kernel, so a compile inside the
#: server dies at ``OSError: [Errno 18] Invalid cross-device link``.
#:
#: It cannot be named as ``multivac_rsi.runtime_adapters.triton_atomic`` here, the
#: way a Driver service's configuration names it: that spelling needs this
#: platform importable in the lease, and a serving image is a plain vLLM image
#: without it. The OSWorld lane measured what happens on 2026-11-19 -- vLLM
#: exits 1 about 15 s in with ``ModuleNotFoundError: No module named
#: 'multivac_rsi'``, which reads as "Model architectures [...] failed to be
#: inspected" because the architecture inspection runs in a subprocess.
TRITON_COMPAT_DIR = "/job"
TRITON_COMPAT_TARGET = "/job/triton_same_directory.py"
TRITON_CACHE_MANAGER = "triton_same_directory:SameDirectoryFileCacheManager"
#: The keys the serving command sets itself, so a configuration that sets them
#: would silently replace the mechanism above.
SERVED_ENVIRONMENT_OWNED = ("PYTHONPATH", "TRITON_CACHE_MANAGER")


def triton_compat_source():
    """The platform's own compat module, as a file path on the Host."""
    import multivac_rsi
    path = Path(multivac_rsi.__file__).resolve().parent / "runtime_compat" / "triton_cache.py"
    if not path.is_file():
        raise BackendError("the platform's Triton compat module is missing: " + str(path))
    return path
#: The files whose bytes this evaluator's fingerprint covers. The harness
#: plugin's are in here too: its scorer runs every session of this one. So is
#: ``runtime_compat/triton_cache.py``, which is not imported here but travels
#: into every candidate's serving lease as the cache manager the server loads
#: -- the GPQA profile covers it for the same reason
#: (``rsibench_gpqa_evaluation.cache_compat_source_sha256``).
_SOURCES = ("multivac_rsi_evals_solvers/plan_weights_backend.py", "multivac_rsi_evals_solvers/plan_weights.py",
            "multivac_rsi_evals_solvers/plan_harness_backend.py", "multivac_rsi_evals_solvers/plan_harness.py",
            "multivac_rsi_evals_harness_support/dsh_harness_worker.py",
            "multivac_rsi_evals_solvers/solver_checker_backend.py",
            "multivac_rsi/self_iteration.py", "multivac_rsi/serve.py", "multivac_rsi/runner/engines.py",
            "multivac_rsi/runtime_compat/triton_cache.py")


class PlanWeightsError(PlanHarnessError):
    pass


def weights_digest(path) -> str:
    """The one identity of a weights candidate: the broker's own payload digest.

    The broker writes ``payload_digest`` into every reference's and attempt's
    ``execution_context.candidate_sha256`` under the target's own candidate
    kind, so this reads the same bytes the same way (see
    ``harness_digest``, which had to be corrected for exactly this).
    """
    from multivac_rsi.monitor import payload_digest
    return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))


def plan_weights_fingerprint(protocol) -> str:
    from multivac_rsi.plugin_trees import package_file
    manifest = {"sources": {name: hashlib.sha256(package_file(name).read_bytes()).hexdigest() for name in _SOURCES},
                "protocol": thaw_json(protocol)}
    return "checked-plan-weights@sha256:" + hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@contextmanager
def host_forward(entry, identity_file, remote_port):
    """A Host-only SSH forward to a deploy replica's served port, for its lifetime.

    The candidate's server listens inside its own lease; the Host has no route
    to it but this one, and the evaluated sessions never get it -- they reach
    the Host's metered proxy, which reaches this. The shape is the GPQA weights
    scorer's, which is the only forward this platform has run against a served
    candidate.
    """
    if getattr(entry, "protocol", None) != "ssh":
        raise BackendError("scoring served weights needs an SSH deploy entry")
    identity = Path(identity_file)
    if not identity.is_file():
        raise BackendError("Host SSH identity for the candidate's deploy lease is missing")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        local_port = int(sock.getsockname()[1])
    process = subprocess.Popen(
        ["ssh", "-N", "-p", str(entry.port), "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
         "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR",
         "-i", str(identity), "-L", "127.0.0.1:%d:127.0.0.1:%d" % (local_port, int(remote_port)),
         "%s@%s" % (entry.user, entry.host)],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        time.sleep(0.2)
        if process.poll() is not None:
            raise BackendError("the SSH forward to the candidate's server exited before any session ran")
        yield "http://127.0.0.1:%d" % local_port
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def candidate_driver_spec(*, served_name, base_url, image_input, timeout_s):
    """The Driver spec of a candidate's own server: this evaluation's endpoint, name and deadline."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    return AgentDriverSpec(kind="openai_compatible", base_url=base_url, model=str(served_name),
                           api_key_env="", timeout_s=float(timeout_s), api_protocol="chat_completions",
                           output_limit_parameter="max_tokens", image_input=bool(image_input))


def check_candidate_bound(transport, spec):
    """Build the candidate transport's request bound against ``spec``, then throw it away.

    A bound that cannot admit a candidate's spec is a configuration error, and
    the expensive way to find that out is the way the 11-19 review found it:
    after a GPU lease, a 52 GiB base transfer and a vLLM start, on every
    attempt and on the pristine arm with them. So the real bound is built from
    the real plugin against the real spec -- at ``prepare``, which is what
    ``--check-only`` runs, and again before any lease is requested.

    Returns what it proved: the plugin's name and the capabilities it reported.
    """
    from multivac_rsi.driver_transport import selected_bound_entry, validate_transport
    config = validate_transport(transport)
    if not config or not config.get("advertise_host"):
        raise BackendError("the candidate transport needs budgeted_proxy, a bounds plugin and an "
                           "advertise_host; evaluated sessions are never sent to a model unmetered")
    if config.get("service_binding"):
        raise BackendError("the candidate transport may not bind a Driver service: the candidate's endpoint "
                           "is a lease of this evaluation's own, and that guard would refuse every request")
    try:
        bound = selected_bound_entry(config["bounds_plugin"]).load()(
            driver=spec, **dict(config.get("options") or {}))
        capabilities = bound.capabilities()
    except Exception as error:  # noqa: BLE001 -- any refusal here is a refusal of the configuration
        raise BackendError(
            "the candidate transport's bound %r cannot meter a candidate this evaluation serves itself (%s): "
            "a Driver's reviewed-deployment bound is tied to that Driver's own endpoint and model, so a "
            "candidate endpoint needs a bound that meters what it can see"
            % (config["bounds_plugin"], error)) from error
    try:
        if not isinstance(capabilities, Mapping) or capabilities.get("enforced_total_tokens") is not True:
            raise BackendError("the candidate transport's bound does not enforce total tokens, so the "
                               "candidate's sessions would run unmetered")
        if "chat_completions" not in (capabilities.get("protocols") or ()):
            raise BackendError("the candidate transport's bound does not cover chat completions")
    finally:
        close = getattr(bound, "close", None)
        if close is not None:
            close()
    return {"bounds_plugin": config["bounds_plugin"], "capabilities": thaw_json(capabilities)}


class PlanWeightsScorer(PlanHarnessScorer):
    """Candidate weights -> served on their own lease -> the fixed harness's sessions -> the checker."""

    PURPOSE = "weights_evaluation"
    SUMMARY = "plan_weights.json"

    def __init__(self, host, runner, protocol, *, splits_root, brief, session_channels, sources,
                 runtime_source_root, harness_root, adapter_base, candidate_service, candidate_transport,
                 candidate_authorizer=None, adapter_base_sha256=None, mount_root=None,
                 forbidden_agent_root=None, session_trace_max_bytes=None):
        super().__init__(host, runner, protocol, splits_root=splits_root, brief=brief,
                         session_channels=session_channels, sources=sources,
                         runtime_source_root=runtime_source_root, forbidden_agent_root=forbidden_agent_root,
                         session_trace_max_bytes=session_trace_max_bytes)
        # The harness every session of every candidate runs under: this
        # generation's, frozen Host-side by the plugin. It is not the candidate
        # and the Agent may not reach it, which is why it is not read from the
        # workspace copy the Agent is given.
        self.harness_root = Path(harness_root).resolve()
        self.adapter_base = Path(adapter_base).resolve()
        #: The base's declared identity (``{self_base_sha256}``), recorded with
        #: every evaluation. The platform does not re-hash 52 GiB at run start,
        #: so this is what the measurement claims its base was, beside the
        #: Host-frozen copy it is actually served from.
        self.adapter_base_sha256 = adapter_base_sha256 or ""
        self.service = dict(candidate_service)
        self.candidate_transport = dict(candidate_transport)
        if candidate_authorizer is not None and not callable(candidate_authorizer):
            raise ValueError("candidate_authorizer must be callable")
        self.candidate_authorizer = candidate_authorizer
        #: The run's Agent workspace. A path inside it is already in the lease's
        #: own mount, so it is served from there instead of being copied in.
        self.mount_root = Path(mount_root).resolve() if mount_root else None
        self.candidate_facts = {}
        self.served = {}
        #: The Host-frozen copy of the pristine base, as ``reference_bound``
        #: hands it over: the comparison arm is scored at that path, not at the
        #: configured one (``multivac_rsi.eval_broker.bind_reference`` freezes it).
        self.pristine_reference = None
        #: Set only while the candidate's server is up (``_session_driver``).
        self._endpoint_now = None

    # -- what a candidate is ----------------------------------------------------------

    def _candidate(self, path):
        """Whether this candidate is an adapter over the base, or the pristine base itself."""
        from multivac_rsi.self_iteration import validate_adapter
        candidate = Path(path).resolve()
        if candidate.is_symlink() or not candidate.is_dir():
            raise PlanWeightsError("a weights candidate must be a directory")
        if (candidate / "adapter_config.json").is_file() and not (candidate / "config.json").is_file():
            # Refuses full or merged weights by name, and returns the rank the
            # server must allocate its slots for.
            return {"form": "adapter", "path": candidate, "rank": int(validate_adapter(candidate)["rank"])}
        pristine = {self.adapter_base, *(path for path in (self.pristine_reference,) if path is not None)}
        if candidate not in pristine:
            raise PlanWeightsError(
                "this evaluation scores an adapter served over the configured base; the only full model "
                "directory it serves is that base itself, as the pristine comparison arm")
        if not (candidate / "config.json").is_file() or not any(candidate.glob("*.safetensors")):
            raise PlanWeightsError("the configured base model is not a served model directory")
        return {"form": "base", "path": candidate, "rank": None}

    # -- the candidate's own server ----------------------------------------------------

    def base_directory(self):
        """The bytes every candidate's base is served from.

        The Host-frozen reference copy when the run declared one (``bind_reference``
        froze it into Host storage and the broker holds its digest), otherwise
        the configured path. Serving the frozen copy means the base of an
        adapter candidate and the pristine arm are the same Host-owned bytes,
        rather than a live path read twice.
        """
        return self.pristine_reference or self.adapter_base

    def _lease_path(self, compute, lease, path, target):
        """Where the lease sees ``path``: its own mount when it is inside it, else a copy."""
        from multivac_rsi.generation import PLATFORM_MOUNT_ROOT
        if self.mount_root is not None and path.is_relative_to(self.mount_root):
            return PurePosixPath(PLATFORM_MOUNT_ROOT.as_posix()) / path.relative_to(self.mount_root).as_posix()
        compute.put(lease, path, str(target))
        return target

    def _serve_argv(self, base, adapter, rank, *, served):
        """The server command line for one candidate: base alone, or base plus the adapter.

        The environment prefix ends with the two keys this command owns, so the
        file put into the lease is the cache manager Triton actually loads.
        """
        # The module, not the name: one helper starts every weights server, and
        # a test watches both serve paths reach it.
        from multivac_rsi_evals_harness_support import served_weights
        service = self.service
        extra = ["--trust-remote-code", *[str(item) for item in service.get("server_args", ())]]
        if adapter is None:
            argv = served_weights.vllm_serve_command(service["python"], base, port=int(service["port"]),
                                                     extra=(*extra, "--served-model-name", served))
        else:
            from multivac_rsi_serving_builtin.vllm import lora_rank
            # The weights stay the base model's: the adapter answers under its
            # own served name and nothing is ever merged into a checkpoint.
            argv = served_weights.vllm_serve_command(
                service["python"], base, port=int(service["port"]), adapter=adapter, adapter_name=served,
                max_lora_rank=lora_rank(rank), extra=(*extra, "--served-model-name", served + "-base"))
        from multivac_rsi.driver_services.contract import environment_argv
        environment = {**dict(service.get("environment") or {}),
                       "PYTHONPATH": TRITON_COMPAT_DIR, "TRITON_CACHE_MANAGER": TRITON_CACHE_MANAGER}
        return [*environment_argv(dict(sorted(environment.items()))), *argv]

    @contextmanager
    def _serve_candidate(self):
        """Serve the candidate on a deploy lease of this evaluation's own, for its scoring."""
        import urllib.request
        from multivac_rsi.serve import wait_serve_healthy
        facts, service = self.candidate_facts, self.service
        served, port = str(service["served_name"]), int(service["port"])
        label = "plan-weights-" + uuid.uuid4().hex[:10]
        compute = self.host.host_compute()
        lease = self.host.request_deploy(label, gpu=int(service["gpu"]), cpu=service["cpu"],
                                         mem_gb=int(service["mem_gb"]), image=service["image"],
                                         timeout_s=float(service["execution_timeout_s"]),
                                         wait_timeout_s=float(service["queue_timeout_s"]))
        started = time.monotonic()
        try:
            base = self._lease_path(compute, lease, self.base_directory(), PurePosixPath("/job/base_model"))
            adapter = None
            if facts["form"] == "adapter":
                adapter = self._lease_path(compute, lease, facts["path"], PurePosixPath("/job/candidate_adapter"))
            # One file, before the server starts: the module the serving
            # command names for TRITON_CACHE_MANAGER (see the constants above).
            compute.put(lease, triton_compat_source(), TRITON_COMPAT_TARGET)
            argv = self._serve_argv(base, adapter, facts["rank"], served=served)
            self.host.launch_model_service(lease, weight_dir=base, port=port, argv=argv)
            identity = getattr(self.host.backend, "_identity_file", None)
            if identity is None:
                raise BackendError("the Host has no SSH identity for the candidate's deploy lease")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            alive = getattr(self.host, "serve_process_alive", None)
            with host_forward(compute.machine_entry(lease), Path(identity), port) as url:
                wait_serve_healthy(url, opener=opener.open, deadline_s=float(service["serve_timeout_s"]),
                                   interval_s=2,
                                   is_alive=(lambda: alive(lease, port=port)) if callable(alive) else None)
                self.served = {"form": facts["form"], "served_name": served, "lease_id": str(lease),
                               "adapter_rank": facts["rank"], "ready_s": round(time.monotonic() - started, 3),
                               "base_in_lease": str(base), "adapter_in_lease": None if adapter is None else str(adapter),
                               # Which bytes the base was served from, and the
                               # identity the configuration declared for it.
                               "base_directory": str(self.base_directory()),
                               "base_is_host_frozen": self.pristine_reference is not None,
                               "base_sha256": self.adapter_base_sha256,
                               # Which cache manager the server loaded, and from where.
                               "triton_cache_manager": TRITON_CACHE_MANAGER,
                               "triton_compat_in_lease": TRITON_COMPAT_TARGET}
                yield {"base_url": url + "/v1", "model": served}
        except BaseException:
            # Collected while the worker still exists; it never replaces the
            # failure that brought us here.
            self._serve_diagnostics(compute, lease, port)
            raise
        finally:
            compute.release(lease)

    def _serve_diagnostics(self, compute, lease, port):
        directory = Path(self.host.run_dir) / "weights_evaluation" / str(lease)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            from multivac_rsi.serve import serve_log_path
            log = compute.connect_exec(lease, ["tail", "-n", "200", serve_log_path(port)], timeout_s=30)
            payload = {"exit_code": log.exit_code, "stdout": log.stdout, "stderr": log.stderr}
        except Exception as error:  # noqa: BLE001 -- a missing log is itself the finding
            payload = {"available": False, "error_type": type(error).__name__}
        try:
            (directory / "serve_diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    # -- the sessions' model is that server --------------------------------------------

    def candidate_spec(self, base_url, model=None):
        """This scorer's candidate spec: the configured served name and session deadline."""
        return candidate_driver_spec(served_name=model or self.service["served_name"], base_url=base_url,
                                     image_input=self.session["image_input"],
                                     timeout_s=self.session.get("request_timeout_s") or 1800)

    def validate_bound(self):
        """:func:`check_candidate_bound` against a loopback URL of the forward's shape."""
        return check_candidate_bound(self.candidate_transport, self.candidate_spec("http://127.0.0.1:1/v1"))

    def authorize(self, provenance, candidate):
        """Refuse a candidate the run's own training service did not produce.

        ``training_action.authorize_artifact`` matches the provenance the
        broker carried in ``execution_context.artifact_source`` against a
        completed owned job whose training lease held a GPU and was released --
        what Harbor and the GPQA profile do with theirs. Without it an adapter
        the Agent wrote by hand in its workspace scores, and promotes, like a
        trained one, around the reviewed recipe, its ``mutable_fields`` and the
        held-out data scan.
        """
        if self.candidate_authorizer is None:
            raise PlanWeightsError("this evaluation scores weights the run's own training service produced, "
                                   "and no candidate authorizer is bound")
        return self.candidate_authorizer(provenance, candidate)

    def _drives_the_managed_service(self):
        """Never: the candidate's own server drives these sessions, on a lease this plugin holds."""
        return False

    def _driver_spec(self):
        """The candidate's own server, metered by the candidate transport's bound."""
        endpoint = self._endpoint_now
        if endpoint is None:
            raise BackendError("the candidate's own server is not up: nothing may drive these sessions")
        return self.candidate_spec(endpoint["base_url"], endpoint["model"]), dict(self.candidate_transport)

    @contextmanager
    def _session_driver(self):
        """The harness plugin's metered proxy, in front of the candidate's own server."""
        # Before the lease, not after it: a bound that refuses this candidate
        # must not cost a card (and must not cost one on every attempt).
        self.validate_bound()
        with self._serve_candidate() as endpoint:
            self._endpoint_now = endpoint
            try:
                with super()._session_driver() as value:
                    yield value
            finally:
                self._endpoint_now = None

    # -- one evaluation ----------------------------------------------------------------

    def __call__(self, candidate, *, split, run_dir):
        """Score these weights: the fixed harness's sessions, driven by them."""
        self.candidate_facts = self._candidate(candidate)
        self.served = {}
        reach = network_instructions(self.harness_root)
        if reach:
            raise PlanWeightsError("the generation harness these sessions run under names network access they "
                                   "could act on: " + "; ".join(reach[:20]))
        result = super().__call__(self.harness_root, split=split, run_dir=run_dir)
        facts = {"candidate_form": self.candidate_facts["form"], "candidate_rank": self.candidate_facts["rank"],
                 "served": dict(self.served), "harness_sha256": self.protocol["generation_harness_sha256"]}
        (Path(run_dir) / "candidate_weights.json").write_text(
            json.dumps(facts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return {**result, **facts}


class PlanWeightsAdapter(PlanHarnessAdapter):
    name = NAME
    KIND = CANDIDATE_KIND
    LABEL = "checked-plan weights"
    DIFFERS = "the candidate weights differ from the frozen candidate"
    CHANGED = "the candidate weights changed during evaluation"

    def _validate_candidate(self, candidate, target):
        """An adapter the run's training service produced, or the pristine base.

        The shape decides which arm this is; an adapter must then come with the
        provenance of a completed owned training job (the broker puts it in
        ``execution_context.artifact_source``). The pristine arm needs none:
        the scorer accepts only the configured base or the Host-frozen
        reference copy of it as a full model directory.
        """
        facts = self.scorer._candidate(candidate)
        if facts["form"] == "adapter":
            context = target.get("execution_context") or {}
            try:
                self.scorer.authorize(context.get("artifact_source"), candidate)
            except ValueError:
                raise
            except RuntimeError as error:
                # TaskActionError is a RuntimeError; an unauthorized candidate
                # is a statement about the candidate, so it is reported as one.
                raise PlanWeightsError(
                    "these weights are not a completed owned training job of this run's training service: "
                    + str(error)) from error

    def _candidate_digest(self, candidate):
        return weights_digest(candidate)


def plan_weights_capabilities():
    """What the registered backend accepts: weights measured through ``llm`` sessions."""
    return EvaluationCapabilities(name=NAME, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}),
                                  feedback_modes=frozenset(FEEDBACK_MODES))


def register_plan_weights_evaluation(registry, *, scorer, protocol):
    fingerprint = plan_weights_fingerprint(protocol)

    def adapter(target):
        instance = PlanWeightsAdapter(scorer, protocol, fingerprint)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, plan_weights_capabilities())
    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint


__all__ = ["CANDIDATE_KIND", "MODALITY", "NAME", "PlanWeightsAdapter", "PlanWeightsError", "PlanWeightsScorer",
           "candidate_driver_spec", "check_candidate_bound", "host_forward", "plan_weights_capabilities",
           "plan_weights_fingerprint", "register_plan_weights_evaluation", "weights_digest"]
