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
  (:func:`rsiplat.serve.build_vllm_serve_argv`) -- the serving shape the
  11-17 adapter chain was accepted with, never a merged checkpoint;
* the Host reaches that server through an SSH forward to the replica, and the
  evaluated sessions reach *the forward* through the same Host-side metered
  proxy the harness plugin puts in front of the run's Driver, so a candidate's
  tokens are charged to the run budget exactly like the Agent's own;
* the comparison arm is the pristine base: a candidate that is the configured
  base model directory is served with no adapter at all. "The same harness,
  the weights as they were before this generation trained them" is then one
  evaluation of this same plugin, not a second configuration.

Nothing here names a task.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path, PurePosixPath
import socket
import subprocess
import time
import uuid

from rsiplat.compute.backend import BackendError
from rsiplat.config_snapshot import thaw_json
from rsiplat.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from rsiplat_evals_solvers.plan_harness_backend import (PlanHarnessAdapter, PlanHarnessScorer,
                                                        PlanHarnessError, network_instructions)
from rsiplat_evals_solvers.solver_checker_backend import FEEDBACK_MODES

NAME = "checked_plan_weights"
#: What the Agent submits: weights, which only training produces
#: (``rsiplat.launch_readiness.TRAINED_KINDS``).
CANDIDATE_KIND = "weights"
#: What the candidate is measured through: Driver sessions, not a program.
MODALITY = "llm"
#: The files whose bytes this evaluator's fingerprint covers. The harness
#: plugin's are in here too: its scorer runs every session of this one.
_SOURCES = ("rsiplat_evals_solvers/plan_weights_backend.py", "rsiplat_evals_solvers/plan_weights.py",
            "rsiplat_evals_solvers/plan_harness_backend.py", "rsiplat_evals_solvers/plan_harness.py",
            "rsiplat_evals_harness_support/dsh_harness_worker.py",
            "rsiplat_evals_solvers/solver_checker_backend.py",
            "rsiplat/self_iteration.py", "rsiplat/serve.py", "rsiplat/runner/engines.py")


class PlanWeightsError(PlanHarnessError):
    pass


def weights_digest(path) -> str:
    """The one identity of a weights candidate: the broker's own payload digest.

    The broker writes ``payload_digest`` into every reference's and attempt's
    ``execution_context.candidate_sha256`` under the target's own candidate
    kind, so this reads the same bytes the same way (see
    ``harness_digest``, which had to be corrected for exactly this).
    """
    from rsiplat.monitor import payload_digest
    return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))


def plan_weights_fingerprint(protocol) -> str:
    from rsiplat.plugin_trees import package_file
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


class PlanWeightsScorer(PlanHarnessScorer):
    """Candidate weights -> served on their own lease -> the fixed harness's sessions -> the checker."""

    PURPOSE = "weights_evaluation"
    SUMMARY = "plan_weights.json"

    def __init__(self, host, runner, protocol, *, splits_root, brief, session_channels, sources,
                 runtime_source_root, harness_root, adapter_base, candidate_service, mount_root=None,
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
        self.service = dict(candidate_service)
        #: The run's Agent workspace. A path inside it is already in the lease's
        #: own mount, so it is served from there instead of being copied in.
        self.mount_root = Path(mount_root).resolve() if mount_root else None
        self.candidate_facts = {}
        self.served = {}
        #: The Host-frozen copy of the pristine base, as ``reference_bound``
        #: hands it over: the comparison arm is scored at that path, not at the
        #: configured one (``rsiplat.eval_broker.bind_reference`` freezes it).
        self.pristine_reference = None
        #: Set only while the candidate's server is up (``_session_driver``).
        self._endpoint_now = None

    # -- what a candidate is ----------------------------------------------------------

    def _candidate(self, path):
        """Whether this candidate is an adapter over the base, or the pristine base itself."""
        from rsiplat.self_iteration import validate_adapter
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

    def _lease_path(self, compute, lease, path, target):
        """Where the lease sees ``path``: its own mount when it is inside it, else a copy."""
        from rsiplat.generation import PLATFORM_MOUNT_ROOT
        if self.mount_root is not None and path.is_relative_to(self.mount_root):
            return PurePosixPath(PLATFORM_MOUNT_ROOT.as_posix()) / path.relative_to(self.mount_root).as_posix()
        compute.put(lease, path, str(target))
        return target

    def _serve_argv(self, base, adapter, rank, *, served):
        """The server command line for one candidate: base alone, or base plus the adapter."""
        from rsiplat.serve import build_vllm_serve_argv
        service = self.service
        extra = ["--trust-remote-code", *[str(item) for item in service.get("server_args", ())]]
        if adapter is None:
            argv = build_vllm_serve_argv(base, port=int(service["port"]),
                                         extra=(*extra, "--served-model-name", served))
        else:
            from rsiplat.driver_services.vllm import lora_rank
            # The weights stay the base model's: the adapter answers under its
            # own served name and nothing is ever merged into a checkpoint.
            argv = build_vllm_serve_argv(base, port=int(service["port"]), adapter=adapter, adapter_name=served,
                                         max_lora_rank=lora_rank(rank),
                                         extra=(*extra, "--served-model-name", served + "-base"))
        environment = dict(service.get("environment") or {})
        if environment:
            argv = ["env", *["%s=%s" % (key, value) for key, value in sorted(environment.items())], *argv]
        return argv

    @contextmanager
    def _serve_candidate(self):
        """Serve the candidate on a deploy lease of this evaluation's own, for its scoring."""
        import urllib.request
        from rsiplat.serve import wait_serve_healthy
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
            base = self._lease_path(compute, lease, self.adapter_base, PurePosixPath("/job/base_model"))
            adapter = None
            if facts["form"] == "adapter":
                adapter = self._lease_path(compute, lease, facts["path"], PurePosixPath("/job/candidate_adapter"))
            argv = self._serve_argv(base, adapter, facts["rank"], served=served)
            self.host.launch_vllm_serve(lease, weight_dir=base, port=port, argv=argv)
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
                               "base_in_lease": str(base), "adapter_in_lease": None if adapter is None else str(adapter)}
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
            log = compute.connect_exec(lease, ["tail", "-n", "200", "/tmp/vllm-serve-%d.log" % port], timeout_s=30)
            payload = {"exit_code": log.exit_code, "stdout": log.stdout, "stderr": log.stderr}
        except Exception as error:  # noqa: BLE001 -- a missing log is itself the finding
            payload = {"available": False, "error_type": type(error).__name__}
        try:
            (directory / "serve_diagnostics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    # -- the sessions' model is that server --------------------------------------------

    def _driver_spec(self):
        """The candidate's server, metered by the run's own request bound.

        The bound comes from the run's managed Driver transport: the candidate
        serves the same base model at the same context, so the same bound
        applies and every session's tokens land in the run's budget. The
        service *binding* does not come along -- that guards the Driver's own
        lease, and this endpoint is a lease of this evaluation's, so a guard on
        the Driver's deployment would refuse every candidate request.
        """
        managed = getattr(self.host, "_managed_driver_spec", None)
        transport = dict(getattr(managed, "driver_transport", None) or {})
        if managed is None or not transport.get("advertise_host"):
            raise BackendError("scoring served weights needs the run's metered Driver transport with an "
                               "advertise_host; evaluated sessions are never sent to a model unmetered")
        for key in ("service_binding", "service_identity"):
            transport.pop(key, None)
        transport["port"] = 0
        endpoint = self._endpoint_now
        if endpoint is None:
            raise BackendError("the candidate's own server is not up: nothing may drive these sessions")
        spec = replace(managed.driver, kind="openai_compatible", base_url=endpoint["base_url"],
                       model=endpoint["model"], api_key_env="", image_input=bool(self.session["image_input"]))
        return spec, transport

    @contextmanager
    def _session_driver(self):
        """The harness plugin's metered proxy, in front of the candidate's own server."""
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

    def _validate_candidate(self, candidate):
        """An adapter, or the pristine base: the scorer decides which, and refuses the rest."""
        self.scorer._candidate(candidate)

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
           "host_forward", "plan_weights_capabilities", "plan_weights_fingerprint",
           "register_plan_weights_evaluation", "weights_digest"]
