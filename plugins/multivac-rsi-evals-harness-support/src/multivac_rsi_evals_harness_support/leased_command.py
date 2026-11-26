"""A package's trusted command on a compute lease, with scoped metered models.

The platform's command transport still owns transfer, hashing, usage and release.
Only the private execution environment carries temporary proxy credentials; they
are never put in the serialised target. The original provider key stays on Host.
"""
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
import os

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import ThreadedEvaluationBackend
from multivac_rsi.evaluation_execution import configured_scoring_adapter
from multivac_rsi.evaluation_runtime import CommandEvaluationAdapter


class _PrivateEnvironment:
    def __init__(self, compute, values):
        self.compute, self.values = compute, values

    def __getattr__(self, name):
        return getattr(self.compute, name)

    def exec(self, handle, argv, *, env=None, timeout_s=3600):
        return self.compute.exec(handle, argv, env={**dict(env or {}), **self.values}, timeout_s=timeout_s)


def declared_out_of_band(compute):
    """Whether this compute object's ``exec`` keeps its environment off the argv.

    Two shapes, because the capability is declared in one place and read
    through a wrapper:

    * a method, which is what ``multivac_rsi.compute.client.ComputeClient``
      has, and now also the ``ComputeClientAdapter`` an evaluation context
      carries;
    * a boolean, which is what the backend's ``Capabilities`` carries.

    Anything else is ``None``, and the caller refuses: a backend that cannot
    say it keeps the environment out of the command line is one that may put a
    credential in it.

    Two earlier versions are worth naming, because each was wrong in a way the
    tests of the time could not see. The first read the attribute off the
    context's compute object and compared it with ``True``; it refused every
    real evaluation, because the adapter did not forward the capability, and
    no test saw it because the fixtures carried the boolean. The second asked
    the object the adapter kept behind it (``getattr(compute, "client", None)``),
    which answered for that one wrapper and for nothing else: a native adapter
    -- an object that satisfies the compute protocol without wrapping a client
    -- has no such attribute, so a backend that does keep the environment off
    the argv was refused anyway. The trunk now forwards the capability, so the
    question is put to the object in hand and to nothing behind it.
    """
    declared = getattr(compute, "env_out_of_band", None)
    if callable(declared):
        declared = declared()
    return None if declared is None else declared is True


class LeasedCommand:
    def __init__(self, target, runtime_context, *, host, name, providers, transport,
                 authorize=None, credential_env=None):
        self.name, self.host = name, host
        self.target, self.context = target, runtime_context
        self.providers, self.transport, self.authorize = providers, transport, authorize
        self.credential_env = dict(credential_env or {})
        self._last, self._usage = None, {}

    def prepare(self, target, *, run_dir):
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        return Path(run_dir)

    def score(self, candidate, target, *, run_dir):
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.driver_transport import budgeted_endpoint

        self._last, self._usage = None, {}
        if self.authorize is not None:
            self.authorize(candidate, target)
        # Construct a fresh adapter for this target, including a final split.
        internal = thaw_json(target)
        internal["adapter"] = "command"
        # Everything assembled below is a credential: the scoped model tokens
        # and whatever the package named in ``credential_env``. They reach the
        # lease through the backend's private environment, and a backend
        # without one passes them as ``-e NAME=value``, which leaves them in
        # the command's argv -- in a process listing on the node and in
        # whatever the scheduler records of the submission.
        #
        # The first consumer of this module carries this check in its own
        # preflight, where it refuses before a run starts and is the one that
        # should fire. This is the copy that holds for the next consumer,
        # which will not think to write it: the hole the review found was that
        # forgetting it here turned no test red.
        if self.credential_env or self.providers:
            # Both shapes, because the capability has two: a method on the
            # compute client, which is what a plugin is handed, and a field on
            # the backend capabilities the client reports from. The first
            # version of this compared the bound method with ``True`` -- which
            # no method is -- and so refused every backend, the declaring one
            # included. Nothing here was red because the fixture carried the
            # field; the timing pilot of 2026-11-26 is what measured it.
            out_of_band = declared_out_of_band(self.context.compute)
            if out_of_band is not True:
                raise ValueError(
                    "this evaluation delivers credentials to the lease and this compute "
                    "backend does not declare env_out_of_band: they would be visible in "
                    "the command's argv")
        with ExitStack() as stack:
            environment = {}
            for destination, source in self.credential_env.items():
                if not os.environ.get(source):
                    raise ValueError("missing configured evaluation credential environment: " + source)
                environment[destination] = os.environ[source]
            for label, declared in self.providers.items():
                endpoint = stack.enter_context(budgeted_endpoint(
                    self.host, AgentDriverSpec(**declared), self.transport,
                    purpose=self.name + "_" + label))
                if endpoint.delivery != "tcp":
                    raise ValueError("this command consumer requires TCP model delivery")
                prefix = "MULTIVAC_EVAL_" + label.upper()
                environment.update({prefix + "_URL": endpoint.base_url,
                                    prefix + "_TOKEN": endpoint.api_key,
                                    prefix + "_MODEL": endpoint.model})
            context = replace(self.context, compute=_PrivateEnvironment(self.context.compute, environment))
            adapter = configured_scoring_adapter(CommandEvaluationAdapter.from_target, internal, context)
            try:
                result = adapter.score(candidate, internal, run_dir=run_dir)
            finally:
                self._usage = adapter.usage() if hasattr(adapter, "usage") else {}
        self._last = EvaluationReceipt(
            adapter=self.name, evaluator_fingerprint=result.evaluator_fingerprint,
            model_fingerprint=result.model_fingerprint, metrics=result.metrics,
            artifact=result.artifact, metadata=result.metadata)
        return self._last

    def receipt(self):
        return self._last

    def usage(self):
        return self._usage

    def project_feedback(self, receipt, *, policy):
        allowed = policy.get("metric_allowlist")
        return {"adapter": self.name, "metrics": {k: v for k, v in receipt.metrics.items()
                                                  if allowed is None or k in allowed}}


def register_leased_command(registry, *, name, capabilities, host, providers, transport,
                            authorize=None, credential_env=None):
    """Register one package's scorer; no library or benchmark names are known here."""
    def adapter(target, runtime_context=None):
        if runtime_context is None:
            raise ValueError("a leased evaluator needs its Host runtime context")
        return LeasedCommand(target, runtime_context, host=host, name=name, providers=providers,
                             transport=transport, authorize=authorize, credential_env=credential_env)

    def backend(target, runtime_context=None):
        adapter(target, runtime_context)
        return ThreadedEvaluationBackend(lambda t: adapter(t, runtime_context), capabilities)

    registry.register("evaluation", name, adapter)
    registry.register("evaluation_backend", name, backend)
