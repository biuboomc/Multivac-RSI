"""Host-side command evaluation runtime.

This is the first concrete EvaluationAdapter runtime.  It does not know about
GPQA, AIME, lm-eval, or a particular vendor: a configured evaluator command
receives a candidate path and a prepared target JSON, then emits a stable
metrics receipt.  The caller is responsible for running it in a pinned image
and enforcing the task's data/network ACL.
"""

from __future__ import annotations

import json
import inspect
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.adapters import ArtifactAdapter, ComputeAdapter, EnvironmentAdapter
from multivac_rsi.config_snapshot import freeze_json, thaw_json


class EvaluationRuntimeError(RuntimeError):
    """An evaluator run that produced no receipt this layer can use.

    The message is value-free, and the evaluator's own output goes in
    ``detail`` instead. A failing evaluator prints what it was evaluating: on a
    held-out suite that is the instances, and sometimes their answers. This
    used to be formatted into the message, where every caller that reports
    ``str(error)`` -- the Agent's own error among them -- carried it along.

    ``deterministic`` says that submitting the same thing again cannot change
    the outcome, because what is wrong is the evaluator's declaration rather
    than this candidate or this run of it. It is the same line
    :class:`eval_broker.EvaluationProjectionError` draws on the backend path:
    past it, there is nothing for the Agent to retry.
    """

    def __init__(self, *args: object, detail: str | None = None,
                 deterministic: bool = False) -> None:
        super().__init__(*args)
        #: The evaluator's own output, for the Host to retain. Never for the Agent.
        self.detail = detail
        #: Whether an identical submission would fail in exactly this way.
        self.deterministic = deterministic


@dataclass(frozen=True)
class EvaluationRuntimeContext:
    """Host-only dependencies for trusted evaluation plugins, never target JSON.

    Evaluation implementations use the same policy-gated compute and artifact
    interfaces as other platform operations. No scheduler connection or driver
    credentials are included in this context.
    """
    compute: ComputeAdapter
    artifacts: ArtifactAdapter
    journal: object
    run_dir: Path
    environment: EnvironmentAdapter | None = None


def _create_evaluation(registry, kind, name, target, runtime_context):
    registration = registry.describe(kind, name)
    parameters = inspect.signature(registration.factory).parameters
    kwargs = {"target":thaw_json(freeze_json(target))}
    # Opt-in by a declared keyword, not by **kwargs: existing factories keep
    # their contract and cannot accidentally forward a Host object to a library.
    if "runtime_context" in parameters:
        if runtime_context is None and parameters['runtime_context'].default is inspect.Parameter.empty:
            raise EvaluationRuntimeError("evaluation factory requires a Host runtime_context")
        kwargs["runtime_context"] = runtime_context
    return registry.create(kind,name,**kwargs)


#: The entry-point group an evaluation adapter registers into, by the name an
#: evaluation target's ``adapter`` field selects. Each entry loads one object
#: with two factories, ``adapter(target, runtime_context=None)`` and
#: ``backend(target, runtime_context=None)``: the synchronous evaluation
#: adapter and its asynchronous evaluation backend. Every framework adapter
#: (lm-eval, inspect_ai, evalscope, ...) is a plugin that registers here;
#: none of them is part of the platform, and this package names none of them.
ADAPTER_GROUP = "multivac_rsi.evaluation_adapters"


def default_evaluation_registry(*, discover: bool = True) -> AdapterRegistry:
    """The platform's two evaluation mechanisms, plus every installed evaluation adapter plugin.

    The platform registers only what is a mechanism rather than a scorer:
    ``command`` (run a configured evaluator command and read its receipt) and
    ``evaluation_group`` (compose several configured targets into one
    lifecycle). Everything that adapts an evaluation framework is found
    through :data:`ADAPTER_GROUP` in every installed distribution, the way a
    third party's adapter is, and is imported only when a target selects it.

    ``discover=False`` skips the entry points: a worker has no distribution
    metadata and registers the one adapter its request names instead
    (:func:`register_adapter_reference`).
    """
    from multivac_rsi.evaluation_execution import configured_scoring_adapter

    registry = AdapterRegistry()
    def command_adapter(target,runtime_context=None):
        return configured_scoring_adapter(CommandEvaluationAdapter.from_target,target,runtime_context)
    registry.register("evaluation", "command", command_adapter)
    from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
    def command_backend(target,runtime_context=None):
        command_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:command_adapter(configured,runtime_context),
            EvaluationCapabilities(name="command",modalities=frozenset({"*"}),candidate_kinds=frozenset({"*"})))
    registry.register("evaluation_backend", "command", command_backend)
    from multivac_rsi.evaluation_group import GroupEvaluationAdapter
    def group_adapter(target,runtime_context=None):
        return GroupEvaluationAdapter(target,registry,runtime_context)
    def group_backend(target,runtime_context=None):
        # Negotiate every component before returning an executor or handle.
        group_adapter(target,runtime_context)
        return ThreadedEvaluationBackend(lambda configured:group_adapter(configured,runtime_context),
            EvaluationCapabilities(name='evaluation_group',modalities=frozenset({'*'}),
                                   candidate_kinds=frozenset({'*'})))
    registry.register('evaluation','evaluation_group',group_adapter)
    registry.register('evaluation_backend','evaluation_group',group_backend)
    if discover:
        from multivac_rsi.plugin_reference import installed
        for entry in sorted(installed(ADAPTER_GROUP), key=lambda item: item.name):
            _register_entry(registry, entry.name, entry.load, str(entry.value))
    return registry


def _register_entry(registry, name, load, reference):
    """Register one adapter plugin under both kinds, importing it only when a target selects it."""
    def lazy(kind):
        def factory(target, runtime_context=None):
            registration = load()
            make = getattr(registration, kind, None)
            if not callable(make):
                raise EvaluationRuntimeError(ADAPTER_GROUP + ":" + name + " has no " + kind + " factory")
            return make(target, runtime_context)
        return factory
    metadata = {"entry_point": reference, "group": ADAPTER_GROUP}
    registry.register("evaluation", name, lazy("adapter"), metadata=metadata)
    registry.register("evaluation_backend", name, lazy("backend"), metadata=metadata)


def adapter_reference(name: str) -> str | None:
    """``module:attr`` of the installed plugin registering adapter ``name``; ``None`` for a core transport adapter.

    At most one installed distribution may register a name. What a worker
    imports for a target is this reference, never a name it would have to
    look up in metadata it does not have. A name no distribution registers
    (one a caller registered in its own registry, or one an explicitly
    selected ``multivac_rsi.adapters`` plugin supplies) has no reference either.
    """
    if name in {"command", "evaluation_group"}:
        return None
    from multivac_rsi.plugin_reference import installed
    matches = [entry for entry in installed(ADAPTER_GROUP) if entry.name == name]
    if not matches:
        return None
    if len(matches) != 1:
        raise EvaluationRuntimeError("evaluation adapter " + repr(name) + " requires exactly one "
                                     + ADAPTER_GROUP + " entry point; found " + str(len(matches)))
    return str(matches[0].value).partition(" ")[0].strip()


def adapter_package(name: str) -> str:
    """The top-level package whose code a worker needs to run adapter ``name``."""
    reference = adapter_reference(name)
    return "multivac_rsi" if reference is None else reference.partition(":")[0].partition(".")[0]


def register_adapter_reference(registry, name: str, reference: str) -> None:
    """Register adapter ``name`` from an explicit ``module:attr`` (a worker's request carries it)."""
    module, separator, attribute = str(reference).partition(":")
    if not module or not separator or not attribute:
        raise EvaluationRuntimeError("evaluation adapter reference must be module:attr: " + repr(reference))

    def load():
        import functools
        import importlib
        return functools.reduce(getattr, attribute.split("."), importlib.import_module(module))
    _register_entry(registry, name, load, reference)


def evaluation_adapter_from_config(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                                   runtime_context: EvaluationRuntimeContext | None = None) -> object:
    """Host-only assembly; configuration cannot import arbitrary Python code."""
    registry = registry if registry is not None else default_evaluation_registry()
    name = str(target.get("adapter") or "").strip()
    adapter = _create_evaluation(registry,"evaluation",name,target,runtime_context)
    return registry.validate("evaluation", adapter)


def evaluator_for_target(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                         runtime_context=None) -> tuple[object | None, object | None]:
    """``(adapter, backend)`` for one evaluation target: exactly one is set.

    The choice was written out at the single site that opened a session from a
    package. A second session on a second set has to make the identical
    choice, and a target scored through a backend in one session and an
    adapter in the other is two different measurements of the same set, so
    the decision lives here rather than in each caller.
    """
    registry = registry if registry is not None else default_evaluation_registry()
    lifecycle = bool(target.get("backend_api_version")
                     or target.get("execution_mode") == "async"
                     or target.get("required_capabilities"))
    if not lifecycle and target.get("adapter") in registry.names("evaluation"):
        return (evaluation_adapter_from_config(target, registry=registry,
                                               runtime_context=runtime_context), None)
    return (None, evaluation_backend_from_config(target, registry=registry,
                                                 runtime_context=runtime_context))


def evaluation_backend_from_config(target: Mapping[str, object], *, registry: AdapterRegistry | None = None,
                                   runtime_context: EvaluationRuntimeContext | None = None) -> object:
    from multivac_rsi.evaluation_backend import evaluation_requirement_errors, negotiate_evaluation_backend, EvaluationCapabilityError

    registry = registry if registry is not None else default_evaluation_registry()
    reasons = evaluation_requirement_errors(target)
    if reasons:
        raise EvaluationCapabilityError("; ".join(reasons))
    backend = _create_evaluation(registry,"evaluation_backend",str(target.get("adapter") or ""),target,runtime_context)
    try:
        negotiate_evaluation_backend(backend, target)
        return backend
    except Exception:
        close = getattr(backend, "close", None)
        if callable(close):
            close()
        raise


@dataclass
class CommandEvaluationAdapter:
    name: str
    command: tuple[str, ...]
    evaluator_fingerprint: str
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "CommandEvaluationAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvaluationRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        if not isinstance(command, (list, tuple)) or not command:
            raise EvaluationRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise EvaluationRuntimeError("evaluator_runtime fingerprint or image is required")
        raw_env = runtime.get("env")
        return cls(
            name=str(target.get("adapter") or "command").strip(),
            command=tuple(str(x) for x in command),
            evaluator_fingerprint=fingerprint,
            timeout_s=int(runtime.get("timeout_s") or 7200),
            env={str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, Mapping) else {},
        )

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, receipt_path: Path,
              run_dir: Path) -> list[str]:
        replacements = {
            "{candidate}": str(candidate),
            # The directory holding the candidate, which is not always inside
            # the run directory: an evaluator reached through a container needs
            # to mount both, and a path it cannot see is a failure inside
            # someone else's tool rather than a message about the candidate.
            "{candidate_dir}": str(Path(str(candidate)).parent),
            "{target}": str(target_path),
            "{receipt}": str(receipt_path),
            "{run_dir}": str(run_dir),
        }
        argv: list[str] = []
        for token in self.command:
            value = token
            for marker, replacement in replacements.items():
                value = value.replace(marker, replacement)
            argv.append(value)
        if not any("{receipt}" in token for token in self.command):
            # The declaration, not the candidate: there is nowhere for this
            # evaluator to put its metrics, and that is true of every
            # submission to it.
            raise EvaluationRuntimeError("evaluator command must contain {receipt}",
                                         deterministic=True)
        return argv

    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt:
        self._last_receipt = None
        run = Path(run_dir)
        target_path = self.prepare(target, run_dir=run)
        receipt_path = run / "receipt.json"
        env = os.environ.copy()
        env.update(self.env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           receipt_path=receipt_path, run_dir=run),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise EvaluationRuntimeError(f"evaluator timed out after {self.timeout_s}s") from exc
        if proc.returncode != 0:
            # The evaluator's own words stay in the message as well as in
            # ``detail``, because two framework evaluations (deepeval,
            # genai_perf) explain a failed profile through exactly this text
            # and are tested on it. What must not carry it is anything the
            # Agent reads, and that is now the broker's own message rather
            # than this one (``EvalBroker._score_all``).
            output = (proc.stderr or proc.stdout or "")[-1000:]
            raise EvaluationRuntimeError(
                f"evaluator exited {proc.returncode}: {output}", detail=output,
            )
        if not receipt_path.is_file():
            raise EvaluationRuntimeError("evaluator did not write receipt.json")
        try:
            raw = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationRuntimeError("invalid evaluator receipt") from exc
        metrics = raw.get("metrics") if isinstance(raw, Mapping) else None
        if not isinstance(metrics, Mapping) or not metrics:
            raise EvaluationRuntimeError("receipt.metrics must be a non-empty object")
        # What the evaluator said about its own measurement, kept. Only the
        # metrics used to survive this step, so a user-source evaluator's
        # per-item outcome record (``outcome_classes``) reached the Broker as
        # nothing at all -- and the two rules that read it, the in-round
        # refusal and the final one, cannot refuse what they cannot see. The
        # same loss is why ``configured.receipt_round_validity`` reads the file
        # from disk instead of the receipt it is handed.
        # ``returncode`` is written after, so it stays this adapter's own fact
        # and an evaluator cannot overwrite it with a number of its choosing.
        declared = raw.get("metadata") if isinstance(raw, Mapping) else None
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=raw.get("evaluator_fingerprint", self.evaluator_fingerprint),
            model_fingerprint=raw.get("model_fingerprint", target.get("execution_context", {}).get("candidate_sha256")),
            metrics={str(k): float(v) for k, v in metrics.items()},
            artifact=str(receipt_path),
            metadata={**({str(k): v for k, v in declared.items()} if isinstance(declared, Mapping) else {}),
                      "returncode": proc.returncode},
        )
        from multivac_rsi.evaluation_backend import validate_evaluation_receipt
        receipt = validate_evaluation_receipt(receipt, target)
        self._last_receipt = receipt
        return receipt

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            selected = {str(k): v for k, v in receipt.metrics.items() if k in {str(x) for x in allowed}}
        else:
            selected = dict(receipt.metrics)
        return {"adapter": receipt.adapter, "metrics": selected}


__all__ = ["ADAPTER_GROUP", "CommandEvaluationAdapter", "EvaluationRuntimeError", "adapter_package", "adapter_reference",
           "default_evaluation_registry", "evaluation_adapter_from_config", "register_adapter_reference"]
