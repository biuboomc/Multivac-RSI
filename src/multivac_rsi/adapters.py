"""Stable extension contracts for external RSI users.

These protocols deliberately contain no benchmark or vendor assumptions.  A
user adapter can wrap a cluster scheduler, a container runtime, a robot, a simulator, a local
filesystem, Inspect AI, VLMEvalKit, or a private serving stack without
changing the RSI kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence, TypeVar

from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.lease import LeaseId, LeaseReceipt, LeaseSpec, Role
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.training import TrainingAdapter, TrainingCapabilities, TrainingPlan
from multivac_rsi.inference import InferenceAdapter, InferenceCapabilities
from multivac_rsi.algorithm_library import (
    AlgorithmLibraryAdapter,
    AlgorithmLibraryCapabilities,
    CompiledAlgorithmLoop,
    StandaloneAlgorithmAdapter,
    StandaloneAlgorithmCapabilities,
)


class ComputeAdapter(Protocol):
    def provision(self, request: Mapping[str, object]) -> object: ...
    def lease(self, request: Mapping[str, object]) -> object: ...
    def wait(self, handle: object, state: str, timeout_s: float) -> object: ...
    def exec(self, handle: object, argv: Sequence[str], *, env: Mapping[str, str] | None = None,
             timeout_s: float = 3600) -> object: ...
    def logs(self, handle: object, since: float | None = None) -> Iterator[str]: ...
    def put(self, handle: object, source: object, destination: str) -> None: ...
    def get(self, handle: object, source: str, destination: object | None = None) -> object: ...
    def release(self, handle: object) -> object: ...
    def usage(self, handle: object) -> Mapping[str, object]: ...
    #: Backend-declared: whether ``exec`` keeps the environment it is given off
    #: the unit's command line
    #: (:attr:`multivac_rsi.compute.backend.Capabilities.env_out_of_band`). A
    #: caller that delivers a credential through ``exec``'s ``env`` has to read
    #: this and refuse an adapter that does not declare it: a transport writing
    #: ``-e NAME=value`` into an argv publishes the credential to every process
    #: listing on the unit.
    #:
    #: A native adapter must answer the question. Not implementing the method is
    #: not a yes -- the read is ``getattr(compute, "env_out_of_band", None)``, so
    #: silence is ``None`` and such a caller refuses. It stays out of
    #: ``ADAPTER_METHODS["compute"]`` on purpose: an adapter whose transport
    #: cannot make the guarantee is still a usable compute adapter, and is
    #: refused at the one call that needs the guarantee rather than at
    #: registration.
    def env_out_of_band(self) -> bool: ...


class EnvironmentAdapter(Protocol):
    def reset(self, *, seed: int | None = None, state: Mapping[str, object] | None = None) -> object: ...
    def observe(self) -> Mapping[str, object]: ...
    def act(self, action: Mapping[str, object]) -> object: ...
    def snapshot(self) -> object: ...
    def restore(self, snapshot: object) -> None: ...
    def close(self) -> None: ...


class EnvironmentAdapterBridge:
    """Validate and expose a user's environment object through the stable contract.

    The wrapped object may be a simulator, browser session, robot controller,
    filesystem sandbox, or physical device proxy.  The RSI runtime only sees
    these six lifecycle methods and never depends on the concrete environment
    package.
    """

    kind = "environment"
    _REQUIRED = ("reset", "observe", "act", "snapshot", "restore", "close")

    def __init__(self, environment: object):
        missing = [name for name in self._REQUIRED if not callable(getattr(environment, name, None))]
        if missing:
            raise TypeError("environment is missing adapter methods: " + ", ".join(missing))
        self.environment = environment

    def reset(self, *, seed: int | None = None, state: Mapping[str, object] | None = None) -> object:
        return self.environment.reset(seed=seed, state=state)  # type: ignore[attr-defined]

    def observe(self) -> Mapping[str, object]:
        return self.environment.observe()  # type: ignore[attr-defined]

    def act(self, action: Mapping[str, object]) -> object:
        return self.environment.act(action)  # type: ignore[attr-defined]

    def snapshot(self) -> object:
        return self.environment.snapshot()  # type: ignore[attr-defined]

    def restore(self, snapshot: object) -> None:
        self.environment.restore(snapshot)  # type: ignore[attr-defined]

    def close(self) -> None:
        self.environment.close()  # type: ignore[attr-defined]


@dataclass(frozen=True)
class EvaluationReceipt:
    adapter: str
    evaluator_fingerprint: str | None
    model_fingerprint: str | None
    metrics: Mapping[str, float]
    artifact: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


class EvaluationAdapter(Protocol):
    name: str

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> object: ...
    def score(self, candidate: object, target: Mapping[str, object], *, run_dir: Path) -> EvaluationReceipt: ...
    def receipt(self) -> EvaluationReceipt | None: ...
    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping[str, object]) -> Mapping[str, object]: ...


class ArtifactAdapter(Protocol):
    def freeze(self, candidate: object, *, metadata: Mapping[str, object] | None = None) -> object: ...
    def fingerprint(self, candidate: object) -> str: ...
    def store(self, candidate: object, *, name: str | None = None) -> str: ...
    def restore(self, reference: str, *, destination: Path | None = None) -> object: ...


class ModelServingAdapter(Protocol):
    def deploy(self, candidate: object, *, config: Mapping[str, object]) -> object: ...
    def health(self, handle: object) -> Mapping[str, object]: ...
    def infer(self, handle: object, request: Mapping[str, object]) -> Mapping[str, object]: ...
    def handover(self, previous: object | None, current: object) -> object: ...
    def stop(self, handle: object) -> object: ...


class ModelServingAdapterBridge:
    """Validate and delegate an external model-serving lifecycle object."""

    kind = "serving"
    _REQUIRED = ("deploy", "health", "infer", "handover", "stop")

    def __init__(self, serving: object):
        missing = [name for name in self._REQUIRED if not callable(getattr(serving, name, None))]
        if missing:
            raise TypeError("serving adapter is missing methods: " + ", ".join(missing))
        self.serving = serving

    def deploy(self, candidate: object, *, config: Mapping[str, object]) -> object:
        return self.serving.deploy(candidate, config=config)  # type: ignore[attr-defined]

    def health(self, handle: object) -> Mapping[str, object]:
        return self.serving.health(handle)  # type: ignore[attr-defined]

    def infer(self, handle: object, request: Mapping[str, object]) -> Mapping[str, object]:
        return self.serving.infer(handle, request)  # type: ignore[attr-defined]

    def handover(self, previous: object | None, current: object) -> object:
        return self.serving.handover(previous, current)  # type: ignore[attr-defined]

    def stop(self, handle: object) -> object:
        return self.serving.stop(handle)  # type: ignore[attr-defined]


class ComputeClientAdapter:
    """Bridge the existing policy-gated ComputeClient to ComputeAdapter.

    This keeps the kernel independent from the current gateway while allowing
    external users to supply a native adapter with the same high-level shape.
    """

    kind = "compute"

    def __init__(self, client: ComputeClient):
        self.client = client
        self._receipts: dict[str, LeaseReceipt] = {}

    @staticmethod
    def _spec(request: Mapping[str, object]) -> LeaseSpec:
        role = Role(str(request.get("role") or Role.WORKER.value))
        return LeaseSpec(
            role=role,
            image=str(request.get("image") or "python:3.12-slim"),
            timeout_s=int(request.get("timeout_s") or 3600),
            gpu=int(request.get("gpu") or 0),
            gpu_mem_gb=(None if request.get("gpu_mem_gb") is None else int(request["gpu_mem_gb"])),
            cpu=float(request.get("cpu") or 2.0),
            mem_gb=int(request.get("mem_gb") or 8),
            disk_gb=int(request.get("disk_gb") or 20),
            label=str(request.get("label") or "adapter"),
        )

    def provision(self, request: Mapping[str, object]) -> LeaseId:
        return self.lease(request)

    def lease(self, request: Mapping[str, object]) -> LeaseId:
        return self.client.request(self._spec(request))

    def wait(self, handle: object, state: str, timeout_s: float) -> object:
        return self.client.wait(LeaseId(str(handle)), state, timeout_s)

    def exec(self, handle: object, argv: Sequence[str], *, env: Mapping[str, str] | None = None,
             timeout_s: float = 3600) -> object:
        return self.client.exec(LeaseId(str(handle)), list(argv), int(timeout_s), env)

    def logs(self, handle: object, since: float | None = None) -> Iterator[str]:
        return self.client.logs(LeaseId(str(handle)), since)

    def put(self, handle: object, source: object, destination: str) -> None:
        self.client.put(LeaseId(str(handle)), source, destination)  # type: ignore[arg-type]

    def get(self, handle: object, source: str, destination: object | None = None) -> object:
        result = self.client.get(LeaseId(str(handle)), source)
        if destination is not None:
            # ComputeClient already materializes into its artifact store. A
            # native adapter may honor destination; this bridge returns the
            # ArtifactRef so callers retain the platform provenance.
            return result
        return result

    def release(self, handle: object) -> object:
        receipt = self.client.release(LeaseId(str(handle)))
        self._receipts[str(handle)] = receipt
        return receipt

    def usage(self, handle: object) -> Mapping[str, object]:
        receipt = self._receipts.get(str(handle))
        if receipt is None:
            return {}
        usage = receipt.usage
        return {
            "wall_s": usage.wall_s,
            "gpu_s": usage.gpu_s,
            "gpu_idle_s": usage.gpu_idle_s,
            "peak_mem_gb": usage.peak_mem_gb,
            "peak_gpu_mem_gb": usage.peak_gpu_mem_gb,
        }

    def env_out_of_band(self) -> bool:
        """Backend-declared: whether ``exec`` keeps its environment off the argv.

        Forwarded rather than left for the caller to find: this bridge is what
        :attr:`multivac_rsi.evaluation_runtime.EvaluationRuntimeContext.compute`
        carries, so a capability it does not answer is one an evaluation's own
        guard cannot see. Read through this object the capability used to be
        ``None`` for every backend, and a guard that refuses on anything but a
        declared yes refused them all -- including the backend that declares it.
        """
        return self.client.env_out_of_band()


class ArtifactStoreAdapter:
    """Bridge the content-addressed ArtifactStore to ArtifactAdapter."""

    kind = "artifact"

    def __init__(self, store: ArtifactStore):
        self._store = store

    def _ref(self, candidate: object, *, name: str | None = None) -> ArtifactRef:
        if isinstance(candidate, ArtifactRef):
            return candidate
        return self._store.add_path(candidate, name=name)

    def freeze(self, candidate: object, *, metadata: Mapping[str, object] | None = None,
               share: bool | None = None, seal: bool | None = None,
               link_sealed: bool | None = None) -> object:
        """Snapshot ``candidate`` into the store.

        ``metadata["snapshot_excludes"]`` (popped, like ``source_root``) names
        build droppings the snapshot leaves out
        (:data:`multivac_rsi.artifacts.CANDIDATE_SNAPSHOT_EXCLUDES`); what it left out
        is returned as ``metadata["snapshot_dropped"]`` so it is never silent.
        """
        metadata = dict(metadata or {})
        source_root = metadata.pop("source_root", None)
        exclude = tuple(metadata.pop("snapshot_excludes", None) or ())
        meta_share = metadata.pop("share", True)
        meta_seal = metadata.pop("seal", False)
        meta_link_sealed = metadata.pop("link_sealed", False)
        use_share = bool(meta_share if share is None else share)
        use_seal = bool(meta_seal if seal is None else seal)
        use_link_sealed = bool(meta_link_sealed if link_sealed is None else link_sealed)
        if exclude and not isinstance(candidate, ArtifactRef):
            from multivac_rsi.artifacts import snapshot_droppings
            dropped = snapshot_droppings(Path(candidate), exclude)
            if dropped:
                metadata["snapshot_dropped"] = dropped
        if source_root is not None:
            ref = self._store.add_path(candidate, source_root=Path(source_root), exclude=exclude,
                                       share=use_share, seal=use_seal, link_sealed=use_link_sealed)
        elif exclude and not isinstance(candidate, ArtifactRef):
            ref = self._store.add_path(candidate, exclude=exclude, share=use_share, seal=use_seal)
        elif not isinstance(candidate, ArtifactRef) and (not use_share or use_seal):
            ref = self._store.add_path(candidate, share=use_share, seal=use_seal)
        else:
            ref = self._ref(candidate)
        return {"artifact": json.loads(json.dumps(ref.__dict__)), "metadata": metadata}

    def fingerprint(self, candidate: object) -> str:
        return self._ref(candidate).sha256

    def store_artifact(self, candidate: object, *, name: str | None = None) -> str:
        ref = self._ref(candidate, name=name)
        return json.dumps(ref.__dict__, sort_keys=True)

    # Keep the protocol spelling while avoiding a collision with the backing
    # ArtifactStore attribute.
    def store(self, candidate: object, *, name: str | None = None) -> str:  # type: ignore[no-redef]
        return self.store_artifact(candidate, name=name)

    def restore(self, reference: str, *, destination: Path | None = None) -> object:
        raw = json.loads(reference)
        ref = ArtifactRef(**raw)
        source = self._store.resolve(ref)
        if destination is None:
            return source
        dest = Path(destination)
        is_sealed = callable(getattr(self._store, "is_sealed", None)) and self._store.is_sealed(source)
        if (getattr(self._store, "object_store", None) is not None or is_sealed) and not dest.exists():
            from multivac_rsi.artifacts import link_or_copy_tree

            return link_or_copy_tree(source, dest)
        if ref.is_dir:
            import shutil

            shutil.copytree(source, dest, dirs_exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            import shutil

            shutil.copy2(source, dest)
        return dest


@dataclass(frozen=True)
class AdapterRegistration:
    kind: str
    name: str
    factory: Callable[..., object]
    metadata: Mapping[str, object] = field(default_factory=dict)


T = TypeVar("T")


def permitted_adapters(default,adapters,*,kind):
    """The libraries a run permits for one role, by adapter name.

    ``adapters`` is None for a run that configured a single library, which is
    the one-element case of the same rule: the configured default is always
    permitted, and every key is its adapter's own capability identity.
    """
    name=default.capabilities().name
    if adapters is None:return {name:default}
    permitted=dict(adapters)
    if permitted.get(name) is not default:
        raise ValueError('the configured default '+kind+' library must be among the permitted adapters')
    for key,adapter in permitted.items():
        if adapter.capabilities().name!=key:
            raise ValueError('permitted '+kind+' adapter name differs from its capability identity: '+str(key))
    return permitted


class AdapterRegistry:
    """Small explicit registry; task packages select names, not Python imports."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], AdapterRegistration] = {}

    def register(self, kind: str, name: str, factory: Callable[..., object], *,
                 metadata: Mapping[str, object] | None = None) -> None:
        key = (str(kind).strip(), str(name).strip())
        if not all(key):
            raise ValueError("adapter kind and name are required")
        if key in self._items:
            raise ValueError(f"adapter already registered: {key[0]}:{key[1]}")
        self._items[key] = AdapterRegistration(key[0], key[1], factory, dict(metadata or {}))

    def create(self, kind: str, name: str, **kwargs: object) -> object:
        try:
            item = self._items[(str(kind).strip(), str(name).strip())]
        except KeyError as exc:
            raise KeyError(f"unknown adapter: {kind}:{name}") from exc
        return item.factory(**kwargs)

    def validate(self, kind: str, adapter: object) -> object:
        """Fail early when an external adapter misses the stable contract."""
        required = ADAPTER_METHODS.get(str(kind).strip())
        if required is None:
            raise KeyError(f"unknown adapter contract: {kind}")
        missing = [name for name in required if not callable(getattr(adapter, name, None))]
        if str(kind).strip() == "agent_harness" and not hasattr(adapter, "workspace"):
            missing.append("workspace")
        if missing:
            raise TypeError(
                f"adapter {kind!r} is missing required methods: {', '.join(missing)}"
            )
        return adapter

    def describe(self, kind: str, name: str) -> AdapterRegistration:
        return self._items[(str(kind).strip(), str(name).strip())]

    def names(self, kind: str | None = None) -> tuple[str, ...]:
        if kind is None:
            return tuple(f"{k}:{n}" for k, n in sorted(self._items))
        return tuple(n for k, n in sorted(self._items) if k == kind)

    def load_entry_points(
        self,
        *,
        group: str = "multivac_rsi.adapters",
        entries: Sequence[object] | None = None,
    ) -> tuple[str, ...]:
        """Load explicitly requested Python entry points into this registry.

        A task manifest never triggers imports. Callers opt in at Host setup;
        entry-point names use ``kind/name`` (or ``kind.name``), and the loaded
        object is the adapter factory. This keeps third-party packaging out of
        the RSI kernel while making external adapters installable.
        """
        if entries is None:
            from importlib import metadata

            discovered = metadata.entry_points()
            if hasattr(discovered, "select"):
                entries = list(discovered.select(group=group))
            elif isinstance(discovered, Mapping):
                entries = list(discovered.get(group, ()))
            else:
                entries = [item for item in discovered if getattr(item, "group", group) == group]
        loaded: list[str] = []
        for entry in entries:
            raw_name = str(getattr(entry, "name", "")).replace("/", ".")
            if "." not in raw_name:
                raise ValueError(f"adapter entry point name must be kind/name: {raw_name!r}")
            kind, name = raw_name.split(".", 1)
            factory = entry.load()  # type: ignore[attr-defined]
            if not callable(factory):
                raise TypeError(f"adapter entry point {raw_name!r} did not load a factory")
            self.register(
                kind,
                name,
                factory,
                metadata={"entry_point": str(getattr(entry, "value", "")), "group": group},
            )
            loaded.append(f"{kind}:{name}")
        return tuple(loaded)


ADAPTER_METHODS: Mapping[str, tuple[str, ...]] = {
    "inference": ("capabilities", "run", "project_outputs", "project_artifact"),
    "training": ("capabilities", "prepare", "train"),
    "compute": ("provision", "lease", "wait", "exec", "logs", "put", "get", "release", "usage"),
    "environment": ("reset", "observe", "act", "snapshot", "restore", "close"),
    "evaluation": ("prepare", "score", "receipt", "project_feedback"),
    "evaluation_backend": ("capabilities", "evaluate", "status", "wait", "cancel", "resume", "receipt", "usage"),
    "artifact": ("freeze", "fingerprint", "store", "restore"),
    "serving": ("deploy", "health", "infer", "handover", "stop"),
    "agent_driver": ("complete", "health", "usage", "fingerprint"),
    "agent_harness": ("capabilities", "start", "stop", "run_turn", "tools", "session", "resume"),
    "algorithm_library": ("capabilities", "list_algorithms", "compile_loop"),
    "algorithm": ("capabilities", "compile_loop"),
}


__all__ = [
    "ADAPTER_METHODS", "AdapterRegistration", "AdapterRegistry", "ArtifactAdapter", "ArtifactStoreAdapter", "ComputeAdapter",
    "ComputeClientAdapter",
    "EnvironmentAdapter", "EnvironmentAdapterBridge", "EvaluationAdapter", "EvaluationReceipt",
    "ModelServingAdapter", "ModelServingAdapterBridge",
    "TrainingAdapter", "TrainingCapabilities", "TrainingPlan",
    "InferenceAdapter", "InferenceCapabilities",
    "AlgorithmLibraryAdapter", "AlgorithmLibraryCapabilities", "CompiledAlgorithmLoop",
    "StandaloneAlgorithmAdapter", "StandaloneAlgorithmCapabilities",
]
