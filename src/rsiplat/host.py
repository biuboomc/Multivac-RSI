"""Host assembly: wire Task Spec + backend into a run and hand the agent its context.

``Host`` owns every host-side object (gateway, ledger, budget, archive,
feedback channel, artifact store). The outer loop (hidden eval, judge,
regression monitor, supervisor) operates on ``Host``; the improver only ever
receives ``host.agent_context()``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from rsiplat.agent import AgentContext, LLMClient
from rsiplat.archive import Archive, ArchiveClient
from rsiplat.artifacts import ArtifactStore
from rsiplat.budget import Budget, Ledger
from rsiplat.compatibility import CompatibilityView, ComputeCompatibilityLayer
from rsiplat.compute.backend import ComputeBackend
from rsiplat.agent_gate import AGENT_GATE_ENV, AGENT_GATE_LISTEN_ENV, AGENT_GATE_TOKEN_ENV, AgentGateServer
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.gateway import PolicyGateway, SecretStore
from rsiplat.compute.lease import LeaseId, LeaseReceipt, Requester
from rsiplat.feedback import FeedbackChannel
from rsiplat.generation import GenerationRegistry, PLATFORM_MOUNT_ROOT
from rsiplat.image import DockerRuntime
from rsiplat.initialization import Initializer, InitializationResult, default_workplace_initializer
from rsiplat.plan_compile import ExecutionPlan, LogicalCycleIntent, compile_cycle_plan as _compile_cycle_plan
from rsiplat.services import ArtifactClient, EnvService, InferService, TrainService
from rsiplat.spec import TaskSpec
from rsiplat.targets import TargetDescriptor, TargetScope
from rsiplat.verify import VerifyService
from rsiplat.workcontainer import WorkContainer, WorkContainerSpec


@dataclass
class Host:
    task: TaskSpec
    backend: ComputeBackend
    run_dir: Path
    ledger: Ledger
    budget: Budget
    artifacts: ArtifactStore
    gateway: PolicyGateway
    archive: Archive
    feedback: FeedbackChannel
    workspace: Path
    llm: LLMClient | None = None
    _ctx: AgentContext | None = field(default=None, repr=False)
    _compatibility: CompatibilityView | None = field(default=None, repr=False)
    _agent_work: WorkContainer | None = field(default=None, repr=False)
    _init_result: InitializationResult | None = field(default=None, repr=False)
    _agent_gate: AgentGateServer | None = field(default=None, repr=False)

    @classmethod
    def create(cls, task: TaskSpec, backend: ComputeBackend, run_dir: str | Path,
               secrets: Mapping[str, str] | None = None, llm: LLMClient | None = None) -> "Host":
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        task.save(run_dir / "task_spec.json")
        ledger = Ledger(run_dir / "ledger.jsonl")
        budget = Budget(task.budget, ledger)
        artifacts = ArtifactStore(run_dir / "artifacts")
        workspace = run_dir / "workspace"
        workspace.mkdir(exist_ok=True)
        sandbox_roots: list[Path] = [run_dir, workspace, artifacts.root, run_dir / "scratch"]
        broot = getattr(backend, "root", None)
        if broot is not None:
            sandbox_roots.append(Path(broot))
        gateway = PolicyGateway(
            task,
            backend,
            budget,
            artifacts,
            SecretStore(secrets),
            run_dir / "scratch",
            path_sandbox_roots=sandbox_roots,
        )
        archive = Archive(ledger, run_dir / "archive.jsonl")
        feedback = FeedbackChannel(task.feedback)
        return cls(task=task, backend=backend, run_dir=run_dir, ledger=ledger, budget=budget, artifacts=artifacts,
                   gateway=gateway, archive=archive, feedback=feedback, workspace=workspace, llm=llm)

    # ---- agent side ---------------------------------------------------------
    def agent_context(self) -> AgentContext:
        if self._ctx is None:
            compute = ComputeClient(self.gateway, Requester.AGENT)
            self._ctx = AgentContext(
                task=self.task.agent_view(),
                compute=compute,
                artifacts=ArtifactClient(self.artifacts, self.workspace),
                archive=ArchiveClient(self.archive, self.task.feedback),
                verify=VerifyService(compute, self.artifacts, self.task, self.ledger),
                train=TrainService(compute, self.artifacts, self.task),
                infer=InferService(compute, self.task),
                env=EnvService(compute, self.artifacts, self.task),
                feedback=self.feedback.view(),
                budget=self.budget.view(),
                workspace=self.workspace,
                llm=AgentContext.wrap_llm(self.llm, self.budget),
                _budget_host=self.budget,
                compatibility=self._compatibility,
                work=self._agent_work,
                image_runtime=(DockerRuntime(self._agent_work)
                               if self._agent_work is not None and self._compatibility is not None
                               and {"image.build", "container.run"} & self._compatibility.features else None),
            )
        return self._ctx

    def compatibility_layer(self, targets: tuple[TargetDescriptor, ...] = (),
                            resources: Mapping[str, object] | None = None,
                            features: tuple[str, ...] = ()) -> ComputeCompatibilityLayer:
        """Return the adapter through which bootstrap can inspect capabilities."""
        return ComputeCompatibilityLayer(self.host_compute(), self.backend.capabilities(), targets, resources, features)

    def initialize_agent(self, initializer: Initializer, *,
                         work_spec: WorkContainerSpec | None = None,
                         targets: tuple[TargetDescriptor, ...] = (),
                         scope: TargetScope | None = None,
                         resources: Mapping[str, object] | None = None,
                         features: tuple[str, ...] = ()) -> InitializationResult:
        """Provision a work container and let the agent compose its own workplace."""
        if self._agent_work is not None:
            raise RuntimeError("agent work container already initialized")
        requested_role = (work_spec or WorkContainerSpec()).role
        role_policy = self.task.roles[requested_role]
        if role_policy.ro_mounts or role_policy.rw_mounts:
            raise ValueError(
                f"isolated agent work container refuses host mounts for role {requested_role.value}"
            )
        adapter = self.compatibility_layer(targets, resources, features)
        self._compatibility = adapter.describe(scope)
        self._agent_work = adapter.open_work_container(work_spec)
        try:
            self._agent_work.start()
            self._ctx = None
            result = initializer.initialize(self.agent_context(), self._agent_work)
            if not result.ready:
                self._agent_work.close()
                self._agent_work = None
                raise RuntimeError(f"agent initialization failed: {result.note}")
            self._init_result = result
            return result
        except Exception:
            if self._agent_work is not None:
                self._agent_work.close()
                self._agent_work = None
            raise

    def bootstrap_workplace(self, initializer: Initializer | None = None, **kwargs) -> InitializationResult:
        """Thin helper: run ``WorkplaceInitializer`` (or a custom one) via ``initialize_agent``.

        Equivalent to ``initialize_agent(default_workplace_initializer(), ...)`` when
        ``initializer`` is omitted. Stores the result on ``last_init_result``.
        """
        return self.initialize_agent(initializer or default_workplace_initializer(), **kwargs)

    def compile_cycle_plan(
        self,
        intent: LogicalCycleIntent | None = None,
        *,
        allow_fallback: bool = False,
        extra_backends: list | None = None,
    ) -> ExecutionPlan:
        """Compile a logical cycle into a physical plan for this host's backend.

        Does **not** run the loop. Typical follow-up::

            plan = host.compile_cycle_plan(LogicalCycleIntent(preferred_medium="local"))
            # backend already matches plan.backend_id — run existing kernel path:
            # InnerLoop(host, KernelCycleImprover(), ...).run()  # HarnessExecutor default

        Extra backends (e.g. stubs under test) may be passed for multi-backend
        selection; by default only ``self.backend`` is considered.
        """
        backends = [self.backend, *(extra_backends or ())]
        return _compile_cycle_plan(
            intent or LogicalCycleIntent(),
            backends,
            allow_fallback=allow_fallback,
        )

    @property
    def last_init_result(self) -> InitializationResult | None:
        """Most recent ``InitializationResult`` from ``initialize_agent``, if any."""
        return self._init_result

    # ---- agent gate (design A) ---------------------------------------------
    def start_agent_gate(self, sock_path: str | Path | None = None) -> Path:
        """Start the Host-side Unix JSON gate the agent CLI talks to.

        Socket defaults to ``<run_dir>/agent.gate.sock``. Sets
        ``RSI_AGENT_GATE`` in the process env and injects the same path into
        future lease policy env (via ``PolicyGateway.set_extra_policy_env``)
        so work units can discover the gate. Writes redacted op audit lines to
        ``<run_dir>/gate_audit.jsonl``. Idempotent if already running
        on the same path.
        """
        import os

        path = Path(sock_path) if sock_path else (self.run_dir / "agent.gate.sock")
        existing = self._agent_gate
        if existing is not None and getattr(existing, "path", None) == path:
            if getattr(existing, "_thread", None) is not None:
                return path
        if existing is not None:
            existing.stop()
            self._agent_gate = None

        def _describe():
            return self._compatibility

        audit = self.run_dir / "gate_audit.jsonl"
        gate = AgentGateServer(
            self.gateway,
            path,
            requester=Requester.AGENT,
            describe_view=_describe,
            audit_path=audit,
        )
        gate.start()
        self._agent_gate = gate
        # Also expose to the current process (tests / host-local CLI).
        os.environ[AGENT_GATE_ENV] = str(path)
        # Optional authenticated TCP for workers that cannot see the Unix socket.
        # Address and token come from the process env. They are not written into images.
        listen = os.environ.get(AGENT_GATE_LISTEN_ENV, "").strip()
        if listen:
            token = os.environ.get(AGENT_GATE_TOKEN_ENV, "")
            try:
                gate.listen_tcp(listen, token)
            except Exception:
                gate.stop()
                self._agent_gate = None
                raise
        return path

    @property
    def agent_gate_path(self) -> Path | None:
        gate = self._agent_gate
        if gate is None:
            return None
        return getattr(gate, "path", None)

    # ---- generation / deploy handover (platform-owned) ----------------------
    @property
    def generations(self) -> GenerationRegistry:
        return self.gateway.generations

    def register_generation(self, generation_id: str | None = None):
        """Platform: record that a generation exists."""
        return self.generations.register(generation_id)

    def mark_generation_served(self, generation_id: str):
        """Platform-only: mark generation served (not model self-report)."""
        return self.generations.mark_served(generation_id)

    def attach_harness(self, generation_id: str):
        """Platform-only: attach harness to the given generation."""
        return self.generations.attach_harness(generation_id)

    def allocate_weight_dir(
        self,
        generation_id: str,
        *,
        mount_root: str | Path | None = None,
    ) -> Path:
        """New child under ``<mount>/self/``; does not overwrite the live dir."""
        root = mount_root if mount_root is not None else PLATFORM_MOUNT_ROOT
        return self.generations.allocate_weight_dir(generation_id, mount_root=root)

    def handover_stop(
        self,
        previous_lid: LeaseId | str,
        *,
        next_generation: str,
    ) -> LeaseReceipt:
        """Platform-checked stop of previous deploy (adapter destroy → rjob stop)."""
        return self.gateway.handover_stop(
            LeaseId(str(previous_lid)),
            next_generation=next_generation,
            requester=Requester.HOST,
        )

    # ---- host side helpers --------------------------------------------------
    def host_compute(self) -> ComputeClient:
        """Ungated client for outer-loop components (heval, judge)."""
        return ComputeClient(self.gateway, Requester.HOST)

    def close(self) -> None:
        if self._agent_gate is not None:
            try:
                self._agent_gate.stop()
            except Exception:
                pass
            self._agent_gate = None
        if self._agent_work is not None:
            self._agent_work.close()
            self._agent_work = None
        self.gateway.shutdown()

    def wipe(self) -> None:
        self.close()
        shutil.rmtree(self.run_dir, ignore_errors=True)
