"""Host assembly: wire Task Spec + backend into a run and hand the agent its context.

``Host`` owns every host-side object (gateway, ledger, budget, archive,
feedback channel, artifact store). The outer loop (hidden eval, judge,
regression monitor, supervisor) operates on ``Host``; the improver only ever
receives ``host.agent_context()``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from rsiplat.agent import AgentContext, LLMClient
from rsiplat.agent_driver import AgentDriver
from rsiplat.archive import Archive, ArchiveClient
from rsiplat.artifacts import ArtifactStore
from rsiplat.budget import Budget, Ledger, LedgerKind
from rsiplat.compatibility import CompatibilityView, ComputeCompatibilityLayer
from rsiplat.compute.backend import ComputeBackend
from rsiplat.agent_gate import AGENT_GATE_ENV, AGENT_GATE_LISTEN_ENV, AGENT_GATE_TOKEN_ENV, AgentGateServer
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.gateway import PolicyGateway, SecretStore
from rsiplat.compute.lease import LeaseId, LeaseReceipt, LeaseSpec, LeaseState, Requester, Role
from rsiplat.feedback import FeedbackChannel
from rsiplat.generation import GenerationRegistry, PLATFORM_MOUNT_ROOT
from rsiplat.image import DockerRuntime
from rsiplat.serve import (
    DEFAULT_VLLM_BIND_HOST,
    DEFAULT_VLLM_PORT,
    UrlOpener,
    build_vllm_serve_argv,
    copy_model_tree,
    harness_serve_config,
    health_check_serve,
    resolve_base_model_source,
    resolve_deploy_image,
    worker_local_health_argv,
    serve_url_for,
    wait_serve_healthy,
)
from rsiplat.initialization import Initializer, InitializationResult, default_workplace_initializer
from rsiplat.plan_compile import ExecutionPlan, LogicalCycleIntent, compile_cycle_plan as _compile_cycle_plan
from rsiplat.services import ArtifactClient, EnvService, InferService, TrainService
from rsiplat.spec import TaskSpec
from rsiplat.run_authority import RunAuthority, RunAuthorityError, bind_run_authority
from rsiplat.run_intent import RunIntent
from rsiplat.targets import TargetDescriptor, TargetScope
from rsiplat.verify import VerifyService
from rsiplat.workcontainer import WorkContainer, WorkContainerSpec


def _shell_quote(s: str) -> str:
    import shlex
    return shlex.quote(str(s))


@dataclass(frozen=True)
class SelfReferentialBootResult:
    """Outcome of ``Host.run_self_referential_boot`` (startup main path)."""

    generation_id: str
    lease_id: str
    weight_dir: str
    serve_url: str
    harness_attached: bool
    harness_workdir: str
    rsi_id: str | None
    live_weight_dir: str | None
    health_via: str | None
    ok: bool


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
    authority: RunAuthority | None = None
    resumed: bool = False
    accounting_root: Host | None = field(default=None, repr=False)
    _accounting_children: list = field(default_factory=list, repr=False)
    _closed: bool = field(default=False, repr=False)
    llm: LLMClient | None = None
    # Explicit name for the controller model. ``llm`` remains as a backward
    # compatible alias for task packages that construct Host directly.
    agent_driver: AgentDriver | None = None
    # Host-only installed adapters; worker-ready bindings must retain the run's
    # explicit plugin choices instead of reconstructing a built-in registry.
    adapter_registry: object | None = field(default=None,repr=False)
    _ctx: AgentContext | None = field(default=None, repr=False)
    _compatibility: CompatibilityView | None = field(default=None, repr=False)
    _agent_work: WorkContainer | None = field(default=None, repr=False)
    _init_result: InitializationResult | None = field(default=None, repr=False)
    _agent_gate: AgentGateServer | None = field(default=None, repr=False)
    _eval_broker: object | None = field(default=None, repr=False)
    _task_actions: object | None = field(default=None, repr=False)
    _training_action: object | None = field(default=None, repr=False)
    _inference_action: object | None = field(default=None, repr=False)
    _trajectory: object | None = field(default=None, repr=False)

    @classmethod
    def create(cls, task: TaskSpec, backend: ComputeBackend, run_dir: str | Path,
               secrets: Mapping[str, str] | None = None, llm: LLMClient | None = None,
               *, resume: bool = False,
               agent_driver: AgentDriver | None = None,
               run_intent: RunIntent | None = None,
               accounting_host: Host | None = None) -> "Host":
        if llm is not None and agent_driver is not None:
            raise ValueError("pass either llm or agent_driver, not both")
        run_dir = Path(run_dir)
        from rsiplat.execution_accounting import bind_execution_accounting
        accounting_root = bind_execution_accounting(run_dir, accounting_host, resume=resume, persist=False)
        # Detach role policies and nested extras from caller-owned dictionaries.
        task = TaskSpec.from_dict(task.to_dict())
        from rsiplat.compute.service_scope import configured_service_roles
        configured_service_roles(task)
        from rsiplat.service_execution import ServiceExecutionPolicy
        for role in ('train','infer'):
            policy=ServiceExecutionPolicy.from_task(task,role)
            if policy.mode=='tracked':
                caps=backend.capabilities()
                if caps.tracked_executions is not True or any(not callable(getattr(backend,name,None))
                    for name in ('begin_execution','lookup_execution','observe_execution','cancel_execution')):
                    raise ValueError('configured service requires a tracked execution backend')
        if run_intent is not None:
            from dataclasses import replace
            task = replace(task, extra={**task.extra, "run_intent": run_intent.agent_projection()})
        authority = RunAuthority.from_configuration(task, run_intent)
        bind_run_authority(run_dir, authority, resume=resume)
        if accounting_root is not None and not resume:
            bind_execution_accounting(run_dir, accounting_host, resume=False)
        run_dir.mkdir(parents=True, exist_ok=True)
        if resume and not (run_dir / "ledger.jsonl").is_file():
            raise RunAuthorityError("cannot resume authority without persisted budget ledger")
        ledger = Ledger(run_dir / "ledger.jsonl", load_existing=resume)
        if resume and not any(event.ref == "budget.start" for event in ledger.of_kind(LedgerKind.NOTE)):
            raise RunAuthorityError("cannot resume authority without budget.start in ledger")
        task.save(run_dir / "task_spec.json")
        if accounting_root is None:
            budget = Budget.resume(task.budget, ledger) if resume else Budget(task.budget, ledger)
        else:
            budget = accounting_root.budget
            if not resume:
                ledger.record(LedgerKind.NOTE, ref='budget.start', charged=False,
                              data={'started_at_wall': budget.started_at_wall})
        ledger.record(LedgerKind.NOTE, ref="run.authority", charged=False, data={
            "sha256": authority.fingerprint, "run_id": task.run_id, "task_id": task.task_id, "resumed": resume,
        })
        artifacts = ArtifactStore(run_dir / "artifacts")
        workspace = run_dir / "workspace"
        workspace.mkdir(exist_ok=True)
        sandbox_roots: list[Path] = [workspace, artifacts.root, run_dir / "scratch"]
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
            protected_host_paths=[run_dir / name for name in (
                "control", "task_spec.json", "ledger.jsonl", "archive.jsonl", "monitor_trajectory.jsonl",
                "compute_device.jsonl",
            )],
            accounting_group=accounting_root.gateway.accounting_group if accounting_root else None,
            retention_journal=cls._compute_retention_journal(run_dir,budget.ledger,authority,task),
            device_journal=run_dir / "compute_device.jsonl",
        )
        archive = Archive(ledger, run_dir / "archive.jsonl")
        feedback = FeedbackChannel(task.feedback)
        host = cls(task=task, backend=backend, run_dir=run_dir, ledger=ledger, budget=budget, artifacts=artifacts,
                   gateway=gateway, archive=archive, feedback=feedback, workspace=workspace,
                   llm=llm, agent_driver=agent_driver,
                   resumed=resume, authority=authority, accounting_root=accounting_root)
        if accounting_root is not None:
            accounting_root._accounting_children.append(host)
            accounting_root.trajectory_journal().append('execution_scope_bound',
                scope_authority_sha256=authority.fingerprint, resumed=resume)
        return host

    @staticmethod
    def _compute_retention_journal(run_dir,ledger,authority,task):
        from rsiplat.compute.retention_journal import RetentionJournal
        config=task.extra.get('compute_retention',{})
        if not isinstance(config,dict) or set(config)-{'max_checkpoint_bytes'}:
            raise ValueError('compute_retention accepts only max_checkpoint_bytes')
        return RetentionJournal(run_dir/'control'/'compute_leases',ledger,
            {'run_authority_sha256':authority.fingerprint},
            max_checkpoint_bytes=config.get('max_checkpoint_bytes',4194304))

    @classmethod
    def from_task_package(cls, package: object, backend: ComputeBackend, run_dir: str | Path,
                          *, adapter_registry: object | None = None,
                          secrets: Mapping[str, str] | None = None,
                          agent_driver: AgentDriver | None = None,
                          evaluation_environment: object | None = None,
                          defer_evaluation: bool = False,
                          resume: bool = False) -> "Host":
        """Assemble configured task, evaluator and Monitor through one entry."""
        from rsiplat.task_package import TaskPackage, load_task_package
        from rsiplat.eval_broker import EvalBroker
        from rsiplat.initialization import build_inventory, write_run_intent

        if not isinstance(package, TaskPackage):
            package = load_task_package(package)
        host = cls.create(package.task_spec, backend, run_dir, secrets=secrets,
                          agent_driver=agent_driver, resume=resume, run_intent=package.host.run_intent)
        host.adapter_registry=adapter_registry
        try:
            from rsiplat.adapters import ArtifactStoreAdapter, ComputeClientAdapter, EnvironmentAdapterBridge
            from rsiplat.evaluation_runtime import EvaluationRuntimeContext
            runtime_context = EvaluationRuntimeContext(
                compute=ComputeClientAdapter(host.host_compute()), artifacts=ArtifactStoreAdapter(host.artifacts),
                journal=host.trajectory_journal(), run_dir=host.run_dir,
                environment=EnvironmentAdapterBridge(evaluation_environment) if evaluation_environment is not None else None,
            )
            if not defer_evaluation:
                broker = EvalBroker.open_from_package(
                    package, workroot=host.workspace, run_dir=host.run_dir / "heval",
                    journal=host.trajectory_journal(), adapter_registry=adapter_registry, resume=resume,
                    runtime_context=runtime_context,
                )
                host.bind_eval_session(broker=broker)
            projection = package.host.run_intent.agent_projection()
            rsi = host.workspace / ".rsi"
            if resume:
                # Restore execution bindings without regenerating an Agent's
                # research context. A missing context requires an explicit
                # migration, not a silent replay of initial staging.
                for name in ("run_intent.json", "inventory.json", "opening_brief.md"):
                    path = rsi / name
                    if path.is_symlink() or not path.is_file():
                        raise RunAuthorityError("cannot resume without retained Agent context")
                write_run_intent(host.workspace, projection)  # Read/compare only.
            else:
                write_run_intent(host.workspace, projection)
                (rsi / "inventory.json").write_text(json.dumps(build_inventory(host.agent_context()), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                (rsi / "opening_brief.md").write_text(package.agent.opening_brief, encoding="utf-8")
            return host
        except Exception:
            host.close()
            raise

    def set_rsi_id(self, rsi_id: str | None) -> None:
        """Bind this Host/Gateway to a platform RSI id (handover overlap key)."""
        rid = (str(rsi_id).strip() or None) if rsi_id is not None else None
        self.gateway.rsi_id = rid
        self.generations.set_rsi_id(rid)

    @property
    def rsi_id(self) -> str | None:
        return self.gateway.rsi_id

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
                train=TrainService(self.gateway.service_compute('train'), self.artifacts, self.task),
                infer=InferService(self.gateway.service_compute('infer'), self.task),
                env=EnvService(self.gateway.service_compute('env'), self.artifacts, self.task),
                feedback=self.feedback.view(),
                budget=self.budget.view(),
                workspace=self.workspace,
                llm=AgentContext.wrap_llm(self.agent_driver or self.llm, self.budget),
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
            # Research execution is delegated to the configured Agent runtime.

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
    def start_agent_gate(self, sock_path: str | Path | None = None, *,
                         listen_tcp: str | None = None, token: str | None = None,
                         unix_socket: bool = True) -> Path:
        """Start the Host-side Unix JSON gate the agent CLI talks to.

        Socket defaults to ``<run_dir>/agent.gate.sock``. Sets
        ``RSI_AGENT_GATE`` in the process env and injects the same path into
        future lease policy env (via ``PolicyGateway.set_extra_policy_env``)
        so work units can discover the gate. Writes redacted op audit lines to
        ``<run_dir>/gate_audit.jsonl`` and the same session's decision replay to
        ``<run_dir>/monitor_trajectory.jsonl``. Idempotent if already running
        on the same path.
        """
        import os

        # Explicit arguments override ambient settings, including an empty
        # listen address to keep a local gate from opening an ambient TCP port.
        listen = os.environ.get(AGENT_GATE_LISTEN_ENV, "").strip() if listen_tcp is None else listen_tcp
        presented = os.environ.get(AGENT_GATE_TOKEN_ENV, "") if token is None else token
        if not unix_socket and not listen:
            raise ValueError("TCP-only Agent gate requires a listen address")
        path = Path(sock_path) if sock_path else (self.run_dir / "agent.gate.sock")
        existing = self._agent_gate
        if existing is not None and getattr(existing, "path", None) == path:
            if getattr(existing, "_thread", None) is not None or getattr(existing, "_tcp_thread", None) is not None:
                existing.set_trajectory(self.trajectory_journal())
                if listen:
                    existing.listen_tcp(listen, presented)
                return path
        if existing is not None:
            existing.stop()
            self._agent_gate = None

        def _describe():
            return self._compatibility

        audit = self.run_dir / "gate_audit.jsonl"
        journal = self.trajectory_journal()
        gate = AgentGateServer(
            self.gateway,
            path,
            requester=Requester.AGENT,
            describe_view=_describe,
            audit_path=audit,
        )
        gate.set_trajectory(journal)
        if unix_socket:
            gate.start()
        self._agent_gate = gate
        if self._eval_broker is not None:
            gate.set_eval_broker(self._eval_broker)
        if self._task_actions is not None:
            gate.set_task_actions(self._task_actions)
        if self._training_action is not None:
            gate.set_training_action(self._training_action)
        if self._inference_action is not None:gate.set_inference_action(self._inference_action)
        # Also expose to the current process (tests / host-local CLI).
        os.environ[AGENT_GATE_ENV] = str(path)
        # Optional authenticated TCP for workers that cannot see the Unix socket.
        # Address and token come from the process env. They are not written into images.
        if listen:
            try:
                gate.listen_tcp(listen, presented)
            except Exception:
                gate.stop()
                self._agent_gate = None
                raise
        return path

    def monitor_resources(self):
        """Read cached resource records across this accounting tree; no probes."""
        rows = []
        for owner in [self, *self._accounting_children]:
            for row in owner.gateway.monitor_snapshot():
                rows.append({**row, 'scope': owner.run_dir.name})
        return rows

    def trajectory_journal(self):
        """Host-owned decision replay. Lives beside gate_audit, not in the agent workspace."""
        from rsiplat.monitor import TrajectoryJournal

        if self._trajectory is None:
            self._trajectory = TrajectoryJournal(self.run_dir / "monitor_trajectory.jsonl")
        return self._trajectory

    def bind_task_actions(self, actions):
        """Trusted startup binds selected actions; no Agent binding operation."""
        from rsiplat.task_actions import TaskActionRegistry
        if not isinstance(actions, TaskActionRegistry):
            raise TypeError("task actions must be a configured TaskActionRegistry")
        if self._task_actions is not None and self._task_actions is not actions:
            raise ValueError("task action bindings cannot change during a live run")
        self._task_actions = actions
        if self._agent_gate is not None:
            self._agent_gate.set_task_actions(actions)
        return actions

    def bind_training_action(self,action):
        """Trusted startup binds training; no Agent reconfiguration operation."""
        if any(not callable(getattr(action,name,None)) for name in ('describe','call','close')):
            raise TypeError('training action must provide describe, call and close')
        if self._training_action is not None and self._training_action is not action:
            raise ValueError('training binding cannot change during a live run')
        self._training_action=action
        if self._agent_gate is not None:self._agent_gate.set_training_action(action)

    def training_action(self):return self._training_action

    def bind_inference_action(self,action):
        if any(not callable(getattr(action,name,None)) for name in ('describe','call','close')):raise TypeError('inference action contract is incomplete')
        if self._inference_action is not None and self._inference_action is not action:raise ValueError('inference binding cannot change')
        self._inference_action=action
        if self._agent_gate is not None:self._agent_gate.set_inference_action(action)

    @property
    def agent_gate_path(self) -> Path | None:
        gate = self._agent_gate
        if gate is None:
            return None
        return getattr(gate, "path", None)

    def evaluation_session(self):
        """Trusted task-plugin access; this service is not an Agent RPC capability."""
        return self._eval_broker

    def bind_eval_session(self, *, broker):
        """Bind a configured Host evaluator; no profile/scorer compatibility."""
        from rsiplat.eval_broker import EvalBroker
        if not isinstance(broker, EvalBroker):
            raise TypeError('bind_eval_session requires a configured EvalBroker')
        self._eval_broker = broker
        gate = self._agent_gate
        if gate is not None:
            gate.set_eval_broker(broker)
        return broker

    # ---- generation / deploy handover (platform-owned) ----------------------
    @property
    def generations(self) -> GenerationRegistry:
        return self.gateway.generations

    def register_generation(self, generation_id: str | None = None):
        """Platform: record that a generation exists."""
        return self.generations.register(generation_id)

    def allocate_weight_dir(
        self,
        generation_id: str,
        *,
        mount_root: str | Path | None = None,
    ) -> Path:
        """New child under ``<mount>/self/``; does not overwrite the live dir."""
        root = mount_root if mount_root is not None else PLATFORM_MOUNT_ROOT
        return self.generations.allocate_weight_dir(generation_id, mount_root=root)

    def copy_base_model_into(
        self,
        generation_id: str,
        *,
        source: str | Path | None = None,
        mount_root: str | Path | None = None,
        weight_dir: str | Path | None = None,
    ) -> Path:
        """Host-side copy of base weights INTO an allocated ``self/<gen>/`` dir.

        ``source`` must be passed explicitly or via env ``RSI_BASE_MODEL_SOURCE``.
        There is no platform MiniCPM default. Never mounts the parent
        ``rsi/models`` tree for the agent.
        """
        self.generations.register(generation_id)
        dest = Path(weight_dir) if weight_dir is not None else self.allocate_weight_dir(
            generation_id, mount_root=mount_root
        )
        src = resolve_base_model_source(source)
        copy_model_tree(src, dest)
        self.generations.set_weight_dir(generation_id, dest)
        return dest

    def request_deploy(
        self,
        generation_id: str,
        *,
        gpu: int = 1,
        cpu: float = 2.0,
        mem_gb: int = 8,
        image: str | None = None,
        timeout_s: int = 3600,
        wait: bool = True,
        wait_timeout_s: float = 3600,
        bind: bool = True,
    ) -> LeaseId:
        """HOST-only ``Role.DEPLOY`` request; bind lease.

        ``image`` must be passed explicitly or via env ``RSI_DEPLOY_IMAGE``.
        There is no welded production deploy-image default. Agent cannot call
        this path (uses ``host_compute``). ``bind=True`` records
        ``deploy_lease_id`` on the generation via ``bind_deploy_lease``.
        """
        self.generations.register(generation_id)
        img = resolve_deploy_image(image)
        host_c = self.host_compute()
        rid = self.rsi_id
        lid = host_c.request(
            LeaseSpec(
                role=Role.DEPLOY,
                image=img,
                timeout_s=int(timeout_s),
                gpu=int(gpu),
                cpu=float(cpu),
                mem_gb=int(mem_gb),
                rsi_id=rid,
            )
        )
        if wait:
            # wait raises on terminal failure / poll timeout; re-read as belt-and-suspenders
            st = host_c.wait(lid, "READY", wait_timeout_s)
            st2 = host_c.state(lid)
            if st not in (LeaseState.READY, LeaseState.RUNNING) or st2 not in (
                LeaseState.READY,
                LeaseState.RUNNING,
            ):
                raise RuntimeError(
                    f"request_deploy: lease {lid} not READY after wait "
                    f"(wait returned {st.value}, state={st2.value})"
                )
        if bind:
            self.generations.bind_deploy_lease(generation_id, lid)
        return lid

    def launch_vllm_serve(
        self,
        lease_id: LeaseId | str,
        *,
        weight_dir: str | Path,
        port: int = DEFAULT_VLLM_PORT,
        bind_host: str = DEFAULT_VLLM_BIND_HOST,
        public_host: str | None = None,
        argv: Sequence[str] | None = None,
        exec_runner: Callable[[Sequence[str]], object] | None = None,
        background: bool = True,
    ) -> str:
        """Start vLLM on the deploy worker; return the candidate ``serve_url``.

        Does **not** mark served — callers must ``mark_generation_served`` after
        a successful health check. ``exec_runner`` is injectable for unit tests
        (no real GPU / docker). Production uses Host ``connect_exec`` with a
        backgrounded shell when ``background=True``.
        """
        lid = LeaseId(str(lease_id))
        cmd = list(argv) if argv is not None else build_vllm_serve_argv(
            weight_dir, host=bind_host, port=port
        )
        if exec_runner is not None:
            exec_runner(cmd)
        else:
            # Background via nohup so connect_exec returns; health check gates served.
            if background:
                shell = (
                    "nohup "
                    + " ".join(_shell_quote(a) for a in cmd)
                    + f" > /tmp/vllm-serve-{port}.log 2>&1 & echo $! > /tmp/vllm-serve-{port}.pid"
                )
                run_argv: list[str] = ["bash", "-lc", shell]
            else:
                run_argv = list(cmd)
            result = self.host_compute().connect_exec(lid, run_argv, timeout_s=60)
            if result.exit_code != 0:
                raise RuntimeError("model service launch failed; inspect worker diagnostics")
        host = public_host
        if not host:
            try:
                entry = self.host_compute().machine_entry(lid)
                host = entry.host or "127.0.0.1"
            except Exception:
                host = "127.0.0.1"
        return serve_url_for(host, port)

    def serve_process_alive(self, lease_id: LeaseId | str, *, port: int) -> bool:
        """Read actual worker process state; a failed observation is not exit."""
        code = (
            "import json,os,pathlib,sys; p=pathlib.Path(sys.argv[1]); pid=int(p.read_text().strip()); "
            "s=pathlib.Path('/proc')/str(pid)/'stat'; "
            "print(json.dumps({'alive':s.exists() and s.read_text().rsplit(')',1)[1].split()[0]!='Z'}))"
        )
        result = self.host_compute().connect_exec(LeaseId(str(lease_id)),
            ["python3", "-c", code, f"/tmp/vllm-serve-{int(port)}.pid"], timeout_s=30)
        if result.exit_code != 0:
            raise RuntimeError("model service process-state observation failed")
        value = json.loads(result.stdout)
        if not isinstance(value.get("alive"), bool):
            raise RuntimeError("invalid model service process state")
        return value["alive"]

    def mark_generation_served(
        self,
        generation_id: str,
        *,
        serve_url: str | None = None,
        require_health: bool = True,
        urlopen: UrlOpener | None = None,
        health_attempts: int = 1,
        health_interval_s: float = 0.0,
    ):
        """Platform-only: mark generation served (not model self-report).

        When ``serve_url`` is provided, optionally health-check first, then
        record ``serve_url`` on the generation, then mark served. Existing
        callers that omit ``serve_url`` keep prior behaviour (mark only).
        """
        if serve_url:
            if require_health:
                if health_attempts > 1:
                    wait_serve_healthy(
                        serve_url,
                        opener=urlopen,
                        attempts=health_attempts,
                        interval_s=health_interval_s,
                    )
                else:
                    health_check_serve(serve_url, opener=urlopen)
            self.generations.set_serve_url(generation_id, serve_url)
        return self.generations.mark_served(generation_id)

    def attach_harness(
        self,
        generation_id: str,
        *,
        workdir: str | Path | None = None,
        start_harness: bool = True,
        harness_id: str = "stub",
    ):
        """Platform-only: attach harness to ``generation_id`` with on-disk evidence.

        Writing ``serve_url`` alone is not enough for handover: this persists
        ``harness_attached=true`` and ``harness_generation=<id>`` under
        ``<workdir>/.rsi/`` (and optionally starts the stub harness so
        ``.rsi/serve_url`` + markers exist). Returns the generation record.
        """
        rec = self.generations.attach_harness(generation_id)
        wd = Path(workdir) if workdir is not None else Path(self.run_dir)
        wd.mkdir(parents=True, exist_ok=True)
        rsi = wd / ".rsi"
        rsi.mkdir(parents=True, exist_ok=True)
        nl = "\n"
        (rsi / "harness_generation").write_text(generation_id + nl, encoding="utf-8")
        (rsi / "harness_attached").write_text("true" + nl, encoding="utf-8")
        snap = self.generations.snapshot()
        (rsi / "generation_snapshot.json").write_text(
            json.dumps(snap, indent=2) + nl, encoding="utf-8"
        )
        cfg = self.harness_config_for(generation_id)
        (rsi / "harness_config.json").write_text(
            json.dumps(cfg, indent=2) + nl, encoding="utf-8"
        )
        if rec.serve_url:
            (rsi / "serve_url").write_text(str(rec.serve_url) + nl, encoding="utf-8")
        if start_harness:
            from rsiplat.runner import load_harness

            harness = load_harness(harness_id)
            harness.start(workdir=wd, config=cfg)
            # Leave started markers on disk; stop in-process adapter so we do not
            # hold engines across smoke exit (disk evidence remains).
            try:
                harness.stop()
            except Exception:
                pass
        return rec

    def harness_config_for(self, generation_id: str) -> dict[str, object]:
        """Config fragment for ``harness.start`` including attached ``serve_url``.

        Wired: ``serve_url`` + ``harness_generation`` / ``harness_attached`` on
        the config mapping (persisted under ``.rsi/`` by ``attach_harness``).
        Stubbed: auto-rewiring every NewAPI/Codex engine to prefer this URL
        (engines still honour their own ``OPENAI_BASE_URL`` / provider env
        unless a wrapper sets them).
        """
        rec = self.generations.get(generation_id)
        attached = bool(rec and rec.harness_attached)
        return harness_serve_config(
            rec.serve_url if rec else None,
            generation_id=generation_id if attached or rec is not None else None,
            harness_attached=attached,
        )


    @classmethod
    def start_self_referential(
        cls,
        task: TaskSpec,
        backend: ComputeBackend,
        run_dir: str | Path,
        *,
        generation_id: str = "gen1",
        rsi_id: str | None = None,
        secrets: Mapping[str, str] | None = None,
        llm: LLMClient | None = None,
        agent_driver: AgentDriver | None = None,
        **boot_kw: object,
    ) -> tuple["Host", SelfReferentialBootResult]:
        """Startup entry: create Host then run self-referential boot main path.

        Call chain: ``Host.start_self_referential`` → ``Host.create`` →
        ``Host.run_self_referential_boot``. Platform boot and smokes must use
        this Host API (or call ``run_self_referential_boot`` on an existing Host).
        """
        host = cls.create(task, backend, run_dir, secrets=secrets, llm=llm,
                          agent_driver=agent_driver)
        if rsi_id is not None:
            host.set_rsi_id(rsi_id)
        result = host.run_self_referential_boot(generation_id, **boot_kw)  # type: ignore[arg-type]
        return host, result

    def run_self_referential_boot(
        self,
        generation_id: str,
        *,
        rsi_id: str | None = None,
        mount_root: str | Path | None = None,
        model_source: str | Path | None = None,
        skip_copy: bool = False,
        weight_dir: str | Path | None = None,
        gpu: int = 1,
        image: str | None = None,
        health_attempts: int = 1,
        health_interval_s: float = 0.0,
        require_health: bool = True,
        harness_workdir: str | Path | None = None,
        start_harness: bool = True,
        harness_id: str = "stub",
        exec_runner: Callable[[Sequence[str]], object] | None = None,
        urlopen: UrlOpener | None = None,
        wait_deploy: bool = True,
        wait_timeout_s: float = 3600,
        worker_health: bool = True,
    ) -> SelfReferentialBootResult:
        """Self-referential init main path (platform Host API).

        Sequence: ensure mount_space + copy weights into ``self/<gen>`` →
        ``request_deploy`` (explicit image / RSI_DEPLOY_IMAGE, gpu=1) → ``launch_vllm_serve`` →
        health (control-plane urllib and/or worker python+urllib) →
        ``mark_generation_served`` → ``attach_harness`` (on-disk ``.rsi/``).
        """
        import time

        if int(gpu) != 1:
            raise ValueError(f"self-referential boot requires gpu=1 (got {gpu})")
        if rsi_id is not None:
            self.set_rsi_id(rsi_id)

        self.generations.register(generation_id)

        # Production: DEPLOY first so the backend creates the platform RSI dir,
        # then copy into that host-visible tree. Tests inject ``mount_root`` and
        # may copy before deploy (FakeGpuBackend has no platform RSI mkdir).
        lid = None
        root: Path
        if mount_root is not None:
            root = Path(mount_root)
            root.mkdir(parents=True, exist_ok=True)
        else:
            lid = self.request_deploy(
                generation_id,
                gpu=1,
                image=image,
                wait=wait_deploy,
                wait_timeout_s=wait_timeout_s,
                bind=True,
            )
            backend = self.backend
            name = getattr(backend, "_platform_rsi_name", None)
            host_root = getattr(backend, "_rsi_host_root", None)
            if not name or host_root is None:
                raise RuntimeError(
                    "self-referential boot: deploy did not create a platform RSI dir "
                    "(backend._platform_rsi_name / _rsi_host_root missing)"
                )
            root = Path(host_root) / str(name)
            if not root.is_dir():
                raise RuntimeError(f"self-referential boot: platform RSI dir missing: {root}")

        if skip_copy:
            if weight_dir is None:
                raise ValueError("skip_copy requires weight_dir")
            dest = Path(weight_dir)
            dest.mkdir(parents=True, exist_ok=True)
            self.generations.set_weight_dir(generation_id, dest)
        else:
            dest = self.copy_base_model_into(
                generation_id,
                source=model_source,
                mount_root=root,
                weight_dir=weight_dir,
            )
        self.generations.set_live_weight_dir(dest)

        if lid is None:
            lid = self.request_deploy(
                generation_id,
                gpu=1,
                image=image,
                wait=wait_deploy,
                wait_timeout_s=wait_timeout_s,
                bind=True,
            )

        # Worker sees the RSI tree at PLATFORM_MOUNT_ROOT; prefer that path for vLLM
        # when dest lives under the platform RSI host dir.
        serve_weight = dest
        try:
            rel = dest.resolve().relative_to(root.resolve())
            serve_weight = PLATFORM_MOUNT_ROOT / rel
        except Exception:
            serve_weight = dest

        serve_url = self.launch_vllm_serve(
            lid,
            weight_dir=serve_weight,
            exec_runner=exec_runner,
        )

        health_via: str | None = None
        health_ok = not require_health
        last_err = ""
        if require_health:
            local_url = serve_url_for("127.0.0.1", DEFAULT_VLLM_PORT)
            urls = [serve_url]
            if local_url not in urls:
                urls.append(local_url)
            for attempt in range(1, max(1, int(health_attempts)) + 1):
                for url in urls:
                    try:
                        health_check_serve(url, opener=urlopen)
                        health_ok = True
                        health_via = "control_plane"
                        serve_url = url
                        break
                    except Exception as e:  # noqa: BLE001 — try next URL / worker
                        last_err = repr(e)
                if health_ok:
                    break
                if worker_health:
                    try:
                        probe = worker_local_health_argv(port=DEFAULT_VLLM_PORT)
                        er = self.host_compute().connect_exec(lid, probe, timeout_s=60)
                        # Do NOT use `rc or 1`: exit_code=0 is success.
                        rc = getattr(er, "exit_code", None)
                        if rc is None:
                            rc = getattr(er, "returncode", None)
                        if rc is None:
                            rc = 1
                        if int(rc) == 0:
                            health_ok = True
                            health_via = "worker_python"
                            serve_url = local_url
                            break
                        last_err = f"worker_python rc={rc}"
                    except Exception as e2:  # noqa: BLE001
                        last_err = f"worker_python: {e2!r}; prior={last_err}"
                if attempt < health_attempts and health_interval_s > 0:
                    time.sleep(float(health_interval_s))
            if not health_ok:
                raise RuntimeError(
                    f"self-referential boot: serve health failed after "
                    f"{health_attempts} attempts ({last_err})"
                )

        mark_require = require_health and health_via == "control_plane"
        self.mark_generation_served(
            generation_id,
            serve_url=serve_url,
            require_health=mark_require,
            urlopen=urlopen,
            health_attempts=1,
        )
        hwd = (
            Path(harness_workdir)
            if harness_workdir is not None
            else Path(self.run_dir) / "harness"
        )
        rec = self.attach_harness(
            generation_id,
            workdir=hwd,
            start_harness=start_harness,
            harness_id=harness_id,
        )
        return SelfReferentialBootResult(
            generation_id=generation_id,
            lease_id=str(lid),
            weight_dir=str(dest),
            serve_url=str(serve_url),
            harness_attached=bool(rec.harness_attached),
            harness_workdir=str(hwd),
            rsi_id=self.rsi_id,
            live_weight_dir=(
                str(self.generations.live_weight_dir)
                if self.generations.live_weight_dir
                else str(dest)
            ),
            health_via=health_via,
            ok=bool(rec.harness_attached),
        )

    def handover_stop(
        self,
        previous_lid: LeaseId | str,
        *,
        next_generation: str,
        initiator: str | None = "platform",
    ) -> LeaseReceipt:
        """Platform-checked stop of previous deploy (adapter destroy → rjob stop).

        ``initiator`` must be ``next_generation`` or ``"platform"`` (default).
        """
        return self.gateway.handover_stop(
            LeaseId(str(previous_lid)),
            next_generation=next_generation,
            initiator=initiator,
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
        try:
            if self._eval_broker is not None:
                close = getattr(self._eval_broker, "close", None)
                if callable(close):
                    close()
        finally:
            try:
                try:
                    try:
                        if self._inference_action is not None:self._inference_action.close()
                    finally:
                        if self._training_action is not None:self._training_action.close()
                finally:
                    if self._task_actions is not None:self._task_actions.close()
            finally:
                try:
                    if self.accounting_root is None:
                        failures = []
                        for child in reversed(self._accounting_children):
                            try:
                                child.close()
                            except Exception as error:
                                failures.append(error)
                        if failures:
                            raise failures[0]
                finally:
                    try:
                        self.gateway.shutdown()
                    finally:
                        self._closed = True

    def wipe(self) -> None:
        self.close()
        shutil.rmtree(self.run_dir, ignore_errors=True)
