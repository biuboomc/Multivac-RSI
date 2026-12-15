"""Host assembly: wire Task Spec + backend into a run and hand the agent its context.

``Host`` owns every host-side object (gateway, ledger, budget, archive,
feedback channel, artifact store). The outer loop (hidden eval, judge,
regression monitor, supervisor) operates on ``Host``; the improver only ever
receives ``host.agent_context()``.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from multivac_rsi.agent import AgentContext, LLMClient
from multivac_rsi.agent_driver import AgentDriver
from multivac_rsi.archive import Archive, ArchiveClient
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import Budget, Ledger, LedgerKind
from multivac_rsi.compatibility import CompatibilityView, ComputeCompatibilityLayer
from multivac_rsi.compute.backend import ComputeBackend
from multivac_rsi.agent_gate import AGENT_GATE_ENV, AGENT_GATE_LISTEN_ENV, AGENT_GATE_TOKEN_ENV, AgentGateServer
from multivac_rsi.compute.client import ComputeClient
from multivac_rsi.compute.gateway import PolicyGateway, SecretStore
from multivac_rsi.compute.held_leases import HeldLeases, held_dir
from multivac_rsi.compute.lease import LeaseId, LeaseReceipt, LeaseSpec, LeaseState, Requester, Role
from multivac_rsi.feedback import FeedbackChannel
from multivac_rsi.generation import GenerationRegistry, PLATFORM_MOUNT_ROOT
from multivac_rsi.image import DockerRuntime
from multivac_rsi.serve import (
    DEFAULT_SERVE_BIND_HOST,
    DEFAULT_SERVE_PORT,
    UrlOpener,
    copy_model_tree,
    health_check_serve,
    resolve_base_model_source,
    resolve_deploy_image,
    serve_log_path,
    serve_pid_path,
    serve_url_for,
    wait_serve_healthy,
)
from multivac_rsi.initialization import Initializer, InitializationResult, default_workplace_initializer
from multivac_rsi.plan_compile import ExecutionPlan, LogicalCycleIntent, compile_cycle_plan as _compile_cycle_plan
from multivac_rsi.services import ArtifactClient, EnvService, InferService, TrainService
from multivac_rsi.spec import TaskSpec
from multivac_rsi.run_authority import RunAuthority, RunAuthorityError, bind_run_authority
from multivac_rsi.run_intent import RunIntent
from multivac_rsi.targets import TargetDescriptor, TargetScope
from multivac_rsi.verify import VerifyService
from multivac_rsi.workcontainer import WorkContainer, WorkContainerSpec


def _shell_quote(s: str) -> str:
    import shlex
    return shlex.quote(str(s))


#: How long, once the Agent session has ended, the Host waits for evaluations
#: already running to finish before finalization goes on without them (task
#: ``extra.evaluation_drain_timeout_s``, seconds; 0 waits without a bound, which
#: is what every run did before 2026-11-23). Longer than an evaluation's own
#: default allowances (an hour's script evaluation lease, two hours' placement),
#: so it ends only an evaluation those did not.
DEFAULT_EVALUATION_DRAIN_TIMEOUT_S = 10800.0
#: After a drain that ran out, how long ``Host.close`` waits for the evaluation
#: backend to close before it goes on, so the run's result is still written.
EXPIRED_DRAIN_CLOSE_WAIT_S = 60.0
#: Transient exit codes when observing a remote serve PID (command timeout /
#: transport disconnect) and retry backoff before treating observation as failed.
_SERVE_ALIVE_TRANSIENT_EXITS = frozenset({124, 255})
_SERVE_ALIVE_RETRY_BACKOFF_S = (2.0, 5.0)


def evaluation_drain_timeout_s(task: TaskSpec) -> float:
    """The task's ``evaluation_drain_timeout_s``, checked."""
    raw = task.extra.get("evaluation_drain_timeout_s", DEFAULT_EVALUATION_DRAIN_TIMEOUT_S)
    if type(raw) not in (int, float) or not raw >= 0 or raw == float("inf"):
        raise ValueError("evaluation_drain_timeout_s must be a finite number of seconds, 0 or more")
    return float(raw)


#: The predicate every reader of a serve PID file needs, and the one reader
#: that cannot do without it. ``serve.serve_pid_path`` is a fixed path in
#: storage the deployment shares (``/tmp/model-serve-<port>.pid``), so a
#: crashed server, a recycled PID, or a second deployment on the same port can
#: each leave it naming a process that is not the server.
#: ``driver_services.process_identity.PROBE_SOURCE`` validates this same file
#: -- no symlink, at most 32 bytes, digits only, PID >= 1, alive and not a
#: corpse -- because reading the wrong PID returns a wrong answer.
#: ``Host.stop_model_service`` *signals* it, which ends an unrelated process
#: instead, so it gets that predicate and two more that only a signaller
#: needs: ``kill(0, ...)`` reaches every process in the sender's own group and
#: PID 1 is init, and the sender and its parent are never the server it
#: launched. The guard resolves and refuses; it never signals, which is what
#: lets a test hand it a live PID.
SERVE_PID_GUARD = """
def live_start_ticks(pid):
    import pathlib
    stat = pathlib.Path('/proc') / str(pid) / 'stat'
    # Gone, reaped, or not ours to read. ``child_runs._alive`` catches the
    # same three, and the third is the one this guard is most likely to meet:
    # "this process is not ours" is its whole threat model, and a PID that
    # belongs to another user under hidepid raises PermissionError here.
    try:
        fields = stat.read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    if fields[0] in {'Z', 'X', 'x'}:
        return None
    return fields[19]


# Whether SIGKILL may still go to this PID. It goes to the process that was
# signalled, not to whoever holds the PID by then: a PID recycled inside the
# grace window is alive again and is someone else, so escalating on mere
# existence would kill a stranger. Comments, not a docstring: this source is
# itself a triple-quoted string, and a docstring inside it would end it.
def should_escalate(pid, ticks):
    return live_start_ticks(pid) == ticks



def resolve_serve_pid(path):
    import os, pathlib
    pid_file = pathlib.Path(path)
    if pid_file.is_symlink():
        raise ValueError('serve PID file must not be a symlink')
    raw = pid_file.read_bytes()
    if len(raw) > 32 or not raw.strip().isdigit():
        raise ValueError('serve PID file does not hold a PID')
    pid = int(raw.strip())
    if pid < 2:
        raise ValueError('refusing to signal PID %d: 0 is the sender process group, 1 is init'
                         % pid)
    if pid in (os.getpid(), os.getppid()):
        raise ValueError('refusing to signal PID %d: it is the signalling process or its parent'
                         % pid)
    return pid, live_start_ticks(pid)
"""


def _serve_answer(result, needs, what: str) -> dict:
    """The last line of stdout, as JSON, with the keys this caller reads.

    ``LinuxProcessIdentityObserver.__call__`` checks the shape of its own
    answer for the same reason: one banner line on the channel, or a program
    that answered something else entirely, should be a refusal that says so
    rather than a ``JSONDecodeError`` or a ``KeyError`` three lines later.
    Taking the last line is what makes a banner harmless.
    """
    lines = (result.stdout or "").strip().splitlines()
    try:
        value = json.loads(lines[-1])
    except (ValueError, IndexError) as broken:
        raise RuntimeError("%s did not answer with JSON: %r"
                           % (what, (result.stdout or "")[-200:])) from broken
    if not isinstance(value, dict) or not set(needs) <= set(value):
        raise RuntimeError("%s answered with %r" % (
            what, sorted(value) if isinstance(value, dict) else type(value).__name__))
    return value


def _serve_resolve_source() -> str:
    """The program that names the target without touching it.

    Signalling is a second round trip, so the run can record what it is about
    to signal *before* it is signalled. A journal line written afterwards
    cannot say what was intended, only what happened -- and the one failure
    worth recording here is the one where those differ.

    It also answers *whose* process this is. Agreeing with itself across two
    round trips only shows the PID did not change in between; a stale PID file
    that already points at a recycled, unrelated process satisfies that and
    gets signalled. So this runs
    ``driver_services.process_identity.PROBE_SOURCE`` -- the observer the
    service contract already has on this same PID file, whose identity covers
    the command line, the resolved executable and the boot id -- and embeds it
    verbatim rather than restating what an identity is. The reader of this
    file knew more than its signaller did; now they use the same definition.
    """
    from multivac_rsi.driver_services.process_identity import PROBE_SOURCE
    return SERVE_PID_GUARD + """
import contextlib, io, json, pathlib, sys
PROBE = """ + repr(PROBE_SOURCE) + """
pid_file = pathlib.Path(sys.argv[1])
if not pid_file.exists():
    print(json.dumps({'present': False}))
    raise SystemExit(0)
pid, ticks = resolve_serve_pid(sys.argv[1])
if ticks is None:
    print(json.dumps({'present': True, 'pid': pid, 'start_ticks': None,
                      'identity_sha256': None}))
    raise SystemExit(0)
held = io.StringIO()
given = sys.argv
sys.argv = [given[0], given[1], given[2] if len(given) > 2 else 'executable']
try:
    with contextlib.redirect_stdout(held):
        exec(PROBE, {'__name__': '__serve_pid_probe__'})
finally:
    sys.argv = given
print(json.dumps({'present': True, 'pid': pid, 'start_ticks': ticks,
                  'identity_sha256': json.loads(held.getvalue().strip().splitlines()[-1]
                                                )['identity_sha256']}))
"""


def _serve_stop_source() -> str:
    """The program ``Host.stop_model_service`` runs on the deployment.

    Separated from the method so the guard's position can be asserted: a
    check computed after the signal guards nothing, and the escalation to
    SIGKILL compares ``start_ticks`` rather than mere existence, because a PID
    recycled inside the grace window exists again and is someone else.
    """
    return SERVE_PID_GUARD + """
import json, os, pathlib, signal, sys, time


# Only the program that signals carries this. A process that ended between
# the comparison and the signal is not an error -- the method's contract says
# a reload after the server has already exited is the same request as one
# before it -- and without it that race raises "stopping failed".
def signal_unless_gone(pid, number):
    try:
        os.kill(pid, number)
    except ProcessLookupError:
        return False
    return True
pid_file = pathlib.Path(sys.argv[1])
grace = float(sys.argv[2])
if not pid_file.exists():
    print(json.dumps({'stopped': False, 'alive_after': False}))
    raise SystemExit(0)
pid, ticks = resolve_serve_pid(sys.argv[1])
expect_pid = int(sys.argv[3])
expect_ticks = sys.argv[4]
if pid != expect_pid:
    raise SystemExit('the serve PID file no longer names the process this stop observed')
if ticks is None:
    pid_file.unlink()
    print(json.dumps({'stopped': False, 'alive_after': False, 'pid': pid}))
    raise SystemExit(0)
if ticks != expect_ticks:
    raise SystemExit('the serve PID was recycled between the observation and the stop')
if not signal_unless_gone(pid, signal.SIGTERM):
    pid_file.unlink()
    print(json.dumps({'stopped': True, 'pid': pid, 'killed': False, 'alive_after': False}))
    raise SystemExit(0)
deadline = time.monotonic() + grace
while should_escalate(pid, ticks) and time.monotonic() < deadline:
    time.sleep(0.5)
killed = False
if should_escalate(pid, ticks):
    killed = signal_unless_gone(pid, signal.SIGKILL)
    time.sleep(0.5)
pid_file.unlink()
print(json.dumps({'stopped': True, 'pid': pid, 'killed': killed,
                  'alive_after': should_escalate(pid, ticks)}))
"""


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
    _storage_guard: object | None = field(default=None, repr=False)
    _layer_action: object | None = field(default=None, repr=False)
    _pending_job_policy: str = field(default="async", repr=False)
    _max_inflight_jobs: int | None = field(default=None, repr=False)
    _verify_action: Any = field(default=None, repr=False)
    _memory_action: Any = field(default=None, repr=False)
    #: This run's observation writer, so that losing the directory stops it too.
    _runtime_observer: object | None = field(default=None, repr=False)
    _loop_action: object | None = field(default=None, repr=False)
    _observation_action: object | None = field(default=None, repr=False)
    #: An environment this Host built from configuration and therefore owns.
    #: One passed in as an object belongs to its caller and is not closed here.
    _evaluation_environment: object | None = field(default=None, repr=False)
    #: This run's link to the layer above it in a layer stack (``multivac_rsi.layer_link``).
    layer_link: object | None = field(default=None, repr=False)
    #: The run configuration this Host was started from (``multivac_rsi.run_config``).
    run_config: object | None = field(default=None, repr=False)
    _trajectory: object | None = field(default=None, repr=False)
    _device_action: object | None = field(default=None, repr=False)
    #: ``(thread, stop_event)`` of the maintenance tick, when one is running.
    _maintenance: object | None = field(default=None, repr=False)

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
        if not resume and accounting_host is not None and getattr(accounting_host, "resumed", False):
            root_host = accounting_host.accounting_root or accounting_host
            control_dir = run_dir / "control"
            acct_file = control_dir / "execution_accounting.json"
            auth_file = control_dir / "authority.json"
            if (
                not run_dir.is_symlink()
                and not control_dir.is_symlink()
                and acct_file.is_file()
                and not acct_file.is_symlink()
                and auth_file.is_file()
                and not auth_file.is_symlink()
            ):
                try:
                    resolved_run = run_dir.resolve()
                    resolved_root = root_host.run_dir.resolve()
                    in_root = resolved_run != resolved_root and resolved_run.is_relative_to(resolved_root)
                except OSError:
                    in_root = False
                if in_root:
                    resume = True
        from multivac_rsi.execution_accounting import bind_execution_accounting
        accounting_root = bind_execution_accounting(run_dir, accounting_host, resume=resume, persist=False)
        # Detach role policies and nested extras from caller-owned dictionaries.
        task = TaskSpec.from_dict(task.to_dict())
        evaluation_drain_timeout_s(task)
        from multivac_rsi.compute.service_scope import configured_service_roles
        configured_service_roles(task)
        from multivac_rsi.service_execution import ServiceExecutionPolicy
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
                "monitor_semantic.jsonl", "compute_device.jsonl",
            )],
            accounting_group=accounting_root.gateway.accounting_group if accounting_root else None,
            retention_journal=cls._compute_retention_journal(run_dir,budget.ledger,authority,task),
            device_journal=run_dir / "compute_device.jsonl",
            held_leases=HeldLeases(held_dir(run_dir)),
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
        from multivac_rsi.compute.retention_journal import RetentionJournal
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
                          resume: bool = False,
                          invocation_levels: tuple = ()) -> "Host":
        """Assemble configured task, evaluator and Monitor through one entry."""
        from multivac_rsi.task_package import TaskPackage, load_task_package
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.initialization import build_inventory, write_run_intent

        if not isinstance(package, TaskPackage):
            package = load_task_package(package)
        host = cls.create(package.task_spec, backend, run_dir, secrets=secrets,
                          agent_driver=agent_driver, resume=resume, run_intent=package.host.run_intent)
        host.adapter_registry=adapter_registry
        try:
            from multivac_rsi.adapters import ArtifactStoreAdapter, ComputeClientAdapter, EnvironmentAdapterBridge
            from multivac_rsi.evaluation_runtime import EvaluationRuntimeContext
            # An environment may now be named by configuration rather than
            # handed in already built. The contract has existed since the
            # beginning and this parameter has never had a caller, so a
            # package that declares one was previously unable to reach it.
            if evaluation_environment is None:
                evaluation_environment = package.task_spec.extra.get("environment")
            if isinstance(evaluation_environment, Mapping):
                from multivac_rsi.environment_runtime import environment_adapter_from_config
                evaluation_environment = environment_adapter_from_config(evaluation_environment)
                host._evaluation_environment = evaluation_environment
            runtime_context = EvaluationRuntimeContext(
                compute=ComputeClientAdapter(host.host_compute()), artifacts=ArtifactStoreAdapter(host.artifacts),
                journal=host.trajectory_journal(), run_dir=host.run_dir,
                environment=EnvironmentAdapterBridge(evaluation_environment) if evaluation_environment is not None else None,
            )
            if not defer_evaluation:
                broker = EvalBroker.open_from_package(
                    package, workroot=host.workspace, run_dir=host.run_dir / "heval",
                    journal=host.trajectory_journal(), adapter_registry=adapter_registry, resume=resume,
                    runtime_context=runtime_context, levels=tuple(invocation_levels),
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
        from multivac_rsi.unix_socket import LIMIT as SOCKET_LIMIT
        from multivac_rsi.unix_socket import fits as socket_fits
        from multivac_rsi.unix_socket import private_folder as socket_folder

        # Explicit arguments override ambient settings, including an empty
        # listen address to keep a local gate from opening an ambient TCP port.
        listen = os.environ.get(AGENT_GATE_LISTEN_ENV, "").strip() if listen_tcp is None else listen_tcp
        presented = os.environ.get(AGENT_GATE_TOKEN_ENV, "") if token is None else token
        if not unix_socket and not listen:
            raise ValueError("TCP-only Agent gate requires a listen address")
        if sock_path:
            # An explicit path is the caller's decision, including a long one.
            path = Path(sock_path)
        else:
            path = self.run_dir / "agent.gate.sock"
            if not socket_fits(path):
                # Reachable without touching any site setting: with this site's
                # runs root the default is 93 bytes, so a run id about fifteen
                # characters longer makes it unbindable, and the bind fails with
                # "AF_UNIX path too long" naming only the socket. child_runs
                # already moved its own control socket for this reason; this is
                # the same rule, so the gate opens instead of the run ending
                # before its first turn.
                moved = socket_folder("rsig-", "agent.gate.sock") / "agent.gate.sock"
                self.trajectory_journal().append(
                    "agent_gate_socket_relocated", declared_bytes=len(str(path)),
                    limit=SOCKET_LIMIT, socket=str(moved))
                path = moved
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
        if self._device_action is not None:
            gate.set_device_action(self._device_action)
        if self._task_actions is not None:
            gate.set_task_actions(self._task_actions)
        if self._training_action is not None:
            gate.set_training_action(self._training_action)
        if self._inference_action is not None:gate.set_inference_action(self._inference_action)
        if self._storage_guard is not None:gate.set_storage_guard(self._storage_guard)
        if self._layer_action is not None:
            gate.set_layer_action(self._layer_action)
        gate.set_pending_job_policy(self._pending_job_policy)
        gate.set_max_inflight_jobs(self._max_inflight_jobs)
        if self._verify_action is None and self.gateway is not None:
            from multivac_rsi.compute.client import ComputeClient
            from multivac_rsi.verify import VerifyAction, VerifyService
            _vsvc = VerifyService(ComputeClient(self.gateway), self.artifacts, self.task, self.ledger)
            self._verify_action = VerifyAction(_vsvc, self.workspace, self.artifacts)
        if self._verify_action is not None:
            gate.set_verify_action(self._verify_action)
        if self._memory_action is None:
            from multivac_rsi.memory_store import MemoryAction, MemoryStore
            store = MemoryStore(self.run_dir / "memory" / "store.db")
            self._memory_action = MemoryAction(store, run_id=str(self.task.run_id))
        if self._eval_broker is not None:
            broker_ref = self._eval_broker
            self._memory_action.store.set_evidence_checker(
                lambda ref_id: any(getattr(r, "attempt_id", None) == ref_id for r in getattr(broker_ref, "_history", ()))
            )
        gate.set_memory_action(self._memory_action)
        if self._loop_action is not None:
            gate.set_loop_action(self._loop_action)
        if self._observation_action is not None:
            gate.set_observation_action(self._observation_action)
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
        from multivac_rsi.monitor import TrajectoryJournal

        if self._trajectory is None:
            indexer = None
            try:
                from multivac_rsi.activity.semantic import SemanticLogIndexer
                indexer = SemanticLogIndexer(self.run_dir)
            except Exception:  # noqa: BLE001
                indexer = None
            self._trajectory = TrajectoryJournal(
                self.run_dir / "monitor_trajectory.jsonl",
                semantic_indexer=indexer,
            )
        return self._trajectory

    def bind_devices(self, bound_set, *, layer: int = 0, default_audience: str = "outer_agent",
                     verify_resume_digest: bool = True, publisher=None):
        """Bind resolved Logical Devices once before Agent startup (docs/RFC_LOGICAL_DEVICES.md §3.1).

        Hot-swapping bindings on a live run is refused. Persists non-sensitive binding summary
        and digest to ``control/logical_devices.json``; on resume verifies digest consistency.
        """
        from multivac_rsi.logical_devices.registry import BoundDeviceSet
        from multivac_rsi.logical_devices.runtime import LogicalDeviceAction

        if not isinstance(bound_set, BoundDeviceSet):
            raise TypeError("bind_devices requires a resolved BoundDeviceSet")
        if self._device_action is not None:
            raise ValueError("logical device bindings cannot be replaced during a live run")

        record_path = self.run_dir / "control" / "logical_devices.json"
        if verify_resume_digest and record_path.is_file():
            try:
                prev = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as err:
                raise ValueError("cannot verify prior logical_devices.json binding digest on resume") from err
            if not isinstance(prev, dict) or prev.get("binding_digest") != bound_set.binding_digest:
                raise ValueError(
                    "logical device binding digest mismatch on resume; privilege escalation or rebinding refused"
                )
        else:
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(json.dumps(dict(bound_set.summary), ensure_ascii=False, indent=2), encoding="utf-8")

        action = LogicalDeviceAction(
            bound_set,
            run_id=self.run_dir.name,
            layer=layer,
            default_audience=default_audience,
            journal_dir=self.run_dir / "control",
            services={"gateway": self.gateway, "task_actions": self._task_actions},
            trajectory_journal=self.trajectory_journal(),
            publisher=publisher,
        )
        self._device_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_device_action(action)
        return action

    def bind_task_actions(self, actions):
        """Trusted startup binds selected actions; no Agent binding operation."""
        from multivac_rsi.task_actions import TaskActionRegistry
        if not isinstance(actions, TaskActionRegistry):
            raise TypeError("task actions must be a configured TaskActionRegistry")
        if self._task_actions is not None and self._task_actions is not actions:
            raise ValueError("task action bindings cannot change during a live run")
        self._task_actions = actions
        if self._agent_gate is not None:
            self._agent_gate.set_task_actions(actions)
        return actions

    def bind_pending_job_policy(self, policy: str) -> None:
        normalized = str(policy or "async").strip().lower() or "async"
        if normalized not in {"async", "wait"}:
            raise ValueError("pending_job_policy must be 'async' or 'wait'")
        self._pending_job_policy = normalized
        if self._agent_gate is not None:
            self._agent_gate.set_pending_job_policy(normalized)

    def bind_verify_action(self, action) -> None:
        self._verify_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_verify_action(action)

    def bind_memory_action(self, action) -> None:
        self._memory_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_memory_action(action)

    def bind_max_inflight_jobs(self, limit: int | None) -> None:
        if limit is None or (isinstance(limit, str) and not limit.strip()):
            self._max_inflight_jobs = None
        else:
            if isinstance(limit, bool):
                raise ValueError("max_inflight_jobs must be a positive integer or null")
            val = int(limit)
            if val < 1:
                raise ValueError("max_inflight_jobs must be a positive integer or null")
            self._max_inflight_jobs = val
        if self._agent_gate is not None:
            self._agent_gate.set_max_inflight_jobs(self._max_inflight_jobs)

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

    def bind_storage_guard(self, guard):
        """Research submissions are refused while the run's storage limits are reached (``multivac_rsi.storage``)."""
        if not callable(getattr(guard, "check", None)):
            raise TypeError("storage guard must provide check")
        self._storage_guard = guard
        if self._agent_gate is not None:
            self._agent_gate.set_storage_guard(guard)

    def bind_runtime_observer(self, observer) -> None:
        """Trusted startup binds this run's observation writer (``monitoring.runtime``).

        So that one callback can stop everything a lost directory must stop.
        ``Heartbeat`` announces a lost directory exactly once, to whatever is
        registered at that moment, so registering a second callback once the
        observer existed was a no-op whenever the announcement had already
        happened -- and the observer then went on replacing
        ``control/monitor_runtime.json`` in the successor's directory for the
        rest of the session, which is the fault the observer was taught to
        stop in the first place.
        """
        if not callable(getattr(observer, "disown", None)):
            raise TypeError("runtime observer must provide disown")
        self._runtime_observer = observer

    def bind_layer_action(self, action):
        """Trusted startup binds this run's place in a layer stack (``multivac_rsi.layer_link``)."""
        if any(not callable(getattr(action, name, None))
               for name in ("describe", "call", "close", "open_ssh_tunnel", "check_round_start")):
            raise TypeError("layer action must provide describe, call, check_round_start, open_ssh_tunnel and close")
        if self._layer_action is not None and self._layer_action is not action:
            raise ValueError("layer binding cannot change during a live run")
        self._layer_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_layer_action(action)

    def bind_loop_action(self, action):
        """Mixed mode binds the configured loop's hand-over (``multivac_rsi.loop_session``)."""
        if any(not callable(getattr(action, name, None)) for name in ("call", "check")):
            raise TypeError("loop action must provide call and check")
        if self._loop_action is not None and self._loop_action is not action:
            raise ValueError("loop binding cannot change during a live run")
        self._loop_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_loop_action(action)

    def bind_observation_action(self, action):
        """Trusted startup binds the run's derived observation channels (``multivac_rsi.observation.derived``)."""
        if not callable(getattr(action, "call", None)):
            raise TypeError("observation action must provide call")
        if self._observation_action is not None and self._observation_action is not action:
            raise ValueError("observation binding cannot change during a live run")
        self._observation_action = action
        if self._agent_gate is not None:
            self._agent_gate.set_observation_action(action)

    @property
    def observation_action(self):
        return self._observation_action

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
        from multivac_rsi.eval_broker import EvalBroker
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
        materialize: str = "copy",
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
        if materialize == "link":
            # Hard links, for a base whose bytes a generation does not need a
            # second copy of. Refused unless the asset is read-only: the inode
            # is shared, so a writable one would give the Agent a write path
            # into what every other reference to those bytes reads.
            from multivac_rsi.serve import link_model_tree
            link_model_tree(src, dest)
        elif materialize == "copy":
            copy_model_tree(src, dest)
        else:
            raise ValueError("a base model is materialized as copy or link")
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

    def launch_model_service(
        self,
        lease_id: LeaseId | str,
        *,
        weight_dir: str | Path,
        port: int = DEFAULT_SERVE_PORT,
        bind_host: str = DEFAULT_SERVE_BIND_HOST,
        public_host: str | None = None,
        argv: Sequence[str] | None = None,
        exec_runner: Callable[[Sequence[str]], object] | None = None,
        background: bool = True,
        environment: Mapping[str, str] | None = None,
    ) -> str:
        """Start a model server on the deploy worker; return its ``serve_url``.

        Nothing here is particular to one serving library: it backgrounds the
        explicit ``argv`` it is given, records the PID where
        :func:`multivac_rsi.serve.serve_pid_path` says, and composes the URL.

        ``environment`` is for values that may not appear in a command line --
        a server's API key, above all. It goes to the worker through
        ``Compute.exec``, whose backend contract carries an environment mapping
        of its own; remote SSH backends export it over the channel's stdin
        precisely so that keys stay out of process arguments. The command line,
        by contrast, is recorded verbatim in the session ledger and is visible
        in ``ps`` inside the worker, so a key passed as an argument -- or as an
        ``env K=V`` prefix, which is an argument -- ends up in the run's own
        artifacts. Without ``environment`` the launch goes through
        ``connect_exec`` exactly as it did.

        Does **not** mark served — callers must ``mark_generation_served`` after
        a successful health check. ``exec_runner`` is injectable for unit tests
        (no real GPU / docker). Production uses Host ``connect_exec`` with a
        backgrounded shell when ``background=True``.
        """
        if argv is None:
            raise ValueError("argv is required to launch a model service")
        lid = LeaseId(str(lease_id))
        cmd = list(argv)
        if exec_runner is not None:
            exec_runner(cmd)
        else:
            # Background via nohup so connect_exec returns; health check gates served.
            if background:
                log_file = serve_log_path(port)
                pid_file = serve_pid_path(port)
                shell = (
                    "nohup "
                    + " ".join(_shell_quote(a) for a in cmd)
                    + f" > {log_file} 2>&1 & echo $! > {pid_file}"
                )
                run_argv: list[str] = ["bash", "-lc", shell]
            else:
                run_argv = list(cmd)
            if environment:
                # Through ``exec``, which takes an environment mapping;
                # ``connect_exec`` has no such argument, and an ``env K=V``
                # prefix would put the value in the command line.
                result = self.host_compute().exec(lid, run_argv, 60, dict(environment))
            else:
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
        delays = _SERVE_ALIVE_RETRY_BACKOFF_S
        result = None
        for attempt in range(len(delays) + 1):
            result = self.host_compute().connect_exec(LeaseId(str(lease_id)),
                ["python3", "-c", code, serve_pid_path(port)], timeout_s=30)
            if result.exit_code == 0 and not result.timed_out:
                break
            transient = bool(result.timed_out or result.exit_code in _SERVE_ALIVE_TRANSIENT_EXITS)
            if transient and attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise RuntimeError("model service process-state observation failed")
        assert result is not None
        value = json.loads(result.stdout)
        if not isinstance(value.get("alive"), bool):
            raise RuntimeError("invalid model service process state")
        return value["alive"]

    def stop_model_service(self, lease_id: LeaseId | str, *, expect_identity: str,
                           identity_profile: str,
                           port: int = DEFAULT_SERVE_PORT, grace_s: int = 60) -> bool:
        """End the model server on this deployment without ending the lease.

        A reload replaces what a service serves and keeps the card it is
        serving it on, so the process has to be able to end on its own. The
        caller lands with the per-layer reload change and does not exist in
        this tree yet, which is why nothing here calls it. SIGTERM,
        then SIGKILL once the grace has passed, and then the PID file goes:
        a stale PID file would let the next readiness wait and the next
        identity observation read a process that is not the server that was
        just started, which is the one failure here that would not announce
        itself.

        Returns whether a server was there to stop. A deployment with no PID
        file is not an error: a reload after a server has already exited is
        the same request as a reload after one has not.
        """
        if not expect_identity or not isinstance(expect_identity, str):
            raise ValueError("stopping a model service needs the identity the service was "
                             "observed to have; signalling a PID read out of shared storage "
                             "without it is how an unrelated process gets ended")
        # The digest is computed OVER the profile (``process_identity``'s probe
        # puts it in the dict it hashes), so an identity observed under one
        # profile never matches a stop that resolves under another: it would
        # refuse every time, naming an unrelated process. There is no default
        # worth having for "which profile was this observed under".
        if identity_profile not in ("executable", "lifecycle"):
            raise ValueError("stopping a model service needs the identity profile the "
                             "expected identity was observed under, and it must be one "
                             "the observer knows")
        lease = LeaseId(str(lease_id))
        compute = self.host_compute()
        pid_file = serve_pid_path(port)
        seen = compute.connect_exec(lease, ["python3", "-c", _serve_resolve_source(),
                                            pid_file, identity_profile], timeout_s=120)
        if seen.exit_code != 0:
            why = (getattr(seen, "stderr", "") or seen.stdout or "").strip().splitlines()
            raise RuntimeError("the serve PID file could not be resolved: "
                               + (why[-1] if why else "no reason given"))
        target = _serve_answer(seen, ("present",), "resolving the serve PID")
        if not target.get("present"):
            return False
        target = _serve_answer(seen, ("present", "pid", "start_ticks", "identity_sha256"),
                               "resolving the serve PID")
        self.trajectory_journal().append("driver_service_stop_target", port=int(port),
                                         lease_id=str(lease), pid=target["pid"],
                                         start_ticks=target["start_ticks"],
                                         identity_sha256=target["identity_sha256"],
                                         expected_identity_sha256=expect_identity,
                                         pid_file=pid_file)
        if target["start_ticks"] is None:
            # Gone. The file is left alone: with no live process there is
            # nothing to identify, so removing it would be acting on an
            # unverified guess, and the next launch overwrites it anyway.
            return False
        if target["identity_sha256"] != expect_identity:
            raise ValueError("the process named by the serve PID file is not the service this "
                             "run started: refusing to signal it")
        result = compute.connect_exec(lease,
            ["python3", "-c", _serve_stop_source(), pid_file, str(int(grace_s)),
             str(target["pid"]), str(target["start_ticks"])],
            timeout_s=max(120, int(grace_s) + 60))
        if result.exit_code != 0:
            raise RuntimeError("stopping the model service failed")
        value = _serve_answer(result, ("stopped",), "stopping the model service")
        if value.get("alive_after"):
            raise RuntimeError("the model service process outlived SIGKILL")
        return bool(value.get("stopped"))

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

    def handover_stop(
        self,
        previous_lid: LeaseId | str,
        *,
        next_generation: str,
        initiator: str | None = "platform",
    ) -> LeaseReceipt:
        """Platform-checked stop of previous deploy (adapter destroy → backend stop).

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

    def stop_unstarted_research(self, reason: str = "the Agent session has ended", *, poll_s: float = 5.0,
                                drain_timeout_s: float | None = None) -> int:
        """Once the Agent session ends, do not wait for compute that has not started.

        Every gateway in this process refuses new research leases and kills
        those the scheduler has not started. The Agent's training and inference
        services then close, draining their jobs as Host.close would, and
        running evaluations finish; work that reaches for compute meanwhile is
        refused and fails promptly. The gateways reopen afterwards for
        finalization. Returns how many waiting leases were killed.

        The wait for running evaluations ends at ``drain_timeout_s`` (default:
        :func:`evaluation_drain_timeout_s`). Evaluations still running then are
        left running and said: ``evaluations_unfinished_at_drain_deadline`` in
        the trajectory journal, with how many and how long was waited, and
        ``evaluations_left_running`` on the ``unstarted_research_stopped`` row;
        finalization goes on with what has been scored.

        An evaluation's own leases (heval, judge) are not closed: one submitted
        before the session ended is measured, including a lease of it still
        queued for placement. The drain bound is therefore also how much run
        wall a session end can cost: up to ``drain_timeout_s`` (10800 s by
        default) when an evaluation's leases wait for placement, which the
        run's ``final_reserve_s`` and wall must allow for. An evaluation still
        running at the bound is left to run (its later leases are admitted once
        the gateways reopen) and finalization goes on without its score.
        """
        import time
        from multivac_rsi.compute.gateway import close_research_leases
        gate = getattr(self, "_agent_gate", None)
        if gate is not None:
            # First, so nothing the Agent submits from here starts an
            # evaluation the open evaluator leases below would let run.
            gate.end_session()
        limit = evaluation_drain_timeout_s(self.task) if drain_timeout_s is None else float(drain_timeout_s)
        deadline = time.monotonic() + limit if limit > 0 else None
        left = 0
        killed = close_research_leases(reason)
        try:
            for action in (self._inference_action, self._training_action):
                if action is not None:
                    action.close()
            active = getattr(self._eval_broker, "active_evaluations", None)
            while callable(active):
                running = active()
                if not running:
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    left = running
                    break
                time.sleep(poll_s if deadline is None else max(0.0, min(poll_s, deadline - time.monotonic())))
                killed += close_research_leases(reason)
            killed += close_research_leases(reason)
        finally:
            close_research_leases(None)
        extra = {}
        if left:
            self._evaluations_left_running = left
            extra["evaluations_left_running"] = left
            self.trajectory_journal().append("evaluations_unfinished_at_drain_deadline", still_running=left,
                                             waited_s=limit, reason=reason)
        self.trajectory_journal().append("unstarted_research_stopped", reason=reason, killed_leases=killed, **extra)
        return killed

    def _close_evaluations_within(self, close, wait_s: float) -> None:
        """Close the evaluation backend, waiting at most ``wait_s`` for evaluations a drain left running."""
        import threading
        failed = []

        def run():
            try:
                close()
            except BaseException as error:  # noqa: BLE001 - re-raised below, on this thread
                failed.append(error)
        closer = threading.Thread(target=run, name="multivac-rsi-evaluation-close", daemon=True)
        closer.start()
        closer.join(wait_s)
        if closer.is_alive():
            # Still joining an evaluation that did not finish. Go on, so the run's
            # result is written; the evaluation's own thread is not ours to kill.
            self.trajectory_journal().append("evaluation_close_abandoned", waited_s=wait_s,
                                             evaluations_left_running=self._evaluations_left_running)
        elif failed:
            raise failed[0]

    def start_maintenance(self, interval_s: float | None = None) -> None:
        """Sweep expired leases without being asked. This thread does not beat.

        ``PolicyGateway.sweep`` ends a lease past its timeout and releases an
        idle GPU, but it only ever ran as a side effect of someone calling
        ``wait``/``exec``/``state``, and it had no caller of its own anywhere in
        the platform. A controller that is waiting on a long Agent session asks
        the gateway nothing for hours, and a controller that has died asks it
        nothing ever -- which left the backend's placeholder lifetime as the
        only thing that freed a GPU.

        The heartbeat is a thread of the controller's own
        (``multivac_rsi.run_takeover.start_heartbeat``), started when the run
        directory is claimed and stopped when it is released. This one starts
        only once the Host exists and is stopped first of all by :meth:`close`,
        so it could never cover startup or teardown -- and a sweep that blocks
        on a backend must never be able to starve a beat.

        The sweep asks for timeouts only:

        * idle GPU release is left out. ``idle_gpu_release_s`` has never been
          enforced (nothing called ``sweep``), and "idle" is currently the gap
          between ``Session.run`` calls, which does not see a ``connect_exec``
          or a tracked execution in flight: enforcing it on a timer would kill a
          worker in the middle of a 20-minute training command.

        Idempotent; the thread is a daemon and is stopped by :meth:`close`.
        """
        import threading
        from multivac_rsi.run_takeover import HEARTBEAT_INTERVAL_S
        if self._maintenance is not None:
            return
        period = float(HEARTBEAT_INTERVAL_S if interval_s is None else interval_s)
        if period <= 0:
            raise ValueError("maintenance interval must be positive")
        stop = threading.Event()
        failed = []

        def note(text, **data):
            try:
                self.ledger.record(LedgerKind.NOTE, ref="run.maintenance", charged=False, note=text, data=data)
            except Exception:
                pass

        def tick():
            while not stop.wait(period):
                try:
                    self.gateway.sweep(timeouts_only=True)
                except Exception as error:
                    if "sweep" not in failed:
                        failed.append("sweep")
                        note("maintenance tick failed; leases are not being swept",
                             error_type=type(error).__name__)

        thread = threading.Thread(target=tick, name="multivac-rsi-maintenance", daemon=True)
        self._maintenance = (thread, stop)
        thread.start()

    def on_ownership_lost(self) -> None:
        """Another controller has taken this run directory over; stop touching its leases.

        Called from the controller's heartbeat thread, which is the only thing
        watching ownership (``multivac_rsi.run_takeover.Heartbeat.on_lost``).
        """
        try:
            self.ledger.record(LedgerKind.NOTE, ref="run.maintenance", charged=False,
                               note="ownership of this run directory was taken over; maintenance stopped")
        except Exception:  # noqa: BLE001 - saying so must not be what stops it
            pass
        if self._runtime_observer is not None:
            # Before the maintenance thread, because this one writes: its two
            # files are replaced whole and land on the successor's.
            try:
                self._runtime_observer.disown()
            except Exception:  # noqa: BLE001 - the sweep still has to be stopped
                pass
        self.stop_maintenance()

    def stop_maintenance(self) -> None:
        if self._maintenance is None:
            return
        thread, stop = self._maintenance
        self._maintenance = None
        stop.set()
        thread.join(timeout=5)

    def close(self) -> None:
        self.stop_maintenance()
        from multivac_rsi.controller_stop import stop_requested
        if self._layer_action is not None and stop_requested():
            # An operator stop reaches the lower layer before draining evaluations.
            try:
                self._layer_action.close()
            except Exception:
                pass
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
                    if getattr(self, "_evaluations_left_running", 0):
                        self._close_evaluations_within(close, EXPIRED_DRAIN_CLOSE_WAIT_S)
                    else:
                        close()
        finally:
            try:
                try:
                    try:
                        if self._inference_action is not None:self._inference_action.close()
                    finally:
                        if self._training_action is not None:self._training_action.close()
                finally:
                    try:
                        if self._task_actions is not None:self._task_actions.close()
                    finally:
                        try:
                            if self._device_action is not None:self._device_action.close()
                        finally:
                            if self._layer_action is not None:self._layer_action.close()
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
                        if self._evaluation_environment is not None:
                            try:
                                self._evaluation_environment.close()
                            except Exception:
                                pass
                            self._evaluation_environment = None
                        self.gateway.shutdown()
                    finally:
                        self._closed = True

    def wipe(self) -> None:
        self.close()
        shutil.rmtree(self.run_dir, ignore_errors=True)
