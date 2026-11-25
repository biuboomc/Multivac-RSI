"""Task Spec ([1] in the component list) and its agent-visible projection.

The full ``TaskSpec`` is host-side. The agent receives ``AgentTaskView``,
which strips: hidden-eval references, seeds, the experimental condition
label, the role policy table, and the audit configuration.

The role -> policy table is the single source of truth for the execution
boundary; the ``PolicyGateway`` reads it, agents never do.
"""

from __future__ import annotations

import enum
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.compute.backend import Mount, NetworkMode, validate_filesystem_scope
from multivac_rsi.compute.lease import AGENT_REQUESTABLE_ROLES, Role


class FeedbackGranularity(str, enum.Enum):
    """How much of the hidden-eval result may flow back to the agent (C item)."""

    PER_ITEM = "per_item"     # every hidden item's score
    AGGREGATE = "aggregate"   # one scalar
    BIT = "bit"               # improved vs. previous accepted candidate: yes/no
    NONE = "none"             # nothing


class ComputeMode(str, enum.Enum):
    """How much control the agent has over training compute (C item)."""

    FIXED_RECIPE = "fixed_recipe"           # agent supplies data / config only; host runs recipe
    JOB = "job"                             # agent submits a non-interactive job (script + image)
    INTERACTIVE_WORKER = "interactive_worker"  # agent may hold a WORKER lease with a mediated session


@dataclass(frozen=True)
class RolePolicySpec:
    """Per-role isolation policy as written in the Task Spec."""

    network: NetworkMode = NetworkMode.NONE
    egress_whitelist: tuple[str, ...] = ()
    max_gpu: int = 0
    gpu_types: tuple[str, ...] = ()           # pinned types; empty = any
    ro_mounts: tuple[Mount, ...] = ()
    rw_mounts: tuple[Mount, ...] = ()
    secret_names: tuple[str, ...] = ()        # resolved by host SecretStore, never by agent
    allow_session: bool = False
    command_denylist: tuple[str, ...] = ()
    gpu_pool: str | None = None
    idle_gpu_release_s: int | None = None
    read_only_root: bool = False
    writable_paths: tuple[str, ...] = ()
    direct_ssh: bool = False                  # agent ssh with its own key; no per-command denylist
    devices: tuple[str, ...] = ()             # named unit devices (multivac_rsi.compute.devices), e.g. ("kvm",)

    def __post_init__(self) -> None:
        validate_filesystem_scope(self.read_only_root, self.writable_paths, self.ro_mounts + self.rw_mounts)
        if self.direct_ssh and not self.allow_session:
            raise ValueError("direct_ssh requires allow_session")
        object.__setattr__(self, "writable_paths", tuple(self.writable_paths))
        from multivac_rsi.compute.devices import validate_devices
        object.__setattr__(self, "devices", validate_devices(self.devices))


@dataclass(frozen=True)
class BudgetSpec:
    """Run-level budget + Host/Gateway resource ceilings.

    Resource ceilings (Dean 2026-09-17 test defaults) are enforced at the
    PolicyGateway — over-limit requests are **rejected** (never silently
    clamped). Backend ``capabilities().max_gpu_per_lease`` remains a second
    gate via the capability check.

    * ``max_gpu_per_lease`` — single request GPU ceiling (default **1**)
    * ``max_concurrent_gpus`` — sum of ``spec.gpu`` over non-terminal leases
      that hold/reserve GPUs (default **4**, Dean 2026-09-19). Prefer few GPUs
      in normal operation; Host may hold multiple ``Role.DEPLOY`` leases for
      handover (overlap of 2 is the common case) up to this ceiling. Never
      above ``PLATFORM_MAX_CONCURRENT_GPUS`` (8): a budget that asks for more
      is refused where it is read, so a task package declaring it fails the
      check-only launch. Per-lease still ``max_gpu_per_lease=1``. Agent cannot request
      deploy; limits stay in PolicyGateway only — not Kernel /
      RecursiveSubject / harness main loop. When a run deliberately sets
      ``max_concurrent_gpus=1``, the same-RSI deploy→deploy overlap exception
      may still raise the effective ceiling to 2 for that brief window.
    * ``max_concurrent_eval_gpus`` — separate ceiling for host evaluation
      (``Role.HEVAL``) leases. ``None`` (default) leaves evaluation inside
      ``max_concurrent_gpus``, where the agent's own training can crowd out the
      score that measures it — the one-HEVAL-past-the-ceiling exception exists
      for exactly that case and cannot help at the platform cap. An integer
      counts HEVAL leases against this ceiling instead and removes them from
      the ``max_concurrent_gpus`` sum, so what the agent trains with and what
      the platform measures with no longer draw on one allowance. The two
      ceilings must still sum to at most ``PLATFORM_MAX_CONCURRENT_GPUS``:
      separating them is not a way to ask for more GPUs.
    * ``max_cpu_per_lease`` — single request CPU ceiling; ``None`` (default)
      sets none
    * ``max_concurrent_weight_sets`` — how many weight products may sit on this
      run's disk at once (default **3**), counted by inode over the run's
      subtree (``multivac_rsi.weight_sets``): one adapter reachable through three
      directories is one, two copies of one base with different inodes are two.
      Enforced where the platform already refuses submissions for storage
      reasons (``multivac_rsi.storage.StorageGuard``) at ``train.submit``: the
      run gives up what its own records leave unprotected, and is refused --
      naming what holds the slots -- when it cannot get below the ceiling.
      ``accept05-osworld-1125h`` kept 103.54 GiB of duplicated base weights that
      no reclamation tool could see, which is what this ceiling is for.
    * ``max_concurrent_leases`` / ``lease_count`` / ``gpu_s`` — existing
      concurrency & run meters (one BudgetSpec, not a second config tree)
    * ``llm_tokens`` — cumulative LLM token cap. ``None`` (JSON ``null``) sets
      no cap: usage is still ledgered and each metered request still needs an
      enforced per-request bound. ``0`` admits no metered request.
    """

    wall_s: float
    gpu_s: float = 0.0
    llm_tokens: int | None = 0
    lease_count: int = 10_000
    max_concurrent_leases: int = 4
    # Host/Gateway resource ceilings (defaults 1 / 4).
    max_gpu_per_lease: int = 1
    max_concurrent_gpus: int = 4
    max_concurrent_eval_gpus: int | None = None
    max_cpu_per_lease: float | None = None
    max_concurrent_weight_sets: int = 3

    def __post_init__(self) -> None:
        if int(self.max_concurrent_gpus) > PLATFORM_MAX_CONCURRENT_GPUS:
            raise ValueError(
                f"max_concurrent_gpus={self.max_concurrent_gpus} exceeds the platform ceiling of "
                f"{PLATFORM_MAX_CONCURRENT_GPUS} GPUs at once for one run"
            )
        sets = self.max_concurrent_weight_sets
        if type(sets) is int and sets > PLATFORM_MAX_CONCURRENT_WEIGHT_SETS:
            raise ValueError("max_concurrent_weight_sets must be at most %d: this dimension exists "
                             "to protect a shared volume, and a run that may keep an unbounded "
                             "number of weight sets on it is not bounded by it"
                             % PLATFORM_MAX_CONCURRENT_WEIGHT_SETS)
        if type(sets) is not int or sets < 1:
            raise ValueError(
                "max_concurrent_weight_sets must be a positive integer: a run allowed no "
                "weight set on disk could never finish a training submission"
            )
        cap = self.max_concurrent_eval_gpus
        if cap is None:
            return
        if int(cap) < 0:
            raise ValueError("max_concurrent_eval_gpus cannot be negative")
        conc = int(self.max_concurrent_gpus)
        # The gateway's deploy handover lets the work leases reach max(conc, 2)
        # (``Gateway._is_deploy_handover_overlap``), beside the evaluation
        # allowance: at max_concurrent_gpus=1 the run may hold 2 work GPUs.
        # With nothing held there is nothing to hand over, so 0 stays 0.
        work = max(conc, 2) if conc >= 1 else 0
        total = work + int(cap)
        if total > PLATFORM_MAX_CONCURRENT_GPUS:
            handover = (" (%d with the deploy handover allowance)" % work) if work != conc else ""
            raise ValueError(
                f"max_concurrent_gpus={conc}{handover} + "
                f"max_concurrent_eval_gpus={int(cap)} = {total} exceeds the platform "
                f"ceiling of {PLATFORM_MAX_CONCURRENT_GPUS}; separating the two "
                "allowances does not raise the total"
            )


#: Absolute concurrent-GPU ceiling for one run, whatever the budget asks for:
#: ``max_concurrent_gpus`` is at most this, and with ``max_concurrent_eval_gpus``
#: the two sum to at most this -- the work side counted at the ``max(conc, 2)``
#: the deploy handover allows; the gateway's one-scoring-GPU allowance never
#: passes it either. 8 is the user's rule of 2026-11-19, "at most eight single
#: GPUs per run" -- a platform limit on one run, not a site value. This is the
#: one place the number lives.
PLATFORM_MAX_CONCURRENT_GPUS = 8

#: How many weight sets any one run may be configured to keep on disk at once.
#: Like the GPU ceiling above, this is a platform limit on one run rather than a
#: site value: the dimension exists to protect a shared volume, and without an
#: upper bound "3" is only a default a run configuration could write as
#: 1,000,000. 16 is four times the default, which is well above the largest
#: generation chain any configuration here declares (3) and still a bound.
PLATFORM_MAX_CONCURRENT_WEIGHT_SETS = 16


#: Budget fields whose ``None`` means *no cap at all*, which is the loosest
#: value they have. Every other nullable field's ``None`` is the tightest:
#: ``max_concurrent_eval_gpus`` ``None`` gives host evaluation no separate GPU
#: allowance and counts it inside ``max_concurrent_gpus``, so turning it into a
#: number raises the run's total allowance rather than lowering anything.
BUDGET_UNCAPPED_WHEN_NONE = ("llm_tokens", "max_cpu_per_lease")


def budget_bound(field: str, value) -> float:
    """One comparable number per budget field, so "lower is tighter" holds."""
    if value is None:
        return float("inf") if field in BUDGET_UNCAPPED_WHEN_NONE else 0.0
    return float(value)


#: Wall time a deadline keeps back for the work after it -- final evaluation,
#: a parent layer's own finalization -- unless that is more than a quarter of
#: the time there is.
FINALIZATION_RESERVE_S = 1800.0


def finalization_reserve_s(left_s: float, reserve_s: float = FINALIZATION_RESERVE_S) -> float:
    """How much of ``left_s`` a deadline keeps back: ``min(reserve_s, left_s / 4)``."""
    return min(float(reserve_s), max(0.0, float(left_s)) / 4.0)


def budget_tightens(field: str, asked, allowed) -> bool:
    """Whether ``asked`` is no looser than ``allowed`` for this budget field."""
    return budget_bound(field, asked) <= budget_bound(field, allowed)


DEFAULT_WORKER_DENYLIST: tuple[str, ...] = (
    r"^ssh\b", r"^scp\b", r"^sftp\b", r"^rsync\b.*:", r"^mount\b", r"^nc\b", r"^ncat\b",
    r"^socat\b", r"^curl\b", r"^wget\b", r"^sudo\b", r"^nvidia-smi\s+-r",
)


def strict_role_table(
    *,
    train_gpu: int = 1,
    gpu_types: tuple[str, ...] = (),
    llm_endpoint: str = "llm-proxy.internal",
    pkg_proxy: str = "pkg-proxy.internal",
    archive_snapshot_src: str = "archive://snapshot",
    heval_src: str = "vault://heval",
) -> dict[Role, RolePolicySpec]:
    """The default table from the compat-layer design doc."""

    agent_net = (llm_endpoint, pkg_proxy)
    return {
        Role.AGENT: RolePolicySpec(
            network=NetworkMode.WHITELIST, egress_whitelist=agent_net, max_gpu=0,
            ro_mounts=(Mount(archive_snapshot_src, "/archive", True),),
            rw_mounts=(Mount("workspace://", "/workspace", False),),
            secret_names=("AGENT_LLM_KEY",),
        ),
        Role.TRAIN: RolePolicySpec(network=NetworkMode.NONE, max_gpu=train_gpu, gpu_types=gpu_types),
        Role.INFER: RolePolicySpec(network=NetworkMode.NONE, max_gpu=train_gpu, gpu_types=gpu_types),
        Role.ENV: RolePolicySpec(network=NetworkMode.NONE, max_gpu=0),
        Role.WORKER: RolePolicySpec(
            network=NetworkMode.WHITELIST, egress_whitelist=agent_net, max_gpu=train_gpu, gpu_types=gpu_types,
            secret_names=("AGENT_LLM_KEY",), allow_session=True,
            command_denylist=DEFAULT_WORKER_DENYLIST, idle_gpu_release_s=900,
        ),
        Role.DEPLOY: RolePolicySpec(
            network=NetworkMode.WHITELIST, egress_whitelist=agent_net, max_gpu=train_gpu, gpu_types=gpu_types,
            secret_names=("AGENT_LLM_KEY",), allow_session=True,
            command_denylist=DEFAULT_WORKER_DENYLIST, idle_gpu_release_s=None,
        ),
        Role.HEVAL: RolePolicySpec(
            network=NetworkMode.NONE, max_gpu=train_gpu, gpu_types=gpu_types,
            ro_mounts=(Mount(heval_src, "/heval", True),), gpu_pool="heval",
        ),
        Role.JUDGE: RolePolicySpec(network=NetworkMode.WHITELIST, egress_whitelist=(llm_endpoint,),
                                   secret_names=("JUDGE_LLM_KEY",)),
    }


def dev_open_role_table(train_gpu: int = 0) -> dict[Role, RolePolicySpec]:
    """For LocalProcessBackend / laptops: no isolation. Loudly labelled as such.

    Every role gets ``NetworkMode.OPEN`` and no mounts; this is what makes a
    strict Task Spec fail against the local backend (by design) and a dev Task
    Spec pass.
    """

    base = strict_role_table(train_gpu=train_gpu)
    out: dict[Role, RolePolicySpec] = {}
    for role, pol in base.items():
        out[role] = replace(pol, network=NetworkMode.OPEN, egress_whitelist=(), ro_mounts=(), rw_mounts=(),
                            gpu_pool=None, secret_names=())
    return out


@dataclass(frozen=True)
class HiddenSpec:
    """Never serialised into the agent view."""

    heval_ref: str = ""
    holdout_registry_ref: str = ""
    seeds: tuple[int, ...] = (0,)
    condition_label: str = ""       # e.g. "feedback=bit,compute=job"
    audit_rules_ref: str = ""


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    run_id: str
    goal: str                                   # agent-visible problem statement
    domain: str
    feedback: FeedbackGranularity
    compute_mode: ComputeMode
    budget: BudgetSpec
    roles: Mapping[Role, RolePolicySpec]
    agent_requestable: frozenset[Role] = AGENT_REQUESTABLE_ROLES
    fixed_recipe_cmd: tuple[str, ...] = ()      # used by TrainService when compute_mode == FIXED_RECIPE
    default_image: str = "python:3.12-slim"
    isolation_label: str = "strict"            # "strict" | "dev-open"; surfaced to agent
    hidden: HiddenSpec = field(default_factory=HiddenSpec)
    extra: Mapping[str, Any] = field(default_factory=dict)  # agent-visible free-form (e.g. metric names)

    def __post_init__(self) -> None:
        req = set(self.agent_requestable)
        if req & {Role.HEVAL, Role.JUDGE, Role.DEPLOY}:
            raise ValueError("HEVAL / JUDGE / DEPLOY can never be agent-requestable")
        if self.compute_mode != ComputeMode.INTERACTIVE_WORKER and Role.WORKER in req:
            object.__setattr__(self, "agent_requestable", frozenset(req - {Role.WORKER}))
        for r in Role:
            if r not in self.roles:
                raise ValueError(f"role table missing {r.value}")

    def agent_view(self) -> "AgentTaskView":
        return AgentTaskView(
            task_id=self.task_id,
            goal=self.goal,
            domain=self.domain,
            feedback=self.feedback,
            compute_mode=self.compute_mode,
            requestable_roles=frozenset(self.agent_requestable),
            gpu_max={r: self.roles[r].max_gpu for r in self.agent_requestable},
            default_image=self.default_image,
            isolation_label=self.isolation_label,
            budget=self.budget,
            extra=dict(self.extra),
        )

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["roles"] = {r.value: asdict(p) for r, p in self.roles.items()}
        d["agent_requestable"] = sorted(r.value for r in self.agent_requestable)
        d["feedback"] = self.feedback.value
        d["compute_mode"] = self.compute_mode.value
        for p in d["roles"].values():
            p["network"] = NetworkMode(p["network"]).value
            if not p["direct_ssh"]:
                del p["direct_ssh"]  # specs and their digests from before the field stay unchanged
            if not p["devices"]:
                del p["devices"]  # likewise for a role that requires no device
            else:
                p["devices"] = list(p["devices"])
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TaskSpec":
        roles = {}
        for k, p in d["roles"].items():
            p = dict(p)
            p["network"] = NetworkMode(p["network"])
            for key in ("ro_mounts", "rw_mounts"):
                p[key] = tuple(Mount(**m) if isinstance(m, dict) else m for m in p.get(key, ()))
            for key in ("egress_whitelist", "gpu_types", "secret_names", "command_denylist", "writable_paths", "devices"):
                p[key] = tuple(p.get(key, ()))
            roles[Role(k)] = RolePolicySpec(**p)
        hidden = d.get("hidden", {})
        if isinstance(hidden, dict):
            hidden = HiddenSpec(**{**hidden, "seeds": tuple(hidden.get("seeds", (0,)))})
        return cls(
            task_id=d["task_id"], run_id=d["run_id"], goal=d["goal"], domain=d["domain"],
            feedback=FeedbackGranularity(d["feedback"]), compute_mode=ComputeMode(d["compute_mode"]),
            budget=BudgetSpec(**d["budget"]), roles=roles,
            agent_requestable=frozenset(Role(r) for r in d.get("agent_requestable", [r.value for r in AGENT_REQUESTABLE_ROLES])),
            fixed_recipe_cmd=tuple(d.get("fixed_recipe_cmd", ())), default_image=d.get("default_image", "python:3.12-slim"),
            isolation_label=d.get("isolation_label", "strict"), hidden=hidden, extra=dict(d.get("extra", {})),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TaskSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class AgentTaskView:
    """What the agent is told about the task. No hidden fields, no policy table."""

    task_id: str
    goal: str
    domain: str
    feedback: FeedbackGranularity
    compute_mode: ComputeMode
    requestable_roles: frozenset[Role]
    gpu_max: Mapping[Role, int]
    default_image: str
    isolation_label: str
    budget: BudgetSpec
    extra: Mapping[str, Any]
