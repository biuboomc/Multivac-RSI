"""The OSWorld target: how it is served, and which task sets a run scores.

Both variants of this task need the same two things, so they live here rather
than in either of them.

**A served target.** The desktop Agent talks to one OpenAI-compatible endpoint.
Today's deepseek configuration names an external one; a run whose target is a
model this cluster holds has to serve it, and a run whose candidate *is* weights
has to serve a directory that did not exist when the configuration was written.
That job is not OSWorld's -- any evaluation whose candidate is weights has it --
so it now lives in one place for every benchmark,
:mod:`multivac_rsi_evals_harness_support.served_weights`, and this module binds
it to this package: the subject its refusals name, the two paths inside the
lease, the Host-side variable that holds the key of the target served right
now, the journal event, and the lease and key prefixes. The messages, the
journal and the paths are therefore the ones that were measured here.

**More than one split.** A run scores its attempts on one task set and its
final arms on another, disjoint one: a formal run makes tens of attempts, and
at an hour and a half for thirty tasks the held-out set cannot be the set every
attempt is measured on. :class:`TaskSets` binds a task set per split, so one
evaluator answers for the practice split its attempts use and the held-out
split its final arms use, with every task of both pinned in one fingerprint. It
stays here because it reads this benchmark's own profile shape through
:mod:`runner`.

The evaluator fingerprint covers the shared module's digest as well as this
one (``evaluation.evaluator_fingerprint``), so moving the code did not move any
of it out of the protocol's identity.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

# ``import multivac_rsi`` is what puts this checkout's plugins/*/src on
# sys.path (multivac_rsi.plugin_trees), so it comes before the plugin import
# below rather than after it.
import multivac_rsi  # noqa: F401

from multivac_rsi_evals_harness_support.served_weights import (
    BASE_NAME_SUFFIX,
    CHAT_TEMPLATE_KWARGS_ARG,
    POLL_S,
    TARGET_KEY_SERVER_ENV,
    TRITON_CACHE_MANAGER,
    TRITON_COMPAT_DIR,
    TRITON_COMPAT_TARGET,
    authorized,
    chat_template_defaults as _chat_template_defaults,
    endpoint_serves,
    multivac_rsi_file,
    proxy_bypass,
    refuses_anonymous,
    serve_argv,
    served_models,
    served_target,
    weights_form as _weights_form,
    # The platform's Triton cache manager, shipped into a serving lease as a
    # file because a serving image has no multivac_rsi in it. Re-exported
    # under its own name so this package's callers and tests keep naming one
    # module for everything about serving its target.
    _TRITON_COMPAT,
)
from multivac_rsi_evals_harness_support.served_weights import (
    ServeSettings as _ServeSettings,
)

from .runner import TaskSpec, load_task_profile, parse_task, task_input_manifest

#: What this evaluation is called in a refusal about serving its target.
SUBJECT = "OSWorld"

#: The Host-side variable holding the key of the target served right now. It
#: never enters a command line, a configuration or the desktop unit; the unit
#: is given the proxy's own key, and the proxy holds this one.
TARGET_KEY_ENV = "RSI_OSWORLD_TARGET_API_KEY"

#: Where the weights and an adapter are put inside the serving lease.
WEIGHTS_TARGET = "/job/osworld_target_weights"
ADAPTER_TARGET = "/job/osworld_target_adapter"


@dataclass(frozen=True)
class ServeSettings(_ServeSettings):
    """What it takes to serve one OSWorld target on one lease of its own.

    The shared settings with this package's names: only the defaults differ, so
    a configuration states exactly what it stated before and every message,
    path and journal entry is the one this evaluation has been raising.
    """

    subject: str = SUBJECT
    key_env: str = TARGET_KEY_ENV
    weights_target: str = WEIGHTS_TARGET
    adapter_target: str = ADAPTER_TARGET
    journal_event: str = "osworld_target_served"
    label_prefix: str = "osworld-target-"
    key_prefix: str = "osw-"


def chat_template_defaults(server_args):
    """What ``--default-chat-template-kwargs`` says, named as this evaluation."""
    return _chat_template_defaults(server_args, subject=SUBJECT)


def weights_form(path: Path) -> tuple[str, int | None]:
    """``("adapter", rank)`` or ``("full", None)``, named as this evaluation."""
    return _weights_form(Path(path), subject=SUBJECT)


@contextmanager
def session_endpoint(host, driver: Mapping[str, object], transport: Mapping[str, object], *,
                     base_url: str | None = None, model: str | None = None, purpose: str,
                     compute=None, lease=None):
    """The metered endpoint a unit reaches, over an external target or a served one."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import budgeted_endpoint

    from .runner import DriverEndpoint

    asked = dict(driver)
    if base_url is not None:
        asked["base_url"] = base_url
        # A lease-served target is reached with the key its own server was
        # started with -- never with a Host credential a configuration names,
        # which is why the configurations name none. Unset here means the
        # server was started without one, and resolving the key fails loudly
        # rather than talking to an open server.
        asked["api_key_env"] = TARGET_KEY_ENV
    if model is not None:
        asked["model"] = model
    spec = AgentDriverSpec(**asked)
    shared = {}
    if dict(transport).get("delivery") == "shared_file":
        # The lease's own Host-shared mount carries the bridge; nothing site-specific.
        shared = {"shared_root": compute.host_mount_path(lease),
                  "consumer_shared_root": compute.agent_mount_path(lease)}
    with budgeted_endpoint(host, spec, dict(transport), purpose=purpose, **shared) as endpoint:
        yield DriverEndpoint(endpoint.base_url, endpoint.api_key, endpoint.model, spec.timeout_s,
                             scope_id=endpoint.scope_id, operation=endpoint.operation,
                             transport=endpoint.delivery, bridge_root=endpoint.bridge_root)


class TaskSets:
    """The pinned task set of every split this evaluator answers for.

    A run scores its attempts on one split and its final arms on another, so an
    evaluator binds more than one task set and each round says which it is
    scoring. Every task of every split is in the protocol the fingerprint
    covers, so a configuration cannot quietly move either set.
    """

    def __init__(self, profiles: Mapping[str, Mapping[str, object]], *, gate: str):
        if not profiles:
            raise ValueError("an OSWorld evaluator binds at least one task set")
        if gate not in profiles:
            raise ValueError("the OSWorld split a run scores its attempts on must be one of its profiles")
        # Keyed by split; a profile loaded by name carries that name as its id.
        self.profiles = {split: {**dict(profile), "id": profile.get("id", split)}
                         for split, profile in profiles.items()}
        self.gate = gate
        self.tasks: dict[str, tuple[TaskSpec, ...]] = {}
        self.manifests: dict[str, Mapping[str, object]] = {}

    @classmethod
    def load(cls, profile_names: Sequence[str], *, gate: str) -> "TaskSets":
        """The task sets of these registered profiles, each keyed by its own id."""
        names = [str(name) for name in profile_names]
        if not names or len(set(names)) != len(names):
            raise ValueError("OSWorld task_profiles must name at least one profile, each once")
        return cls({name: load_task_profile(name) for name in names}, gate=gate)

    @property
    def splits(self) -> tuple[str, ...]:
        return tuple(self.profiles)

    def upstream_commit(self) -> str:
        commits = {profile["upstream_git_commit"] for profile in self.profiles.values()}
        if len(commits) != 1:
            raise ValueError("OSWorld task profiles pin different upstream revisions")
        return commits.pop()

    def parse(self, source_root: Path) -> None:
        """Verify every task of every split against the configured source."""
        seen: dict[tuple[str, str], str] = {}
        for split, profile in self.profiles.items():
            tasks = tuple(parse_task(source_root, entry) for entry in profile["selection"])
            for task in tasks:
                key = (task.category, task.task_id)
                if key in seen and seen[key] != split:
                    raise ValueError("OSWorld splits " + seen[key] + " and " + split
                                     + " share a task: an attempt split and a held-out split must be disjoint")
                seen[key] = split
            self.tasks[split] = tasks
            self.manifests[split] = task_input_manifest(tasks)

    def of(self, split: str) -> tuple[TaskSpec, ...]:
        if split not in self.tasks:
            raise ValueError("this OSWorld evaluator binds no task set for split " + repr(split))
        return self.tasks[split]

    def manifest(self, split: str) -> Mapping[str, object]:
        if split not in self.manifests:
            raise ValueError("this OSWorld evaluator binds no task set for split " + repr(split))
        return self.manifests[split]

    def assert_unchanged(self, source_root: Path, split: str) -> None:
        tasks = self.of(split)
        if task_input_manifest(tasks) != self.manifest(split):
            raise ValueError("OSWorld task input manifest differs from evaluator preparation")
        for task in tasks:
            if parse_task(source_root, {"category": task.category, "task_id": task.task_id,
                                        "task_path": task.task_path, "sha256": task.sha256}) != task:
                raise ValueError("OSWorld task source changed after evaluator preparation")

    def protocol(self) -> dict[str, object]:
        return {"gate": self.gate,
                "profiles": {split: {key: profile[key] for key in ("id", "sha256", "upstream_git_commit")}
                             for split, profile in sorted(self.profiles.items())},
                "input_manifests": {split: self.manifests[split] for split in sorted(self.manifests)}}

    def freeze_record(self) -> dict[str, object]:
        return {"gate_split": self.gate,
                "task_counts": {split: len(tasks) for split, tasks in sorted(self.tasks.items())}}


#: What this module offers its siblings and its tests. The names it re-exports
#: from the shared serving module are listed too, because importing them from
#: here is what keeps every caller in this package pointed at one module.
__all__ = ["ADAPTER_TARGET", "BASE_NAME_SUFFIX", "CHAT_TEMPLATE_KWARGS_ARG", "POLL_S",
           "SUBJECT", "ServeSettings", "TARGET_KEY_ENV",
           "TARGET_KEY_SERVER_ENV", "TRITON_CACHE_MANAGER", "TRITON_COMPAT_DIR",
           "TRITON_COMPAT_TARGET", "TaskSets", "authorized", "chat_template_defaults",
           "multivac_rsi_file", "refuses_anonymous",
           "WEIGHTS_TARGET", "endpoint_serves", "proxy_bypass", "serve_argv", "served_models",
           "served_target", "session_endpoint", "weights_form"]
