"""Pinned OSWorld profile loading and the Host side of the visual target-Agent runner.

The evaluator owns this runtime.  It deliberately retains only structural
receipts: task IDs, timing, score and fixed error categories.  Screenshots,
instructions, model completions and typed text never leave the unit.  Each
task's own record (``task-<domain>-<task id>/result.json`` beside the round's
receipt) is of the same kind: scalars plus references to what upstream left in
the unit, never its contents.

Where it runs. The control host has no ``/dev/kvm`` and cannot open TCP into a
unit, so nothing here starts a VM or talks to one. Each scored candidate holds
one lease on the evaluator's container device (``compute.container.*`` with
``kvm``) and, inside that unit:

* a **loop container** from the env image (``osworld_env_image``) holding the
  pinned upstream ``desktop_env/`` tree and this package's ``unit_loop.py``;
  the target model is reached through the platform's shared-file relay on its
  loopback, so no port is opened in either direction;
* per task, a fresh **VM container** from the OSWorld VM image
  (``osworld_docker_image``) that joins the loop container's network namespace,
  boots the shared qcow2 mounted read-only (the image writes a copy-on-write
  overlay inside the container) and is removed after the task.

The loop runs upstream ``DesktopEnv`` reset, steps and ``evaluate()`` there,
and prints one structural result line this runner parses.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time
from typing import Iterator, Mapping, Sequence
import uuid

from multivac_rsi.compute.containers import ContainerCommandError
from multivac_rsi.declared_driver_bounds import MAX_INLINE_IMAGE_BYTES

from .unit_loop import (
    RESULT_MARKER,
    ModelRequestFailure,
    action_to_command as _action_to_command,
)


TARGET_RUNTIME = "osworld"
TASK_PROFILE_SCHEMA = "multivac_rsi.osworld.task-profile.v1"
UPSTREAM_REPOSITORY = "https://github.com/xlang-ai/OSWorld.git"
UPSTREAM_COMMIT = "8903ebeb0efdf74331bd7dc37ed91ccbbff22317"
_PROFILE_FILES = {"domains_n3_v1": "profile_domains_n3_v1.json",
                  "practice_n1_v1": "profile_practice_n1_v1.json",
                  # Five tasks for a settings and timing measurement. Not a score:
                  # these five are the first five of the practice profile.
                  "smoke_n5_v1": "profile_smoke_n5_v1.json",
                  # Six held-out tasks, one per category, for a smoke whose final
                  # protocol must run on a split that is not its gate split.
                  "smoke_heldout_n6_v1": "profile_smoke_heldout_n6_v1.json"}
_CREDENTIAL_SETUP_TYPES = frozenset({"googledrive", "login"})
#: Where the loop container keeps the upstream tree, the loop and per-task files.
_LOOP_ROOT = "/opt/rsi-osworld"
_SOURCE_DIR = _LOOP_ROOT + "/source"
_LOOP_FILE = _LOOP_ROOT + "/unit_loop.py"
_WORK_ROOT = "/run/rsi-osworld"
_BRIDGE_PATH = "/run/rsi-osworld-bridge"
_RELAY_CONFIG_PATH = _WORK_ROOT + "/relay.json"
_RELAY_LOG_PATH = _WORK_ROOT + "/relay.log"
#: The VM image boots ``/System.qcow2`` through an overlay it creates itself.
_VM_DISK = "/System.qcow2"
_NETWORKS = frozenset({"default", "none"})
#: One record per task, in the round's own evaluation directory.
TASK_RECORD_SCHEMA = "multivac_rsi.osworld.task-record.v1"

#: What a trajectory directory may contain once it is out of the unit. The unit
#: writes ``step-000.png`` and ``step-000.json``; anything else in there did not
#: come from :class:`unit_loop.TrajectoryWriter`, and a scored run does not copy
#: unexamined bytes out of a unit into its run directory.
TRAJECTORY_VIDEO_FILE = "trajectory.mp4"
TRAJECTORY_MEMBER = re.compile(r"^(?:step-\d{3}\.(?:png|json)|trajectory\.mp4)$")
MAX_TRAJECTORY_FILES = 2 * 60 + 1
MAX_TRAJECTORY_BYTES = 256 * 1024 * 1024
MAX_TRAJECTORY_VIDEO_BYTES = 32 * 1024 * 1024
TASK_RECORD_FILE = "result.json"
#: A record holds scalars and references only; this bounds it even so.
MAX_TASK_RECORD_ARTIFACTS = 64
MAX_TASK_RECORD_BYTES = 64 << 10


class OsWorldRunnerError(RuntimeError):
    """A stable, receipt-safe runner failure."""


class OsWorldProviderUnavailable(OsWorldRunnerError):
    """The device has no usable OSWorld prerequisites."""


@dataclass(frozen=True)
class TaskSpec:
    category: str
    task_id: str
    task_path: str
    sha256: str
    #: The upstream setup action types this task declares, sorted. Read at
    #: preparation so a run can be refused for needing something the unit does
    #: not have -- the internet, for one -- before it leases anything.
    setup_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class DriverEndpoint:
    """The scoped target-model endpoint of one candidate's score.

    With ``transport="shared_file"`` ``bridge_root`` is the bridge directory as
    the unit names it; the loop container mounts it and a relay on its loopback
    serves ``/v1``. ``api_key`` is the proxy's scoped key, never a provider
    credential, and it reaches the unit only over ``exec`` stdin.
    """

    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout_s: float
    scope_id: str = ""
    operation: str = "/chat/completions"
    transport: str = "tcp"
    bridge_root: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.transport not in {"tcp", "shared_file"}:
            raise ValueError("OSWorld model transport is tcp or shared_file")
        if self.transport == "shared_file" and (not isinstance(self.bridge_root, str)
                                                 or not self.bridge_root.startswith("/")):
            raise ValueError("OSWorld shared-file endpoint needs an absolute bridge root")


@dataclass(frozen=True)
class RunnerSettings:
    """What one OSWorld task needs on the container device; every value is in the fingerprint."""

    vm_image: str
    env_image: str
    path_to_vm: str
    provider_name: str = "docker"
    os_type: str = "Ubuntu"
    screen_width: int = 1920
    screen_height: int = 1080
    max_steps: int = 15
    task_timeout_s: int = 900
    #: What the task's own setup may take, separately from the whole task.
    #:
    #: Reusing the task bound for the setup is wrong in both directions: a task
    #: allowed an hour for fifty model steps would let a setup that cannot
    #: finish hang for that hour, and a short task bound would cut a setup that
    #: was making progress. Upstream setup is seconds to a couple of minutes
    #: when the network it needs is there; when it is not, this is what the
    #: round pays per unreachable task instead of the whole task bound.
    task_setup_timeout_s: int = 300
    model_timeout_s: int = 120
    model_max_tokens: int = 4096
    action_pause_s: float = 1.0
    enable_proxy: bool = False
    vm_cpus: int = 4
    vm_ram_gb: int = 4
    vm_mem_gb: int = 6
    vm_disk_size_gb: int = 32
    vm_ready_timeout_s: int = 600
    env_cpus: float = 2.0
    env_mem_gb: int = 4
    network: str = "default"
    relay_port: int = 18790
    #: Per-request sampling, which this loop used to hard-code: temperature 0
    #: and no top_p, so a run could not say what it sampled and could not be
    #: compared with a published number. Upstream OSWorld's ``run.py`` uses
    #: temperature 1.0 with top_p 0.9; the Qwen3.8-27B card asks for 0.7/0.80
    #: with top_k 20 and presence_penalty 1.5 without thinking, and 1.0/0.95
    #: with top_k 20 and no penalty with thinking. None leaves the field out of
    #: the request, which is the server's own default.
    #:
    #: Greedy (temperature 0) is still a legitimate choice for a paired n=1
    #: comparison -- it removes sampling noise from a difference measured once
    #: -- but it is a deviation from every published setting and has to be
    #: stated rather than inherited from a constant in the loop.
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    #: How many earlier (screenshot, reply) pairs travel with the current
    #: screenshot, as upstream's ``max_trajectory_length`` (3 by default there).
    #: 0 is what this loop did: one screenshot and a list of recent action
    #: kinds, which tells the target what it pressed but not what it saw.
    #:
    #: Each pair is one more image in the request, so the server's
    #: ``--limit-mm-per-prompt image`` must allow ``history_steps + 1`` and the
    #: context has to hold them.
    history_steps: int = 0
    #: Unparseable or disallowed model replies a task tolerates before it ends.
    #: ``None`` is upstream OSWorld's behaviour: each such reply spends one of
    #: ``max_steps`` and the model is asked again, with no other cap. ``0`` ends
    #: the task on the first one (what this loop did before the option existed).
    max_invalid_replies: int | None = None
    #: Outbound proxy for the loop container (upstream setup downloads and
    #: evaluator gold files) and the VM guest (a task may install packages in
    #: it, as upstream's own VMs, which have the internet, allow). ``None``, the
    #: default, is no egress. ``{"proxy": URL, "no_proxy": [...]}`` from the
    #: run config, normally ``{site:...}``; see :mod:`multivac_rsi.compute.egress`.
    egress: object = None

    def __post_init__(self) -> None:
        from multivac_rsi.compute.egress import EgressProxy

        if not isinstance(self.egress, EgressProxy):
            object.__setattr__(self, "egress", EgressProxy.from_config(self.egress))
        if self.provider_name != "docker":
            raise ValueError("OSWorld on a container device runs the upstream Docker VM image: provider_name=docker")
        if self.os_type != "Ubuntu":
            raise ValueError("the pinned OSWorld profile requires os_type=Ubuntu")
        for name in ("vm_image", "env_image"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or any(char.isspace() for char in value):
                raise ValueError("OSWorld " + name + " must name one image")
        disk = PurePosixPath(self.path_to_vm) if isinstance(self.path_to_vm, str) else None
        if (disk is None or not disk.is_absolute() or ".." in disk.parts
                or any(char in self.path_to_vm for char in ":,\x00\r\n")):
            raise ValueError("OSWorld path_to_vm must be an absolute path to the VM disk as the unit sees it")
        if type(self.task_setup_timeout_s) is not int or self.task_setup_timeout_s <= 0:
            raise ValueError("OSWorld task_setup_timeout_s must be a positive integer")
        if self.task_setup_timeout_s > self.task_timeout_s:
            raise ValueError("OSWorld task_setup_timeout_s cannot exceed task_timeout_s: the setup "
                             "happens inside the task's own time")
        for name in ("screen_width", "screen_height", "max_steps", "task_timeout_s", "model_timeout_s",
                     "model_max_tokens", "vm_cpus", "vm_ram_gb", "vm_mem_gb", "vm_disk_size_gb",
                     "vm_ready_timeout_s", "env_mem_gb", "relay_port"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError("OSWorld " + name + " must be a positive integer")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise ValueError("OSWorld temperature must be a number")
        if not 0.0 <= float(self.temperature) <= 2.0:
            raise ValueError("OSWorld temperature must be between 0 and 2")
        for name, lower, upper in (("top_p", 0.0, 1.0), ("min_p", 0.0, 1.0),
                                   ("presence_penalty", -2.0, 2.0)):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("OSWorld " + name + " must be null or a number")
            if not lower <= float(value) <= upper:
                raise ValueError("OSWorld " + name + " must be between %g and %g" % (lower, upper))
        if self.top_p is not None and float(self.top_p) <= 0.0:
            raise ValueError("OSWorld top_p must be above 0")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k < 1):
            raise ValueError("OSWorld top_k must be null or a positive integer")
        if type(self.history_steps) is not int or self.history_steps < 0:
            raise ValueError("OSWorld history_steps must be a non-negative integer")
        if self.history_steps >= self.max_steps:
            raise ValueError("OSWorld history_steps must be fewer than max_steps: a request cannot "
                             "carry more earlier steps than the task is allowed to take")
        for name in ("action_pause_s", "env_cpus"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError("OSWorld " + name + " must be a non-negative number")
        if self.env_cpus <= 0:
            raise ValueError("OSWorld env_cpus must be positive")
        if self.vm_mem_gb <= self.vm_ram_gb:
            raise ValueError("OSWorld vm_mem_gb must leave room above the guest's vm_ram_gb for QEMU itself")
        if self.relay_port > 65535 or self.relay_port in (5000, 8006, 8080, 9222):
            raise ValueError("OSWorld relay_port must be a free loopback port beside the VM's own")
        if self.network not in _NETWORKS:
            raise ValueError("OSWorld network is default or none")
        if self.max_invalid_replies is not None and (type(self.max_invalid_replies) is not int
                                                     or not 0 <= self.max_invalid_replies <= self.max_steps):
            raise ValueError("OSWorld max_invalid_replies must be null or an integer from 0 to max_steps")
        if not isinstance(self.enable_proxy, bool) or self.enable_proxy:
            raise ValueError("the pinned OSWorld profile excludes proxy tasks: enable_proxy must be false")

    def sampling(self) -> dict[str, object]:
        """The sampling fields one request carries; an unset one is left out."""
        values: dict[str, object] = {"temperature": float(self.temperature)}
        for name in ("top_p", "min_p", "presence_penalty"):
            value = getattr(self, name)
            if value is not None:
                values[name] = float(value)
        if self.top_k is not None:
            values["top_k"] = int(self.top_k)
        return values

    def protocol(self) -> dict[str, object]:
        """Every setting, with egress described but its address left out of fingerprints and receipts."""
        out = {key: value for key, value in asdict(self).items() if key != "egress"}
        out["egress"] = self.egress.protocol() if self.egress is not None else None
        return out

    def guest_proxy_environment(self) -> dict[str, str] | None:
        """The proxy variables the VM guest's shells and pip get, or ``None`` without egress."""
        return self.egress.environment() if self.egress is not None else None

    def vm_environment(self) -> dict[str, str]:
        """The VM image's own settings: user-mode networking forwarding the OSWorld ports.

        User-mode networking needs no NET_ADMIN or TUN device in the nested
        container; the forwarded ports land on the loop container's loopback.
        """
        return {"NETWORK": "user", "USER_PORTS": "5000,9222,8080", "CPU_CORES": str(self.vm_cpus),
                "RAM_SIZE": str(self.vm_ram_gb) + "G", "DISK_SIZE": str(self.vm_disk_size_gb) + "G"}


@dataclass(frozen=True)
class TaskResult:
    category: str
    task_id: str
    score: float
    scored: bool
    steps: int
    elapsed_s: float
    error: str | None = None
    invalid_replies: int = 0
    #: Set only when the loop ended the task on a screenshot the endpoint would refuse.
    screenshot_invalid: Mapping[str, object] | None = None
    #: How many actions of each kind ran, the loop's own count.
    action_kinds: Mapping[str, int] = field(default_factory=dict)
    #: References to what upstream left in this task's unit cache; never its contents.
    artifacts: Mapping[str, object] | None = None
    #: The task ran out of its own time, in the unit or at the Host's exec bound.
    timed_out: bool = False
    #: The server's own token counts: the largest prompt any step of this task
    #: sent and the completion tokens it all produced. Empty when the endpoint
    #: reported no usage. With screenshot history in every request this is how
    #: the context a setting really needs is known rather than estimated.
    tokens: Mapping[str, int] = field(default_factory=dict)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()




def _json_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(label + " is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(label + " must be a JSON object")
    return value


def _safe_relative(path: str, label: str) -> PurePosixPath:
    value = PurePosixPath(path)
    if not path or value.is_absolute() or ".." in value.parts or "\\" in path:
        raise ValueError(label + " must be a relative source path")
    return value


def _task_setup_types(task: Mapping[str, object]) -> set[str]:
    config = task.get("config", [])
    if not isinstance(config, list):
        raise ValueError("OSWorld task config must be a list")
    return {str(item.get("type", "")) for item in config if isinstance(item, Mapping)}


def _validate_task_metadata(task: Mapping[str, object], *, task_id: str) -> None:
    if task.get("id") != task_id:
        raise ValueError("OSWorld task id differs from its filename")
    if task.get("proxy") is True or task.get("fixed_ip") is True:
        raise ValueError("OSWorld fixed profile may not require proxy or fixed_ip")
    if _CREDENTIAL_SETUP_TYPES & _task_setup_types(task):
        raise ValueError("OSWorld fixed profile may not require external credentials")
    if not isinstance(task.get("instruction"), str) or not task["instruction"].strip():
        raise ValueError("OSWorld task has no instruction")
    if not isinstance(task.get("evaluator"), Mapping):
        raise ValueError("OSWorld task has no evaluator")


def validate_task_profile_name(name: str) -> None:
    """Validate an OSWorld task profile identifier without touching disk."""
    if name not in _PROFILE_FILES:
        raise ValueError("OSWorld task_profile is unsupported")


def load_task_profile(name: str, *, package_root: str | Path) -> dict[str, object]:
    """Load and validate an immutable, task-ID-only profile."""
    validate_task_profile_name(name)
    path = Path(package_root) / "eval" / _PROFILE_FILES[name]
    raw_bytes = path.read_bytes()
    try:
        raw = json.loads(raw_bytes)
    except ValueError as error:
        raise ValueError("OSWorld task profile is not valid JSON") from error
    if not isinstance(raw, Mapping) or raw.get("schema_version") != TASK_PROFILE_SCHEMA:
        raise ValueError("OSWorld task profile has an unsupported schema")
    if raw.get("profile_id") != name:
        raise ValueError("OSWorld task profile id differs from its filename")
    upstream = raw.get("upstream")
    if not isinstance(upstream, Mapping) or upstream.get("repository") != UPSTREAM_REPOSITORY or upstream.get("git_commit") != UPSTREAM_COMMIT:
        raise ValueError("OSWorld task profile has an unexpected upstream pin")
    selection = raw.get("selection")
    if not isinstance(selection, list) or not selection:
        raise ValueError("OSWorld task profile has no selection")
    paths: list[str] = []
    counts: dict[str, int] = {}
    normalized: list[dict[str, str]] = []
    for item in selection:
        if not isinstance(item, Mapping):
            raise ValueError("OSWorld task selection entries must be objects")
        category, task_id, task_path, digest = (item.get("category"), item.get("task_id"), item.get("task_path"), item.get("sha256"))
        if not all(isinstance(value, str) and value for value in (category, task_id, task_path, digest)):
            raise ValueError("OSWorld task selection entry is incomplete")
        expected = "evaluation_examples/examples/" + category + "/" + task_id + ".json"
        if task_path != expected or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError("OSWorld task selection entry is invalid")
        _safe_relative(task_path, "OSWorld task_path")
        paths.append(task_path)
        counts[category] = counts.get(category, 0) + 1
        normalized.append({"category": category, "task_id": task_id, "task_path": task_path, "sha256": digest})
    if len(paths) != len(set(paths)):
        raise ValueError("OSWorld task profile repeats a task")
    coverage = raw.get("coverage")
    if not isinstance(coverage, Mapping) or coverage.get("task_count") != len(paths) or coverage.get("category_counts") != counts:
        raise ValueError("OSWorld task profile coverage differs from its selection")
    return {"id": name, "selection": tuple(normalized), "coverage": {"task_count": len(paths), "category_counts": counts},
            "upstream_git_commit": UPSTREAM_COMMIT, "sha256": _sha256_bytes(raw_bytes)}


def parse_task(source_root: str | Path, entry: Mapping[str, str]) -> TaskSpec:
    """Verify one selected upstream task without persisting its instruction."""
    source = Path(source_root).resolve()
    relative = _safe_relative(entry["task_path"], "OSWorld task_path")
    path = (source / relative).resolve()
    if not path.is_relative_to(source) or not path.is_file():
        raise ValueError("OSWorld selected task is missing from its source")
    raw = path.read_bytes()
    if _sha256_bytes(raw) != entry["sha256"]:
        raise ValueError("OSWorld selected task differs from its pinned profile digest")
    try:
        task = json.loads(raw)
    except ValueError as error:
        raise ValueError("OSWorld selected task is not valid JSON") from error
    if not isinstance(task, Mapping):
        raise ValueError("OSWorld selected task is not an object")
    _validate_task_metadata(task, task_id=entry["task_id"])
    kinds = tuple(sorted({str(action.get("type")) for action in (task.get("config") or ())
                          if isinstance(action, Mapping) and isinstance(action.get("type"), str)}))
    return TaskSpec(category=entry["category"], task_id=entry["task_id"], task_path=entry["task_path"],
                    sha256=entry["sha256"], setup_kinds=kinds)


#: The upstream setup action that needs the internet. A task carrying one
#: cannot be set up in a unit with no egress, and the way it fails is a long
#: hang followed by ``task_setup_timeout``: measured on 2026-11-19, two of the
#: first five practice tasks spent 1600 s each arriving at that.
EGRESS_SETUP_TYPE = "download"


def host_of(url_or_host: str) -> str:
    """The host part of a URL, read the way the proxy environment reads it."""
    from multivac_rsi.compute.egress import host_of as _host_of

    return _host_of(url_or_host)


#: The target's image patch size and spatial merge factor, from the base
#: checkpoint's own ``preprocessor_config.json`` (``patch_size`` 16,
#: ``merge_size`` 2, ``Qwen2VLImageProcessorFast``). One visual token therefore
#: covers a 32x32 block of pixels, and the processor rounds each side up to a
#: multiple of that before it tokenizes.
IMAGE_PATCH_SIZE = 16
IMAGE_MERGE_SIZE = 2
#: Each image also costs its two delimiter tokens in the chat template.
IMAGE_DELIMITER_TOKENS = 2


def screenshot_tokens(width: int, height: int) -> int:
    """How many tokens one screenshot of this size becomes in the target's prompt.

    Not an estimate and not a measurement of a run: it is the arithmetic the
    model's own image processor does. A step of this evaluation sends one
    screenshot per observation, so the training sequence length that must hold
    a step is a multiple of this plus the text -- and the configured 1920x1080
    screen is the single largest term in it, which is why a 4096-token training
    recipe was training on truncated prefixes with the action cut off.
    """
    cell = IMAGE_PATCH_SIZE * IMAGE_MERGE_SIZE
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("a screenshot has a positive width and height")
    across = -(-int(width) // cell)
    down = -(-int(height) // cell)
    return across * down + IMAGE_DELIMITER_TOKENS


def step_token_floor(settings, *, harness_tokens: int = 0) -> int:
    """The smallest sequence length that can hold one step of this evaluation, images included.

    One step's prompt is the harness, then ``history_steps`` past
    (screenshot, reply) pairs, then the current screenshot; its completion is
    bounded by ``model_max_tokens``. A training recipe whose length is under
    this cannot represent a step the evaluation allowed, and truncating it
    removes the end of the sequence -- which is the action being learned.
    """
    one = screenshot_tokens(settings.screen_width, settings.screen_height)
    images = (int(settings.history_steps) + 1) * one
    replies = (int(settings.history_steps) + 1) * int(settings.model_max_tokens)
    return int(harness_tokens) + images + replies


def tasks_needing_egress(tasks: Sequence[TaskSpec]) -> tuple[str, ...]:
    """The selected tasks whose upstream setup downloads something."""
    return tuple(task.task_id for task in tasks if EGRESS_SETUP_TYPE in task.setup_kinds)


def assert_egress_for_tasks(tasks: Sequence[TaskSpec], egress, *, split: str) -> int:
    """Refuse a split whose tasks need the internet in a unit that has none.

    The profiles exclude tasks that need a proxy, a fixed IP or a credentialed
    login, but not tasks whose setup downloads a file -- and four of the ten
    practice tasks and ten of the thirty held-out ones do. With no egress each
    of them hangs for its setup bound and then fails, so the round pays the
    bound for nothing and reports an agent error that has no agent in it. At
    four of ten the round is over RoundValidity's error ceiling and carries no
    gain at all, which means a run configured this way can never promote
    anything.

    Checked at preparation, before a card or a device is leased, because the
    answer is in the task files and the configuration.
    """
    needs = tasks_needing_egress(tasks)
    if needs and egress is None:
        raise ValueError(
            "OSWorld split " + repr(split) + " has " + str(len(needs)) + " of " + str(len(tasks))
            + " tasks whose upstream setup downloads a file, and this evaluator is configured with "
            "no egress: each of them would hang for its setup bound and fail. Configure egress "
            "({\"proxy\": URL, \"no_proxy\": [...]}) or select a profile of tasks that need none")
    return len(needs)


def assert_model_endpoint_direct(egress, base_url: str, *, bypass=()) -> str:
    """Refuse an endpoint whose traffic would leave through the egress proxy; the host kept direct.

    The loop container is given the site's proxy for one reason: a task's own
    setup downloads its files from the internet. The model is not that. Its
    traffic is this evaluation's measurement -- every prompt and every reply --
    and sending it through a shared HTTP proxy would put it through a hop
    nobody in this configuration chose, change its latency, and, when the
    endpoint is a managed server on a lease, usually not arrive at all.

    ``egress`` keeps loopback and every private and carrier-grade range direct
    by default, which is where a managed server on this cluster lives, and the
    caller adds the endpoint itself to ``bypass``. This asserts the result
    rather than trusting it: an endpoint on a public address with a bypass list
    that does not reach it is refused here, before the first task, instead of
    being discovered as a round of timeouts.
    """
    if egress is None:
        return host_of(base_url)
    host = host_of(base_url)
    # The declared list plus what the caller keeps direct, matched by the same
    # exact / suffix / CIDR rule the environment's NO_PROXY is read with.
    effective = type(egress)(proxy=egress.proxy, no_proxy=egress.bypass(bypass))
    if not effective.covers(host):
        raise ValueError(
            "the OSWorld loop container has declared egress, and its model endpoint " + host
            + " is not kept off that proxy: the model's own traffic would go through it. Add the "
            "endpoint's host to the evaluator's egress no_proxy")
    return host


def task_input_manifest(tasks: Sequence[TaskSpec]) -> dict[str, object]:
    return {"tasks": [{"category": item.category, "task_id": item.task_id, "task_path": item.task_path, "sha256": item.sha256}
                      for item in tasks]}


def validate_osworld_harness(path: str | Path) -> list[str]:
    """Evaluator-owned target harness contract: instructions plus optional skills."""
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("OSWorld target harness must be a directory")
    files: list[str] = []
    total = 0
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        if item.is_symlink():
            raise ValueError("OSWorld target harness may not contain links: " + relative)
        if item.is_dir():
            if relative != "skills":
                raise ValueError("OSWorld target harness may contain only AGENTS.md and skills/: " + relative)
            continue
        parts = PurePosixPath(relative).parts
        if relative != "AGENTS.md" and not (len(parts) == 2 and parts[0] == "skills" and parts[1].endswith(".md")):
            raise ValueError("OSWorld target harness may contain only AGENTS.md and skills/*.md: " + relative)
        data = item.read_bytes()
        total += len(data)
        text = data.decode("utf-8")
        if parts[0] == "skills":
            header = text.split("\n---\n", 1)[0] if text.startswith("---\n") else ""
            keys = {line.split(":", 1)[0].strip() for line in header.splitlines()[1:] if ":" in line}
            if not {"name", "description"} <= keys:
                raise ValueError("OSWorld target harness skill needs name/description frontmatter: " + relative)
        files.append(relative)
    if "AGENTS.md" not in files:
        raise ValueError("OSWorld target harness requires AGENTS.md")
    if total > 1 << 20:
        raise ValueError("OSWorld target harness exceeds its size limit")
    return files


def osworld_harness_manifest(path: str | Path) -> dict[str, object]:
    root = Path(path)
    files = validate_osworld_harness(root)
    return {"files": files, "size_bytes": sum((root / item).stat().st_size for item in files),
            "sha256": _tree_sha256(root, files)}


def _tree_sha256(root: Path, files: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for relative in files:
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update((root / relative).read_bytes())
    return digest.hexdigest()


def _harness_prompt(path: Path) -> str:
    files = validate_osworld_harness(path)
    pieces = []
    for relative in files:
        pieces.append("## " + relative + "\n" + (path / relative).read_text(encoding="utf-8"))
    return "\n\n".join(pieces)




def desktop_env_digest(source_root: str | Path) -> str:
    """The pinned upstream ``desktop_env/`` tree the loop container receives."""
    root = Path(source_root).resolve() / "desktop_env"
    if not root.is_dir():
        raise ValueError("OSWorld source lacks desktop_env/")
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("OSWorld desktop_env/ may not contain links")
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _secrets(endpoint: DriverEndpoint | None) -> tuple[str, ...]:
    return (endpoint.api_key,) if endpoint is not None else ()


_SCREENSHOT_CHECKS = frozenset({"empty", "signature", "size"})
_ACTION_KIND = re.compile(r"[a-z_]{1,24}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
MAX_ARTIFACT_PATH = 120


def _empty_artifacts() -> dict[str, object]:
    """No artifact references: what a task that left nothing describable reports."""
    return {"files": [], "count": 0, "bytes": 0, "truncated": False}


def _screenshot_facts(value: object) -> dict[str, object]:
    """The loop's refused-screenshot facts, kept only in their structural shape."""
    if (not isinstance(value, dict) or set(value) != {"check", "bytes", "head"}
            or value["check"] not in _SCREENSHOT_CHECKS or type(value["bytes"]) is not int or value["bytes"] < 0
            or not isinstance(value["head"], str) or not re.fullmatch(r"[0-9a-f]{0,16}", value["head"])):
        raise OsWorldRunnerError("loop_result_invalid")
    return {"check": value["check"], "bytes": value["bytes"], "head": value["head"]}


def _action_kinds(value: object) -> dict[str, int]:
    """The loop's per-kind action counts, kept only where they are well formed."""
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in sorted(value.items())
            if isinstance(key, str) and _ACTION_KIND.fullmatch(key) and type(item) is int and item >= 0}


def _token_tally(value: object) -> dict[str, int]:
    """The server's own token counts for one task, kept only where well formed.

    Attribution rather than score: a tally the loop could not produce -- an
    endpoint that reports no usage, an older loop -- is empty, and never ends a
    task the way an unreadable score does.
    """
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in sorted(value.items())
            if key in ("prompt_tokens_peak", "completion_tokens_total")
            and type(item) is int and item >= 0}


def _artifact_reference(value: object) -> str | None:
    """A cached file's relative path as the unit named it, or ``None``.

    Spaces and other printable characters are kept -- a pulled file carries the
    name upstream gave it -- while anything that would not be a plain relative
    name inside the task cache is dropped.
    """
    if not isinstance(value, str) or not 0 < len(value) <= MAX_ARTIFACT_PATH or value.startswith("/"):
        return None
    parts = PurePosixPath(value).parts
    if not parts or ".." in parts or any(not part.isprintable() or "\\" in part for part in parts):
        return None
    return value


def _artifact_manifest(value: object) -> dict[str, object]:
    """The loop's artifact references, bounded and sanitized.

    A manifest the loop could not build, or one that arrives malformed, is
    dropped: it is attribution evidence, never part of the score, so it may not
    end a task the way :func:`_screenshot_facts` ends an invalid result line.
    """
    if not isinstance(value, dict):
        return _empty_artifacts()
    files: list[dict[str, object]] = []
    raw = value.get("files")
    for item in (raw if isinstance(raw, list) else [])[:MAX_TASK_RECORD_ARTIFACTS]:
        if not isinstance(item, dict):
            continue
        name, size, digest = _artifact_reference(item.get("path")), item.get("bytes"), item.get("sha256")
        if name is None or type(size) is not int or size < 0:
            continue
        entry: dict[str, object] = {"path": name, "bytes": size}
        if isinstance(digest, str) and _SHA256.fullmatch(digest):
            entry["sha256"] = digest
        files.append(entry)
    count, total = value.get("count"), value.get("bytes")
    described = len(files)
    return {
        "files": files,
        "count": count if type(count) is int and count >= described else described,
        "bytes": total if type(total) is int and total >= 0 else sum(int(item["bytes"]) for item in files),
        "truncated": bool(value.get("truncated")) or (type(count) is int and count > described),
    }


def parse_loop_result(stdout: str) -> dict[str, object]:
    """The loop's one structural line; anything else is a fixed failure category."""
    lines = [line for line in stdout.splitlines() if line.startswith(RESULT_MARKER)]
    if not lines:
        raise OsWorldRunnerError("loop_result_missing")
    try:
        value = json.loads(lines[-1][len(RESULT_MARKER):])
    except ValueError as error:
        raise OsWorldRunnerError("loop_result_invalid") from error
    if not isinstance(value, dict):
        raise OsWorldRunnerError("loop_result_invalid")
    score, scored, steps, error = value.get("score"), value.get("scored"), value.get("steps"), value.get("error")
    if (isinstance(score, bool) or not isinstance(score, (int, float)) or type(scored) is not bool
            or type(steps) is not int or steps < 0 or (error is not None and not isinstance(error, str))):
        raise OsWorldRunnerError("loop_result_invalid")
    invalid = value.get("invalid_replies", 0)
    if type(invalid) is not int or invalid < 0:
        raise OsWorldRunnerError("loop_result_invalid")
    tokens = _token_tally(value.get("tokens"))
    facts = value.get("screenshot_invalid")
    if facts is not None:
        facts = _screenshot_facts(facts)
    timings = value.get("timings") if isinstance(value.get("timings"), dict) else {}
    return {"score": float(score), "scored": scored, "steps": steps, "invalid_replies": invalid,
            "tokens": tokens,
            "error": error[:80] if isinstance(error, str) else None, "screenshot_invalid": facts,
            "action_kinds": _action_kinds(value.get("action_kinds")),
            "artifacts": _artifact_manifest(value.get("artifacts")),
            "trajectory": _trajectory_facts(value.get("trajectory")),
            "timings": {str(key): float(item) for key, item in timings.items()
                        if isinstance(item, (int, float)) and not isinstance(item, bool)}}


def _trajectory_facts(value: object) -> dict[str, object]:
    """The unit's own counts, in their structural shape only."""
    if not isinstance(value, Mapping):
        return {}
    steps, size = value.get("steps"), value.get("bytes")
    return {"steps": steps if type(steps) is int and steps >= 0 else 0,
            "bytes": size if type(size) is int and size >= 0 else 0,
            "truncated": bool(value.get("truncated"))}


def validate_trajectory_export(root: str | Path) -> dict[str, object]:
    """What the Host actually received, or a refusal.

    A unit is the least trusted thing in a round, so the export is checked
    rather than believed: every entry a regular file whose name the unit's
    writer produces, no symlink, no directory, and both counts bounded. A
    trajectory that fails this is left where it is for inspection and reported
    as a failure; it is never deleted and never made Agent-visible.
    """
    base = Path(root)
    entries = sorted(base.iterdir()) if base.is_dir() else []
    files, size = 0, 0
    has_video = False
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise OsWorldRunnerError("trajectory_member_not_a_file")
        if not TRAJECTORY_MEMBER.match(entry.name):
            raise OsWorldRunnerError("trajectory_member_unexpected")
        entry_size = entry.stat().st_size
        if entry.name == TRAJECTORY_VIDEO_FILE:
            has_video = True
            if entry_size > MAX_TRAJECTORY_VIDEO_BYTES:
                raise OsWorldRunnerError("trajectory_video_too_large")
            try:
                with entry.open("rb") as handle:
                    header = handle.read(12)
            except OSError as error:
                raise OsWorldRunnerError("trajectory_video_invalid") from error
            if len(header) < 12 or header[4:8] != b"ftyp":
                raise OsWorldRunnerError("trajectory_video_invalid")
        files += 1
        size += entry_size
        if files > MAX_TRAJECTORY_FILES or size > MAX_TRAJECTORY_BYTES:
            raise OsWorldRunnerError("trajectory_too_large")
    shots = sum(1 for entry in entries if entry.name.endswith(".png"))
    documents = sum(1 for entry in entries if entry.name.endswith(".json"))
    if shots != documents or (has_video and documents < 1):
        raise OsWorldRunnerError("trajectory_step_incomplete")
    return {"steps": documents, "files": files, "bytes": size}


def task_record_dirname(task: TaskSpec) -> str:
    """``task-<domain>-<task id>``, the per-task evidence directory other packages also write."""
    return "task-" + _record_name(task.category) + "-" + _record_name(task.task_id)


def _record_name(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in str(value))
    return (safe[:96] or "unnamed")


def task_record(result: TaskResult, *, timings: Mapping[str, float] | None = None) -> dict[str, object]:
    """One task's record: which task, what it scored, why, and what it left behind.

    The round's own ``receipt.json`` sits beside these records and states the
    split and the purpose, so a record repeats neither.
    """
    return {
        "schema_version": TASK_RECORD_SCHEMA, "domain": result.category, "task_id": result.task_id,
        "score": result.score, "scored": result.scored, "error": result.error, "timed_out": result.timed_out,
        "steps": result.steps, "action_kinds": dict(result.action_kinds or {}),
        "invalid_replies": result.invalid_replies, "elapsed_s": result.elapsed_s,
        "tokens": dict(result.tokens or {}),
        "timings": {str(key): float(item) for key, item in dict(timings or {}).items()},
        "screenshot_invalid": dict(result.screenshot_invalid) if result.screenshot_invalid else None,
        "artifacts": dict(result.artifacts) if result.artifacts else _empty_artifacts(),
    }


def write_task_record(directory: str | Path, record: Mapping[str, object]) -> bool:
    """Write one task's record; a record that cannot be written never fails its task.

    The record is bounded: over :data:`MAX_TASK_RECORD_BYTES` its artifact
    references are dropped (their totals stay) rather than the scalars that say
    what the task scored.
    """
    try:
        value = dict(record)
        text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if len(text.encode("utf-8")) > MAX_TASK_RECORD_BYTES:
            artifacts = dict(value.get("artifacts") or _empty_artifacts())
            value["artifacts"] = {**artifacts, "files": [], "truncated": True}
            text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / TASK_RECORD_FILE).write_text(text, encoding="utf-8")
        return True
    except (OSError, TypeError, ValueError):
        return False


class OsWorldUnitRunner:
    """One candidate's tasks on one container-device lease: a loop container and a fresh VM per task.

    ``containers`` is the lease's :class:`multivac_rsi.compute.containers.LeaseContainers`;
    the device, its daemon, output redaction and container cleanup are the
    platform's. This runner only says which images, files and commands one
    OSWorld task needs.
    """

    def __init__(self, settings: RunnerSettings, *, source_root: str | Path, containers,
                 loop_file: str | Path | None = None):
        self.settings = settings
        self.source_root = Path(source_root).resolve()
        if not (self.source_root / "desktop_env").is_dir():
            raise ValueError("OSWorld source lacks desktop_env/")
        self.loop_file = Path(loop_file or Path(__file__).with_name("unit_loop.py")).resolve()
        self.containers = containers
        #: Per-task timings of the last :meth:`run_task` calls, receipt-safe numbers only.
        self.timings: list[dict[str, float]] = []
        #: Records written and records a filesystem refused, for the round's receipt.
        self.records_written = 0
        self.records_failed = 0
        self.trajectories_written = 0
        self.trajectories_failed = 0
        self.trajectory_steps = 0

    # ---------------------------------------------------------------- pieces
    def _exec(self, name: str, argv: Sequence[str], *, timeout_s: float, input_text: str | None = None,
              secrets: Sequence[str] = (), check: bool = True, detach: bool = False):
        return self.containers.exec(name, list(argv), timeout_s=timeout_s, input_text=input_text,
                                    secrets=secrets, check=check, detach=detach)

    def _put_text(self, name: str, destination: str, value: str, *, secrets: Sequence[str] = ()) -> None:
        self._exec(name, ["/bin/bash", "-c", 'umask 077; mkdir -p "$(dirname "$1")"; cat > "$1"',
                          "rsi-osworld-put", destination], input_text=value, timeout_s=60, secrets=secrets)

    def _start_relay(self, loop: str, endpoint: DriverEndpoint) -> None:
        """The platform's shared-file relay on the loop container's loopback."""
        from multivac_rsi.driver_file_bridge import TARGET_RELAY_SOURCE, relay_config

        secrets = _secrets(endpoint)
        config = relay_config(root=_BRIDGE_PATH, api_key=endpoint.api_key, operation=endpoint.operation,
                              scope_id=endpoint.scope_id,
                              timeout_s=self.settings.task_timeout_s + self.settings.vm_ready_timeout_s)
        self._put_text(loop, _RELAY_CONFIG_PATH, json.dumps(config, separators=(",", ":")), secrets=secrets)
        self._exec(loop, ["/bin/bash", "-c", 'exec python3 -I -c "$1" "$2" "$3" >"$4" 2>&1', "rsi-osworld-relay",
                          TARGET_RELAY_SOURCE, _RELAY_CONFIG_PATH, str(self.settings.relay_port), _RELAY_LOG_PATH],
                   timeout_s=30, detach=True, secrets=secrets)
        probe = ('import sys, urllib.request\n'
                 'opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n'
                 'sys.exit(0 if opener.open("http://127.0.0.1:" + sys.argv[1] + "/health", timeout=1).status == 200 '
                 'else 1)')
        for _ in range(60):
            if self._exec(loop, ["python3", "-c", probe, str(self.settings.relay_port)], timeout_s=10,
                          secrets=secrets, check=False).returncode == 0:
                return
            time.sleep(0.5)
        raise OsWorldRunnerError("model_relay_not_ready")

    def _model(self, endpoint: DriverEndpoint) -> dict[str, object]:
        base_url = ("http://127.0.0.1:" + str(self.settings.relay_port) + "/v1"
                    if endpoint.transport == "shared_file" else endpoint.base_url)
        return {"base_url": base_url, "api_key": endpoint.api_key, "model": endpoint.model,
                "timeout_s": min(float(endpoint.timeout_s), float(self.settings.model_timeout_s))}

    @contextmanager
    def loop(self, endpoint: DriverEndpoint | None = None) -> Iterator[str]:
        """The candidate's loop container, with the upstream tree, the loop and (optionally) the relay."""
        settings = self.settings
        name = "rsi-osworld-loop-" + uuid.uuid4().hex[:12]
        mounts = ()
        if endpoint is not None and endpoint.transport == "shared_file":
            mounts = ((endpoint.bridge_root, _BRIDGE_PATH),)
        secrets = _secrets(endpoint)
        # The loop downloads upstream setup files and gold files itself; the
        # model relay is on its loopback (always direct) or, over TCP, at the
        # endpoint's host, which is kept off the egress proxy.
        bypass = (endpoint.base_url,) if endpoint is not None and endpoint.transport != "shared_file" else ()
        if endpoint is not None:
            # What the loop will actually open, which for a shared_file
            # endpoint is the relay on its own loopback.
            assert_model_endpoint_direct(settings.egress, str(self._model(endpoint)["base_url"]),
                                         bypass=bypass)
        with self.containers.lease(name, settings.env_image, cpus=settings.env_cpus, mem_gb=settings.env_mem_gb,
                                   network=settings.network, mounts=mounts, secrets=secrets,
                                   egress=settings.egress, egress_bypass=bypass):
            self._exec(name, ["mkdir", "-p", _SOURCE_DIR, _WORK_ROOT], timeout_s=60)
            self.containers.copy_in(name, self.source_root / "desktop_env", _SOURCE_DIR + "/desktop_env",
                                    secrets=secrets)
            self.containers.copy_in(name, self.loop_file, _LOOP_FILE, secrets=secrets)
            if endpoint is not None and endpoint.transport == "shared_file":
                self._start_relay(name, endpoint)
            yield name

    def _task_bytes(self, task: TaskSpec) -> bytes:
        raw = (self.source_root / task.task_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != task.sha256:
            raise ValueError("OSWorld source task changed after evaluator preparation")
        return raw

    def run_task(self, loop: str, task: TaskSpec, *, harness: str, endpoint: DriverEndpoint | None = None,
                 scripted_actions: Sequence[Mapping[str, object]] | None = None,
                 screenshot_to: str | Path | None = None,
                 record_dir: str | Path | None = None,
                 trajectory_to: str | Path | None = None) -> TaskResult:
        """One task on a fresh VM container; ``scripted_actions`` replaces the model (smoke tests only).

        ``screenshot_to`` copies the task's first screenshot out of the unit --
        an operator's smoke check, never part of a scored evaluation.

        ``record_dir``, when given, receives this task's own record
        (:func:`task_record`): without it a round keeps only its aggregate, and
        which task changed between two rounds cannot be told afterwards.

        ``trajectory_to``, when given, receives this task's prompts, screenshots
        and replies. It is the only way a weights run can obtain training data,
        and it is the caller's business -- not this runner's -- whether the split
        being scored may be shown to an Agent.
        """
        if (endpoint is None) == (scripted_actions is None):
            raise ValueError("an OSWorld task runs with a model endpoint or a scripted action list")
        settings = self.settings
        started = time.monotonic()
        key = uuid.uuid4().hex[:12]
        work = _WORK_ROOT + "/" + key
        vm = "rsi-osworld-vm-" + key
        secrets = _secrets(endpoint)
        timings: dict[str, float] = {}
        steps, score, scored, error, invalid = 0, 0.0, False, None, 0
        tokens: Mapping[str, int] = {}
        shot = None
        trajectory: Mapping[str, object] | None = None
        kinds: Mapping[str, int] = {}
        artifacts: Mapping[str, object] = _empty_artifacts()
        timed_out = False
        try:
            payload = self._task_bytes(task)
            request = {
                "task_path": work + "/task.json", "source_root": _SOURCE_DIR, "cache_dir": work + "/cache",
                "harness": harness, "screen_width": settings.screen_width, "screen_height": settings.screen_height,
                "max_steps": settings.max_steps, "task_timeout_s": settings.task_timeout_s,
                "task_setup_timeout_s": settings.task_setup_timeout_s,
                "action_pause_s": settings.action_pause_s, "model_max_tokens": settings.model_max_tokens,
                "vm_ready_timeout_s": settings.vm_ready_timeout_s,
                "max_invalid_replies": settings.max_invalid_replies,
                "sampling": settings.sampling(), "history_steps": settings.history_steps,
                "screenshot_limits": {"max_bytes": MAX_INLINE_IMAGE_BYTES},
                "guest_proxy": settings.guest_proxy_environment(),
                "model": self._model(endpoint) if endpoint is not None else None,
                "scripted_actions": list(scripted_actions) if scripted_actions is not None else None,
                "screenshot_path": work + "/first.png" if screenshot_to is not None else None,
                "trajectory_dir": work + "/trajectory" if trajectory_to is not None else None,
            }
            self._put_text(loop, work + "/task.json", payload.decode("utf-8"))
            self._put_text(loop, work + "/request.json", json.dumps(request), secrets=secrets)
            with self.containers.lease(vm, settings.vm_image, cpus=settings.vm_cpus, mem_gb=settings.vm_mem_gb,
                                       network="container:" + loop, devices=("kvm",),
                                       read_only_mounts=((settings.path_to_vm, _VM_DISK),),
                                       env=settings.vm_environment(), secrets=secrets):
                timings["vm_container_started_s"] = round(time.monotonic() - started, 3)
                result = self._exec(loop, ["python3", _LOOP_FILE, work + "/request.json"],
                                    timeout_s=settings.vm_ready_timeout_s + settings.task_timeout_s + 600,
                                    secrets=secrets, check=False)
                if result.timed_out:
                    timed_out = True
                    raise OsWorldRunnerError("task_timeout")
                parsed = parse_loop_result(result.stdout)
                steps, score, scored, error = parsed["steps"], parsed["score"], parsed["scored"], parsed["error"]
                invalid = parsed["invalid_replies"]
                tokens = parsed["tokens"]
                shot = parsed["screenshot_invalid"]
                kinds, artifacts = parsed["action_kinds"], parsed["artifacts"]
                timed_out = timed_out or error == "task_timeout"
                timings.update(parsed["timings"])
                if screenshot_to is not None:
                    self.containers.copy_out(loop, work + "/first.png", Path(screenshot_to), secrets=secrets)
                if trajectory_to is not None:
                    # Out before the work directory is removed, then checked
                    # before anything is said about it. In its own handler: a
                    # trajectory is an observation of the task and must not be
                    # able to change what the task scored, or a refused export
                    # would move agent_error_rate.
                    try:
                        target = Path(trajectory_to)
                        target.mkdir(parents=True, exist_ok=True)
                        self.containers.copy_out(loop, work + "/trajectory", target,
                                                 contents=True, secrets=secrets)
                        trajectory = validate_trajectory_export(target)
                    except (OsWorldRunnerError, ContainerCommandError, OSError):
                        trajectory = None
        except OsWorldRunnerError as failure:
            error = str(failure)
        except ContainerCommandError:
            error = "container_command_failed"
        except Exception:
            error = "task_execution_failed"
        finally:
            self._exec(loop, ["rm", "-rf", "--", work], timeout_s=60, check=False)
        timings["task_s"] = round(time.monotonic() - started, 3)
        self.timings.append(timings)
        if trajectory_to is not None:
            if trajectory is None:
                self.trajectories_failed += 1
            else:
                self.trajectories_written += 1
                self.trajectory_steps += int(trajectory.get("steps") or 0)
        outcome = TaskResult(category=task.category, task_id=task.task_id, score=score, scored=scored, steps=steps,
                             elapsed_s=timings["task_s"], error=error, invalid_replies=invalid,
                             screenshot_invalid=shot, action_kinds=kinds, artifacts=artifacts,
                             timed_out=timed_out, tokens=tokens)
        if record_dir is not None:
            written = write_task_record(record_dir, task_record(outcome, timings=timings))
            self.records_written += int(written)
            self.records_failed += int(not written)
        return outcome

    def evaluate(self, harness_path: str | Path, tasks: Sequence[TaskSpec], endpoint: DriverEndpoint, *,
                 record_dir: str | Path | None = None,
                 trajectory_root: str | Path | None = None) -> list[TaskResult]:
        """Every task of one candidate, each leaving its own record under ``record_dir``.

        With ``trajectory_root``, each task also leaves its prompts, screenshots
        and replies under ``<root>/<task directory>/trajectory``. Whether the
        split being scored may be exported at all, and whether any of it may be
        read by an Agent, is decided by the caller.
        """
        harness = _harness_prompt(Path(harness_path).resolve())
        root = Path(record_dir) if record_dir is not None else None
        trajectories = Path(trajectory_root) if trajectory_root is not None else None
        with self.loop(endpoint) as loop:
            return [self.run_task(
                loop, task, harness=harness, endpoint=endpoint,
                record_dir=None if root is None else root / task_record_dirname(task),
                trajectory_to=(None if trajectories is None
                               else trajectories / task_record_dirname(task) / "trajectory"))
                for task in tasks]


def aggregate_task_results(results: Sequence[TaskResult]) -> dict[str, float]:
    if not results:
        raise ValueError("OSWorld evaluation has no task results")
    total = len(results)
    return {
        "overall_score": sum(item.score for item in results) / total,
        "scored_task_rate": sum(item.scored for item in results) / total,
        "agent_error_rate": sum(item.error is not None for item in results) / total,
    }


__all__ = [
    "DriverEndpoint", "MAX_TASK_RECORD_ARTIFACTS", "MAX_TASK_RECORD_BYTES",
    "MAX_TRAJECTORY_BYTES", "MAX_TRAJECTORY_FILES", "ModelRequestFailure",
    "OsWorldProviderUnavailable", "OsWorldRunnerError", "OsWorldUnitRunner", "RunnerSettings",
    "TASK_PROFILE_SCHEMA", "TASK_RECORD_FILE", "TASK_RECORD_SCHEMA", "TARGET_RUNTIME", "TaskResult", "TaskSpec",
    "UPSTREAM_COMMIT", "UPSTREAM_REPOSITORY", "aggregate_task_results", "desktop_env_digest", "load_task_profile",
    "osworld_harness_manifest", "parse_loop_result", "parse_task", "task_input_manifest", "task_record",
    "task_record_dirname", "validate_osworld_harness", "write_task_record",
]
