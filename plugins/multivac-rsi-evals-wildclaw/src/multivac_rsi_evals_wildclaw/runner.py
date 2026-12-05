"""Host-owned native runner for the OpenClaw flavor of WildClawBench.

This deliberately does not invoke the upstream ``eval/run_batch.py``.  Its
runner injects a long-lived provider key into the task container and grades in
that same container.  RSI instead supplies a short-lived Host proxy key and
starts a fresh verifier container after the target container is frozen.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import tempfile
import time
import uuid
from typing import Iterable, Mapping, Sequence
from urllib.parse import urlsplit

from multivac_rsi.compute.containers import ContainerCommandError, redact as _redact
from multivac_rsi.deadline import ERROR as DEADLINE_ERROR
from multivac_rsi.deadline import TRUNCATED as DEADLINE_TRUNCATED
from multivac_rsi.deadline import deadline_verdict
from multivac_rsi.driver_file_bridge import TARGET_RELAY_SOURCE, relay_config


_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,127}\Z")
_TASK_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_PRIVATE_INPUTS = frozenset({"gt"})
_TRANSCRIPT_PATH = "/root/.openclaw/agents/main/sessions/chat.jsonl"
#: The OpenClaw session this runner drives per task.  Its gateway lines
#: carry this id; a subagent's lines carry that subagent's own session id.
_AGENT_SESSION_ID = "chat"
_WORKSPACE_PATH = "/tmp_workspace"
_APP_PATH = "/app"
_OPENCLAW_CONFIG_PATH = "/root/.openclaw/openclaw.json"
_TASK_ENV_PATH = "/tmp/.rsi_wildclaw_task_env"
_GATEWAY_LOG_PATH = "/tmp/.rsi_wildclaw_gateway.log"
_GRADER_TRANSCRIPT_PATH = "/tmp/.rsi_wildclaw_transcript.jsonl"
_GRADER_RUNNER_PATH = "/tmp/.rsi_wildclaw_grade_runner.py"
_GRADER_LOADER_PATH = "/tmp/_transcript_loader.py"
_DRIVER_BRIDGE_PATH = "/tmp/.rsi_wildclaw_driver_bridge"
_DRIVER_RELAY_CONFIG_PATH = "/tmp/.rsi_wildclaw_driver_relay.json"
_DRIVER_RELAY_LOG_PATH = "/tmp/.rsi_wildclaw_driver_relay.log"
_MAX_TREE_FILES = 65_536
#: A verifier's dependency install is the one command in a task that is both
#: idempotent (pip reinstalling what is already there is a no-op) and reliant
#: on the egress proxy, so it is the one worth retrying. Two of the six
#: unscored tasks of runs/v02cua-wildclaw-smoke-20261119a died here: one with
#: pip's own read timeout mid-download, one with the exec transport dropping
#: (exit 255) while pip was fetching 53.5 MB of wheels.
#: The warmup lines the checker's dependency install covers (and that the
#: lease-wall requirement counts attempts for).
PIP_WARMUP = re.compile(r"\s*(pip3?|python3? -m pip) install\b")
_ENV_ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*\Z", re.DOTALL)
_PYTHON_BIN = re.compile(r"python3?(?:\.\d+)?\Z")


def _split_and_or_semicolon(command: str) -> list[list[str]] | None:
    """Split a shell command on top-level ``&&`` and ``;`` into token lists."""
    lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
    lexer.whitespace_split = True
    segments: list[list[str]] = []
    current: list[str] = []
    try:
        for token in lexer:
            if token in ("&&", ";"):
                if not current:
                    return None
                segments.append(current)
                current = []
            elif token in ("&", "|", "||"):
                return None
            else:
                current.append(token)
    except ValueError:
        return None
    if current:
        segments.append(current)
    return segments or None


def _is_package_install_tokens(tokens: list[str]) -> bool:
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN.fullmatch(tokens[idx]):
        idx += 1
    if idx < len(tokens) and tokens[idx] == "sudo":
        idx += 1
    if idx >= len(tokens):
        return False
    cmd = tokens[idx].rsplit("/", 1)[-1]
    rest = tokens[idx + 1:]
    if cmd in ("pip", "pip3", "npm", "conda", "mamba"):
        return bool(rest) and rest[0] == "install"
    if cmd in ("apt", "apt-get"):
        return bool(rest) and rest[0] in ("update", "install")
    if cmd == "uv":
        return len(rest) >= 2 and rest[0] == "pip" and rest[1] == "install"
    if _PYTHON_BIN.fullmatch(cmd):
        return len(rest) >= 3 and rest[0] == "-m" and rest[1] == "pip" and rest[2] == "install"
    return False


def is_offline_package_install_warmup(command: str) -> bool:
    """Return True for foreground online package-installer warmup commands."""
    stripped = command.strip()
    if not stripped or stripped.endswith("&"):
        return False
    segments = _split_and_or_semicolon(stripped)
    if segments is None:
        return False
    saw_installer = False
    for tokens in segments:
        if _is_package_install_tokens(tokens):
            saw_installer = True
        elif tokens[0] == "cd" and len(tokens) <= 2:
            continue
        else:
            return False
    return saw_installer
GRADER_DEPS_ATTEMPTS = 3
GRADER_DEPS_BACKOFF_S = (5.0, 15.0)
#: pip output that will say the same thing on every attempt: the index has no
#: such version, or the requirements cannot be resolved at all. Retrying it
#: spends two backoffs (20 s per command) and reports the same failure later,
#: so it is reported at once. Anything else -- a reset connection, a 5xx from
#: the index, a DNS failure -- is what the retry is for.
_PIP_SETTLED = re.compile(
    r"No matching distribution found|Could not find a version that satisfies"
    r"|ResolutionImpossible|is not a valid editable requirement"
    r"|No such file or directory|Invalid requirement|double requirement given")
_CONTROLLED_ENV_NAMES = frozenset({"OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "JUDGE_MODEL"})



#: A container command failed before a task could be scored.  Containers are
#: nested containers on a ``container`` compute device, driven through the
#: gateway's ``compute.container.*`` capabilities
#: (:class:`multivac_rsi.compute.containers.LeaseContainers`); this runner never
#: shells out to a container CLI itself.
DockerCommandError = ContainerCommandError
#: Task network -> nested-container network.  ``open`` shares the unit's own
#: network, which works whether or not the unit's daemon has a bridge.
_CONTAINER_NETWORK = {"open": "host", "none": "none"}


@dataclass(frozen=True)
class ProxyEndpoint:
    """The short-lived, scoped model endpoint an evaluated container may use.

    ``api_key`` deliberately has no repr so routine Host logs cannot disclose
    it.  It is sent only over ``docker exec`` stdin, never in a Docker argv or
    evaluator receipt.
    """

    base_url: str
    api_key: str = field(repr=False)
    model: str
    scope_id: str = ""
    operation: str = "/chat/completions"
    transport: str = "tcp"
    bridge_root: str | None = field(default=None, repr=False)

    def __post_init__(self):
        parsed = urlsplit(self.base_url)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or any(char.isspace() for char in self.base_url)):
            raise ValueError("WildClaw proxy base_url must be an HTTP URL")
        if not self.api_key or "\x00" in self.api_key or "\n" in self.api_key or "\r" in self.api_key:
            raise ValueError("WildClaw proxy credential is invalid")
        if (not self.model or len(self.model) > 256 or any(char.isspace() or ord(char) < 32 for char in self.model)):
            raise ValueError("WildClaw proxy model id is invalid")
        if self.operation not in {"/chat/completions", "/responses", "/messages"}:
            raise ValueError("WildClaw proxy operation is invalid")
        if self.transport not in {"tcp", "shared_file"}:
            raise ValueError("WildClaw proxy transport is invalid")
        if self.transport == "shared_file":
            if (not isinstance(self.bridge_root, str) or not self.bridge_root.startswith("/")
                    or any(char in self.bridge_root for char in ("\r", "\n", "\x00"))):
                raise ValueError("WildClaw shared-file proxy needs an absolute bridge root")
        elif self.bridge_root is not None:
            raise ValueError("WildClaw TCP proxy must not carry a bridge root")


@dataclass(frozen=True)
class TaskSpec:
    id: str
    category: str
    path: Path
    #: Upstream task root.  Its ``gt/`` directory is Host-only verifier input.
    workspace_root: Path
    #: ``workspace_root/exec``: the exact tree mounted as ``/app`` and copied
    #: to ``/tmp_workspace`` for an OpenClaw task.
    workspace: Path
    prompt: str
    automated_checks: str
    skills: tuple[str, ...]
    env_names: tuple[str, ...]
    warmup: tuple[str, ...]
    timeout_seconds: int


@dataclass(frozen=True)
class RunnerSettings:
    image: str
    proxy_advertise_host: str
    cpu: float = 2.0
    mem_gb: int = 8
    pids_limit: int = 512
    gateway_port: int = 18789
    gateway_ready_s: float = 2.0
    task_timeout_s: int = 900
    # OpenClaw defaults each model response to 30 seconds. That is too short
    # for some otherwise healthy remote models, so make the bound explicit and
    # part of the evaluator protocol. The effective value is still bounded by
    # the selected task's overall deadline.
    model_timeout_s: int = 120
    # Written into the custom provider model entry and part of the frozen
    # evaluator protocol, so an inherited image catalog cannot decide it. The
    # default is deliberately small; upstream WildClawBench sets no cap, so a
    # profile that wants the model's own ceiling states it (the shipped ones
    # ask for 32768, which deepseek-v4.1-flash answers: 26406 completion
    # tokens in one reply, finishing on "stop" rather than "length").
    model_max_tokens: int = 8192
    #: Written into the custom OpenClaw model entry as ``input: ["text", "image"]``
    #: when the configured target driver accepts image inputs.
    model_image_input: bool = False
    grader_timeout_s: int = 180
    #: Bound on each foreground warmup command and on the verifier's grader
    #: dependency install. Upstream WildClawBench runs warmups with no bound;
    #: 300 s is this adapter's own default. Installs through a slow egress
    #: proxy can need more (pip install playwright: 53.5 MB at ~277 kB/s).
    warmup_timeout_s: int = 300
    driver_relay_port: int = 18790
    # The platform driver transport's ``delivery``: ``shared_file`` is for
    # containers that cannot route TCP to the Host. Its directory is the
    # container lease's own Host-shared mount, so it has no setting here.
    proxy_transport: str = "tcp"
    input_max_bytes: int = 8 << 30
    output_max_bytes: int = 256 << 20
    network: str = "open"
    verifier_network: str = "open"
    grade_on_agent_error: bool = False
    ambient_env_names: tuple[str, ...] = ()
    #: Outbound proxy for the target container (warmups, the evaluated agent's
    #: own web tools) and for the verifier's dependency install only. ``None``,
    #: the default, is no egress; see :mod:`multivac_rsi.compute.egress`.
    egress: object = None

    def __post_init__(self):
        from multivac_rsi.compute.egress import EgressProxy

        if not isinstance(self.egress, EgressProxy):
            object.__setattr__(self, "egress", EgressProxy.from_config(self.egress))
        if (isinstance(self.warmup_timeout_s, bool) or not isinstance(self.warmup_timeout_s, int)
                or self.warmup_timeout_s <= 0):
            raise ValueError("WildClaw warmup_timeout_s must be a positive integer")
        if self.network not in {"none", "open"} or self.verifier_network not in {"none", "open"}:
            raise ValueError("WildClaw runner network must be none or open")
        if self.proxy_transport not in {"tcp", "shared_file"}:
            raise ValueError("WildClaw runner proxy_transport must be tcp or shared_file")
        if (not isinstance(self.proxy_advertise_host, str) or not self.proxy_advertise_host
                or any(char in self.proxy_advertise_host for char in ("/", "\\", "\r", "\n", " ", "@", "?", "#"))):
            raise ValueError("WildClaw runner requires a safe proxy_advertise_host")
        for name, value in (("cpu", self.cpu), ("mem_gb", self.mem_gb), ("gateway_ready_s", self.gateway_ready_s)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError("WildClaw runner " + name + " must be positive")
        for name, value in (("pids_limit", self.pids_limit), ("gateway_port", self.gateway_port),
                            ("task_timeout_s", self.task_timeout_s), ("model_timeout_s", self.model_timeout_s),
                            ("model_max_tokens", self.model_max_tokens),
                            ("grader_timeout_s", self.grader_timeout_s), ("driver_relay_port", self.driver_relay_port),
                            ("input_max_bytes", self.input_max_bytes), ("output_max_bytes", self.output_max_bytes)):
            if type(value) is not int or value <= 0:
                raise ValueError("WildClaw runner " + name + " must be a positive integer")
        if self.gateway_port > 65535 or self.driver_relay_port > 65535:
            raise ValueError("WildClaw runner ports must be at most 65535")
        if type(self.model_image_input) is not bool:
            raise ValueError("WildClaw runner model_image_input must be boolean")
        if type(self.grade_on_agent_error) is not bool:
            raise ValueError("WildClaw runner grade_on_agent_error must be boolean")
        if (not isinstance(self.ambient_env_names, tuple)
                or any(not _ENV_NAME.fullmatch(name) for name in self.ambient_env_names)
                or len(set(self.ambient_env_names)) != len(self.ambient_env_names)):
            raise ValueError("WildClaw runner ambient_env_names must be distinct environment names")

    def protocol(self) -> dict[str, object]:
        """A credential-free description used in evaluator fingerprints."""
        return {
            "image": self.image,
            "proxy_advertise_host": self.proxy_advertise_host,
            "cpu": self.cpu,
            "mem_gb": self.mem_gb,
            "pids_limit": self.pids_limit,
            "gateway_port": self.gateway_port,
            "gateway_ready_s": self.gateway_ready_s,
            "task_timeout_s": self.task_timeout_s,
            "model_timeout_s": self.model_timeout_s,
            "model_max_tokens": self.model_max_tokens,
            **({"model_image_input": True} if self.model_image_input else {}),
            "grader_timeout_s": self.grader_timeout_s,
            "warmup_timeout_s": self.warmup_timeout_s,
            "driver_relay_port": self.driver_relay_port,
            "proxy_transport": self.proxy_transport,
            "input_max_bytes": self.input_max_bytes,
            "output_max_bytes": self.output_max_bytes,
            "network": self.network,
            "verifier_network": self.verifier_network,
            "grade_on_agent_error": self.grade_on_agent_error,
            "ambient_env_names": list(self.ambient_env_names),
            "egress": self.egress.protocol() if self.egress is not None else None,
        }


def _safe_relative(value: str, *, label: str) -> PurePosixPath:
    path = PurePosixPath(value.replace("\\", "/"))
    if not value or path.is_absolute() or ".." in path.parts or any(not part for part in path.parts):
        raise ValueError(label + " must be a relative path without parent segments")
    return path


def _strip_codeblock(raw: str) -> str:
    value = raw.strip()
    value = re.sub(r"^```[^\n]*\n?", "", value)
    return re.sub(r"\n?```$", "", value).strip()


def _sections(body: str) -> dict[str, str]:
    found: dict[str, str] = {}
    current: str | None = None
    lines: list[str] = []
    for line in body.splitlines():
        header = re.match(r"^##\s+(.+)$", line)
        if header:
            if current is not None:
                found[current] = "\n".join(lines).strip()
            current, lines = header.group(1), []
        else:
            lines.append(line)
    if current is not None:
        found[current] = "\n".join(lines).strip()
    return found


def _frontmatter_value(frontmatter: str, name: str) -> str | None:
    match = re.search(r"^" + re.escape(name) + r":\s*(.+?)\s*$", frontmatter, re.MULTILINE)
    return None if match is None else match.group(1).strip().strip(chr(34) + chr(39))


def parse_task(task_path: str | Path, *, source_root: str | Path) -> TaskSpec:
    """Read the small, stable subset of the upstream task markdown format."""
    source = Path(source_root).resolve()
    path = Path(task_path).resolve()
    if not path.is_relative_to(source / "tasks") or not path.is_file():
        raise ValueError("WildClaw task must be a task markdown file inside source/tasks")
    text = path.read_text(encoding="utf-8")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)\Z", text, re.DOTALL)
    if match is None:
        raise ValueError("WildClaw task has no YAML frontmatter: " + str(path))
    frontmatter, body = match.groups()
    sections = _sections(body)
    task_id = _frontmatter_value(frontmatter, "id") or path.stem
    if not _TASK_COMPONENT.fullmatch(task_id):
        raise ValueError("WildClaw task id is unsafe: " + task_id)
    try:
        timeout = int(_frontmatter_value(frontmatter, "timeout_seconds") or "120")
    except ValueError as error:
        raise ValueError("WildClaw task timeout_seconds must be an integer") from error
    if timeout <= 0:
        raise ValueError("WildClaw task timeout_seconds must be positive")
    prompt = sections.get("Prompt", "").strip()
    checks = _strip_codeblock(sections.get("Automated Checks", ""))
    workspace_ref = _strip_codeblock(sections.get("Workspace Path", ""))
    if not prompt or not checks or not workspace_ref:
        raise ValueError("WildClaw task needs Prompt, Workspace Path, and Automated Checks")
    workspace_root = (source / _safe_relative(workspace_ref, label="WildClaw Workspace Path")).resolve()
    if not workspace_root.is_relative_to(source):
        raise ValueError("WildClaw Workspace Path escapes its source")
    # Every upstream runner mounts only this subdirectory.  The sibling gt/
    # directory is deliberately withheld until the fresh verifier phase.
    workspace = workspace_root / "exec"
    skills: list[str] = []
    for entry in _strip_codeblock(sections.get("Skills", "")).splitlines():
        entry = entry.strip()
        if entry:
            _safe_relative(entry, label="WildClaw skill path")
            skills.append(entry)
    env_names: list[str] = []
    for name in _strip_codeblock(sections.get("Env", "")).splitlines():
        name = name.strip()
        if name:
            if not _ENV_NAME.fullmatch(name):
                raise ValueError("WildClaw task environment name is unsafe: " + name)
            env_names.append(name)
    warmup = tuple(line.strip() for line in _strip_codeblock(sections.get("Warmup", "")).splitlines()
                   if line.strip() and not line.lstrip().startswith("#"))
    return TaskSpec(id=task_id, category=path.parent.name, path=path, workspace_root=workspace_root,
                    workspace=workspace, prompt=prompt,
                    automated_checks=checks, skills=tuple(skills), env_names=tuple(env_names), warmup=warmup,
                    timeout_seconds=timeout)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: str | Path) -> str:
    """Stable tree identity that refuses links and special files."""
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("WildClaw source tree must be a directory without links")
    digest = hashlib.sha256()
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError("WildClaw source tree contains a link or special file: " + relative)
        if stat.S_ISREG(mode):
            digest.update(relative.encode("utf-8") + b"\0")
            digest.update(file_sha256(item).encode("ascii") + b"\n")
    return digest.hexdigest()


def held_out_fingerprints(tasks: Iterable[TaskSpec], *, split: str) -> list[dict]:
    """Every task of the split a run is measured on, as the training guard records it.

    ``multivac_rsi.heldout_guard`` compares every training snapshot a run
    submits against this record, and a run for which no evaluation wrote one
    reports "held-out check not performed" -- which is not "clean".

    This package declares one split and scores both its gate and its final
    measurement on it, so the split a run is measured on is the only split
    there is, and every task of it is held out: none is published to the
    improvement side.

    Registered per task: its id, its prompt, its automated checks, the task
    file itself, and every file of the withheld ``gt/`` tree beside its
    workspace (the verifier input the upstream runner keeps back). A copied
    prompt, a copied check, a copied task file or a copied verifier input is
    caught. A task reworded, or a check rewritten to the same effect, is not:
    the comparison is byte-exact. The task's ``exec`` workspace is *not*
    registered -- it is mounted into the task's own container as the work to be
    done, so it is not held-out content.
    """
    from multivac_rsi.heldout_guard import file_fingerprint

    instances = []
    for task in tasks:
        documents = [task.path] if task.path.is_file() and not task.path.is_symlink() else []
        documents += [item for item in sorted((task.workspace_root / "gt").rglob("*"))
                      if item.is_file() and not item.is_symlink()]
        instances.append({
            "id": task.id, "split": str(split),
            "strings": [value for value in (task.id, task.prompt, task.automated_checks)
                        if isinstance(value, str) and len(value) >= 4],
            "files": [file_fingerprint(item) for item in documents],
        })
    return instances


def task_input_manifest(tasks: Iterable[TaskSpec], *, source_root: str | Path) -> dict[str, object]:
    """Everything that can affect a selected task, before a candidate starts."""
    source = Path(source_root)
    entries = []
    for task in tasks:
        if not task.workspace_root.is_dir():
            raise ValueError("WildClaw task root is missing: " + str(task.workspace_root))
        if not task.workspace.is_dir():
            raise ValueError("WildClaw task exec workspace is missing: " + str(task.workspace))
        if task.workspace != task.workspace_root / "exec":
            raise ValueError("WildClaw task execution workspace must be workspace_root/exec")
        skills = {}
        for relative in task.skills:
            skill = (source / "skills" / _safe_relative(relative, label="WildClaw skill path")).resolve()
            if not skill.is_relative_to(source / "skills") or not skill.is_dir():
                raise ValueError("WildClaw task names a missing skill: " + relative)
            skills[relative] = tree_sha256(skill)
        entries.append({"id": task.id, "task_sha256": file_sha256(task.path),
                        # Hash the full task root, including private gt/, so
                        # either public input or verifier truth cannot drift
                        # after prepare().  Record the mounted exec tree too
                        # for diagnostics without exposing its contents.
                        "workspace_sha256": tree_sha256(task.workspace_root),
                        "exec_workspace_sha256": tree_sha256(task.workspace), "skills": skills})
    loader = source / "src/utils/transcript_loader.py"
    if not loader.is_file():
        raise ValueError("WildClaw source lacks src/utils/transcript_loader.py")
    return {"tasks": entries, "transcript_loader_sha256": file_sha256(loader)}


def _copy_public_file(source: Path, destination: Path) -> None:
    """Copy a source file before changing modes; never mutate its inode."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def stage_public_workspace(source: str | Path, destination: str | Path) -> Path:
    """Make a target input tree without private ``gt`` material."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("WildClaw public workspace destination already exists")
    if source.is_symlink() or not source.is_dir():
        raise ValueError("WildClaw workspace source must be a real directory")
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        if relative.parts and relative.parts[0] in _PRIVATE_INPUTS:
            continue
        output = destination / relative
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError("WildClaw workspace contains a link or special file: " + relative.as_posix())
        if stat.S_ISDIR(mode):
            output.mkdir(parents=True, exist_ok=True)
        else:
            _copy_public_file(item, output)
            output.chmod(stat.S_IMODE(mode) & 0o555)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def install_private_gt(workspace_root: str | Path, destination: str | Path, *, max_bytes: int) -> Path | None:
    """Copy the upstream task's private ``gt/`` into a fresh verifier only.

    Target containers receive only ``workspace_root/exec``.  This function is
    called after the output delta has been checked and applied to a new
    verifier workspace, so neither the agent nor its mutable container can
    observe or manufacture the grading truth.
    """
    source = Path(workspace_root) / "gt"
    if not source.exists():
        return None
    if source.is_symlink() or not source.is_dir():
        raise ValueError("WildClaw private gt must be a real directory")
    target = Path(destination) / "gt"
    if target.exists():
        raise ValueError("WildClaw verifier workspace already contains gt")
    return _copy_safe_tree(source, target, max_bytes=max_bytes, label="WildClaw verifier private gt")


# Container runner ---------------------------------------------------------


@dataclass(frozen=True)
class CommandResult:
    """The small, secret-free subset of one container command result."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


@dataclass(frozen=True)
class TaskResult:
    """One immutable task outcome, safe to summarize in a receipt."""

    task_id: str
    overall_score: float
    scored: bool
    agent_exit_code: int | None
    agent_timed_out: bool
    error: str | None
    elapsed_s: float
    score: Mapping[str, object] = field(default_factory=dict, repr=False)
    delta: Mapping[str, object] = field(default_factory=dict, repr=False)
    transcript_sha256: str | None = None
    skipped_warmup: tuple[str, ...] = field(default=(), repr=False)

    def summary(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "task_id": self.task_id,
            "overall_score": self.overall_score,
            "scored": self.scored,
            "agent_exit_code": self.agent_exit_code,
            "agent_timed_out": self.agent_timed_out,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 3),
            "transcript_sha256": self.transcript_sha256,
        }
        if self.skipped_warmup:
            payload["skipped_warmup"] = list(self.skipped_warmup)
        return payload


def aggregate_task_results(results: Sequence[TaskResult]) -> dict[str, float]:
    """Aggregate the only public metrics the OpenClaw adapter exposes."""
    if not results:
        raise ValueError("WildClaw evaluation needs at least one task result")
    count = len(results)
    return {
        "overall_score": sum(result.overall_score for result in results) / count,
        "scored_task_rate": sum(result.scored for result in results) / count,
        "agent_error_rate": sum(result.error is not None for result in results) / count,
    }


#: Directories of a task tree that are Host-only verifier input: the private
#: ground truth a checker reads. A message about a limit says where in the
#: tree it was tripped, and under these it says only that.
_PRIVATE_TREE_PARTS = frozenset({"gt"})


def _tree_place(relative: str) -> str:
    """Where in the tree, without naming a private verifier file."""
    parts = PurePosixPath(relative).parts
    if parts and parts[0] in _PRIVATE_TREE_PARTS:
        return parts[0] + "/ (private verifier input)"
    return relative


def _tree_size(directory: Path) -> tuple[int, int]:
    """The whole tree's real size and file count, for a message about a limit it did not fit.

    The running total at the file that tripped the limit says nothing about how
    far over the tree is: a 9 GiB workspace and a 9 TiB one both report the
    limit plus one file. Whoever reads the refusal has to decide between
    raising the bound and fixing the task, and that needs the real number.
    """
    total = count = 0
    for item in directory.rglob("*"):
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
            count += 1
    return total, count


def _safe_tree_manifest(root: str | Path, *, max_bytes: int, label: str) -> dict[str, object]:
    """Describe a task tree without following links or retaining its contents."""
    directory = Path(root)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(label + " must be a real directory")
    files: dict[str, dict[str, object]] = {}
    directories: list[str] = []
    total = 0
    for item in sorted(directory.rglob("*")):
        relative = item.relative_to(directory).as_posix()
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError(label + " contains a link or special file: " + _tree_place(relative))
        if stat.S_ISDIR(mode):
            directories.append(relative)
            continue
        if len(files) >= _MAX_TREE_FILES:
            total_bytes, total_files = _tree_size(directory)
            raise ValueError(label + " exceeds its file-count limit of " + str(_MAX_TREE_FILES)
                             + ": the tree holds " + str(total_files) + " files in "
                             + str(total_bytes) + " bytes, over the limit at " + _tree_place(relative))
        size = item.stat().st_size
        total += size
        if total > max_bytes:
            # Name the tree's real size and where the limit was tripped: a bare
            # "exceeds its byte limit" leaves no way to tell an oversized
            # workspace from a limit set too low, and the running total says
            # only "the limit plus one file". The manifest is not written on
            # this path, so nothing else records the size either.
            total_bytes, total_files = _tree_size(directory)
            raise ValueError(label + " exceeds its byte limit of " + str(max_bytes) + " bytes: the tree holds "
                             + str(total_bytes) + " bytes in " + str(total_files) + " files, over the limit at "
                             + _tree_place(relative) + " (" + str(size) + " bytes)")
        files[relative] = {
            "sha256": file_sha256(item),
            "size": size,
            "mode": stat.S_IMODE(mode) & 0o777,
        }
    return {"files": files, "directories": directories, "size_bytes": total}


def _copy_safe_tree(source: str | Path, destination: str | Path, *, max_bytes: int, label: str) -> Path:
    """Copy a checked tree without preserving links or privileged modes."""
    source, destination = Path(source), Path(destination)
    manifest = _safe_tree_manifest(source, max_bytes=max_bytes, label=label)
    if destination.exists():
        raise ValueError(label + " destination already exists")
    destination.mkdir(parents=True)
    for relative in manifest["directories"]:
        (destination / str(relative)).mkdir(exist_ok=True)
    for relative, metadata in dict(manifest["files"]).items():
        target = destination / str(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / str(relative), target)
        # The Host applies a delta next.  Preserve executable bits while
        # ensuring its own reconstructed verifier tree remains writable.
        target.chmod((int(metadata["mode"]) & 0o777) | 0o600)
    return destination


def _same_content(before_meta: Mapping[str, object] | None, after_meta: Mapping[str, object]) -> bool:
    if before_meta is None:
        return False
    return (
        before_meta.get("sha256") == after_meta.get("sha256")
        and before_meta.get("size") == after_meta.get("size")
    )


def _file_unchanged(before_meta: Mapping[str, object] | None, after_meta: Mapping[str, object]) -> bool:
    """Treat Host-staged read-only inputs made owner-writable by _prepare_workspace as unchanged."""
    if not _same_content(before_meta, after_meta):
        return False
    assert before_meta is not None
    return (int(before_meta["mode"]) | 0o600) == (int(after_meta["mode"]) | 0o600)


def workspace_delta(public_input: str | Path, target_output: str | Path, *, input_max_bytes: int,
                    output_max_bytes: int) -> dict[str, object]:
    """Describe target changes without allowing it to manufacture private ``gt``.

    The target sees a public input workspace.  A verifier later starts from a
    fresh complete workspace and applies this delta, so the grader never runs
    in the target's mutable container.

    ``output_max_bytes`` bounds bytes written or modified by the target rather
    than unchanged large input assets (already bounded by ``input_max_bytes``).
    """
    before = _safe_tree_manifest(public_input, max_bytes=input_max_bytes, label="WildClaw public workspace")
    before_size = int(before["size_bytes"])
    after = _safe_tree_manifest(
        target_output,
        max_bytes=before_size + output_max_bytes,
        label="WildClaw target output",
    )
    after_files = dict(after["files"])
    after_dirs = [str(value) for value in after["directories"]]
    if any(PurePosixPath(path).parts[:1] == ("gt",) for path in [*after_files, *after_dirs]):
        raise ValueError("WildClaw target output attempted to create private gt material")
    before_files = dict(before["files"])
    changed = {
        name: metadata for name, metadata in after_files.items()
        if not _file_unchanged(before_files.get(name), metadata)
    }
    written_bytes = sum(
        int(metadata["size"])
        for name, metadata in changed.items()
        if not _same_content(before_files.get(name), metadata)
    )
    if written_bytes > output_max_bytes:
        raise ValueError(
            "WildClaw target output exceeds its byte limit of " + str(output_max_bytes)
            + " bytes: changed files hold " + str(written_bytes) + " bytes in " + str(len(changed)) + " files"
        )
    return {
        "deleted": sorted(set(before_files) - set(after_files)),
        "changed": changed,
        "directories": after_dirs,
        "output_size_bytes": after["size_bytes"],
    }


def apply_workspace_delta(complete_input: str | Path, target_output: str | Path, delta: Mapping[str, object],
                          destination: str | Path, *, input_max_bytes: int, output_max_bytes: int) -> Path:
    """Reconstruct the candidate's task workspace over a clean verifier input."""
    complete_input, target_output, destination = Path(complete_input), Path(target_output), Path(destination)
    _copy_safe_tree(complete_input, destination, max_bytes=input_max_bytes, label="WildClaw verifier input")
    changed = delta.get("changed", {})
    deleted = delta.get("deleted", ())
    directories = delta.get("directories", ())
    if not isinstance(changed, Mapping) or not isinstance(deleted, list) or not isinstance(directories, list):
        raise ValueError("WildClaw workspace delta is malformed")

    def target_path(relative: object) -> Path:
        if not isinstance(relative, str):
            raise ValueError("WildClaw workspace delta has a non-string path")
        safe = _safe_relative(relative, label="WildClaw workspace delta path")
        if safe.parts[:1] == ("gt",):
            raise ValueError("WildClaw workspace delta touches private gt")
        output = (destination / safe.as_posix()).resolve()
        if not output.is_relative_to(destination.resolve()):
            raise ValueError("WildClaw workspace delta escapes verifier input")
        return output

    for relative in sorted(deleted, key=lambda value: len(str(value).split("/")), reverse=True):
        path = target_path(relative)
        if path.is_symlink():
            raise ValueError("WildClaw verifier input acquired a link")
        if path.is_file():
            path.unlink()
        elif path.exists() and not path.is_dir():
            raise ValueError("WildClaw verifier input contains a special file")
    for relative in sorted(directories, key=lambda value: len(str(value).split("/"))):
        path = target_path(relative)
        if path.is_file():
            path.unlink()
        path.mkdir(parents=True, exist_ok=True)
    for relative, metadata in sorted(changed.items()):
        source = (target_output / _safe_relative(str(relative), label="WildClaw changed output").as_posix()).resolve()
        if not source.is_relative_to(target_output.resolve()) or source.is_symlink() or not source.is_file():
            raise ValueError("WildClaw changed output is not a regular file: " + str(relative))
        if not isinstance(metadata, Mapping) or metadata.get("sha256") != file_sha256(source):
            raise ValueError("WildClaw changed output differs from its checked delta: " + str(relative))
        target = target_path(relative)
        if target.is_dir():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(int(metadata.get("mode", 0o644)) & 0o777)
    _safe_tree_manifest(destination, max_bytes=input_max_bytes + output_max_bytes,
                        label="WildClaw reconstructed verifier workspace")
    return destination


def _tail(value: str, *, limit: int = 8_000) -> str:
    return value[-limit:] if len(value) > limit else value


def _score_from_stdout(value: str) -> dict[str, object]:
    """Accept the last JSON object, as upstream graders may log before it."""
    for line in reversed(value.splitlines()):
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict):
            return decoded
    raise ValueError("WildClaw grader emitted no JSON object")


#: The gateway line OpenClaw writes when its embedded agent run hits the
#: ``openclaw agent --timeout`` deadline, verbatim from an evaluated
#: container (run ``v02cua-wildclaw-smoke-20261117a``)::
#:
#:   2026-11-16T21:27:30.921+00:00 [agent/embedded] embedded run timeout: \
#:     runId=81eafb71-a455-4662-b322-0b5d109de0a6 sessionId=chat timeoutMs=600000
#:
#: ``openclaw agent`` still exits 0 after it, so this is the only faithful
#: record that the task run was cut off instead of finishing.
_EMBEDDED_RUN_TIMEOUT = re.compile(
    r"\[agent/embedded\] embedded run timeout: runId=(?P<run>\S+) "
    r"sessionId=(?P<session>\S+) timeoutMs=(?P<ms>[0-9]+)")


def embedded_run_timeout_ms(gateway_output: str | None, *, session_id: str = _AGENT_SESSION_ID) -> int | None:
    """The deadline, in milliseconds, the evaluated session was cut off at.

    ``None`` when this task's own OpenClaw run did not time out.  The image
    logs the same line for a subagent run under that subagent's session id;
    only the session this runner drives ends the task, so match on it and
    ignore the rest.  The gateway tail is bounded, so this is evidence of a
    timeout, never evidence of its absence.
    """
    if not gateway_output:
        return None
    deadline = None
    for match in _EMBEDDED_RUN_TIMEOUT.finditer(gateway_output):
        if match.group("session") == session_id:
            deadline = int(match.group("ms"))
    return deadline


#: The ``error`` a task ends with when the evaluated model answered none of
#: its requests (``model_request_record``): the evaluation was not
#: established, so the task is an ``error`` unit, never a graded zero.
NO_MODEL_ANSWER = "no_model_answer"


def model_request_record(transcript_text: str | None) -> tuple[int, int, str | None]:
    """How many of the session's model requests were answered, how many failed, and the first failure.

    OpenClaw writes one ``assistant`` entry per model request into the session
    transcript, and writes a request that got no answer too: ``stopReason:
    "error"``, no content, no output tokens, the failure in ``errorMessage``.
    Verbatim from run wcw15smk-20261123h, where the evaluated model refused
    every request (HTTP 400) and its proxy answered ``502``::

      {"type": "message", ..., "message": {"role": "assistant", "content": [],
       ..., "usage": {"input": 0, "output": 0, ...}, "stopReason": "error",
       "errorMessage": "502 driver_upstream_failed scope=..."}}

    Any other stop reason (``toolUse``, ``stop``, ``aborted`` in the earlier
    runs' 194 answered units) is an answer. Unreadable lines are skipped. The
    transcript, not the gateway log, because the gateway log is a bounded tail.
    """
    answered = failed = 0
    first = None
    for line in (transcript_text or "").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        message = entry.get("message") if isinstance(entry, dict) and entry.get("type") == "message" else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if message.get("stopReason") == "error":
            failed += 1
            if first is None and isinstance(message.get("errorMessage"), str):
                first = message["errorMessage"]
        else:
            answered += 1
    return answered, failed, first


class WildClawOpenClawRunner:
    """Run one candidate workspace through fresh target and verifier containers.

    This is deliberately Host-owned glue instead of a shell wrapper around the
    upstream batch runner.  In particular, every target container gets only a
    proxy credential that expires with this method, and grading occurs in a
    second container reconstructed from the untouched task input plus a safe
    workspace delta.
    """

    _SYSTEM_PROMPT = (
        "You are an expert in a restricted, non-interactive environment. Solve the task efficiently "
        "before the timeout. Run all processes in the foreground without user input or background services. "
        "Provide a complete, functional solution with no placeholders.\n\n"
    )
    _ENV_EXEC = 'set -a; . "$1"; set +a; shift; exec "$@"'

    def __init__(self, settings: RunnerSettings, *, source_root: str | Path,
                 transcript_loader: str | Path | None = None, containers=None,
                 staging_dir: str | Path | None = None):
        self.settings = settings
        self.source_root = Path(source_root).resolve()
        self.transcript_loader = (Path(transcript_loader).resolve() if transcript_loader is not None
                                  else self.source_root / "src/utils/transcript_loader.py")
        if not self.transcript_loader.is_file():
            raise ValueError("WildClaw transcript loader is missing")
        # The device, its daemon, output redaction and container cleanup are
        # the platform's; this runner only says which image, files and
        # commands one WildClaw task needs.
        self.containers = containers
        self.staging_dir: Path | None = None
        if staging_dir is not None:
            if isinstance(staging_dir, str) and not staging_dir.strip():
                raise ValueError("WildClaw staging_dir must not be empty")
            candidate_dir = Path(staging_dir)
            if candidate_dir.is_symlink():
                raise ValueError("WildClaw staging_dir must not be a symlink")
            resolved = candidate_dir.resolve()
            if resolved.exists() and not resolved.is_dir():
                raise ValueError("WildClaw staging_dir must be a directory")
            self.staging_dir = resolved

    def _temp_directory(self, prefix: str) -> tempfile.TemporaryDirectory[str]:
        parent = getattr(self, "staging_dir", None)
        if parent is not None:
            if parent.is_symlink():
                raise ValueError("WildClaw staging_dir must not be a symlink")
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
        return tempfile.TemporaryDirectory(prefix=prefix)

    def _container_name(self, purpose: str, task: TaskSpec) -> str:
        return "rsi-wildclaw-" + purpose + "-" + task.id.lower()[:40] + "-" + uuid.uuid4().hex[:12]

    def _container(self, name: str, *, network: str, secrets: Iterable[str], bridge_root: str | None = None,
                   egress_proxy: ProxyEndpoint | None = None):
        """A platform container lease: started now, removed on every exit.

        ``egress_proxy`` (the model endpoint, kept direct) gives the container
        the declared egress, when the run declares one; only the target gets it.
        """
        options = {}
        if egress_proxy is not None and self.settings.egress is not None:
            options = {"egress": self.settings.egress,
                       "egress_bypass": (egress_proxy.base_url, self.settings.proxy_advertise_host)}
        return self.containers.lease(
            name, self.settings.image, cpus=self.settings.cpu, mem_gb=self.settings.mem_gb,
            pids_limit=self.settings.pids_limit, network=_CONTAINER_NETWORK[network], secrets=secrets,
            mounts=((bridge_root, _DRIVER_BRIDGE_PATH),) if bridge_root is not None else (), **options)

    def _stop(self, name: str, *, secrets: Iterable[str]) -> None:
        self.containers.stop(name, secrets=secrets)

    def _exec(self, name: str, argv: Sequence[str], *, cwd: str | None = None, detach: bool = False,
              timeout_s: float | None = None, input_text: str | None = None,
              secrets: Iterable[str] = (), check: bool = True) -> CommandResult:
        result = self.containers.exec(name, argv, cwd=cwd, detach=detach, timeout_s=timeout_s,
                                      input_text=input_text, secrets=secrets, check=check)
        return CommandResult(result.returncode, result.stdout, result.stderr, result.timed_out)

    def _copy_to(self, name: str, source: Path, destination: str, *, secrets: Iterable[str]) -> None:
        self.containers.copy_in(name, source, destination, contents=True, secrets=secrets)

    def _copy_from(self, name: str, source: str, destination: Path, *, secrets: Iterable[str]) -> None:
        self.containers.copy_out(name, source, destination, contents=True, secrets=secrets)

    def _copy_file_to(self, name: str, source: Path, destination: str, *, secrets: Iterable[str]) -> None:
        self.containers.copy_in(name, source, destination, secrets=secrets)

    def _put_text(self, name: str, destination: str, value: str, *, secrets: Iterable[str]) -> None:
        self._exec(name, ["/bin/bash", "-lc", 'umask 077; cat > "$1"; chmod 600 "$1"',
                          "rsi-wildclaw-put", destination], input_text=value, timeout_s=30,
                   secrets=secrets)

    def _task_environment(self, task: TaskSpec, proxy: ProxyEndpoint, *, loopback_proxy: bool = False,
                          egress: bool = False) -> tuple[str, tuple[str, ...]]:
        values: dict[str, str] = {}
        for name in (*self.settings.ambient_env_names, *task.env_names):
            if name not in _CONTROLLED_ENV_NAMES and name in os.environ:
                value = os.environ[name]
                if "\x00" in value:
                    raise ValueError("WildClaw task environment value contains NUL: " + name)
                values[name] = value
        # The benchmark's OpenRouter variables point at the Host-owned proxy,
        # never at a provider credential inherited from the controller.
        values.update({"OPENROUTER_API_KEY": proxy.api_key, "OPENROUTER_BASE_URL": proxy.base_url,
                       "JUDGE_MODEL": proxy.model})
        if loopback_proxy:
            # The upstream image may inherit a corporate HTTP proxy. Its proxy
            # settings must not capture the target-local bridge relay. The
            # benchmark task itself uses direct container egress, not a Host
            # localhost proxy, so clear every inherited proxy variable too.
            values.update({"NO_PROXY": "*", "no_proxy": "*", "http_proxy": "", "https_proxy": "",
                           "HTTP_PROXY": "", "HTTPS_PROXY": "", "all_proxy": "", "ALL_PROXY": ""})
        if egress and self.settings.egress is not None:
            # The declared egress proxy replaces whatever the image inherited;
            # the model endpoint (loopback relay or the Host's proxy) stays direct.
            values.update(self._egress_environment(proxy))
        text = "".join(name + "=" + shlex.quote(value) + "\n" for name, value in sorted(values.items()))
        return text, tuple(values.values())

    def _egress_environment(self, proxy: ProxyEndpoint) -> dict[str, str]:
        if self.settings.egress is None:
            return {}
        return self.settings.egress.environment(bypass=(proxy.base_url, self.settings.proxy_advertise_host))

    #: A warmup line that installs Python packages. Upstream grades in the
    #: container the agent ran in; this evaluator grades in a fresh verifier,
    #: so the packages a task's checker imports are installed there too.
    #: The warmup lines this retry covers: the checker's own dependency
    #: installs, which are idempotent and network-bound. Every other warmup
    #: line runs once, in ``_run_warmup``, because nothing here knows whether
    #: running it twice is safe. ``PIP_WARMUP`` is the module-level name, so
    #: the lease-wall requirement can count the same lines this retries.
    _PIP_WARMUP = PIP_WARMUP

    def _install_grader_dependencies(self, name: str, task: TaskSpec, proxy: ProxyEndpoint, *,
                                     secrets: Iterable[str]) -> None:
        commands = [line for line in task.warmup if self._PIP_WARMUP.match(line) and not line.rstrip().endswith("&")]
        if not commands:
            return
        environment = self._egress_environment(proxy)
        exports = "".join("export " + key + "=" + shlex.quote(value) + "; " for key, value in sorted(environment.items()))
        for command in commands:
            # The proxy is in this command's environment only, never in the
            # task environment file the checker itself runs with.
            argv = ["/bin/bash", "-lc", exports + 'export PATH="$HOME/.local/bin:$PATH"; eval "$1"',
                    "rsi-wildclaw-grader-deps", command]
            for attempt in range(GRADER_DEPS_ATTEMPTS):
                result = self._exec(name, argv, timeout_s=self.settings.warmup_timeout_s, secrets=secrets,
                                    check=False)
                if result.returncode == 0:
                    break
                output = (result.stderr or "") + "\n" + (result.stdout or "")
                # Only a transient failure is worth another attempt. A settled
                # pip answer says the same thing every time, and a command
                # that ran out of ``warmup_timeout_s`` would cost that bound
                # again -- three attempts and two backoffs is 3 x 300 s + 20 s
                # of a round's wall for one task's dependencies.
                settled = bool(_PIP_SETTLED.search(output)) or result.timed_out
                if settled or attempt + 1 >= GRADER_DEPS_ATTEMPTS:
                    detail = (result.stderr or result.stdout)[-800:]
                    raise DockerCommandError(
                        "WildClaw grader dependency install failed after " + str(attempt + 1)
                        + (" attempt; its answer will not change on another" if settled
                           else " attempts") + " (exit "
                        + str(result.returncode) + ("; timed out" if result.timed_out else "") + "): " + detail)
                time.sleep(GRADER_DEPS_BACKOFF_S[min(attempt, len(GRADER_DEPS_BACKOFF_S) - 1)])

    @staticmethod
    def _provider_model(proxy: ProxyEndpoint) -> str:
        return "rsi-proxy/" + proxy.model

    def _target_proxy(self, proxy: ProxyEndpoint) -> ProxyEndpoint:
        if proxy.transport == "tcp":
            return proxy
        return ProxyEndpoint("http://127.0.0.1:" + str(self.settings.driver_relay_port) + "/v1", proxy.api_key,
                             proxy.model, proxy.scope_id, operation=proxy.operation)

    def _start_file_relay(self, name: str, proxy: ProxyEndpoint, task: TaskSpec, *, secrets: Iterable[str]) -> None:
        if proxy.transport != "shared_file":
            return
        config = relay_config(root=_DRIVER_BRIDGE_PATH, api_key=proxy.api_key, operation=proxy.operation,
                              scope_id=proxy.scope_id,
                              timeout_s=min(task.timeout_seconds, self.settings.task_timeout_s))
        self._put_text(name, _DRIVER_RELAY_CONFIG_PATH,
                       json.dumps(config, ensure_ascii=False, separators=(",", ":")), secrets=secrets)
        command = 'exec python3 -I -c "$1" "$2" "$3" >"$4" 2>&1'
        self._exec(name, ["/bin/bash", "-lc", command, "rsi-wildclaw-relay", TARGET_RELAY_SOURCE,
                          _DRIVER_RELAY_CONFIG_PATH, str(self.settings.driver_relay_port), _DRIVER_RELAY_LOG_PATH],
                   detach=True, timeout_s=30, secrets=secrets)
        probe = ('exec env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY '
                 'python3 -c \'import sys, urllib.request; url="http://127.0.0.1:" + sys.argv[1] + "/health"; '
                 'sys.exit(0 if urllib.request.urlopen(url, timeout=1).status == 200 else 1)\' "$1"')
        for _ in range(30):
            ready = self._exec(name, ["/bin/bash", "-lc", probe, "rsi-wildclaw-relay",
                                      str(self.settings.driver_relay_port)], timeout_s=5, secrets=secrets, check=False)
            if ready.returncode == 0:
                return
            time.sleep(0.1)
        output = self._exec(name, ["/bin/bash", "-lc", 'test -f "$1" && tail -c 4000 "$1" || true',
                                   "rsi-wildclaw-relay-log", _DRIVER_RELAY_LOG_PATH],
                            timeout_s=30, secrets=secrets, check=False)
        detail = _tail(output.stdout + "\n" + output.stderr).strip()
        raise DockerCommandError("WildClaw shared driver relay did not become ready"
                                 + (": " + detail if detail else ""))

    def _inject_models(self, name: str, proxy: ProxyEndpoint, *, secrets: Iterable[str]) -> None:
        model_entry: dict[str, object] = {
            "id": proxy.model,
            "name": proxy.model,
            "maxTokens": self.settings.model_max_tokens,
        }
        if self.settings.model_image_input:
            model_entry["input"] = ["text", "image"]
        models = {
            # OpenClaw otherwise merges this entry with the image's implicit
            # catalog and deliberately keeps the larger maxTokens value. That
            # can silently restore the image's 32K allowance. This evaluator
            # supplies the entire provider surface, so make it authoritative.
            "mode": "replace",
            "providers": {
                "rsi-proxy": {
                    "baseUrl": proxy.base_url,
                    "apiKey": proxy.api_key,
                    "api": "openai-completions",
                    "models": [model_entry],
                }
            }
        }
        script = (
            "import json, pathlib, sys\n"
            "path = pathlib.Path(" + repr(_OPENCLAW_CONFIG_PATH) + ")\n"
            "path.parent.mkdir(parents=True, exist_ok=True)\n"
            "try:\n"
            "    config = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}\n"
            "except Exception:\n"
            "    config = {}\n"
            "config['models'] = json.load(sys.stdin)\n"
            "path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')\n"
        )
        self._exec(name, ["python3", "-c", script], input_text=json.dumps(models), timeout_s=30, secrets=secrets)
        selected = self._provider_model(proxy)
        self._exec(name, ["openclaw", "models", "set", selected], timeout_s=30, secrets=secrets)
        self._exec(name, ["openclaw", "config", "set", "agents.defaults.imageModel.primary", selected],
                   timeout_s=30, secrets=secrets)

    def _configure_optional_web_search(self, name: str, *, secrets: Iterable[str]) -> None:
        """Disable the image's unresolved optional Brave secret when absent.

        The official image enables Brave search with ``${BRAVE_API_KEY}`` by
        default.  Newer OpenClaw releases refuse to start a gateway when that
        optional secret is unset, even though task agents can still use their
        browser or direct network tools.  An operator may supply
        ``BRAVE_API_KEY`` through ``ambient_env_names``; otherwise the Host
        disables just this optional tool before anything loads the config --
        including ``openclaw models set``, which is why this runs before
        :meth:`_inject_models`.

        Any unresolvable ``apiKey`` counts, not only the literal
        ``${BRAVE_API_KEY}``: an absent or differently written placeholder
        refuses the same way. A literal key baked into the image is left as
        it is, and a config with nothing to disable is not rewritten.
        """
        if os.environ.get("BRAVE_API_KEY"):
            return
        script = (
            "import json, pathlib\n"
            "path = pathlib.Path(" + repr(_OPENCLAW_CONFIG_PATH) + ")\n"
            "try:\n"
            "    config = json.loads(path.read_text(encoding='utf-8'))\n"
            "except Exception:\n"
            "    config = {}\n"
            "search = config.get('tools', {}).get('web', {}).get('search')\n"
            "key = search.get('apiKey') if isinstance(search, dict) else None\n"
            "# Reached only when the operator supplied no BRAVE_API_KEY, so any\n"
            "# placeholder is unresolvable and an absent key is unusable. A literal\n"
            "# key baked into the image is left alone.\n"
            "if isinstance(search, dict) and (not isinstance(key, str) or not key or '${' in key):\n"
            "    search.clear()\n"
            "    search['enabled'] = False\n"
            "    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')\n"
        )
        self._exec(name, ["python3", "-c", script], timeout_s=30, secrets=secrets)

    def _configure_model_timeout(self, name: str, timeout_s: int, *, secrets: Iterable[str]) -> None:
        """Set OpenClaw's per-response deadline before its gateway starts.

        ``openclaw agent --timeout`` governs the client request to the gateway,
        but the embedded agent has a separate 30-second default for an LLM
        response. Write the latter explicitly so a slow first token is not
        mistaken for a failed provider request.
        """
        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError("WildClaw OpenClaw model timeout must be positive")
        script = (
            "import json, pathlib\n"
            "path = pathlib.Path(" + repr(_OPENCLAW_CONFIG_PATH) + ")\n"
            "try:\n"
            "    config = json.loads(path.read_text(encoding='utf-8'))\n"
            "except Exception:\n"
            "    config = {}\n"
            "agents = config.get('agents')\n"
            "if not isinstance(agents, dict):\n"
            "    agents = {}\n"
            "    config['agents'] = agents\n"
            "defaults = agents.get('defaults')\n"
            "if not isinstance(defaults, dict):\n"
            "    defaults = {}\n"
            "    agents['defaults'] = defaults\n"
            "defaults['timeoutSeconds'] = " + str(timeout_s) + "\n"
            "path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')\n"
        )
        self._exec(name, ["python3", "-c", script], timeout_s=30, secrets=secrets)

    def _effective_model_timeout_s(self, task: TaskSpec) -> int:
        return min(task.timeout_seconds, self.settings.task_timeout_s, self.settings.model_timeout_s)

    def _prepare_workspace(self, name: str, *, copy_from_app: bool, secrets: Iterable[str]) -> None:
        if copy_from_app:
            command = (
                "mkdir -p " + _WORKSPACE_PATH + " && cp -a " + _APP_PATH + "/. " + _WORKSPACE_PATH + "/ && "
                "chmod -R u+rwX " + _WORKSPACE_PATH + " && rm -rf /root/.openclaw/workspace && "
                "ln -s " + _WORKSPACE_PATH + " /root/.openclaw/workspace"
            )
        else:
            command = "mkdir -p " + _WORKSPACE_PATH + " && chmod -R u+rwX " + _WORKSPACE_PATH
        self._exec(name, ["/bin/bash", "-lc", command], timeout_s=60, secrets=secrets)

    def _install_skills(self, name: str, task: TaskSpec, *, secrets: Iterable[str]) -> None:
        for relative in task.skills:
            source = (self.source_root / "skills" / _safe_relative(relative, label="WildClaw skill path").as_posix()).resolve()
            if not source.is_relative_to(self.source_root / "skills") or not source.is_dir():
                raise ValueError("WildClaw task names a missing skill: " + relative)
            destination = "/root/skills/" + PurePosixPath(relative).name
            self._exec(name, ["mkdir", "-p", destination], timeout_s=30, secrets=secrets)
            self._copy_to(name, source, destination, secrets=secrets)

    def _run_warmup(self, name: str, task: TaskSpec, *, secrets: Iterable[str]) -> tuple[str, ...]:
        skipped: list[str] = []
        offline = self.settings.egress is None
        for index, command in enumerate(task.warmup, start=1):
            background = command.rstrip().endswith("&")
            if offline and not background and is_offline_package_install_warmup(command):
                skipped.append(command)
                continue
            payload = command.rstrip()[:-1].strip() if background else command
            if background:
                script = ('set -a; . "$1"; set +a; export PATH="$HOME/.local/bin:$PATH"; cd ' + _WORKSPACE_PATH
                          + '; nohup /bin/bash -lc "$2" >/tmp/rsi-wildclaw-warmup-' + str(index)
                          + '.log 2>&1 < /dev/null &')
            else:
                script = ('set -a; . "$1"; set +a; export PATH="$HOME/.local/bin:$PATH"; cd ' + _WORKSPACE_PATH
                          + '; eval "$2"')
            self._exec(name, ["/bin/bash", "-lc", script, "rsi-wildclaw-warmup", _TASK_ENV_PATH, payload],
                       timeout_s=self.settings.warmup_timeout_s, secrets=secrets)
        return tuple(skipped)

    def _run_agent(self, name: str, task: TaskSpec, *, secrets: Iterable[str]) -> CommandResult:
        gateway = (
            'set -a; . "$1"; set +a; '
            'exec openclaw gateway --port "$2" >"$3" 2>&1'
        )
        self._exec(name, ["/bin/bash", "-lc", gateway, "rsi-wildclaw-gateway", _TASK_ENV_PATH,
                          str(self.settings.gateway_port), _GATEWAY_LOG_PATH],
                   cwd=_WORKSPACE_PATH, detach=True, timeout_s=30, secrets=secrets)
        time.sleep(self.settings.gateway_ready_s)
        timeout = min(task.timeout_seconds, self.settings.task_timeout_s)
        return self._exec(name, ["/bin/bash", "-lc", self._ENV_EXEC, "rsi-wildclaw-agent", _TASK_ENV_PATH,
                                 "openclaw", "agent", "--session-id", _AGENT_SESSION_ID,
                                 "--timeout", str(timeout),
                                 "--message", self._SYSTEM_PROMPT + task.prompt],
                          cwd=_WORKSPACE_PATH, timeout_s=timeout + 30, secrets=secrets, check=False)

    def _gateway_output(self, name: str, *, secrets: Iterable[str]) -> str | None:
        result = self._exec(name, ["/bin/bash", "-lc", 'test -f "$1" && tail -c 8000 "$1" || true',
                                   "rsi-wildclaw-gateway-log", _GATEWAY_LOG_PATH],
                            timeout_s=30, secrets=secrets, check=False)
        return (result.stdout + "\n" + result.stderr).strip() or None

    def _collect_transcript(self, name: str, destination: Path, *, secrets: Iterable[str]) -> bool:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = self.containers.copy_out(name, _TRANSCRIPT_PATH, destination, timeout_s=120, secrets=secrets,
                                          check=False)
        if result.returncode != 0 or not destination.is_file():
            destination.write_text("", encoding="utf-8")
            return False
        if destination.stat().st_size > self.settings.output_max_bytes:
            raise ValueError("WildClaw transcript exceeds the configured output limit")
        return True

    def _grade(self, name: str, task: TaskSpec, workspace: Path, transcript: Path, *, task_env: str,
               secrets: Iterable[str]) -> tuple[dict[str, object], CommandResult]:
        self._copy_to(name, workspace, _WORKSPACE_PATH, secrets=secrets)
        self._prepare_workspace(name, copy_from_app=False, secrets=secrets)
        self._copy_file_to(name, self.transcript_loader, _GRADER_LOADER_PATH, secrets=secrets)
        self._copy_file_to(name, transcript, _GRADER_TRANSCRIPT_PATH, secrets=secrets)
        runner = "\n".join([
            "import json",
            "from _transcript_loader import load_transcript",
            "_transcript = load_transcript(" + repr(_GRADER_TRANSCRIPT_PATH) + ")",
            "",
            task.automated_checks,
            "",
            "result = grade(transcript=_transcript, workspace_path=" + repr(_WORKSPACE_PATH) + ")",
            "print(json.dumps(result, ensure_ascii=False, allow_nan=False))",
            "",
        ])
        with self._temp_directory("rsi-wildclaw-grade-") as temporary:
            source = Path(temporary) / "grade_runner.py"
            source.write_text(runner, encoding="utf-8")
            self._copy_file_to(name, source, _GRADER_RUNNER_PATH, secrets=secrets)
        self._put_text(name, _TASK_ENV_PATH, task_env, secrets=secrets)
        execution = self._exec(name, ["/bin/bash", "-lc", self._ENV_EXEC, "rsi-wildclaw-grade", _TASK_ENV_PATH,
                                      "python3", _GRADER_RUNNER_PATH], timeout_s=self.settings.grader_timeout_s,
                               secrets=secrets, check=False)
        if execution.timed_out:
            raise DockerCommandError("WildClaw grader timed out")
        if execution.returncode != 0:
            raise DockerCommandError("WildClaw grader failed (exit " + str(execution.returncode) + "): "
                                     + _tail(execution.stderr or execution.stdout))
        return _score_from_stdout(execution.stdout), execution

    def _write_evidence(self, directory: Path, *, result: TaskResult,
                        transcript_text: str | None, agent_output: str | None,
                        gateway_output: str | None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "result.json").write_text(json.dumps(result.summary(), ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
        (directory / "score.json").write_text(json.dumps(result.score, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")
        (directory / "workspace_delta.json").write_text(json.dumps(result.delta, ensure_ascii=False, indent=2) + "\n",
                                                          encoding="utf-8")
        if transcript_text is not None:
            (directory / "transcript.jsonl").write_text(transcript_text, encoding="utf-8")
        if agent_output:
            # ``_run`` has already redacted the scoped proxy credential and
            # any task environment values.  Keeping a bounded process tail is
            # essential when OpenClaw exits before it can create a transcript.
            (directory / "agent-output.log").write_text(_tail(agent_output) + "\n", encoding="utf-8")
        if gateway_output:
            (directory / "gateway-output.log").write_text(_tail(gateway_output) + "\n", encoding="utf-8")
        if result.skipped_warmup:
            (directory / "warmup-skipped.log").write_text(
                "\n".join(result.skipped_warmup) + "\n", encoding="utf-8"
            )

    def evaluate(self, candidate: str | Path, tasks: Sequence[TaskSpec], proxy: ProxyEndpoint, *,
                 evidence_dir: str | Path, judge: ProxyEndpoint | None = None) -> list[TaskResult]:
        """Evaluate a frozen candidate sequentially, keeping all credentials transient.

        ``judge``, when given, is the separate scoped endpoint the task's own
        checker reaches (its judge/VLM calls); the evaluated agent never sees
        it. Without it the checker shares the agent's endpoint, as before.
        """
        from .openclaw_harness import validate_openclaw_harness

        candidate = Path(candidate).resolve()
        validate_openclaw_harness(candidate)
        if self.containers is None:
            raise ValueError("WildClaw evaluation needs nested containers on a container compute device")
        if not tasks:
            raise ValueError("WildClaw evaluation needs at least one task")
        judge = proxy if judge is None else judge
        if judge.transport != proxy.transport:
            raise ValueError("WildClaw judge endpoint must use the agent endpoint's delivery")
        evidence_root = Path(evidence_dir)
        evidence_root.mkdir(parents=True, exist_ok=True)
        results: list[TaskResult] = []
        for task in tasks:
            task_evidence = evidence_root / ("task-" + task.id)
            target_proxy = self._target_proxy(proxy)
            task_env, task_secrets = self._task_environment(task, target_proxy,
                                                             loopback_proxy=proxy.transport == "shared_file",
                                                             egress=True)
            # The checker runs without the egress proxy, against the judge endpoint.
            judge_proxy = self._target_proxy(judge)
            grade_env, _ = self._task_environment(task, judge_proxy, loopback_proxy=proxy.transport == "shared_file")
            secrets = tuple({proxy.api_key, judge.api_key, *task_secrets})
            started = time.monotonic()
            transcript_sha = None
            score: dict[str, object] = {}
            delta: dict[str, object] = {}
            agent_result = CommandResult(returncode=-1)
            error: str | None = None
            timed_out = False
            scored = False
            overall = 0.0
            transcript_text: str | None = None
            agent_output: str | None = None
            gateway_output: str | None = None
            skipped_warmup: tuple[str, ...] = ()
            try:
                with self._temp_directory("rsi-wildclaw-task-") as temporary, ExitStack() as containers:
                    root = Path(temporary)
                    public_input = stage_public_workspace(task.workspace, root / "public")
                    target_output = root / "target-output"
                    transcript = root / "transcript.jsonl"
                    bridge_root = proxy.bridge_root if proxy.transport == "shared_file" else None
                    target = containers.enter_context(self._container(
                        self._container_name("target", task), network=self.settings.network, secrets=secrets,
                        bridge_root=bridge_root, egress_proxy=target_proxy))
                    self._copy_to(target, public_input, _APP_PATH, secrets=secrets)
                    self._prepare_workspace(target, copy_from_app=True, secrets=secrets)
                    self._copy_to(target, candidate, "/root", secrets=secrets)
                    self._install_skills(target, task, secrets=secrets)
                    self._put_text(target, _TASK_ENV_PATH, task_env, secrets=secrets)
                    # Before _inject_models: that method ends with two openclaw CLI
                    # calls, and loading the config is what refuses when the image's
                    # optional ${BRAVE_API_KEY} is unresolved -- so the mitigation has
                    # to have run by then. Two of the eighteen gate cells of
                    # acc15s-wcw-1125a died at exit 255 on exactly that ordering.
                    self._configure_optional_web_search(target, secrets=secrets)
                    self._inject_models(target, target_proxy, secrets=secrets)
                    self._configure_model_timeout(target, self._effective_model_timeout_s(task), secrets=secrets)
                    self._start_file_relay(target, proxy, task, secrets=secrets)
                    skipped_warmup = tuple(self._run_warmup(target, task, secrets=secrets) or ())
                    agent_result = self._run_agent(target, task, secrets=secrets)
                    agent_output = (agent_result.stdout + "\n" + agent_result.stderr).strip() or None
                    gateway_output = self._gateway_output(target, secrets=secrets)
                    self._stop(target, secrets=secrets)  # Freeze before copying untrusted output.
                    self._copy_from(target, _WORKSPACE_PATH, target_output, secrets=secrets)
                    self._collect_transcript(target, transcript, secrets=secrets)
                    transcript_sha = file_sha256(transcript)
                    transcript_text = _redact(transcript.read_text(encoding="utf-8", errors="replace"), secrets)
                    delta = workspace_delta(public_input, target_output, input_max_bytes=self.settings.input_max_bytes,
                                            output_max_bytes=self.settings.output_max_bytes)
                    # An embedded run that hit its deadline leaves a zero exit
                    # status behind, so without the gateway line a cut-off run
                    # would be graded like a finished one and its partial
                    # workspace would enter the metric as a real zero.
                    embedded_timeout_ms = embedded_run_timeout_ms(gateway_output)
                    timed_out = agent_result.timed_out or embedded_timeout_ms is not None
                    # Whose deadline ended this run (``multivac_rsi.deadline``):
                    # the task's own ``timeout_seconds``, or one of this
                    # evaluator's bounds cutting it short. The deadline the run
                    # actually had is ``_effective_model_timeout_s`` -- the
                    # task's own, ``task_timeout_s`` and ``model_timeout_s``,
                    # whichever is smallest, which is the number the embedded
                    # run is configured with. Comparing only ``task_timeout_s``
                    # read a cut by ``model_timeout_s`` (120 s by default,
                    # against tasks that declare 300-1200 s) as the task's own
                    # deadline, so a task this evaluator never gave the time it
                    # asks for entered the metric as a real zero.
                    #
                    # A task's own deadline is graded, not zeroed: upstream
                    # WildClawBench kills the agent on
                    # ``subprocess.TimeoutExpired`` and returns its execution
                    # with ``error=None``
                    # (src/agents/openclaw/runner.py, commit 8e1fde74), so its
                    # own grading runs on the partial workspace exactly as it
                    # does for a run that finished. ``agent_timed_out`` still
                    # says what happened.
                    effective = self._effective_model_timeout_s(task)
                    verdict = deadline_verdict(
                        timed_out=timed_out,
                        failed=agent_result.returncode != 0 and not agent_result.timed_out,
                        declared_s=task.timeout_seconds, effective_s=effective)
                    if verdict == DEADLINE_ERROR:
                        # One class per task, so a scored rate and an error
                        # rate count the same tasks: a run that exited nonzero
                        # *and* left an embedded-timeout line used to be both.
                        error = "OpenClaw agent exited " + str(agent_result.returncode)
                    elif verdict == DEADLINE_TRUNCATED:
                        error = (("OpenClaw agent timed out" if agent_result.timed_out
                                  else "OpenClaw embedded run timed out after " + str(embedded_timeout_ms) + " ms")
                                 + ": this evaluator's bounds cut this task's declared "
                                 + str(task.timeout_seconds) + " s to " + str(effective)
                                 + " s (task_timeout_s " + str(self.settings.task_timeout_s)
                                 + ", model_timeout_s " + str(self.settings.model_timeout_s) + ")")
                    if error is None or verdict == DEADLINE_TRUNCATED:
                        # OpenClaw exits 0 when every model request failed
                        # (wcw15smk-20261123h: the served model refused each
                        # one, and all 18 units were graded on a workspace the
                        # agent never touched and counted as scored). A run the
                        # model answered nothing in did not measure the model:
                        # an error, before grading, whatever deadline it also
                        # ran out of or was cut to (an ``error`` unit, not a
                        # ``timeout`` one). A model that answered at all is graded as
                        # before, wrong answers included. A transcript with no
                        # request recorded is not judged here.
                        answered, failed, first = model_request_record(transcript_text)
                        if failed and not answered:
                            error = (NO_MODEL_ANSWER + ": the evaluated model answered none of this task's "
                                     + str(failed) + " model requests"
                                     + (" (first failure: " + first[:200] + ")" if first else ""))
                    if error is None or self.settings.grade_on_agent_error:
                        verifier_workspace = apply_workspace_delta(task.workspace, target_output, delta,
                                                                  root / "verifier-workspace",
                                                                  input_max_bytes=self.settings.input_max_bytes,
                                                                  output_max_bytes=self.settings.output_max_bytes)
                        install_private_gt(task.workspace_root, verifier_workspace,
                                           max_bytes=self.settings.input_max_bytes)
                        # A semantic task checker may make a judge request.
                        # In shared-file mode it needs its own target-local
                        # loopback relay just like the evaluated container;
                        # the scoped credential still terminates at the same
                        # Host-owned bridge.
                        verifier = containers.enter_context(self._container(
                            self._container_name("verifier", task), network=self.settings.verifier_network,
                            secrets=secrets,
                            bridge_root=judge.bridge_root if judge.transport == "shared_file" else None))
                        self._copy_to(verifier, task.workspace, _APP_PATH, secrets=secrets)
                        self._start_file_relay(verifier, judge, task, secrets=secrets)
                        self._install_grader_dependencies(verifier, task, judge_proxy, secrets=secrets)
                        score, _ = self._grade(verifier, task, verifier_workspace, transcript, task_env=grade_env,
                                               secrets=secrets)
                        value = score.get("overall_score")
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise ValueError("WildClaw grader returned no finite overall_score")
                        if not 0.0 <= float(value) <= 1.0:
                            raise ValueError("WildClaw grader overall_score is outside [0, 1]")
                        # A task the evaluator could not run is not a measured
                        # one, however well its leftovers grade:
                        # ``grade_on_agent_error`` keeps the grade (it is in
                        # ``score`` and in the evidence) without letting the
                        # task count in ``scored_task_rate`` as well as in
                        # ``agent_error_rate``. The two rates cover the same
                        # tasks, and a ``scored_task_rate`` floor cannot be
                        # met with tasks nobody measured.
                        overall, scored = float(value), error is None
                    else:
                        score = {"overall_score": 0.0, "skipped": "agent_error"}
            except Exception as failure:
                error = _redact(str(failure), secrets)
                score = {"overall_score": 0.0, "error": error}
                overall, scored = 0.0, False
            result = TaskResult(task.id, overall, scored, None if agent_result.timed_out else agent_result.returncode,
                                timed_out, error, time.monotonic() - started, score, delta, transcript_sha,
                                skipped_warmup=skipped_warmup)
            self._write_evidence(task_evidence, result=result, transcript_text=transcript_text,
                                 agent_output=agent_output, gateway_output=gateway_output)
            results.append(result)
        return results
