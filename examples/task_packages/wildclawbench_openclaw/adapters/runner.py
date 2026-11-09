"""Host-owned native runner for the OpenClaw flavor of WildClawBench.

This deliberately does not invoke the upstream ``eval/run_batch.py``.  Its
runner injects a long-lived provider key into the task container and grades in
that same container.  RSI instead supplies a short-lived Host proxy key and
starts a fresh verifier container after the target container is frozen.
"""
from __future__ import annotations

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
import subprocess
import tempfile
import time
import uuid
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlsplit


_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,127}\Z")
_TASK_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_PRIVATE_INPUTS = frozenset({"gt"})
_TRANSCRIPT_PATH = "/root/.openclaw/agents/main/sessions/chat.jsonl"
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
_CONTROLLED_ENV_NAMES = frozenset({"OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "JUDGE_MODEL"})

# A target-local HTTP adapter for the Host-owned shared-file bridge. It carries
# the scoped proxy credential only in its mode-0600 configuration file, never
# in a container argv. The bridge directory itself is untrusted transport, so
# Host-side validation remains authoritative.
_FILE_RELAY_SOURCE = r'''
import base64
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import time
from uuid import uuid4

config_path, port = sys.argv[1], int(sys.argv[2])
config = json.loads(Path(config_path).read_text(encoding="utf-8"))
root = Path(config["root"])
requests, responses = root / "requests", root / "responses"
api_key, operation, scope = config["api_key"], config["operation"], config["scope_id"]
deadline_s, max_body = float(config["timeout_s"]), int(config["max_body_bytes"])

def write_request(request_id, value):
    temporary = requests / ("." + request_id + "." + uuid4().hex + ".tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(temporary, flags, 0o600)
    try:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        view = memoryview(encoded)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, requests / (request_id + ".json"))

def error_body(code):
    return json.dumps({"error": {"type": "platform_driver_error", "code": code,
                                   "message": code + " scope=" + scope}}, separators=(",", ":")).encode("utf-8")

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def reply(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True
    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b"ok", "text/plain")
        else:
            self.reply(404, error_body("unsupported_operation"))
    def do_POST(self):
        if self.path != operation:
            self.reply(404, error_body("unsupported_operation")); return
        supplied = self.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied.encode(), ("Bearer " + api_key).encode()):
            self.reply(401, error_body("unauthorized")); return
        if self.headers.get("Transfer-Encoding") is not None:
            self.reply(400, error_body("unsupported_request_encoding")); return
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.reply(400, error_body("invalid_request_length")); return
        length = int(lengths[0])
        if not 0 < length <= max_body:
            self.reply(413, error_body("request_body_limit")); return
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.reply(400, error_body("truncated_request")); return
        request_id = uuid4().hex
        try:
            write_request(request_id, {"authorization": supplied, "path": self.path,
                                       "body_b64": base64.b64encode(payload).decode("ascii")})
        except Exception:
            self.reply(502, error_body("bridge_write_failed")); return
        response_path = responses / (request_id + ".json")
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            try:
                raw = response_path.read_bytes()
                response_path.unlink()
                reply = json.loads(raw)
                status = reply.get("status")
                encoded = reply.get("body_b64")
                content_type = reply.get("content_type", "application/json")
                if type(status) is not int or not isinstance(encoded, str) or not isinstance(content_type, str):
                    raise ValueError("invalid bridge response")
                body = base64.b64decode(encoded.encode("ascii"), validate=True)
                if not body and status >= 400:
                    body = error_body(reply.get("code") if isinstance(reply.get("code"), str) else "driver_upstream_failed")
                self.reply(status, body, content_type)
                return
            except FileNotFoundError:
                time.sleep(0.02)
            except Exception:
                self.reply(502, error_body("bridge_response_invalid")); return
        self.reply(504, error_body("bridge_response_timeout"))

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


class DockerCommandError(RuntimeError):
    """A Host-owned Docker command failed before a task could be scored."""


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
    container_engine: str = "docker"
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
    # Do not let an inherited image catalog turn an otherwise short OpenClaw
    # turn into a 32k-token upstream request.  This is written into the custom
    # provider model entry and is also part of the frozen evaluator protocol.
    model_max_tokens: int = 8192
    grader_timeout_s: int = 180
    driver_relay_port: int = 18790
    # ``shared_file`` is for VM arrangements where target containers cannot
    # route TCP to the Host; it still uses a Host-owned model client.
    proxy_transport: str = "tcp"
    shared_proxy_root: str = ""
    input_max_bytes: int = 8 << 30
    output_max_bytes: int = 256 << 20
    network: str = "open"
    verifier_network: str = "open"
    grade_on_agent_error: bool = False
    ambient_env_names: tuple[str, ...] = ()

    def __post_init__(self):
        if self.network not in {"none", "open"} or self.verifier_network not in {"none", "open"}:
            raise ValueError("WildClaw runner network must be none or open")
        if self.proxy_transport not in {"tcp", "shared_file"}:
            raise ValueError("WildClaw runner proxy_transport must be tcp or shared_file")
        if self.proxy_transport == "shared_file":
            shared_root = Path(self.shared_proxy_root)
            if (not self.shared_proxy_root or not shared_root.is_absolute() or shared_root.is_symlink()
                    or not shared_root.is_dir() or any(char in self.shared_proxy_root for char in ("\r", "\n", "\x00", ":"))):
                raise ValueError("WildClaw shared_file proxy requires an existing safe absolute shared_proxy_root")
        elif self.shared_proxy_root:
            raise ValueError("WildClaw TCP proxy must not set shared_proxy_root")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", self.container_engine):
            raise ValueError("WildClaw runner container_engine is unsafe")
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
            "container_engine": self.container_engine,
            "proxy_advertise_host": self.proxy_advertise_host,
            "cpu": self.cpu,
            "mem_gb": self.mem_gb,
            "pids_limit": self.pids_limit,
            "gateway_port": self.gateway_port,
            "gateway_ready_s": self.gateway_ready_s,
            "task_timeout_s": self.task_timeout_s,
            "model_timeout_s": self.model_timeout_s,
            "model_max_tokens": self.model_max_tokens,
            "grader_timeout_s": self.grader_timeout_s,
            "driver_relay_port": self.driver_relay_port,
            "proxy_transport": self.proxy_transport,
            "shared_proxy_root": self.shared_proxy_root,
            "input_max_bytes": self.input_max_bytes,
            "output_max_bytes": self.output_max_bytes,
            "network": self.network,
            "verifier_network": self.verifier_network,
            "grade_on_agent_error": self.grade_on_agent_error,
            "ambient_env_names": list(self.ambient_env_names),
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

    def summary(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "overall_score": self.overall_score,
            "scored": self.scored,
            "agent_exit_code": self.agent_exit_code,
            "agent_timed_out": self.agent_timed_out,
            "error": self.error,
            "elapsed_s": round(self.elapsed_s, 3),
            "transcript_sha256": self.transcript_sha256,
        }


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
            raise ValueError(label + " contains a link or special file: " + relative)
        if stat.S_ISDIR(mode):
            directories.append(relative)
            continue
        if len(files) >= _MAX_TREE_FILES:
            raise ValueError(label + " exceeds its file-count limit")
        size = item.stat().st_size
        total += size
        if total > max_bytes:
            raise ValueError(label + " exceeds its byte limit")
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


def workspace_delta(public_input: str | Path, target_output: str | Path, *, input_max_bytes: int,
                    output_max_bytes: int) -> dict[str, object]:
    """Describe target changes without allowing it to manufacture private ``gt``.

    The target sees a public input workspace.  A verifier later starts from a
    fresh complete workspace and applies this delta, so the grader never runs
    in the target's mutable container.
    """
    before = _safe_tree_manifest(public_input, max_bytes=input_max_bytes, label="WildClaw public workspace")
    after = _safe_tree_manifest(target_output, max_bytes=output_max_bytes, label="WildClaw target output")
    after_files = dict(after["files"])
    after_dirs = [str(value) for value in after["directories"]]
    if any(PurePosixPath(path).parts[:1] == ("gt",) for path in [*after_files, *after_dirs]):
        raise ValueError("WildClaw target output attempted to create private gt material")
    before_files = dict(before["files"])
    changed = {
        name: metadata for name, metadata in after_files.items()
        if before_files.get(name) != metadata
    }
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


def _redact(value: str, secrets: Iterable[str]) -> str:
    text = value
    for secret in sorted({item for item in secrets if isinstance(item, str) and len(item) >= 4}, key=len, reverse=True):
        text = text.replace(secret, "[REDACTED]")
    return text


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
                 transcript_loader: str | Path | None = None,
                 command_runner: Callable[..., Any] | None = None):
        self.settings = settings
        self.source_root = Path(source_root).resolve()
        self.transcript_loader = (Path(transcript_loader).resolve() if transcript_loader is not None
                                  else self.source_root / "src/utils/transcript_loader.py")
        if not self.transcript_loader.is_file():
            raise ValueError("WildClaw transcript loader is missing")
        self._command_runner = command_runner or subprocess.run

    def _run(self, argv: Sequence[str], *, timeout_s: float | None = None, input_text: str | None = None,
             secrets: Iterable[str] = (), check: bool = True) -> CommandResult:
        try:
            raw = self._command_runner(list(argv), capture_output=True, text=True, input=input_text,
                                       timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return CommandResult(returncode=-1, timed_out=True)
        stdout = _redact(str(getattr(raw, "stdout", "") or ""), secrets)
        stderr = _redact(str(getattr(raw, "stderr", "") or ""), secrets)
        result = CommandResult(int(getattr(raw, "returncode", 1)), stdout, stderr)
        if check and result.returncode != 0:
            detail = _tail(result.stderr or result.stdout)
            raise DockerCommandError("WildClaw container command failed (exit " + str(result.returncode) + ")"
                                     + (": " + detail if detail else ""))
        return result

    def _container_name(self, purpose: str, task: TaskSpec) -> str:
        return "rsi-wildclaw-" + purpose + "-" + task.id.lower()[:40] + "-" + uuid.uuid4().hex[:12]

    def _start(self, name: str, *, network: str, secrets: Iterable[str], bridge_root: str | None = None) -> None:
        command = [self.settings.container_engine, "run", "-d", "--name", name,
                   "--cpus", str(self.settings.cpu), "--memory", str(self.settings.mem_gb) + "g",
                   "--pids-limit", str(self.settings.pids_limit)]
        if network == "none":
            command += ["--network", "none"]
        if bridge_root is not None:
            root = Path(bridge_root)
            if root.is_symlink() or not root.is_dir() or any(char in bridge_root for char in ("\r", "\n", "\x00", ":")):
                raise ValueError("WildClaw shared driver bridge root is invalid")
            command += ["--volume", bridge_root + ":" + _DRIVER_BRIDGE_PATH + ":rw"]
        command += [self.settings.image, "/bin/bash", "-lc", "tail -f /dev/null"]
        self._run(command, timeout_s=60, secrets=secrets)

    def _stop(self, name: str, *, secrets: Iterable[str]) -> None:
        self._run([self.settings.container_engine, "stop", "-t", "2", name], timeout_s=20,
                  secrets=secrets, check=False)

    def _remove(self, name: str, *, secrets: Iterable[str]) -> None:
        self._run([self.settings.container_engine, "rm", "-f", name], timeout_s=30,
                  secrets=secrets, check=False)

    def _exec(self, name: str, argv: Sequence[str], *, cwd: str | None = None, detach: bool = False,
              timeout_s: float | None = None, input_text: str | None = None,
              secrets: Iterable[str] = (), check: bool = True) -> CommandResult:
        command = [self.settings.container_engine, "exec"]
        if input_text is not None:
            command.append("-i")
        if detach:
            command.append("-d")
        if cwd:
            command += ["-w", cwd]
        command += [name, *argv]
        return self._run(command, timeout_s=timeout_s, input_text=input_text, secrets=secrets, check=check)

    def _copy_to(self, name: str, source: Path, destination: str, *, secrets: Iterable[str]) -> None:
        self._run([self.settings.container_engine, "cp", str(source) + "/.", name + ":" + destination],
                  timeout_s=180, secrets=secrets)

    def _copy_from(self, name: str, source: str, destination: Path, *, secrets: Iterable[str]) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        self._run([self.settings.container_engine, "cp", name + ":" + source.rstrip("/") + "/.", str(destination)],
                  timeout_s=180, secrets=secrets)

    def _copy_file_to(self, name: str, source: Path, destination: str, *, secrets: Iterable[str]) -> None:
        self._run([self.settings.container_engine, "cp", str(source), name + ":" + destination],
                  timeout_s=180, secrets=secrets)

    def _put_text(self, name: str, destination: str, value: str, *, secrets: Iterable[str]) -> None:
        self._exec(name, ["/bin/bash", "-lc", 'umask 077; cat > "$1"; chmod 600 "$1"',
                          "rsi-wildclaw-put", destination], input_text=value, timeout_s=30,
                   secrets=secrets)

    def _task_environment(self, task: TaskSpec, proxy: ProxyEndpoint, *, loopback_proxy: bool = False) -> tuple[str, tuple[str, ...]]:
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
        text = "".join(name + "=" + shlex.quote(value) + "\n" for name, value in sorted(values.items()))
        return text, tuple(values.values())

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
        config = {
            "root": _DRIVER_BRIDGE_PATH,
            "api_key": proxy.api_key,
            "operation": "/v1" + proxy.operation,
            "scope_id": proxy.scope_id,
            "timeout_s": min(task.timeout_seconds, self.settings.task_timeout_s),
            "max_body_bytes": 16 << 20,
        }
        self._put_text(name, _DRIVER_RELAY_CONFIG_PATH,
                       json.dumps(config, ensure_ascii=False, separators=(",", ":")), secrets=secrets)
        command = 'exec python3 -c "$1" "$2" "$3" >"$4" 2>&1'
        self._exec(name, ["/bin/bash", "-lc", command, "rsi-wildclaw-relay", _FILE_RELAY_SOURCE,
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
                    "models": [{"id": proxy.model, "name": proxy.model,
                                "maxTokens": self.settings.model_max_tokens}],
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
        disables just this optional tool before the gateway starts.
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
            "if isinstance(search, dict) and search.get('apiKey') == '${BRAVE_API_KEY}':\n"
            "    search.clear()\n"
            "    search['enabled'] = False\n"
            "path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')\n"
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

    def _run_warmup(self, name: str, task: TaskSpec, *, secrets: Iterable[str]) -> None:
        for index, command in enumerate(task.warmup, start=1):
            background = command.rstrip().endswith("&")
            payload = command.rstrip()[:-1].strip() if background else command
            if background:
                script = ('set -a; . "$1"; set +a; cd ' + _WORKSPACE_PATH
                          + '; nohup /bin/bash -lc "$2" >/tmp/rsi-wildclaw-warmup-' + str(index)
                          + '.log 2>&1 < /dev/null &')
            else:
                script = 'set -a; . "$1"; set +a; cd ' + _WORKSPACE_PATH + '; eval "$2"'
            self._exec(name, ["/bin/bash", "-lc", script, "rsi-wildclaw-warmup", _TASK_ENV_PATH, payload],
                       timeout_s=min(300, self.settings.task_timeout_s), secrets=secrets)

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
                                 "openclaw", "agent", "--session-id", "chat", "--timeout", str(timeout),
                                 "--message", self._SYSTEM_PROMPT + task.prompt],
                          cwd=_WORKSPACE_PATH, timeout_s=timeout + 30, secrets=secrets, check=False)

    def _gateway_output(self, name: str, *, secrets: Iterable[str]) -> str | None:
        result = self._exec(name, ["/bin/bash", "-lc", 'test -f "$1" && tail -c 8000 "$1" || true',
                                   "rsi-wildclaw-gateway-log", _GATEWAY_LOG_PATH],
                            timeout_s=30, secrets=secrets, check=False)
        return (result.stdout + "\n" + result.stderr).strip() or None

    def _collect_transcript(self, name: str, destination: Path, *, secrets: Iterable[str]) -> bool:
        destination.parent.mkdir(parents=True, exist_ok=True)
        result = self._run([self.settings.container_engine, "cp", name + ":" + _TRANSCRIPT_PATH, str(destination)],
                           timeout_s=120, secrets=secrets, check=False)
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
        with tempfile.TemporaryDirectory(prefix="rsi-wildclaw-grade-") as temporary:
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

    def evaluate(self, candidate: str | Path, tasks: Sequence[TaskSpec], proxy: ProxyEndpoint, *,
                 evidence_dir: str | Path) -> list[TaskResult]:
        """Evaluate a frozen candidate sequentially, keeping all credentials transient."""
        from rsiplat.openclaw_workspace import validate_openclaw_harness

        candidate = Path(candidate).resolve()
        validate_openclaw_harness(candidate)
        if not tasks:
            raise ValueError("WildClaw evaluation needs at least one task")
        evidence_root = Path(evidence_dir)
        evidence_root.mkdir(parents=True, exist_ok=True)
        results: list[TaskResult] = []
        for task in tasks:
            task_evidence = evidence_root / ("task-" + task.id)
            target_proxy = self._target_proxy(proxy)
            task_env, task_secrets = self._task_environment(task, target_proxy,
                                                             loopback_proxy=proxy.transport == "shared_file")
            secrets = tuple({proxy.api_key, *task_secrets})
            started = time.monotonic()
            target = verifier = None
            transcript_sha = None
            score: dict[str, object] = {}
            delta: dict[str, object] = {}
            agent_result = CommandResult(returncode=-1)
            error: str | None = None
            scored = False
            overall = 0.0
            transcript_text: str | None = None
            agent_output: str | None = None
            gateway_output: str | None = None
            try:
                with tempfile.TemporaryDirectory(prefix="rsi-wildclaw-task-") as temporary:
                    root = Path(temporary)
                    public_input = stage_public_workspace(task.workspace, root / "public")
                    target_output = root / "target-output"
                    transcript = root / "transcript.jsonl"
                    target = self._container_name("target", task)
                    self._start(target, network=self.settings.network, secrets=secrets,
                                bridge_root=proxy.bridge_root if proxy.transport == "shared_file" else None)
                    self._copy_to(target, public_input, _APP_PATH, secrets=secrets)
                    self._prepare_workspace(target, copy_from_app=True, secrets=secrets)
                    self._copy_to(target, candidate, "/root", secrets=secrets)
                    self._install_skills(target, task, secrets=secrets)
                    self._put_text(target, _TASK_ENV_PATH, task_env, secrets=secrets)
                    self._inject_models(target, target_proxy, secrets=secrets)
                    self._configure_optional_web_search(target, secrets=secrets)
                    self._configure_model_timeout(target, self._effective_model_timeout_s(task), secrets=secrets)
                    self._start_file_relay(target, proxy, task, secrets=secrets)
                    self._run_warmup(target, task, secrets=secrets)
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
                    if agent_result.timed_out:
                        error = "OpenClaw agent timed out"
                    elif agent_result.returncode != 0:
                        error = "OpenClaw agent exited " + str(agent_result.returncode)
                    if error is None or self.settings.grade_on_agent_error:
                        verifier_workspace = apply_workspace_delta(task.workspace, target_output, delta,
                                                                  root / "verifier-workspace",
                                                                  input_max_bytes=self.settings.input_max_bytes,
                                                                  output_max_bytes=self.settings.output_max_bytes)
                        install_private_gt(task.workspace_root, verifier_workspace,
                                           max_bytes=self.settings.input_max_bytes)
                        verifier = self._container_name("verifier", task)
                        # A semantic task checker may make a judge request.
                        # In shared-file mode it needs its own target-local
                        # loopback relay just like the evaluated container;
                        # the scoped credential still terminates at the same
                        # Host-owned bridge.
                        self._start(verifier, network=self.settings.verifier_network, secrets=secrets,
                                    bridge_root=proxy.bridge_root if proxy.transport == "shared_file" else None)
                        self._copy_to(verifier, task.workspace, _APP_PATH, secrets=secrets)
                        self._start_file_relay(verifier, proxy, task, secrets=secrets)
                        score, _ = self._grade(verifier, task, verifier_workspace, transcript, task_env=task_env,
                                               secrets=secrets)
                        value = score.get("overall_score")
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise ValueError("WildClaw grader returned no finite overall_score")
                        if not 0.0 <= float(value) <= 1.0:
                            raise ValueError("WildClaw grader overall_score is outside [0, 1]")
                        overall, scored = float(value), True
                    else:
                        score = {"overall_score": 0.0, "skipped": "agent_error"}
            except Exception as failure:
                error = _redact(str(failure), secrets)
                score = {"overall_score": 0.0, "error": error}
                overall, scored = 0.0, False
            finally:
                if target is not None:
                    self._remove(target, secrets=secrets)
                if verifier is not None:
                    self._remove(verifier, secrets=secrets)
            result = TaskResult(task.id, overall, scored, None if agent_result.timed_out else agent_result.returncode,
                                agent_result.timed_out, error, time.monotonic() - started, score, delta, transcript_sha)
            self._write_evidence(task_evidence, result=result, transcript_text=transcript_text,
                                 agent_output=agent_output, gateway_output=gateway_output)
            results.append(result)
        return results
