"""Pinned OSWorld profile loading and a minimal visual target-Agent runner.

The evaluator owns this runtime.  It deliberately retains only structural
receipts: task IDs, timing, score and fixed error categories.  Screenshots,
instructions, model completions and typed text never leave the live session.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time
from typing import Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


TARGET_RUNTIME = "osworld"
TASK_PROFILE_SCHEMA = "rsiplat.osworld.task-profile.v1"
UPSTREAM_REPOSITORY = "https://github.com/xlang-ai/OSWorld.git"
UPSTREAM_COMMIT = "8903ebeb0efdf74331bd7dc37ed91ccbbff22317"
_PROFILE_FILES = {"domains_n3_v1": "profile_domains_n3_v1.json"}
_CREDENTIAL_SETUP_TYPES = frozenset({"googledrive", "login"})
_ACTION_TYPES = frozenset({"click", "double_click", "right_click", "drag", "hotkey", "press", "scroll", "type", "wait", "done", "fail"})
_KEY = re.compile(r"[a-z0-9_+\-]{1,32}\Z")


class OsWorldRunnerError(RuntimeError):
    """A stable, receipt-safe runner failure."""


class OsWorldProviderUnavailable(OsWorldRunnerError):
    """The host has no usable OSWorld provider prerequisites."""


class ModelRequestFailure(OsWorldRunnerError):
    """The scoped target-model request failed without exposing provider text."""


@dataclass(frozen=True)
class TaskSpec:
    category: str
    task_id: str
    task_path: str
    sha256: str


@dataclass(frozen=True)
class DriverEndpoint:
    base_url: str
    api_key: str
    model: str
    timeout_s: float


@dataclass(frozen=True)
class RunnerSettings:
    provider_name: str = "docker"
    path_to_vm: str | None = None
    region: str | None = None
    os_type: str = "Ubuntu"
    headless: bool = True
    screen_width: int = 1920
    screen_height: int = 1080
    max_steps: int = 15
    task_timeout_s: int = 900
    model_timeout_s: int = 120
    model_max_tokens: int = 4096
    action_pause_s: float = 1.0
    allow_software_emulation: bool = False
    enable_proxy: bool = False

    def __post_init__(self) -> None:
        if self.provider_name not in {"docker", "vmware", "virtualbox", "aws", "azure", "aliyun", "volcengine", "fastvm", "daytona", "modal", "pyromind"}:
            raise ValueError("OSWorld provider_name is unsupported")
        if self.os_type != "Ubuntu":
            raise ValueError("the pinned OSWorld profile requires os_type=Ubuntu")
        for name in ("screen_width", "screen_height", "max_steps", "task_timeout_s", "model_timeout_s", "model_max_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError("OSWorld " + name + " must be a positive integer")
        if isinstance(self.action_pause_s, bool) or not isinstance(self.action_pause_s, (int, float)) or self.action_pause_s < 0:
            raise ValueError("OSWorld action_pause_s must be a non-negative number")
        if not isinstance(self.allow_software_emulation, bool) or not isinstance(self.enable_proxy, bool):
            raise ValueError("OSWorld boolean runner settings are invalid")
        if self.path_to_vm is not None and (not isinstance(self.path_to_vm, str) or not self.path_to_vm.strip()):
            raise ValueError("OSWorld path_to_vm must be a nonempty string when set")

    def protocol(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TaskResult:
    category: str
    task_id: str
    score: float
    scored: bool
    steps: int
    elapsed_s: float
    error: str | None = None


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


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


def load_task_profile(name: str) -> dict[str, object]:
    """Load and validate an immutable, task-ID-only profile."""
    if name not in _PROFILE_FILES:
        raise ValueError("OSWorld task_profile is unsupported")
    path = _package_root() / "eval" / _PROFILE_FILES[name]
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
    return TaskSpec(category=entry["category"], task_id=entry["task_id"], task_path=entry["task_path"], sha256=entry["sha256"])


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


def _extract_json(text: str) -> dict[str, object]:
    text = text.strip()
    if text.startswith("```"):
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if match:
            text = match.group(1)
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ModelRequestFailure("model_response_invalid") from error
    if not isinstance(value, dict):
        raise ModelRequestFailure("model_response_invalid")
    return value


def _integer(value: object, label: str, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ModelRequestFailure("model_action_invalid_" + label)
    return value


def _action_to_command(action: Mapping[str, object], *, width: int, height: int) -> tuple[str, str]:
    name = action.get("action")
    if not isinstance(name, str) or name not in _ACTION_TYPES:
        raise ModelRequestFailure("model_action_invalid_kind")
    if name in {"done", "fail", "wait"}:
        return {"done": "DONE", "fail": "FAIL", "wait": "WAIT"}[name], name
    if name in {"click", "double_click", "right_click"}:
        x, y = _integer(action.get("x"), "x", 0, width - 1), _integer(action.get("y"), "y", 0, height - 1)
        method = {"click": "click", "double_click": "doubleClick", "right_click": "rightClick"}[name]
        return "pyautogui." + method + "(" + str(x) + ", " + str(y) + ")", name
    if name == "drag":
        x1, y1 = _integer(action.get("x1"), "x1", 0, width - 1), _integer(action.get("y1"), "y1", 0, height - 1)
        x2, y2 = _integer(action.get("x2"), "x2", 0, width - 1), _integer(action.get("y2"), "y2", 0, height - 1)
        return "pyautogui.moveTo(" + str(x1) + ", " + str(y1) + "); pyautogui.dragTo(" + str(x2) + ", " + str(y2) + ", duration=0.5)", name
    if name == "type":
        text = action.get("text")
        if not isinstance(text, str) or not text or len(text) > 4096:
            raise ModelRequestFailure("model_action_invalid_text")
        return "pyautogui.write(" + repr(text) + ", interval=0.01)", name
    if name == "press":
        key = action.get("key")
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ModelRequestFailure("model_action_invalid_key")
        presses = _integer(action.get("presses", 1), "presses", 1, 20)
        return "pyautogui.press(" + repr(key) + ", presses=" + str(presses) + ")", name
    if name == "hotkey":
        keys = action.get("keys")
        if not isinstance(keys, list) or not 1 <= len(keys) <= 4 or any(not isinstance(key, str) or not _KEY.fullmatch(key) for key in keys):
            raise ModelRequestFailure("model_action_invalid_hotkey")
        return "pyautogui.hotkey(" + ", ".join(repr(key) for key in keys) + ")", name
    if name == "scroll":
        clicks = _integer(action.get("clicks"), "clicks", -20, 20)
        if clicks == 0:
            raise ModelRequestFailure("model_action_invalid_scroll")
        return "pyautogui.scroll(" + str(clicks) + ")", name
    raise ModelRequestFailure("model_action_invalid_kind")


class OsWorldVisualRunner:
    """One fresh DesktopEnv sequence per scored harness candidate."""

    def __init__(self, settings: RunnerSettings, *, source_root: str | Path):
        self.settings = settings
        self.source_root = Path(source_root).resolve()

    def _desktop_env(self):
        if self.settings.provider_name == "docker" and not self.settings.allow_software_emulation:
            # The launch preflight already refused a control host without
            # KVM; this guards the device disappearing afterwards.
            from rsiplat.compute.devices import detect_host_devices
            if "kvm" not in detect_host_devices():
                raise OsWorldProviderUnavailable("osworld_kvm_required")
        source = str(self.source_root)
        inserted = source not in sys.path
        if inserted:
            sys.path.insert(0, source)
        try:
            from desktop_env.desktop_env import DesktopEnv
        except Exception as error:  # The upstream optional dependency stack is host-owned.
            raise OsWorldProviderUnavailable("osworld_runtime_dependencies_unavailable") from error
        return DesktopEnv(
            provider_name=self.settings.provider_name,
            region=self.settings.region,
            path_to_vm=self.settings.path_to_vm,
            action_space="pyautogui",
            screen_size=(self.settings.screen_width, self.settings.screen_height),
            headless=self.settings.headless,
            require_a11y_tree=False,
            os_type=self.settings.os_type,
            enable_proxy=self.settings.enable_proxy,
        )

    def _request_action(self, endpoint: DriverEndpoint, *, harness: str, instruction: str, screenshot: bytes,
                        recent_actions: Sequence[str]) -> tuple[str, str]:
        image = "data:image/png;base64," + base64.b64encode(screenshot).decode("ascii")
        system = (
            "You control an Ubuntu desktop for one OSWorld task. Follow the target harness below. "
            "Return exactly one JSON object and no prose. Allowed schemas are: "
            "{\"action\":\"click|double_click|right_click\",\"x\":int,\"y\":int}; "
            "{\"action\":\"drag\",\"x1\":int,\"y1\":int,\"x2\":int,\"y2\":int}; "
            "{\"action\":\"type\",\"text\":string}; {\"action\":\"press\",\"key\":string,\"presses\":int}; "
            "{\"action\":\"hotkey\",\"keys\":[string]}; {\"action\":\"scroll\",\"clicks\":int}; "
            "or {\"action\":\"wait|done|fail\"}. Never emit shell or Python code.\n\n"
            "TARGET HARNESS:\n" + harness
        )
        history = ", ".join(recent_actions[-6:]) if recent_actions else "none"
        payload = {
            "model": endpoint.model,
            "max_tokens": self.settings.model_max_tokens,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "text", "text": "Task instruction:\n" + instruction + "\nRecent action kinds: " + history},
                    {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
                ]},
            ],
        }
        request = Request(endpoint.base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
                          headers={"Authorization": "Bearer " + endpoint.api_key, "Content-Type": "application/json", "Accept": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=min(endpoint.timeout_s, self.settings.model_timeout_s)) as response:
                value = json.loads(response.read().decode("utf-8"))
            text = value["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("content is not text")
        except (HTTPError, URLError, OSError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ModelRequestFailure("model_request_failed") from error
        action = _extract_json(text)
        return _action_to_command(action, width=self.settings.screen_width, height=self.settings.screen_height)

    def _task_payload(self, task: TaskSpec) -> dict[str, object]:
        path = self.source_root / task.task_path
        raw = path.read_bytes()
        if _sha256_bytes(raw) != task.sha256:
            raise ValueError("OSWorld source task changed after evaluator preparation")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("OSWorld source task is not an object")
        _validate_task_metadata(value, task_id=task.task_id)
        return value

    def evaluate(self, harness_path: str | Path, tasks: Sequence[TaskSpec], endpoint: DriverEndpoint) -> list[TaskResult]:
        harness_path = Path(harness_path).resolve()
        harness = _harness_prompt(harness_path)
        environment = self._desktop_env()
        results: list[TaskResult] = []
        try:
            for task in tasks:
                started = time.monotonic()
                steps, error, score, scored = 0, None, 0.0, False
                try:
                    payload = self._task_payload(task)
                    observation = environment.reset(payload)
                    actions: list[str] = []
                    for _ in range(self.settings.max_steps):
                        if time.monotonic() - started >= self.settings.task_timeout_s:
                            error = "task_timeout"
                            break
                        screenshot = observation.get("screenshot") if isinstance(observation, Mapping) else None
                        if not isinstance(screenshot, (bytes, bytearray)):
                            raise OsWorldRunnerError("screenshot_unavailable")
                        command, action_name = self._request_action(endpoint, harness=harness,
                            instruction=str(payload["instruction"]), screenshot=bytes(screenshot), recent_actions=actions)
                        actions.append(action_name)
                        observation, _, done, _ = environment.step(command, pause=self.settings.action_pause_s)
                        steps += 1
                        if done:
                            break
                    if error is None:
                        raw_score = environment.evaluate()
                        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                            raise OsWorldRunnerError("invalid_evaluator_score")
                        score, scored = float(raw_score), True
                except ModelRequestFailure as failure:
                    error = str(failure)
                    try:
                        raw_score = environment.evaluate()
                        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
                            score, scored = float(raw_score), True
                    except Exception:
                        pass
                except OsWorldRunnerError as failure:
                    error = str(failure)
                except Exception:
                    error = "task_execution_failed"
                results.append(TaskResult(category=task.category, task_id=task.task_id, score=score, scored=scored,
                                          steps=steps, elapsed_s=round(time.monotonic() - started, 3), error=error))
        finally:
            try:
                environment.close()
            except Exception:
                pass
        return results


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
    "DriverEndpoint", "ModelRequestFailure", "OsWorldProviderUnavailable", "OsWorldRunnerError", "OsWorldVisualRunner",
    "RunnerSettings", "TASK_PROFILE_SCHEMA", "TARGET_RUNTIME", "TaskResult", "TaskSpec", "UPSTREAM_COMMIT",
    "UPSTREAM_REPOSITORY", "aggregate_task_results", "load_task_profile", "osworld_harness_manifest", "parse_task",
    "task_input_manifest", "validate_osworld_harness",
]
