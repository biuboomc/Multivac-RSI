"""One OSWorld task, run inside the evaluator's loop container on the unit.

The evaluator copies this file next to the pinned upstream ``desktop_env/``
tree into a nested container started from the env image (site value
``osworld_env_image``) and runs ``python3 unit_loop.py <request.json>`` once per
task. It imports only the standard library, upstream ``desktop_env`` and that
image's dependencies -- never ``multivac-rsi`` -- because it runs where the platform
does not.

* **The VM** runs in a sibling container that shares this container's network
  namespace, so its OSWorld server, Chrome and VLC ports are on ``localhost``.
  :class:`AttachedProvider` hands DesktopEnv that address instead of starting
  a VM itself: the evaluator owns the VM container and gives each task a fresh
  one, so a task never reverts a snapshot.
* **Actions** come from the target model through a loopback endpoint the
  evaluator started (its shared-file relay or its proxy), or -- for an
  evaluator smoke test with no model at all -- from a fixed scripted list.
* **Grading** is upstream ``DesktopEnv.evaluate()`` here, because its getters
  read files and state from the VM over the same ``localhost`` ports.

The single stdout line ``RSI_OSWORLD_RESULT {...}`` carries only structural
fields (score, executed-action count, action kinds, invalid-reply count, a
fixed error category, timings, and a bounded manifest of what upstream left in
this task's cache: relative path, size and digest, never contents).
Instructions, screenshots, model text and typed content stay in this
container unless the Host asks for a trajectory (``trajectory_dir``), which is
how a weights run gets training data at all; the Host decides per split whether
any of it may be read by an Agent, because a held-out split's trajectory names
tasks the Agent must not see. Otherwise they stay here, apart from an
explicitly requested first screenshot written to a
container path.
"""
from __future__ import annotations

import base64
import collections
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import re
import signal
import sys
import time
from typing import Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

RESULT_MARKER = "RSI_OSWORLD_RESULT "
ACTION_TYPES = frozenset({"click", "double_click", "right_click", "drag", "hotkey", "press", "scroll", "type",
                          "wait", "done", "fail"})
_KEY = re.compile(r"[a-z0-9_+\-]{1,32}\Z")
#: The upstream port layout of the OSWorld VM image: server, Chrome, VNC, VLC.
VM_PORTS = (5000, 9222, 8006, 8080)
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: Used only when a request names no limit; the evaluator passes the platform's.
_DEFAULT_SCREENSHOT_MAX_BYTES = 10 << 20
#: How many times a screenshot that fails the check is taken again.
SCREENSHOT_RETAKES = 2
SCREENSHOT_RETAKE_WAIT_S = 1.0
#: Bounds on the per-task artifact manifest: entries described, path length and
#: the size above which a file is listed without a digest.
MAX_ARTIFACTS = 64
MAX_ARTIFACT_PATH = 120
MAX_ARTIFACT_DIGEST_BYTES = 4 << 20


class ModelRequestFailure(RuntimeError):
    """The scoped target-model request failed without exposing provider text."""


class ModelResponseInvalid(ModelRequestFailure):
    """The reply could not be turned into allowed actions.

    Upstream OSWorld's ``PromptAgent`` (``mm_agents/agent.py``) and its driver
    ``lib_run_single.run_single_example`` never end a task on such a reply: the
    parser yields no action, nothing is executed, the step is spent and the
    model is asked again on the next step, up to ``max_steps``. The loop does
    the same, bounded additionally by ``max_invalid_replies`` when set.
    """


class LoopError(RuntimeError):
    """A stable, receipt-safe failure category."""


class ScreenshotInvalid(ModelRequestFailure):
    """The screenshot failed the check the model endpoint's bound would apply.

    Sending it would only be refused (and spend the step); the loop retakes it
    and, if it still fails, ends the task as a model failure would.
    """


def screenshot_problem(data: object, *, max_bytes: int) -> str | None:
    """Which check a screenshot fails, or None: what the endpoint's image bound checks for a PNG."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        return "empty"
    if not bytes(data).startswith(_PNG_SIGNATURE):
        return "signature"
    if len(data) > max_bytes:
        return "size"
    return None


def cache_artifacts(cache_dir: object, *, limit: int = MAX_ARTIFACTS,
                    max_digest_bytes: int = MAX_ARTIFACT_DIGEST_BYTES) -> dict[str, object]:
    """What upstream left in this task's cache, as bounded references.

    Upstream writes a task's downloaded setup files and the files its evaluator
    getters pull back out of the VM under ``cache_dir/<task id>/``. They are the
    only per-task files OSWorld produces here (``recording_update="off"`` starts
    no recording server and no a11y tree is requested), and they may hold task
    content, so only each file's relative path, size and digest are described --
    never its bytes. The cache lives in the unit and goes with it; the evaluator
    keeps this manifest, not the files.
    """
    root = Path(str(cache_dir)) if isinstance(cache_dir, (str, Path)) else None
    entries: list[dict[str, object]] = []
    count = 0
    total = 0
    try:
        paths = sorted(root.rglob("*")) if root is not None else []
    except OSError:
        paths = []
    for path in paths:
        try:
            if path.is_symlink() or not path.is_file():
                continue
            size = path.stat().st_size
        except OSError:
            continue
        count += 1
        total += size
        if len(entries) >= max(0, limit):
            continue
        entry: dict[str, object] = {"path": path.relative_to(root).as_posix()[:MAX_ARTIFACT_PATH], "bytes": size}
        if size <= max_digest_bytes:
            digest = _file_digest(path)
            if digest is not None:
                entry["sha256"] = digest
        entries.append(entry)
    return {"files": entries, "count": count, "bytes": total, "truncated": count > len(entries)}


def _file_digest(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def screenshot_facts(data: object, problem: str) -> dict[str, object]:
    """Receipt-safe facts about a refused screenshot: its length, first 8 bytes in hex, the failed check."""
    raw = bytes(data) if isinstance(data, (bytes, bytearray)) else b""
    return {"check": problem, "bytes": len(raw), "head": raw[:8].hex()}


# --------------------------------------------------------------- the actions
def _integer(value: object, label: str, lower: int, upper: int) -> int:
    if type(value) is not int or not lower <= value <= upper:
        raise ModelResponseInvalid("model_action_invalid_" + label)
    return value


def action_to_command(action: Mapping[str, object], *, width: int, height: int) -> tuple[str, str]:
    """A closed JSON action -> one pyautogui command string (or WAIT/DONE/FAIL)."""
    name = action.get("action")
    if not isinstance(name, str) or name not in ACTION_TYPES:
        raise ModelResponseInvalid("model_action_invalid_kind")
    if name in {"done", "fail", "wait"}:
        return {"done": "DONE", "fail": "FAIL", "wait": "WAIT"}[name], name
    if name in {"click", "double_click", "right_click"}:
        x, y = _integer(action.get("x"), "x", 0, width - 1), _integer(action.get("y"), "y", 0, height - 1)
        method = {"click": "click", "double_click": "doubleClick", "right_click": "rightClick"}[name]
        return "pyautogui." + method + "(" + str(x) + ", " + str(y) + ")", name
    if name == "drag":
        x1, y1 = _integer(action.get("x1"), "x1", 0, width - 1), _integer(action.get("y1"), "y1", 0, height - 1)
        x2, y2 = _integer(action.get("x2"), "x2", 0, width - 1), _integer(action.get("y2"), "y2", 0, height - 1)
        return ("pyautogui.moveTo(" + str(x1) + ", " + str(y1) + "); pyautogui.dragTo(" + str(x2) + ", " + str(y2)
                + ", duration=0.5)"), name
    if name == "type":
        text = action.get("text")
        if not isinstance(text, str) or not text or len(text) > 4096:
            raise ModelResponseInvalid("model_action_invalid_text")
        return "pyautogui.write(" + repr(text) + ", interval=0.01)", name
    if name == "press":
        key = action.get("key")
        # Upstream validates keys case-insensitively (``key.lower() in KEYBOARD_KEYS``)
        # and pyautogui lower-cases named keys itself.
        key = key.lower() if isinstance(key, str) else key
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise ModelResponseInvalid("model_action_invalid_key")
        presses = _integer(action.get("presses", 1), "presses", 1, 20)
        return "pyautogui.press(" + repr(key) + ", presses=" + str(presses) + ")", name
    if name == "hotkey":
        keys = action.get("keys")
        if isinstance(keys, list):
            keys = [key.lower() if isinstance(key, str) else key for key in keys]
        if (not isinstance(keys, list) or not 1 <= len(keys) <= 4
                or any(not isinstance(key, str) or not _KEY.fullmatch(key) for key in keys)):
            raise ModelResponseInvalid("model_action_invalid_hotkey")
        return "pyautogui.hotkey(" + ", ".join(repr(key) for key in keys) + ")", name
    if name == "scroll":
        clicks = _integer(action.get("clicks"), "clicks", -20, 20)
        if clicks == 0:
            raise ModelResponseInvalid("model_action_invalid_scroll")
        return "pyautogui.scroll(" + str(clicks) + ")", name
    raise ModelResponseInvalid("model_action_invalid_kind")


_SPECIAL_REPLIES = {"WAIT": "wait", "DONE": "done", "FAIL": "fail"}
_JSON_FENCE = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_PLAIN_FENCE = re.compile(r"```\s*(.*?)\s*```", re.DOTALL)


def extract_actions(text: str) -> list[dict[str, object]]:
    """The reply's actions, read the way upstream ``parse_actions_from_string`` reads them.

    Upstream (``mm_agents/agent.py``, the JSON action space): a bare ``WAIT``,
    ``DONE`` or ``FAIL``; otherwise every ```json fenced block anywhere in the
    reply, prose around them allowed, one action each; otherwise every plain
    ``` block; otherwise the whole reply as one JSON value. Fence tag case and
    the whitespace after a fence are not required here (the previous parser
    accepted both). Two bare objects back to back are not JSON upstream either.
    """
    stripped = text.strip()
    if stripped in _SPECIAL_REPLIES:
        return [{"action": _SPECIAL_REPLIES[stripped]}]
    blocks = _JSON_FENCE.findall(text) or _PLAIN_FENCE.findall(text)
    try:
        values = [json.loads(block) for block in blocks] if blocks else [json.loads(stripped)]
    except ValueError as error:
        raise ModelResponseInvalid("model_response_invalid") from error
    if not values or any(not isinstance(value, dict) for value in values):
        raise ModelResponseInvalid("model_response_invalid")
    return values


def system_prompt(harness: str) -> str:
    return (
        "You control an Ubuntu desktop for one OSWorld task. Follow the target harness below. "
        "Return exactly one JSON object and no prose. Allowed schemas are: "
        "{\"action\":\"click|double_click|right_click\",\"x\":int,\"y\":int}; "
        "{\"action\":\"drag\",\"x1\":int,\"y1\":int,\"x2\":int,\"y2\":int}; "
        "{\"action\":\"type\",\"text\":string}; {\"action\":\"press\",\"key\":string,\"presses\":int}; "
        "{\"action\":\"hotkey\",\"keys\":[string]}; {\"action\":\"scroll\",\"clicks\":int}; "
        "or {\"action\":\"wait|done|fail\"}. Never emit shell or Python code.\n\n"
        "TARGET HARNESS:\n" + harness
    )


def _current_user_text(instruction: str, recent_actions: Sequence[str]) -> str:
    history = ", ".join(recent_actions[-6:]) if recent_actions else "none"
    return "Task instruction:\n" + instruction + "\nRecent action kinds: " + history


def render_step_messages(*, harness: str, instruction: str, recent_actions: Sequence[str],
                         screenshot_name: str,
                         past_steps: Sequence[tuple[str, str]] = ()) -> tuple[str, str, list[dict[str, object]], list[str]]:
    """Build the non-secret rendered prompt structure matching :func:`request_action`.

    Image entries reference local trajectory PNG filenames (``step-NNN.png``)
    rather than base64 data URLs so exported trajectory records stay compact
    and directly usable as multimodal training data.
    """
    sys_text = system_prompt(harness)
    user_text = _current_user_text(instruction, recent_actions)
    messages: list[dict[str, object]] = [{"role": "system", "content": sys_text}]
    images: list[str] = []
    for index, (past_shot_name, past_reply) in enumerate(past_steps, start=1):
        messages.append({"role": "user", "content": [
            {"type": "text", "text": "Screenshot before earlier step " + str(index) + ":"},
            {"type": "image", "image": past_shot_name}]})
        messages.append({"role": "assistant", "content": past_reply})
        images.append(past_shot_name)
    messages.append({"role": "user", "content": [
        {"type": "text", "text": user_text},
        {"type": "image", "image": screenshot_name}]})
    images.append(screenshot_name)
    return sys_text, user_text, messages, images


#: A trajectory is the only place a weights run can get training data from:
#: the target's own prompts and replies. Nothing else in this loop leaves the
#: unit, so this is written only when the Host asks for it, and the Host decides
#: per split where -- if anywhere -- a copy may be read by an Agent. A held-out
#: split's trajectory names tasks the Agent must not see.
TRAJECTORY_SCHEMA = "multivac_rsi.osworld.trajectory.v1"

#: Bounds, so one task cannot fill the unit's disk or the run directory. A step
#: is a 1920x1080 PNG plus a little text; 60 steps is above max_steps for every
#: shipped profile.
MAX_TRAJECTORY_STEPS = 60
MAX_TRAJECTORY_BYTES = 256 * 1024 * 1024
TRAJECTORY_VIDEO_FILE = "trajectory.mp4"
MAX_TRAJECTORY_VIDEO_BYTES = 32 * 1024 * 1024
DEFAULT_VIDEO_FPS = 1.0
DEFAULT_VIDEO_TIMEOUT_S = 30.0


def _is_valid_mp4_header(path: Path) -> bool:
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb") as handle:
            header = handle.read(12)
        return len(header) >= 12 and header[4:8] == b"ftyp"
    except OSError:
        return False


class TrajectoryWriter:
    """One directory per task: a step's screenshot, its prompt and its reply.

    The reply is written before it is parsed, so a reply that yields no legal
    action is in the trajectory too -- for a weights run those are exactly the
    steps worth training away from.
    """

    def __init__(self, root: object, *, max_steps: int = MAX_TRAJECTORY_STEPS,
                 max_bytes: int = MAX_TRAJECTORY_BYTES):
        self.root = Path(str(root))
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_steps, self.max_bytes = int(max_steps), int(max_bytes)
        self.steps = 0
        self.bytes = 0
        self.truncated = False
        self.video_written = False

    def step(self, *, instruction: str, harness: str, recent_actions: Sequence[str],
             screenshot: bytes, reply: str, past_replies: Sequence[str] | None = None) -> None:
        if self.steps >= self.max_steps or self.bytes >= self.max_bytes:
            self.truncated = True
            return
        index = self.steps
        name = "step-%03d" % index
        shot = self.root / (name + ".png")
        past_list = list(past_replies or ())
        if len(past_list) > index:
            past_list = past_list[-index:] if index > 0 else []
        start_index = index - len(past_list)
        past_steps = [("step-%03d.png" % (start_index + offset), past_reply)
                      for offset, past_reply in enumerate(past_list)]
        sys_text, user_text, rendered_messages, image_names = render_step_messages(
            harness=harness, instruction=instruction, recent_actions=recent_actions,
            screenshot_name=shot.name, past_steps=past_steps)
        try:
            shot.write_bytes(bytes(screenshot))
            document = {
                "schema": TRAJECTORY_SCHEMA, "step": index,
                "instruction": instruction, "harness": harness,
                "recent_action_kinds": list(recent_actions[-6:]),
                "screenshot": shot.name, "screenshot_bytes": len(screenshot),
                "reply": reply,
                "system_prompt": sys_text,
                "user_prompt": user_text,
                "messages": rendered_messages,
                "images": image_names,
            }
            text = json.dumps(document, ensure_ascii=False, sort_keys=True)
            (self.root / (name + ".json")).write_text(text, encoding="utf-8")
        except OSError:
            # A trajectory is never worth failing a scored task for.
            self.truncated = True
            return
        self.steps += 1
        self.bytes += len(screenshot) + len(text.encode("utf-8"))

    def finalize_video(self, *, fps: float = DEFAULT_VIDEO_FPS,
                       max_bytes: int = MAX_TRAJECTORY_VIDEO_BYTES,
                       timeout_s: float = DEFAULT_VIDEO_TIMEOUT_S,
                       ffmpeg_bin: str = "ffmpeg") -> bool:
        """Stitch ``step-NNN.png`` screenshots into a bounded H.264 ``trajectory.mp4``.

        Best-effort and strictly non-fatal: never fails a scored task, always runs
        ``ffmpeg`` with ``shell=False``, ``-nostdin``, and an explicit timeout,
        and unlinks any temporary or partial output that fails ``ftyp`` header
        validation or exceeds ``max_bytes`` / ``self.max_bytes``.
        """
        if self.steps < 1 or fps <= 0 or max_bytes <= 0 or timeout_s <= 0:
            return False
        if not (self.root / "step-000.png").is_file():
            return False
        ffmpeg_exe = ffmpeg_bin if "/" in ffmpeg_bin else shutil.which(ffmpeg_bin)
        if not ffmpeg_exe or not Path(ffmpeg_exe).is_file():
            return False
        target = self.root / TRAJECTORY_VIDEO_FILE
        tmp = self.root / ".trajectory.tmp.mp4"
        for stale in (tmp, target):
            try:
                if stale.is_symlink() or stale.exists():
                    stale.unlink()
            except OSError:
                return False
        argv = [
            ffmpeg_exe, "-nostdin", "-y", "-loglevel", "error",
            "-framerate", str(float(fps)),
            "-start_number", "0",
            "-i", str(self.root / "step-%03d.png"),
            "-vf", "scale=1280:-2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-f", "mp4", str(tmp),
        ]
        try:
            proc = subprocess.run(
                argv,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=float(timeout_s),
                check=False,
            )
            if proc.returncode != 0 or tmp.is_symlink() or not tmp.is_file():
                return False
            size = tmp.stat().st_size
            if size < 12 or size > int(max_bytes) or self.bytes + size > self.max_bytes:
                return False
            if not _is_valid_mp4_header(tmp):
                return False
            os.replace(tmp, target)
            self.bytes += size
            self.video_written = True
            return True
        except (OSError, subprocess.SubprocessError):
            return False
        finally:
            try:
                if tmp.is_symlink() or tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    def facts(self) -> dict[str, object]:
        """Receipt-safe: counts and bytes, never a prompt or a reply."""
        return {"steps": self.steps, "bytes": self.bytes, "truncated": self.truncated}


def _image_url(screenshot: bytes) -> dict[str, object]:
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64,"
                                 + base64.b64encode(screenshot).decode("ascii"), "detail": "high"}}


def request_action(model: Mapping[str, object], *, harness: str, instruction: str, screenshot: bytes,
                   recent_actions: Sequence[str], max_tokens: int, width: int, height: int,
                   timeout_s: float, sampling: Mapping[str, object] | None = None,
                   past=None, tally: dict | None = None,
                   trajectory: "TrajectoryWriter | None" = None) -> list[tuple[str, str]]:
    """Ask the target model for the next actions through the evaluator's loopback endpoint.

    Every action is validated before any runs, so an invalid one spends the
    step without half-executing the reply.

    ``past`` is the bounded deque of earlier (screenshot, reply) pairs, which
    this function reads to build the request and then appends this step to --
    the loop owns its length through the deque's ``maxlen``, so a zero-length
    one keeps no history and the request looks exactly as it did before this
    option existed. Each pair becomes a user turn holding that screenshot and
    the assistant turn that answered it; the instruction is not repeated in
    them, since it is in the final turn where the target is being asked, so the
    cost of history is one image per pair.

    The reply is appended whether or not it parses, which is upstream's
    behaviour: the target sees what it actually said.

    ``sampling`` is the request's sampling fields. Absent, it is greedy, which
    is what this loop used to hard-code.

    ``tally`` collects the server's own token counts: the largest prompt any
    step of this task sent and the completion tokens it all produced. With
    three screenshots of history in every request, whether the context fits is
    a measured quantity rather than an estimate, and it is the first thing to
    look at when a round of a context-hungry arm fails.
    """
    prior_replies = [past_reply for _, past_reply in (past or ())]
    messages: list[dict[str, object]] = [{"role": "system", "content": system_prompt(harness)}]
    for index, (past_shot, past_reply) in enumerate(past or (), start=1):
        messages.append({"role": "user", "content": [
            {"type": "text", "text": "Screenshot before earlier step " + str(index) + ":"},
            _image_url(past_shot)]})
        messages.append({"role": "assistant", "content": past_reply})
    messages.append({"role": "user", "content": [
        {"type": "text", "text": _current_user_text(instruction, recent_actions)},
        _image_url(screenshot)]})
    payload = {
        "model": model["model"], "max_tokens": max_tokens,
        **dict(sampling or {"temperature": 0}),
        "messages": messages,
    }
    request = Request(str(model["base_url"]).rstrip("/") + "/chat/completions",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Authorization": "Bearer " + str(model["api_key"]),
                               "Content-Type": "application/json", "Accept": "application/json"}, method="POST")
    try:
        # The endpoint is loopback or the evaluator's own proxy: never an inherited HTTP proxy.
        with build_opener(ProxyHandler({})).open(request, timeout=timeout_s) as response:
            value = json.loads(response.read().decode("utf-8"))
        if tally is not None:
            usage = value.get("usage")
            if isinstance(usage, Mapping):
                for name, key in (("prompt_tokens_peak", "prompt_tokens"),
                                  ("completion_tokens_total", "completion_tokens")):
                    seen = usage.get(key)
                    if type(seen) is int and seen >= 0:
                        tally[name] = (max(tally.get(name, 0), seen) if name.endswith("peak")
                                       else tally.get(name, 0) + seen)
        text = value["choices"][0]["message"]["content"]
        if not isinstance(text, str):
            raise ValueError("content is not text")
    except (HTTPError, URLError, OSError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as error:
        raise ModelRequestFailure("model_request_failed") from error
    if past is not None:
        # Before parsing, for the same reason the trajectory is written here:
        # what the target said is what the next request should show it, legal
        # action or not. The deque's maxlen does the trimming.
        past.append((screenshot, text))
    if trajectory is not None:
        # Before parsing: a reply that yields no legal action is a step a
        # weights run wants in its data, and ``extract_actions`` can raise.
        trajectory.step(instruction=instruction, harness=harness, recent_actions=recent_actions,
                        screenshot=screenshot, reply=text, past_replies=prior_replies)
    return [action_to_command(action, width=width, height=height) for action in extract_actions(text)]


# ------------------------------------------------------------- the provider
class AttachedManager:
    """DesktopEnv's VM manager for a VM it did not start: nothing to register."""

    def get_vm_path(self, *args, **kwargs):
        return "attached"

    def add_vm(self, *args, **kwargs):
        return None

    def delete_vm(self, *args, **kwargs):
        return None

    def occupy_vm(self, *args, **kwargs):
        return None


class AttachedProvider:
    """DesktopEnv's provider for the sibling VM container on ``localhost``."""

    def __init__(self, *, ready_timeout_s: float, host: str = "localhost"):
        self.ready_timeout_s = float(ready_timeout_s)
        self.host = host
        self.ready_after_s: float | None = None

    def start_emulator(self, path_to_vm, headless, os_type):
        started = time.monotonic()
        opener = build_opener(ProxyHandler({}))
        url = "http://" + self.host + ":" + str(VM_PORTS[0]) + "/screenshot"
        while time.monotonic() - started < self.ready_timeout_s:
            try:
                with opener.open(url, timeout=10) as response:
                    if response.status == 200:
                        self.ready_after_s = round(time.monotonic() - started, 3)
                        return
            except (HTTPError, URLError, OSError, TimeoutError):
                pass
            time.sleep(1)
        raise LoopError("vm_not_ready")

    def get_ip_address(self, path_to_vm) -> str:
        return self.host + ":" + ":".join(str(port) for port in VM_PORTS)

    def save_state(self, path_to_vm, snapshot_name):
        raise NotImplementedError("the evaluator gives each task a fresh VM container")

    def revert_to_snapshot(self, path_to_vm, snapshot_name):
        raise LoopError("vm_reuse_refused")

    def stop_emulator(self, path_to_vm, *args, **kwargs):
        # The evaluator removes the VM container; this loop never owned it.
        return None


# --------------------------------------------------------------------- loop
def _request(path: str) -> dict[str, object]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LoopError("request_invalid")
    return value


def _scripted(actions: object, *, width: int, height: int) -> list[tuple[str, str]]:
    if not isinstance(actions, list) or not actions or len(actions) > 50:
        raise LoopError("scripted_actions_invalid")
    try:
        return [action_to_command(item, width=width, height=height) for item in actions]
    except ModelRequestFailure as error:
        raise LoopError("scripted_actions_invalid") from error


#: Where the guest's shells and pip read the egress proxy (upstream's own
#: ``_proxy_setup`` exports the same variables from ``~/.bashrc``).
_GUEST_PROXY_SCRIPT = """set -e
{exports}
grep -q '^# rsi-egress' ~/.bashrc 2>/dev/null || {{ echo '# rsi-egress'; cat <<'RSI_EOF'
{exports}
RSI_EOF
}} >> ~/.bashrc
mkdir -p ~/.config/pip
printf '[global]\\nproxy = %s\\n' "$https_proxy" > ~/.config/pip/pip.conf
python3 - <<'RSI_EOF'
import urllib.request
try:
    print("RSI_GUEST_EGRESS", urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=20).status)
except Exception as error:
    print("RSI_GUEST_EGRESS", 0)
RSI_EOF
"""


def guest_execute(environment, script: str, *, timeout_s: float = 90.0) -> str:
    """Run ``bash -c script`` as the guest user through the VM server's ``/execute``; its output.

    ``/execute`` is the endpoint every upstream setup step uses. The image's
    ``/run_bash_script`` answered 500 on the pinned VM (run 20261115d).
    """
    server = str(getattr(environment.controller, "http_server"))
    body = json.dumps({"command": ["bash", "-c", script], "shell": False}).encode("utf-8")
    request = Request(server + "/execute", data=body, headers={"Content-Type": "application/json"}, method="POST")
    # The VM server is on the loop's loopback: never through any proxy.
    with build_opener(ProxyHandler({})).open(request, timeout=timeout_s) as response:
        value = json.loads(response.read().decode("utf-8"))
    return str(value.get("output") or "") if isinstance(value, dict) else ""


def configure_guest_proxy(environment, variables: Mapping[str, str]) -> float:
    """Give the guest's shells and pip the egress proxy; the HTTP status a probe got through it (0 = none)."""
    exports = "\n".join("export " + name + "=" + _shell_quote(value) for name, value in sorted(variables.items()))
    try:
        output = guest_execute(environment, _GUEST_PROXY_SCRIPT.format(exports=exports))
    except Exception:
        return 0.0
    match = re.search(r"RSI_GUEST_EGRESS (\d+)", output)
    return float(match.group(1)) if match else 0.0


def _shell_quote(value: str) -> str:
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


class _SetupTimeout(Exception):
    """The task's own setup ran past the task's deadline."""


@contextlib.contextmanager
def _bounded(seconds: float):
    """Bound one blocking call by the task's remaining time.

    Measured on 2026-11-19: an OSWorld task whose ``reset`` hangs -- upstream
    setup that downloads, opens an application, or waits on a guest service --
    ran 1600 s before failing, with ``task_timeout_s`` at 900. The deadline was
    only read in the step loop, so nothing between attaching to the VM and the
    first screenshot was bounded by it; what finally ended the task was the
    Host's exec bound, ``vm_ready_timeout_s + task_timeout_s + 600``. Thirty
    such tasks in one arm is most of a day spent on nothing.

    ``SIGALRM`` rather than a thread, because the call being bounded is deep in
    upstream's own code and there is nothing to cancel: this loop is a
    standalone script in its own container, on its main thread, and the process
    ends with the task.
    """
    remaining = max(1, int(seconds))
    previous = signal.getsignal(signal.SIGALRM)

    def fire(signum, frame):
        raise _SetupTimeout()

    signal.signal(signal.SIGALRM, fire)
    signal.alarm(remaining)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _score(environment) -> float:
    raw = environment.evaluate()
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise LoopError("invalid_evaluator_score")
    return float(raw)


def run(request: Mapping[str, object]) -> dict[str, object]:
    started = time.monotonic()
    width, height = int(request["screen_width"]), int(request["screen_height"])
    max_steps, pause = int(request["max_steps"]), float(request["action_pause_s"])
    deadline = started + float(request["task_timeout_s"])
    task = json.loads(Path(str(request["task_path"])).read_text(encoding="utf-8"))
    harness = str(request.get("harness", ""))
    model = request.get("model")
    scripted = (_scripted(request["scripted_actions"], width=width, height=height)
                if request.get("scripted_actions") is not None else None)
    if (model is None) == (scripted is None):
        raise LoopError("request_needs_model_or_script")
    timings: dict[str, float] = {}
    result: dict[str, object] = {"score": 0.0, "scored": False, "steps": 0, "invalid_replies": 0, "error": None,
                                 "timings": timings, "action_kinds": {}, "artifacts": None,
                                 "tokens": {}}
    actions: list[str] = []
    #: The server's own token counts for this task, reported with the result.
    tokens: dict[str, int] = {}
    invalid_limit = request.get("max_invalid_replies")
    limits = request.get("screenshot_limits") or {}
    trajectory = (TrajectoryWriter(request["trajectory_dir"],
                                   max_steps=int(request.get("trajectory_max_steps")
                                                 or MAX_TRAJECTORY_STEPS),
                                   max_bytes=int(request.get("trajectory_max_bytes")
                                                 or MAX_TRAJECTORY_BYTES))
                  if request.get("trajectory_dir") else None)
    max_bytes = int(limits.get("max_bytes", _DEFAULT_SCREENSHOT_MAX_BYTES))

    sys.path.insert(0, str(request["source_root"]))
    try:
        import desktop_env.desktop_env as upstream
    except Exception as error:
        raise LoopError("osworld_runtime_dependencies_unavailable") from error
    provider = AttachedProvider(ready_timeout_s=float(request["vm_ready_timeout_s"]))
    # DesktopEnv builds its provider through this module-level factory.
    upstream.create_vm_manager_and_provider = lambda *args, **kwargs: (AttachedManager(), provider)
    timings["import_s"] = round(time.monotonic() - started, 3)
    try:
        environment = upstream.DesktopEnv(
            provider_name="docker", path_to_vm="attached", action_space="pyautogui",
            cache_dir=str(request["cache_dir"]), screen_size=(width, height), headless=True,
            require_a11y_tree=False, os_type="Ubuntu", enable_proxy=False, recording_update="off")
    except LoopError:
        raise
    except Exception as error:
        raise LoopError("vm_attach_failed") from error
    timings["vm_ready_s"] = provider.ready_after_s if provider.ready_after_s is not None else -1.0
    timings["attach_s"] = round(time.monotonic() - started, 3)
    try:
        guest_proxy = request.get("guest_proxy")
        if guest_proxy:
            timings["guest_egress_status"] = configure_guest_proxy(environment, guest_proxy)
        try:
            # Its own bound, not the task's: see ``RunnerSettings``.
            with _bounded(min(deadline - time.monotonic(),
                              float(request.get("task_setup_timeout_s") or 300))):
                observation = environment.reset(task)
        except _SetupTimeout as error:
            # Its own category: a setup that ran out of time is a different
            # fact about the task from a setup that raised, and a round reading
            # error rates should be able to tell them apart.
            raise LoopError("task_setup_timeout") from error
        except Exception as error:
            raise LoopError("task_setup_failed") from error
        timings["reset_s"] = round(time.monotonic() - started, 3)
        first = True
        # Upstream's ``max_trajectory_length``: the request carries this many
        # earlier screenshots and the replies that answered them. maxlen does
        # the trimming, and 0 keeps none -- the behaviour before the option.
        past = collections.deque(maxlen=max(0, int(request.get("history_steps") or 0)))
        try:
            for index in range(max_steps if scripted is None else len(scripted)):
                if time.monotonic() >= deadline:
                    result["error"] = "task_timeout"
                    break
                screenshot = observation.get("screenshot") if isinstance(observation, Mapping) else None
                if not isinstance(screenshot, (bytes, bytearray)):
                    raise LoopError("screenshot_unavailable")
                if first:
                    timings["first_screenshot_s"] = round(time.monotonic() - started, 3)
                    if request.get("screenshot_path"):
                        Path(str(request["screenshot_path"])).write_bytes(bytes(screenshot))
                    first = False
                if scripted is not None:
                    commands = [scripted[index]]
                else:
                    screenshot = checked_screenshot(environment, screenshot, max_bytes=max_bytes, result=result)
                    try:
                        commands = request_action(
                            model, harness=harness, instruction=str(task["instruction"]),
                            screenshot=bytes(screenshot), recent_actions=actions,
                            max_tokens=int(request["model_max_tokens"]), width=width, height=height,
                            timeout_s=min(float(model["timeout_s"]), max(1.0, deadline - time.monotonic())),
                            sampling=request.get("sampling"), past=past, tally=tokens,
                            trajectory=trajectory)
                    except ModelResponseInvalid:
                        # Upstream: no action, the step is spent, ask again.
                        result["invalid_replies"] = int(result["invalid_replies"]) + 1
                        actions.append("invalid")
                        if invalid_limit is not None and int(result["invalid_replies"]) > int(invalid_limit):
                            raise
                        continue
                done = False
                for command, kind in commands:
                    if time.monotonic() >= deadline:
                        result["error"] = "task_timeout"
                        break
                    actions.append(kind)
                    observation, _, done, _ = environment.step(command, pause=pause)
                    result["steps"] = int(result["steps"]) + 1
                    if done:
                        break
                if done or result["error"] is not None:
                    break
            timings["actions_s"] = round(time.monotonic() - started, 3)
            result["tokens"] = dict(tokens)
            result["tokens"] = dict(tokens)
            result["tokens"] = dict(tokens)
            if result["error"] is None:
                result["score"], result["scored"] = _score(environment), True
        except ModelRequestFailure as failure:
            result["error"] = str(failure)
            try:
                result["score"], result["scored"] = _score(environment), True
            except Exception:
                pass
        timings["evaluated_s"] = round(time.monotonic() - started, 3)
    except LoopError as error:
        result["error"] = str(error)
    except Exception:
        result["error"] = "task_execution_failed"
    finally:
        # Attribution facts, never a reason to lose a score: a cache that cannot
        # be described leaves an empty manifest and the result stands.
        result["action_kinds"] = {kind: actions.count(kind) for kind in sorted(set(actions))}
        if trajectory is not None:
            try:
                trajectory.finalize_video()
            except Exception:
                pass
        try:
            result["artifacts"] = cache_artifacts(request.get("cache_dir"))
            if trajectory is not None:
                result["trajectory"] = trajectory.facts()
        except Exception:
            result["artifacts"] = {"files": [], "count": 0, "bytes": 0, "truncated": False}
        try:
            environment.close()
        except Exception:
            pass
    return result


def checked_screenshot(environment, screenshot, *, max_bytes: int, result: dict,
                       retakes: int = SCREENSHOT_RETAKES) -> bytes:
    """The screenshot, or a retaken one, that passes :func:`screenshot_problem`.

    A screenshot the endpoint would refuse is taken again from the VM up to
    ``retakes`` times. If none passes, ``result["screenshot_invalid"]`` records
    the last one's facts and :class:`ScreenshotInvalid` ends the task before
    any model call.
    """
    problem = screenshot_problem(screenshot, max_bytes=max_bytes)
    for _ in range(retakes):
        if problem is None:
            break
        time.sleep(SCREENSHOT_RETAKE_WAIT_S)
        try:
            screenshot = environment.controller.get_screenshot()
        except Exception:
            screenshot = None
        problem = screenshot_problem(screenshot, max_bytes=max_bytes)
    if problem is not None:
        result["screenshot_invalid"] = screenshot_facts(screenshot, problem)
        raise ScreenshotInvalid("screenshot_invalid")
    return bytes(screenshot)


def main(argv: Sequence[str]) -> int:
    if len(argv) != 2:
        print("usage: unit_loop.py <request.json>", file=sys.stderr)
        return 2
    try:
        result = run(_request(argv[1]))
    except LoopError as error:
        result = {"score": 0.0, "scored": False, "steps": 0, "invalid_replies": 0, "error": str(error), "timings": {}}
    except Exception:
        result = {"score": 0.0, "scored": False, "steps": 0, "invalid_replies": 0, "error": "task_execution_failed",
                  "timings": {}}
    print(RESULT_MARKER + json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
