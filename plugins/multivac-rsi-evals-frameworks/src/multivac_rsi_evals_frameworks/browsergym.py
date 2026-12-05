r"""Host-only adapter for BrowserGym, the platform's first live environment.

Every other library in this catalog is scored by a call: a command runs, a
number comes back, the receipt is written. An environment is not a call. It
is a session -- reset, observe, act, observe again -- and the platform has
declared that shape since the beginning (``adapters.EnvironmentAdapter``, six
methods, carried into every evaluation runtime context) without one
implementation of it. ``Host.from_task_package`` has taken an
``evaluation_environment`` object all along and nothing has ever passed one.
This module is the first, so the things below are properties of the contract
meeting a real library for the first time, not of BrowserGym alone.

**The adapter never imports browsergym.** Playwright, chromium and the nine
browsergym packages live in the pinned image; this module speaks to a driver
running inside it. :data:`DRIVER_TEMPLATE` is that driver, byte for byte the
same every session, and :data:`DRIVER_SHA256` is its digest. Nothing a target
says is ever Python source.

**The transport is one JSON object per line, in each direction.** The platform
reaches a leased pod by running an argv over ssh, so stdin and stdout of that
argv are the only channel a session has; a port would need a route that a pod
does not have. ``command`` is that argv prefix and is empty when the driver
runs beside the Host.

**A command prefix decides how the interpreter call is quoted, and ssh is why.**
``subprocess`` hands an argv straight to the program, but ssh does not: it
joins what it is given with spaces and a shell on the far side splits the
result again. A driver passed as ``python -c <source>`` therefore arrives
mangled -- the source is many words, and its newlines and semicolons are the
remote shell's, not Python's. A prefix like ``docker run -i <image>``, on the
other hand, passes argv through untouched and would be broken by quoting. The
two cannot be told apart by looking, so ``command_quoting`` states which it
is: ``"argv"`` (the default, and the only correct answer with no prefix at
all) or ``"shell"``, which joins the interpreter call into one already-quoted
element. Getting this wrong is not a subtle failure -- nothing starts.

**An ssh session carries none of the image's ENV, so the driver's environment
is configuration.** Measured in the pushed digest on 2026-11-11: ``ssh`` into
the pod and ``env | grep -i playwright`` is empty, although the image sets
``PLAYWRIGHT_BROWSERS_PATH=/opt/pw`` and playwright cannot find chromium
without it. This is the same thing the TGI bridge found when its launcher
died for want of ``LD_LIBRARY_PATH``. ``env`` sets variables for the local
child -- which is ssh itself, not the driver -- so ``remote_env`` is a
separate field, rendered into the remote line, and available only under
shell quoting: a prefix that passes argv through has its own mechanism
(``docker run -e``) and this bridge will not guess which.

**An action is a string, and the contract passes a mapping.** BrowserGym's
``step`` takes one line of its own action-set language (``click('42')``),
while :class:`~multivac_rsi.adapters.EnvironmentAdapter` passes a mapping, because
a robot controller's action is not a string. So an action here is
``{"action": "click('42')"}`` and exactly that: a mapping with other keys is
refused rather than quietly ignored, since an ignored key is an action the
caller believes it took.

**An observation is not returned whole.** A reset gives fifteen keys, two of
which (``dom_object``, ``axtree_object``) are large nested structures and one
of which (``screenshot``) is an image array. ``observe`` goes into the
trajectory journal, so returning all of it would put megabytes per step into
the run record. A target names the keys it wants; the driver refuses a key the
observation does not carry, naming the ones it does, and refuses a key whose
value will not serialize, naming its type. Three keys are **derived** rather
than read -- ``axtree_txt`` and ``dom_txt`` are browsergym's own flatteners,
and ``screenshot_png`` writes a file and returns its path, size and digest
instead of its bytes.

**snapshot/restore is a replay, and says so.** The contract's two methods are
written for an environment that can be checkpointed. A live browser cannot:
playwright has no process snapshot, and neither browsergym nor gymnasium
offers one. What is reproducible is the task: ``reset(seed=...)`` followed by
the same actions in the same order. :meth:`snapshot` therefore returns the
seed and the action log, and :meth:`restore` resets and replays them. For a
deterministic task that is the same state; for a task whose page is live, or
whose model-driven content varies, it is not, and the snapshot says which task
and seed it belongs to so a restore into a different session is refused rather
than silently wrong. Nothing here claims a restored session is byte-identical
to the one snapshotted.

The image is ``examples/framework_images/pjlab_browsergym_existing.json``:
browsergym 0.14.3, playwright 1.44.0, gymnasium 1.4.0, chromium under
``/opt/pw``, pushed digest-pinned, with the distribution's own chromium
package kept because purging it takes ``libgobject-2.0.so.0`` with it.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shlex
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from multivac_rsi.config_snapshot import freeze_json, thaw_json

#: The wire contract between this adapter and the driver in the image.
PROTOCOL = "multivac_rsi.environment.stdio.v1"

#: Keys the driver computes rather than reads off the observation.
DERIVED_KEYS = ("axtree_txt", "dom_txt", "screenshot_png")

#: Configuration this bridge reads. Anything else is a configuration error,
#: so a misspelled key is a refusal and not a silently ignored setting.
_RUNTIME_FIELDS = frozenset({
    "adapter", "version", "dependencies", "python", "command", "fingerprint",
    "timeout_s", "env", "task", "task_kwargs", "headless", "observation_keys",
    "max_steps", "artifacts_dir", "command_quoting", "remote_env"})

#: How ``command`` passes the interpreter call on. See the module docstring.
QUOTING = ("argv", "shell")

_REFUSED = {
    "driver": "the driver is this module's own and is never configured: a target that could "
              "supply Python source would be running code the Host did not write",
    "code": "a target never carries Python source",
    "action_mapping": "browsergym's action set is chosen by the task id, and a mapping supplied "
                      "here would be Python",
    "env_class": "the environment is made by gymnasium from the task id, not by naming a class",
}


def _jsonable(value: object) -> bool:
    try:
        json.dumps(value)
    except Exception:
        return False
    return True


DRIVER_TEMPLATE = r"""
import hashlib, json, os, sys, traceback

PROTOCOL = "multivac_rsi.environment.stdio.v1"


def send(payload):
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def jsonable(value):
    try:
        json.dumps(value)
    except Exception:
        return False
    return True


class Session(object):
    def __init__(self):
        self.spec = None
        self.env = None
        self.obs = None
        self.steps = 0
        self.artifacts = None

    def op_hello(self, request):
        import importlib.metadata as md
        self.spec = dict(request.get("spec") or {})
        self.artifacts = self.spec.get("artifacts_dir")
        versions = {}
        for name in ("browsergym", "browsergym-core", "playwright", "gymnasium"):
            try:
                versions[name] = md.version(name)
            except Exception:
                versions[name] = None
        return {"protocol": PROTOCOL, "versions": versions, "pid": os.getpid()}

    def op_reset(self, request):
        import gymnasium
        import browsergym.core  # noqa: F401  -- importing registers the task ids
        if self.env is None:
            kwargs = dict(self.spec.get("task_kwargs") or {})
            kwargs["headless"] = bool(self.spec.get("headless", True))
            self.env = gymnasium.make(self.spec["task"], **kwargs)
        obs, info = self.env.reset(seed=request.get("seed"))
        self.obs = obs
        self.steps = 0
        return {"keys": sorted(obs), "info": {k: v for k, v in dict(info or {}).items() if jsonable(v)}}

    def op_act(self, request):
        if self.env is None:
            raise LookupError("act before reset: the environment has no episode")
        obs, reward, terminated, truncated, info = self.env.step(request["action"])
        self.obs = obs
        self.steps += 1
        return {"reward": float(reward), "terminated": bool(terminated),
                "truncated": bool(truncated), "steps": self.steps,
                "info": {k: v for k, v in dict(info or {}).items() if jsonable(v)}}

    def op_observe(self, request):
        if self.obs is None:
            raise LookupError("observe before reset: the environment has no episode")
        out = {}
        for key in request["keys"]:
            if key == "axtree_txt":
                from browsergym.utils.obs import flatten_axtree_to_str
                out[key] = flatten_axtree_to_str(self.obs["axtree_object"])
            elif key == "dom_txt":
                from browsergym.utils.obs import flatten_dom_to_str
                out[key] = flatten_dom_to_str(self.obs["dom_object"])
            elif key == "screenshot_png":
                out[key] = self.write_screenshot()
            elif key not in self.obs:
                raise KeyError("the observation has no key %r; it carries %s"
                               % (key, ", ".join(sorted(self.obs))))
            elif not jsonable(self.obs[key]):
                raise TypeError("observation key %r is a %s and does not serialize; ask for a "
                                "derived key instead" % (key, type(self.obs[key]).__name__))
            else:
                out[key] = self.obs[key]
        return out

    def write_screenshot(self):
        if not self.artifacts:
            raise LookupError("screenshot_png needs artifacts_dir, which the target did not set")
        from PIL import Image
        os.makedirs(self.artifacts, exist_ok=True)
        path = os.path.join(self.artifacts, "screenshot-%06d.png" % self.steps)
        Image.fromarray(self.obs["screenshot"]).save(path)
        with open(path, "rb") as handle:
            raw = handle.read()
        return {"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    def op_close(self, request):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.obs = None
        return {"closed": True}


def main():
    session = Session()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            handler = getattr(session, "op_" + str(request.get("op", "")), None)
            if handler is None:
                raise LookupError("unknown op %r" % request.get("op"))
            send({"ok": True, "result": handler(request)})
        except Exception as error:
            send({"ok": False, "kind": type(error).__name__, "error": str(error),
                  "traceback": traceback.format_exc()[-2000:]})
        if str(json.loads(line).get("op")) == "close":
            break


main()
"""

#: The digest of the driver above, recorded in every session's handshake.
DRIVER_SHA256 = hashlib.sha256(DRIVER_TEMPLATE.encode("utf-8")).hexdigest()


class BrowsergymEnvironmentError(RuntimeError):
    pass


class BrowsergymProtocolError(BrowsergymEnvironmentError):
    """The driver answered something this adapter cannot read."""


@dataclass
class BrowsergymEnvironmentAdapter:
    """One BrowserGym episode, driven over the stdio protocol above."""

    task: str
    python: str = "/usr/local/bin/python"
    command: tuple[str, ...] = ()
    command_quoting: str = "argv"
    remote_env: Mapping[str, str] = field(default_factory=dict)
    observation_keys: tuple[str, ...] = ("url", "last_action_error")
    task_kwargs: Mapping[str, object] = field(default_factory=dict)
    headless: bool = True
    timeout_s: int = 300
    max_steps: int | None = None
    artifacts_dir: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    fingerprint: str | None = None
    driver: str = DRIVER_TEMPLATE

    name = "browsergym"

    _process: subprocess.Popen | None = field(default=None, init=False, repr=False)
    _lines: "queue.Queue[str | None]" = field(default_factory=queue.Queue, init=False, repr=False)
    _reader: threading.Thread | None = field(default=None, init=False, repr=False)
    _handshake: dict[str, object] | None = field(default=None, init=False, repr=False)
    _seed: int | None = field(default=None, init=False, repr=False)
    _actions: list[str] = field(default_factory=list, init=False, repr=False)
    _episode: bool = field(default=False, init=False, repr=False)

    # -- configuration -----------------------------------------------------

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "BrowsergymEnvironmentAdapter":
        target = thaw_json(freeze_json(target))
        for name, why in _REFUSED.items():
            if name in target:
                raise ValueError(f"environment target may not set {name!r}: {why}")
        unknown = sorted(set(target) - _RUNTIME_FIELDS)
        if unknown:
            raise ValueError("unknown browsergym environment fields: " + ", ".join(unknown))
        task = str(target.get("task") or "").strip()
        if not task:
            raise ValueError("a browsergym environment names its gymnasium task id")
        keys = target.get("observation_keys")
        if keys is None:
            keys = cls.observation_keys
        if isinstance(keys, str) or not isinstance(keys, Sequence) or not keys:
            raise ValueError("observation_keys is a non-empty list of key names")
        keys = tuple(str(key) for key in keys)
        if len(set(keys)) != len(keys):
            raise ValueError("observation_keys repeats a key")
        if "screenshot" in keys:
            raise ValueError("ask for screenshot_png, which writes a file: the raw screenshot is "
                             "an image array and would go into the trajectory whole")
        command = target.get("command") or ()
        if isinstance(command, str) or not isinstance(command, Sequence):
            raise ValueError("command is a list of argv elements, placed before the interpreter")
        quoting = str(target.get("command_quoting") or "argv")
        if quoting not in QUOTING:
            raise ValueError("command_quoting is one of " + ", ".join(QUOTING))
        if quoting == "shell" and not command:
            raise ValueError("command_quoting 'shell' needs a command to quote for: with no "
                             "prefix the interpreter is executed directly and nothing re-parses it")
        task_kwargs = target.get("task_kwargs") or {}
        if not isinstance(task_kwargs, Mapping):
            raise ValueError("task_kwargs is a mapping")
        if "headless" in task_kwargs:
            raise ValueError("headless is its own field, so one place decides it")
        steps = target.get("max_steps")
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError("max_steps is a positive integer when it is set")
        timeout = target.get("timeout_s", cls.timeout_s)
        if type(timeout) is not int or timeout < 1:
            raise ValueError("timeout_s is a positive integer")
        environment = target.get("env") or {}
        remote = target.get("remote_env") or {}
        for name, mapping in (("env", environment), ("remote_env", remote)):
            if not isinstance(mapping, Mapping) or any(
                    type(k) is not str or type(v) is not str for k, v in mapping.items()):
                raise ValueError(f"{name} maps variable names to string values")
        if remote and quoting != "shell":
            raise ValueError("remote_env needs command_quoting 'shell': a prefix that passes "
                             "argv through has its own mechanism for the far side's environment "
                             "and this bridge will not guess which")
        return cls(
            task=task,
            python=str(target.get("python") or cls.python),
            command=tuple(str(part) for part in command),
            command_quoting=quoting,
            observation_keys=keys,
            task_kwargs=dict(task_kwargs),
            headless=bool(target.get("headless", True)),
            timeout_s=timeout,
            max_steps=steps,
            artifacts_dir=str(target["artifacts_dir"]) if target.get("artifacts_dir") else None,
            env=dict(environment),
            remote_env=dict(remote),
            fingerprint=str(target["fingerprint"]) if target.get("fingerprint") else None,
        )

    def spec(self) -> dict[str, object]:
        """What the driver is told. Never a credential, never Python."""
        return {"task": self.task, "task_kwargs": dict(self.task_kwargs),
                "headless": self.headless, "artifacts_dir": self.artifacts_dir}

    # -- session -----------------------------------------------------------

    def _start(self) -> None:
        if self._process is not None:
            return
        argv = self.argv()
        child_env = dict(os.environ)
        child_env.update(self.env)
        self._process = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=child_env)
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._handshake = self._request({"op": "hello", "spec": self.spec()})

    def argv(self) -> tuple[str, ...]:
        """What is executed. Public because the quoting is worth looking at."""
        invocation = (self.python, "-c", self.driver)
        if self.command_quoting == "shell":
            prefix = ()
            if self.remote_env:
                prefix = ("env", *(f"{name}={value}" for name, value
                                   in sorted(self.remote_env.items())))
            return (*self.command,
                    " ".join(shlex.quote(part) for part in (*prefix, *invocation)))
        return (*self.command, *invocation)

    def _pump(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _request(self, payload: Mapping[str, object]) -> dict[str, object]:
        process = self._process
        if process is None or process.stdin is None:
            raise BrowsergymEnvironmentError("the environment session is not running")
        process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        process.stdin.flush()
        try:
            line = self._lines.get(timeout=self.timeout_s)
        except queue.Empty:
            raise BrowsergymEnvironmentError(
                f"the environment did not answer {payload['op']!r} within {self.timeout_s}s"
            ) from None
        if line is None:
            raise BrowsergymEnvironmentError(
                f"the environment exited while answering {payload['op']!r}: " + self._stderr())
        try:
            answer = json.loads(line)
        except ValueError:
            raise BrowsergymProtocolError("the environment wrote a line that is not JSON") from None
        if not isinstance(answer, Mapping) or "ok" not in answer:
            raise BrowsergymProtocolError("the environment answered without an ok field")
        if not answer.get("ok"):
            raise BrowsergymEnvironmentError(
                f"{payload['op']}: {answer.get('kind') or 'error'}: {answer.get('error')}")
        result = answer.get("result")
        if not isinstance(result, Mapping):
            raise BrowsergymProtocolError("the environment answered without a result mapping")
        return dict(result)

    def _stderr(self) -> str:
        process = self._process
        if process is None or process.stderr is None:
            return "(no stderr)"
        try:
            return (process.stderr.read() or "(empty stderr)")[-2000:]
        except Exception:
            return "(stderr unreadable)"

    def handshake(self) -> Mapping[str, object]:
        """Versions read out of the image, plus the digest of the driver."""
        self._start()
        return {**dict(self._handshake or {}), "driver_sha256": DRIVER_SHA256,
                "task": self.task, "fingerprint": self.fingerprint}

    # -- the contract ------------------------------------------------------

    def reset(self, *, seed: int | None = None, state: Mapping[str, object] | None = None) -> object:
        if state is not None:
            raise ValueError("a browsergym episode starts from a seed, not from a state mapping; "
                             "restore() replays a snapshot taken from this adapter")
        self._start()
        result = self._request({"op": "reset", "seed": seed})
        self._seed = seed
        self._actions = []
        self._episode = True
        return result

    def observe(self) -> Mapping[str, object]:
        if not self._episode:
            raise BrowsergymEnvironmentError("observe before reset: there is no episode")
        return self._request({"op": "observe", "keys": list(self.observation_keys)})

    def act(self, action: Mapping[str, object]) -> object:
        if not self._episode:
            raise BrowsergymEnvironmentError("act before reset: there is no episode")
        if not isinstance(action, Mapping) or set(action) != {"action"}:
            raise ValueError("a browsergym action is {'action': \"<one line of its action set>\"}; "
                             "another key would be an action the caller believes it took")
        line = action["action"]
        if type(line) is not str or not line.strip():
            raise ValueError("a browsergym action is a non-empty string")
        if self.max_steps is not None and len(self._actions) >= self.max_steps:
            raise BrowsergymEnvironmentError(
                f"the episode has taken its {self.max_steps} configured steps")
        result = self._request({"op": "act", "action": line})
        self._actions.append(line)
        return result

    def snapshot(self) -> object:
        """The seed and the action log: a replay, not a process checkpoint."""
        if not self._episode:
            raise BrowsergymEnvironmentError("snapshot before reset: there is no episode")
        return {"protocol": PROTOCOL, "kind": "replay", "task": self.task,
                "seed": self._seed, "actions": tuple(self._actions),
                "driver_sha256": DRIVER_SHA256}

    def restore(self, snapshot: object) -> None:
        """Reset to the snapshot's seed and replay its actions, in order."""
        if not isinstance(snapshot, Mapping) or snapshot.get("kind") != "replay":
            raise ValueError("a browsergym snapshot is the mapping snapshot() returns")
        if snapshot.get("task") != self.task:
            raise ValueError(f"snapshot belongs to task {snapshot.get('task')!r}, not {self.task!r}")
        if snapshot.get("driver_sha256") != DRIVER_SHA256:
            raise ValueError("snapshot was taken with a different driver, so replaying it would "
                             "not reproduce the session it describes")
        actions = snapshot.get("actions") or ()
        if isinstance(actions, str) or not isinstance(actions, Sequence):
            raise ValueError("a browsergym snapshot's actions are a list")
        self.reset(seed=snapshot.get("seed"))
        for line in actions:
            self.act({"action": line})

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        try:
            self._request({"op": "close"})
        except BrowsergymEnvironmentError:
            pass
        try:
            if process.stdin is not None:
                process.stdin.close()
            process.wait(timeout=30)
        except Exception:
            process.kill()
        finally:
            self._process = None
            self._episode = False
            self._handshake = None


def create(target: Mapping[str, object]) -> BrowsergymEnvironmentAdapter:
    return BrowsergymEnvironmentAdapter.from_target(target)


def catalog_entry():
    from multivac_rsi.library_catalog import LibraryEntry

    return LibraryEntry(
        "eval",
        "browsergym",
        "ServiceNow/BrowserGym",
        "browser environments with environment-owned scoring",
        status="smoke_verified",
        entrypoint="registered:multivac_rsi.environments:browsergym",
        notes="0.14.3 locked to 182 hashed wheels against python@sha256:78387bc3, with"
              " all nine browsergym sub-packages, playwright 1.44.0 and gymnasium 1.4.0."
              " A real episode ran with no network at all: reset gave all fifteen"
              " observation keys including a screenshot, its own AXTree said"
              " `Not clicked`, click on the bid the environment itself assigned returned"
              " no action error, and the AXTree then said `Clicked once`. The wheels"
              " alone are not enough to do that -- the image needs a browser binary and"
              " chromium's runtime libraries"
              " (docs/evidence/2026-10-31-library-locks.json)"
              ". Such an image now exists and is pushed digest-pinned: the"
              " distribution's own chromium package supplies those libraries and is kept,"
              " because purging it takes libgobject-2.0.so.0 with it and playwright's"
              " chrome then exits 127, and `playwright install chromium` places the"
              " pinned 1117 build -- `install --with-deps` cannot, it names Debian 12"
              " packages and this base is Debian 13. The episode above was repeated"
              " inside that exact digest with no network at all"
              " (docs/evidence/2026-10-31-framework-images-pushed.json)"
              ". The adapter landed on 2026-11-11 and is the first implementation of"
              " this platform's environment contract rather than its evaluation one:"
              " adapters.EnvironmentAdapter has declared six methods since the"
              " beginning, with no implementation and no way for a configuration to"
              " select one -- Host.from_task_package took an evaluation_environment"
              " object that no caller ever passed. A package now declares"
              " extra.environment and the Host builds it through a registry. Driven for"
              " real the same day on a 4-CPU lease of the pushed digest, from the"
              " control host over ssh into the pod: the handshake read browsergym"
              " 0.14.3, browsergym-core 0.14.3, playwright 1.44.0 and gymnasium 1.4.0"
              " back out of the image, reset gave the same fifteen keys, the AXTree said"
              " `Not clicked`, click on bid 5 returned no action error and it then said"
              " `Clicked once`, and the replay was exercised too -- a second reset said"
              " `Not clicked` again and restoring the snapshot's one action put it back."
              " 9.5s wall"
              " (docs/evidence/2026-11-11-browsergym-environment.json)"
              ". Three things that session settled, each a property of the contract"
              " meeting a library rather than of browsergym: an action is a mapping in"
              " the contract and a string here, so it is {\"action\": \"click('5')\"} and"
              " exactly that; snapshot/restore cannot be a process checkpoint because a"
              " live browser has none, so it is a replay of (seed, actions) and says so;"
              " and the transport decides the quoting, because ssh joins its argv and a"
              " remote shell splits the result, while docker run -i passes argv through"
              " untouched. The same session re-found what the TGI bridge found: an ssh"
              " session carries none of the image's ENV, so PLAYWRIGHT_BROWSERS_PATH is"
              " configuration (remote_env) and not something the image can be trusted to"
              " supply. What is still unmeasured is a benchmark task: miniwob, webarena"
              " and workarena each need their own served content and none of it is on"
              " this deployment, so reward is 0.0 here because browsergym/openended has"
              " no goal, not because the bridge dropped one",
    )


def eval_descriptor_shape() -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (("agent",), ("code", "final_model"))


from multivac_rsi.environment_runtime import EnvironmentRegistration  # noqa: E402

registration = EnvironmentRegistration(
    factory=create,
    catalog_entry_fn=catalog_entry,
    descriptor_shape_fn=eval_descriptor_shape,
)
