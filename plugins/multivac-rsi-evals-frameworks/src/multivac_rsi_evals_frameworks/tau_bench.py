r"""Host-only adapter for tau-bench, its retail/airline environments over an endpoint.

The adapter does not import ``tau_bench``. The evaluator image supplies the
library and runs the configured command; this module standardizes the
environment's own reward into the platform receipt and feedback contracts.

This bridge is a different shape from the other endpoint ones here, and the
difference is the point: **the environment owns the score.** The other bridges
ask a library to grade an answer. tau-bench runs a conversation -- the agent and
the simulated user are both the served model -- and then its own environment
compares the database writes the agent made against the task's ground truth and
returns a reward. Nothing here computes or post-processes that number.

Five things about tau-bench at commit ``59a200c6`` are encoded here, each read
out of the installed package rather than assumed.

**There is no command line.** The distribution ships no ``console_scripts``, no
``tau_bench/__main__.py``, and the packaged ``tau_bench/run.py`` has neither an
``argparse`` parser nor a ``__main__`` guard -- the repository's own ``run.py``
at the top level is the CLI and it is not part of the wheel. What the wheel
exposes is a Python API: ``tau_bench.run.run(config: RunConfig)`` returning a
list of ``EnvRunResult``. So this bridge runs a **driver script it owns**, byte
for byte the same every run, which reads ``tau_bench_spec.json`` beside it,
builds the ``RunConfig`` from it and writes the results out as JSON. Nothing
from the target is ever Python source; :data:`DRIVER_TEMPLATE` is that script
and :data:`DRIVER_SHA256` is its digest, which goes into every receipt.

**The key stays out of the command line.** tau-bench reaches models through
litellm, which resolves credentials from the environment, so the key is exported
into the child from the variable the configuration names and the endpoint root
goes beside it in ``OPENAI_BASE_URL`` and ``OPENAI_API_BASE`` (litellm reads
either depending on the path taken, and setting both avoids depending on which).
The key is never an argv element and never in the spec written to the run
directory, and ``api_key`` in a target is refused outright.

**Both models are named, and both are in the receipt.** ``RunConfig`` carries
``model``/``model_provider`` for the agent and ``user_model``/
``user_model_provider`` for the simulated user, and the user model is as much
part of what produced the reward as the agent is -- a weaker simulated user is
an easier conversation. Its default is ``gpt-4o``, which is not reachable here,
so both are required rather than defaulted.

**A model name must not carry a ``provider/`` prefix, and for the simulated
user that is not a style rule but a crash.** Both the agent and the user call
``litellm.completion(model=self.model, custom_llm_provider=self.provider, ...)``,
so the provider travels in its own argument and belongs in ``model_provider`` /
``user_model_provider`` rather than in the name. Putting it in the name breaks
the run at the very end: ``tau_bench.run`` builds its checkpoint path as

    f"{config.log_dir}/{config.agent_strategy}-{config.model.split('/')[-1]}-..."
    f"..._user-{config.user_model}-{config.user_strategy}_{time_str}.json"

-- the *agent* model is passed through ``split('/')[-1]`` and the *user* model
is interpolated raw. A ``user_model`` of ``openai/some-model`` therefore puts a
path separator inside the filename, and since the library only does
``os.makedirs(config.log_dir)`` the directory that implies does not exist. The
conversation runs, the environment scores it, and then the save raises
``FileNotFoundError`` and the whole run is lost. This bridge refuses a ``/`` in
either name rather than discovering that after paying for the trajectory.

**A task range is required.** ``end_index`` defaults to ``-1``, which is every
task in the split: 115 of them for retail test, each a multi-turn conversation
with two model calls per turn. A bridge that let that through by default would
make an accidental configuration enormously expensive, so the range has to be
stated.

**``shuffle`` is refused.** It reorders the tasks, so ``start_index`` and
``end_index`` would no longer identify which tasks were run, and a reward
reported against a range would not say what it measured.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.evaluation_runtime import EvaluationReceipt
from multivac_rsi.monitor import payload_digest

#: The distribution name pip knows. The package is tau_bench.
DISTRIBUTION = "tau-bench"

#: The variable litellm reads the endpoint key from.
KEY_VARIABLE = "OPENAI_API_KEY"

#: The variables litellm reads the endpoint root from. Both are set because
#: which one is consulted depends on the path litellm takes.
BASE_VARIABLES = ("OPENAI_BASE_URL", "OPENAI_API_BASE")

#: The environments tau-bench ships. Only retail has been driven here.
ENVIRONMENTS = ("retail", "airline")

#: The agent strategies tau-bench ships. Only tool-calling has been driven here.
STRATEGIES = ("tool-calling", "act", "react", "few-shot")

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "commit", "dependencies", "python", "command", "fingerprint", "timeout_s",
    "env", "api_base", "api_key_env", "model", "model_provider", "user_model",
    "user_model_provider", "environment", "agent_strategy", "user_strategy", "task_split",
    "start_index", "end_index", "task_ids", "num_trials", "temperature", "seed",
    "max_concurrency"})

_REFUSED = {
    "api_key": "the endpoint key is named by api_key_env, never written into the target: the "
               "target is written to the run directory",
    "key": "the endpoint key is named by api_key_env, never written into the target",
    "shuffle": "it reorders the tasks, so start_index and end_index would no longer say which "
               "tasks were run and the reward would not identify what it measured",
    "log_dir": "the results directory is the one this bridge gives the library, so that the "
               "receipt and the library's own output agree",
    "few_shot_displays_path": "the few-shot strategy and its displays file have not been "
                              "driven through this bridge",
}

#: The driver, byte for byte, every run. Everything a target chooses travels
#: beside it in tau_bench_spec.json. See the module docstring.
DRIVER_TEMPLATE = '''\
"""Written by multivac_rsi's tau-bench bridge. Do not edit; it is generated.

tau-bench exposes a Python API and no command line, so this script is what runs
it. Every value it uses is read from tau_bench_spec.json beside it, so the file
is identical for every run and no configured string is ever code.
"""
import json
import os
import sys

from tau_bench.run import run
from tau_bench.types import RunConfig

spec_path, out_path = sys.argv[1], sys.argv[2]
with open(spec_path, encoding="utf-8") as handle:
    spec = json.load(handle)

config = RunConfig(**spec)
results = run(config)

payload = []
for item in results:
    body = item.model_dump()
    payload.append({
        "task_id": body.get("task_id"),
        "trial": body.get("trial"),
        "reward": body.get("reward"),
        "info": body.get("info"),
        "turns": len(body.get("traj") or []),
    })
with open(out_path, "w", encoding="utf-8") as handle:
    json.dump({"results": payload}, handle, ensure_ascii=False, indent=2)
print("tau_bench results:", len(payload))
'''

#: The digest of the driver above, recorded in every receipt.
DRIVER_SHA256 = hashlib.sha256(DRIVER_TEMPLATE.encode("utf-8")).hexdigest()


class TauBenchRuntimeError(RuntimeError):
    """tau-bench could not be driven as configured."""


class TauBenchConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def _native_options(runtime: Mapping) -> None:
    for name, why in _REFUSED.items():
        if name in runtime:
            raise TauBenchConfigurationError(name + " is not offered: " + why)
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise TauBenchConfigurationError(
            "unknown native tau-bench runtime fields: " + ", ".join(sorted(unknown)))
    for name in ("api_base", "api_key_env", "model", "model_provider", "user_model",
                 "user_model_provider"):
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise TauBenchConfigurationError(
                name + " is required: the agent model and the simulated user model both "
                "produce the reward, so neither is defaulted")
    for name in ("model", "user_model"):
        if "/" in runtime[name]:
            raise TauBenchConfigurationError(
                name + " must not carry a provider prefix: litellm takes the provider as its "
                "own custom_llm_provider argument, which is what " + name + "_provider is for. "
                "For user_model it is worse than redundant -- tau_bench.run interpolates it raw "
                "into the checkpoint filename while passing the agent model through "
                "split('/')[-1], so a slash puts a path separator in the filename, the library "
                "only makedirs the log_dir itself, and the run dies with FileNotFoundError "
                "after the conversation has run and been scored")
    environment = runtime.get("environment", "retail")
    if environment not in ENVIRONMENTS:
        raise TauBenchConfigurationError(
            "environment must be one of " + ", ".join(ENVIRONMENTS))
    strategy = runtime.get("agent_strategy", "tool-calling")
    if strategy not in STRATEGIES:
        raise TauBenchConfigurationError(
            "agent_strategy must be one of " + ", ".join(STRATEGIES))
    if runtime.get("task_split", "test") not in ("test", "train", "dev"):
        raise TauBenchConfigurationError("task_split must be test, train or dev")
    if runtime.get("user_strategy", "llm") not in ("llm", "react", "verify", "reflection"):
        raise TauBenchConfigurationError(
            "user_strategy must be llm, react, verify or reflection")
    task_ids = runtime.get("task_ids")
    has_range = runtime.get("end_index") is not None
    if task_ids is not None:
        if (not isinstance(task_ids, (list, tuple)) or not task_ids
                or any(type(item) is not int or item < 0 for item in task_ids)):
            raise TauBenchConfigurationError(
                "task_ids must be a nonempty list of non-negative integers")
    elif not has_range:
        raise TauBenchConfigurationError(
            "end_index is required: it defaults to -1, which is every task in the split -- "
            "115 multi-turn conversations for retail test, each with two model calls a turn")
    for name in ("start_index", "end_index"):
        value = runtime.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise TauBenchConfigurationError(
                name + " must be a non-negative integer; -1 for every task has to be spelled "
                "out as the real count instead")
    if (runtime.get("start_index") is not None and runtime.get("end_index") is not None
            and runtime["end_index"] <= runtime["start_index"]):
        raise TauBenchConfigurationError("end_index must be greater than start_index")
    for name in ("num_trials", "max_concurrency"):
        value = runtime.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise TauBenchConfigurationError(name + " must be a positive integer")
    if runtime.get("seed") is not None and type(runtime["seed"]) is not int:
        raise TauBenchConfigurationError("seed must be an integer")
    temperature = runtime.get("temperature")
    if temperature is not None and (isinstance(temperature, bool)
                                    or not isinstance(temperature, (int, float))
                                    or not math.isfinite(temperature) or temperature < 0):
        raise TauBenchConfigurationError("temperature must be a non-negative number")


def _run_config(runtime: Mapping) -> dict:
    """The RunConfig keyword arguments, named as tau-bench names them."""
    body = {
        "model": str(runtime["model"]),
        "model_provider": str(runtime["model_provider"]),
        "user_model": str(runtime["user_model"]),
        "user_model_provider": str(runtime["user_model_provider"]),
        "env": str(runtime.get("environment", "retail")),
        "agent_strategy": str(runtime.get("agent_strategy", "tool-calling")),
        "user_strategy": str(runtime.get("user_strategy", "llm")),
        "task_split": str(runtime.get("task_split", "test")),
        "num_trials": int(runtime.get("num_trials", 1)),
        "temperature": float(runtime.get("temperature", 0.0)),
        "seed": int(runtime.get("seed", 10)),
        "max_concurrency": int(runtime.get("max_concurrency", 1)),
    }
    if runtime.get("task_ids") is not None:
        body["task_ids"] = [int(item) for item in runtime["task_ids"]]
    else:
        body["start_index"] = int(runtime.get("start_index", 0))
        body["end_index"] = int(runtime["end_index"])
    return body


def _reward_metrics(payload: Mapping, *, prefix: str) -> dict:
    """The environment's own rewards, aggregated and per task.

    ``EnvRunResult.reward`` is what the environment returned; ``info`` carries
    the breakdown, of which ``r_actions`` is the part that says whether the
    actions the agent took matched the ground truth. Nothing is recomputed here.
    """
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise TauBenchRuntimeError(
            "tau-bench returned no results, so no task was run")
    rewards = []
    out = {}
    for item in results:
        if not isinstance(item, Mapping):
            raise TauBenchRuntimeError("tau-bench result is not an object")
        reward = item.get("reward")
        if (isinstance(reward, bool) or not isinstance(reward, (int, float))
                or not math.isfinite(float(reward))):
            raise TauBenchRuntimeError(
                "tau-bench returned a task with no finite reward, which is not a score: "
                "task " + str(item.get("task_id")))
        rewards.append(float(reward))
        task = str(item.get("task_id"))
        trial = str(item.get("trial"))
        stem = ".".join(part for part in (prefix, "task" + task, "trial" + trial) if part)
        out[stem + ".reward"] = float(reward)
        info = item.get("info")
        if isinstance(info, Mapping):
            for name in ("r_actions", "r_outputs", "reward"):
                value = info.get(name)
                if (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(float(value))):
                    out[stem + ".info." + name] = float(value)
        turns = item.get("turns")
        if isinstance(turns, int) and not isinstance(turns, bool):
            out[stem + ".turns"] = float(turns)
    head = prefix or "tau_bench"
    out[head + ".reward_mean"] = sum(rewards) / len(rewards)
    out[head + ".reward_min"] = min(rewards)
    out[head + ".tasks_scored"] = float(len(rewards))
    # tau-bench's rewards are 0 or 1 per task, so the mean is the pass rate;
    # it is reported under both names because the library calls it reward and
    # readers look for a rate.
    out[head + ".pass_rate"] = sum(1.0 for value in rewards if value > 0) / len(rewards)
    return out


def _candidate_digest(candidate: object):
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        return None
    if path.is_symlink():
        raise TauBenchRuntimeError("tau-bench candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise TauBenchRuntimeError(
                    "tau-bench candidate contains an unsafe file type")
    elif not path.is_file():
        raise TauBenchRuntimeError("tau-bench candidate is not a regular file or directory")
    return payload_digest(kind="code", answers={}, path=path)


class TauBenchAdapter:
    """tau-bench's own environments, driven through its Python API."""

    def __init__(self, *, evaluator_fingerprint: str, command: tuple,
                 name: str = "tau_bench", timeout_s: int = 7200, env: Mapping = None,
                 native_cli: bool = False, expected_versions: Mapping = None,
                 spec: Mapping = None, api_base: str = None, api_key_env: str = None,
                 python: str = None) -> None:
        if "@sha256:" not in str(evaluator_fingerprint):
            raise ValueError("tau-bench evaluator_fingerprint must be digest-pinned")
        if not command:
            raise ValueError("tau-bench command is required")
        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError("tau-bench timeout_s must be a positive integer")
        self.evaluator_fingerprint = str(evaluator_fingerprint)
        self.command = tuple(str(token) for token in command)
        self.name = str(name)
        self.timeout_s = timeout_s
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.native_cli = bool(native_cli)
        self.expected_versions = dict(expected_versions or {})
        self.spec = freeze_json(spec or {})
        self.api_base = api_base
        self.api_key_env = api_key_env
        self.python = str(python or self.command[0])
        self._last_receipt = None

    @classmethod
    def from_target(cls, target: Mapping) -> "TauBenchAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise TauBenchRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        native_cli = command is None
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise TauBenchRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise TauBenchRuntimeError("env must map nonempty names to strings")
        for reserved in (KEY_VARIABLE,) + BASE_VARIABLES:
            if reserved in environment:
                raise TauBenchRuntimeError(
                    reserved + " is set by this bridge from api_key_env and api_base, not by "
                    "configuration: a key written into env would be a key in the target on disk")
        python = str(runtime.get("python") or sys.executable)
        spec = {}
        if native_cli:
            _native_options(runtime)
            spec = _run_config(runtime)
            # No console script and no __main__ guard in the packaged run.py:
            # the wheel exposes run(config), so a driver this bridge owns is
            # what calls it. See the module docstring.
            command = [python, "{driver}", "{spec}", "{results}"]
        elif not isinstance(command, (list, tuple)) or not command:
            raise TauBenchRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise TauBenchRuntimeError("evaluator fingerprint or image is required")
        dependencies = runtime.get("dependencies", {})
        if not isinstance(dependencies, Mapping):
            raise TauBenchRuntimeError("tau-bench dependencies must be a version mapping")
        pins = dict(dependencies)
        if "version" in runtime:
            version = runtime["version"]
            if not isinstance(version, str) or not version.strip():
                raise TauBenchRuntimeError("tau-bench version must be explicit")
            if pins.get(DISTRIBUTION, version) != version:
                raise TauBenchRuntimeError("tau-bench library version declarations conflict")
            pins[DISTRIBUTION] = version
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env={str(k): str(v) for k, v in environment.items()},
            native_cli=native_cli,
            expected_versions=pins,
            spec=spec,
            api_base=(str(runtime["api_base"]) if runtime.get("api_base") else None),
            api_key_env=(str(runtime["api_key_env"]) if runtime.get("api_key_env") else None),
            python=python,
        )

    # -------------------------------------------------------------- internals
    def _verify_versions(self, run: Path, env: Mapping) -> dict:
        if not self.expected_versions:
            return {}
        script = ("import json,sys;from importlib.metadata import version;"
                  "print(json.dumps({name:version(name) for name in json.loads(sys.argv[1])}))")
        try:
            result = subprocess.run(
                [self.python, "-c", script, json.dumps(sorted(self.expected_versions))],
                cwd=str(run), env=dict(env), capture_output=True, text=True,
                timeout=min(self.timeout_s, 60), check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise TauBenchRuntimeError("tau-bench dependency version probe failed") from error
        if result.returncode != 0:
            raise TauBenchRuntimeError("tau-bench declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise TauBenchRuntimeError(
                "tau-bench dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise TauBenchRuntimeError(
                "tau-bench dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping, *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _write_driver(self, run: Path, results_dir: Path):
        """The fixed driver, plus the spec it reads. Neither holds the key."""
        spec = thaw_json(self.spec)
        if not spec:
            raise TauBenchRuntimeError(
                "tau-bench driver can only be written for the native API path")
        body = dict(spec)
        body["log_dir"] = str(results_dir)
        spec_path = run / "tau_bench_spec.json"
        spec_path.write_text(
            json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        driver = run / "tau_bench_driver.py"
        driver.write_text(DRIVER_TEMPLATE, encoding="utf-8")
        if hashlib.sha256(driver.read_bytes()).hexdigest() != DRIVER_SHA256:
            raise TauBenchRuntimeError(
                "the tau-bench driver written to the run directory is not the template this "
                "bridge owns")
        return driver, spec_path

    def _argv(self, *, driver: Path, spec_path: Path, results_path: Path) -> list:
        table = {"{driver}": str(driver), "{spec}": str(spec_path),
                 "{results}": str(results_path)}
        return [table.get(token, token) for token in self.command]

    def score(self, candidate: object, target: Mapping, *, run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        candidate_digest = _candidate_digest(candidate)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise TauBenchRuntimeError("tau-bench candidate differs from frozen submission")
        key = ""
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise TauBenchRuntimeError(
                    "the endpoint key environment variable " + self.api_key_env
                    + " is not set on the Host")
        target_path = self.prepare(target, run_dir=run)
        results_dir = run / "tau_bench_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        results_path = run / "tau_bench_output.json"
        driver, spec_path = self._write_driver(run, results_dir)
        env = os.environ.copy()
        env.update(self.env)
        if key:
            # The one place the key is handled: a child environment, which is
            # where litellm looks.
            env[KEY_VARIABLE] = key
        if self.api_base:
            for name in BASE_VARIABLES:
                env[name] = self.api_base
        observed_versions = self._verify_versions(run, env)
        try:
            proc = subprocess.run(
                self._argv(driver=driver, spec_path=spec_path, results_path=results_path),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_bytes(
                    value if isinstance(value, bytes) else (value or "").encode("utf-8"))
            raise TauBenchRuntimeError(
                f"tau-bench timed out after {self.timeout_s}s") from exc
        for name, text in (("stdout.log", proc.stdout), ("stderr.log", proc.stderr)):
            body = text or ""
            if key:
                body = body.replace(key, "<redacted>")
            (run / name).write_text(body, encoding="utf-8")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1000:]
            if key:
                tail = tail.replace(key, "<redacted>")
            raise TauBenchRuntimeError(f"tau-bench exited {proc.returncode}: {tail}")
        if not results_path.is_file():
            raise TauBenchRuntimeError("tau-bench wrote no results file")
        try:
            payload = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TauBenchRuntimeError("invalid tau-bench results JSON") from exc
        spec = thaw_json(self.spec)
        prefix = str(spec.get("env") or "")
        merged = _reward_metrics(payload, prefix=prefix)
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise TauBenchRuntimeError(
                "tau-bench dependency versions changed during scoring")
        metadata = {
            "library": "tau_bench", "returncode": proc.returncode,
            # Both models produced the reward, so both are named.
            "agent_model": {"model": spec.get("model"),
                            "provider": spec.get("model_provider")},
            "user_model": {"model": spec.get("user_model"),
                           "provider": spec.get("user_model_provider"),
                           "strategy": spec.get("user_strategy")},
            "api_base": self.api_base,
            "run_config": spec,
            # The driver is generated, so its digest is what says which driver
            # produced this number.
            "driver_sha256": DRIVER_SHA256,
            "scored_by": "the tau-bench environment itself; this bridge does not compute or "
                         "post-process the reward",
            "results": str(results_path.relative_to(run)),
            "target": str(target_path),
        }
        if observed_versions:
            metadata["dependency_versions"] = observed_versions
        receipt_path = run / "receipt.json"
        receipt_path.write_text(json.dumps({
            "schema": "multivac_rsi.evaluator_receipt.v1",
            "adapter": self.name,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "model_fingerprint": candidate_digest,
            "metrics": merged,
            "source_results": str(results_path),
            "metadata": metadata,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=self.evaluator_fingerprint,
            model_fingerprint=candidate_digest,
            metrics=merged,
            artifact=str(receipt_path),
            metadata=metadata,
        )
        self._last_receipt = receipt
        return receipt

    def receipt(self):
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *, policy: Mapping) -> Mapping:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            names = {str(item) for item in allowed}
            metrics = {key: value for key, value in receipt.metrics.items() if key in names}
        else:
            metrics = dict(receipt.metrics)
        return {"metrics": metrics}


__all__ = ["TauBenchAdapter", "TauBenchRuntimeError", "TauBenchConfigurationError",
           "DISTRIBUTION", "KEY_VARIABLE", "BASE_VARIABLES", "ENVIRONMENTS", "STRATEGIES",
           "DRIVER_TEMPLATE", "DRIVER_SHA256"]
