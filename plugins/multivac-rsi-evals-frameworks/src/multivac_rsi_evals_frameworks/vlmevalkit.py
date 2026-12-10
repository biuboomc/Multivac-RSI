"""Host-only adapter for VLMEvalKit, its own ``run.py`` driven with an LLM judge.

The adapter does not import ``vlmeval``.  The evaluator image supplies the
library and runs the configured command; this module standardizes VLMEvalKit's
own accuracy table into the platform receipt and feedback contracts.

Unlike the other endpoint bridges here, what this one measures is a *local* VLM
answering a multimodal benchmark, and the endpoint is the **judge** rather than
the subject.  That shape is what the library's own MMBench path requires, and
seven things about commit ``e6fcedaf`` are encoded here, each read out of the
library's source rather than assumed.

**The benchmark requires a judge, and that is the library's design, not a gap.**
``ImageMCQDataset.evaluate_heuristic`` takes the judge from
``judge_kwargs.get('model', 'exact_matching')``, and for a ``TYPE == 'MCQ'``
dataset ``get_default_judge_model`` returns ``gpt-4o-mini``, so left alone the
library builds an LLM judge.  Forced to ``exact_matching`` instead it completes
and writes an *empty* accuracy table: on this library's own recorded run only 3
of 300 predictions were a bare option letter, the rest read like
``"B. The group of people is..."``, and the rule-based extractor drops them
rather than scoring them.  There is no fallback that recovers a number from
that.  So ``exact_matching`` is refused outright by this bridge: it is not a
cheaper path to the same score, it is a path to no score.

**A judge that does not answer degrades silently to that empty table.**
``evaluate_heuristic`` builds the judge and then checks ``model.working()``; if
that is false it emits a ``warnings.warn`` and sets ``model = None``, which is
the same code path as ``exact_matching``.  The run still exits 0.  Worse, the
output file name is built from ``name_str`` *before* the fallback, so the
artifacts are still named after the judge that never ran.  Nothing in the
accuracy table distinguishes "the judge scored these" from "the judge was
unreachable and the extractor dropped everything".  This bridge therefore reads
the library's own warning out of the captured output and refuses the run, and
refuses an accuracy table with no data rows as well.  ``working()`` itself costs
five ``generate('hello')`` calls before giving up, so the failure is slow as
well as quiet.

**The key stays out of the command line.** ``run.py`` offers ``--judge-key``,
and this bridge does not use it, because an argv element is visible in process
listings and in anything that logs the command.  ``run.py`` sets
``judge_kwargs['key']`` only ``if args.judge_key``, and ``OpenAIWrapper``
resolves ``key is None`` to ``os.environ.get('OPENAI_API_KEY', '')``.  So
omitting the option is what hands the key over through the environment instead.
``judge_key`` in a target is refused outright.

``--judge-base-url`` is not a secret and does stay in argv, but it is not passed
through verbatim: ``run.py`` appends the path itself, as
``judge_kwargs['api_base'] = f"{args.judge_base_url.rstrip('/')}/chat/completions"``.
The configuration therefore names the API root, and a configuration that already
ends in ``/chat/completions`` is refused rather than silently doubled.

**The judge is in the protocol fingerprint**, computed the way the deepeval
bridge computes it, because the judge model decides the number: a receipt that
did not name it would be claiming more than it measured.  The library agrees --
``judge_util.warn_if_judge_model_changed`` exists precisely to warn that "using
a different or newer judge model may change evaluation scores".  The judge here
is whichever model the configuration names; the library's default
``gpt-4o-mini`` is not reachable from this site and is not a requirement of the
benchmark.

**``run.py`` is not an installed entry point.** ``setup.py`` packages only
``vlmeval*`` and declares no ``console_scripts``, so there is no ``vlmeval``
command and ``-m vlmeval`` is not a runner either.  ``run.py`` is a file in the
source tree, and the configuration has to say where it is; ``script`` is
required for that reason.

**The data root is an environment variable.** ``LMUDataRoot()`` reads
``LMUData`` and falls back to ``~/LMUData``, so a benchmark TSV staged on a
mount is reached by setting ``lmudata`` rather than by any command-line option.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.evaluation_runtime import EvaluationReceipt
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_frameworks._candidate_binding import read_endpoint_candidate

#: The distribution name pip knows. The project is VLMEvalKit; the package is
#: vlmeval, and its setup.py declares version 0.1.0 for every commit, so a
#: version pin alone does not identify it.
DISTRIBUTION = "vlmeval"

#: The environment variable OpenAIWrapper falls back to when no key is passed.
KEY_VARIABLE = "OPENAI_API_KEY"

#: The environment variable LMUDataRoot() reads for the benchmark data root.
DATA_VARIABLE = "LMUData"

#: The library's own warning when the judge did not answer. Reaching this means
#: the run silently became an exact_matching run, which writes an empty table.
JUDGE_FELL_BACK = "will use exact matching for evaluation"

#: The rule-based judge, refused: on an MCQ benchmark it writes an empty
#: accuracy table by design and there is no fallback that recovers a number.
RULE_BASED = "exact_matching"

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "commit", "dependencies", "python", "script", "command", "fingerprint",
    "timeout_s", "env", "datasets", "models", "judge", "judge_base_url", "judge_args",
    "judge_api_nproc", "judge_retry", "judge_timeout", "api_key_env", "api_nproc",
    "retry", "mode", "reuse", "verbose", "lmudata", "allow_unauthenticated_judge"})

_REFUSED = {
    "judge_key": "the judge key is named by api_key_env and handed over through the "
                 "environment, never as an argv element; run.py only sets the key from this "
                 "option when it is given, and OpenAIWrapper reads OPENAI_API_KEY when it is not",
    "use_verifier": "it routes scoring through evaluate_verifier instead of the benchmark's own "
                    "report_acc, which is a different metric and nothing here has measured it",
    "use_vllm": "it stands up a local judge server, which is a second model this bridge has not "
                "measured",
    "config": "a config json is not offered; the configuration is the target",
    "data_config": "a data config file is not offered; the configuration is the target",
    "api_mode": "the API-subject path has not been driven through this bridge; the subject here "
                "is a local VLM and the endpoint is the judge",
    "base_url": "this names the SUBJECT model's endpoint, not the judge's; judge_base_url is the "
                "judge, and the API-subject path has not been driven through this bridge",
    "model_class": "it only applies to the API-subject path, which is not offered",
    "key": "this is the SUBJECT model's key and the API-subject path is not offered; the judge "
           "key is api_key_env",
}

#: ``store_true``-style flags.
_FLAGS = ("reuse", "verbose")


class VlmevalkitRuntimeError(RuntimeError):
    """VLMEvalKit could not be driven as configured."""


class VlmevalkitConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def _string_list(value, label: str) -> tuple[str, ...]:
    if (not isinstance(value, (list, tuple)) or not value
            or any(not isinstance(item, str) or not item.strip() for item in value)):
        raise VlmevalkitConfigurationError(label + " must be a nonempty list of names")
    return tuple(item.strip() for item in value)


def protocol_fingerprint(target: Mapping) -> str:
    """The identity of what this configuration measures, judge included.

    The judge model decides the number, so it is inside the digest rather than
    beside it; the library's own ``warn_if_judge_model_changed`` says the same
    thing in a warning.  The bridge's own bytes are in the digest too, so a
    change to how the accuracy table is read moves the fingerprint with it.
    """
    runtime = thaw_json(target["evaluator_runtime"])
    # Before the unknown-field check, so the fields most likely to be wrong are
    # told why rather than lumped in with a typo.
    for name, why in _REFUSED.items():
        if name in runtime:
            raise VlmevalkitConfigurationError(name + " is not offered: " + why)
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise VlmevalkitConfigurationError(
            "unknown vlmevalkit evaluator_runtime fields: " + ", ".join(sorted(unknown)))
    allow_unauth = runtime.get("allow_unauthenticated_judge", False)
    if type(allow_unauth) is not bool:
        raise VlmevalkitConfigurationError("allow_unauthenticated_judge must be boolean")
    required = ("version", "commit", "script", "judge", "judge_base_url")
    if not allow_unauth:
        required = required + ("api_key_env",)
    for name in required:
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise VlmevalkitConfigurationError(name + " is required")
    if "api_key_env" in runtime and runtime["api_key_env"] is not None:
        if not isinstance(runtime["api_key_env"], str) or not runtime["api_key_env"].strip():
            raise VlmevalkitConfigurationError("api_key_env is required")
    if runtime["judge"].strip() == RULE_BASED:
        raise VlmevalkitConfigurationError(
            "judge cannot be " + RULE_BASED + ": on an MCQ benchmark the library's rule-based "
            "extractor writes an empty accuracy table by design, because the subject answers "
            "with prose rather than a bare option letter, and there is no fallback that "
            "recovers a number from it")
    base = runtime["judge_base_url"].strip()
    if base.rstrip("/").endswith("/chat/completions"):
        raise VlmevalkitConfigurationError(
            "judge_base_url must be the API root: run.py appends /chat/completions itself, so a "
            "value that already ends in it becomes /chat/completions/chat/completions")
    datasets = _string_list(runtime.get("datasets"), "datasets")
    is_endpoint_cand = target.get("candidate_kind") == "endpoint"
    if is_endpoint_cand and runtime.get("models") is None:
        models: tuple[str, ...] = ()
    else:
        models = _string_list(runtime.get("models"), "models")
    mode = runtime.get("mode", "all")
    if mode not in ("all", "infer", "eval"):
        raise VlmevalkitConfigurationError("mode must be all, infer or eval")
    if mode == "infer":
        raise VlmevalkitConfigurationError(
            "mode 'infer' produces predictions and no score, so it cannot satisfy an evaluation")
    judge_args = runtime.get("judge_args", {})
    if not isinstance(judge_args, Mapping):
        raise VlmevalkitConfigurationError("judge_args must be an object")
    if "model" in judge_args:
        raise VlmevalkitConfigurationError(
            "the judge is named by judge, not by judge_args.model: run.py lets judge_args.model "
            "win when --judge is absent, and two places naming the judge is one too many")
    dependencies = runtime.get("dependencies", {})
    if not isinstance(dependencies, Mapping) or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(value, str) or not value.strip()
            for name, value in dependencies.items()):
        raise VlmevalkitConfigurationError(
            "vlmevalkit dependency pins must map package names to version strings")
    identity = {key: runtime.get(key) for key in
                ("version", "commit", "dependencies", "judge", "judge_base_url", "judge_args",
                 "judge_timeout", "mode")}
    if allow_unauth:
        identity["allow_unauthenticated_judge"] = True
    identity.update({"datasets": list(datasets), "models": list(models),
                     "suite": target.get("suite"), "split": target.get("split"),
                     "bridge_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    return "vlmevalkit@sha256:" + hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _strip_symlinks(root: Path) -> None:
    """Remove convenience symlinks created by VLMEvalKit's run.py inside work_dir.

    ``run.py`` creates top-level symlinks pointing into ``<eval_id>/`` alongside
    the real files.  Confined compute downloads refuse symlinks, and the real
    files already live under ``<eval_id>/``.
    """
    for item in list(Path(root).rglob("*")):
        if item.is_symlink():
            item.unlink()


def _accuracy_files(results_dir: Path) -> list[Path]:
    """VLMEvalKit's own accuracy tables, named ``<predictions>_acc.csv``."""
    found = sorted(path for path in Path(results_dir).rglob("*_acc.csv") if not path.is_symlink())
    if not found:
        raise VlmevalkitRuntimeError(
            "VLMEvalKit wrote no accuracy table; evaluate_heuristic dumps one as "
            "<prediction file>_acc.csv, so none means scoring did not finish")
    return found


def _accuracy_metrics(path: Path, *, prefix: str) -> dict[str, float]:
    """One accuracy table, read as ``report_acc`` writes it.

    ``report_acc`` returns a frame of one row per split, a column ``Overall``
    and a column per category.  An 18-byte file holding only the header is the
    documented shape of a run whose judge never scored anything, so a table with
    no data rows is an error here rather than an empty metric set.
    """
    try:
        rows = list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise VlmevalkitRuntimeError("unreadable VLMEvalKit accuracy table: "
                                     + path.name) from exc
    if not rows:
        raise VlmevalkitRuntimeError(
            "VLMEvalKit's accuracy table " + path.name + " has a header and no rows, which is "
            "what this benchmark writes when nothing was scored -- a judge that did not answer "
            "and the rule-based extractor both end here")
    out: dict[str, float] = {}
    for row in rows:
        split = (row.get("split") or "").strip()
        for column, raw in row.items():
            if column is None or column == "split" or raw is None or not str(raw).strip():
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                continue
            parts = [prefix] + ([split] if split and split != "none" else []) + [column]
            out[".".join(part for part in parts if part)] = value
    if not out:
        raise VlmevalkitRuntimeError(
            "VLMEvalKit's accuracy table " + path.name + " carries no numeric column")
    return out


def _candidate_digest(candidate: object) -> str | None:
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        return None
    if path.is_symlink():
        raise VlmevalkitRuntimeError("vlmevalkit candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise VlmevalkitRuntimeError("vlmevalkit candidate contains an unsafe file type")
    elif not path.is_file():
        raise VlmevalkitRuntimeError(
            "vlmevalkit candidate is not a regular file or directory")
    return payload_digest(kind="code", answers={}, path=path)


class VlmevalkitAdapter:
    """VLMEvalKit's own run.py, driven with an endpoint judge."""

    def __init__(self, *, evaluator_fingerprint: str, command: tuple[str, ...],
                 name: str = "vlmevalkit", timeout_s: int = 7200,
                 env: Mapping[str, str] | None = None,
                 expected_versions: Mapping[str, str] | None = None,
                 judge: Mapping[str, object] | None = None,
                 api_key_env: str | None = None,
                 allow_unauthenticated_judge: bool = False,
                 candidate_kind: str = "",
                 datasets: tuple[str, ...] = (), models: tuple[str, ...] = (),
                 lmudata: str | None = None) -> None:
        if "@sha256:" not in str(evaluator_fingerprint):
            raise ValueError("vlmevalkit evaluator_fingerprint must be digest-pinned")
        if not command:
            raise ValueError("vlmevalkit command is required")
        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError("vlmevalkit timeout_s must be a positive integer")
        self.evaluator_fingerprint = str(evaluator_fingerprint)
        self.command = tuple(str(token) for token in command)
        self.name = str(name)
        self.timeout_s = timeout_s
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.expected_versions = dict(expected_versions or {})
        self.judge = freeze_json(judge or {})
        self.api_key_env = api_key_env
        self.allow_unauthenticated_judge = bool(allow_unauthenticated_judge)
        self.candidate_kind = str(candidate_kind or "")
        self.datasets = tuple(datasets)
        self.models = tuple(models)
        self.lmudata = lmudata
        self._last_receipt: EvaluationReceipt | None = None

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "VlmevalkitAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise VlmevalkitRuntimeError("target.evaluator_runtime is required")
        expected = protocol_fingerprint(target)
        if runtime.get("fingerprint") != expected:
            raise VlmevalkitRuntimeError("vlmevalkit evaluator protocol fingerprint differs")
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise VlmevalkitRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise VlmevalkitRuntimeError("env must map nonempty names to strings")
        for reserved in (KEY_VARIABLE, DATA_VARIABLE):
            if reserved in environment:
                raise VlmevalkitRuntimeError(
                    reserved + " is set by this bridge, not by env: the judge key comes from "
                    "api_key_env and the data root from lmudata")
        candidate_kind = str(target.get("candidate_kind") or "")
        allow_unauth = bool(runtime.get("allow_unauthenticated_judge", False))
        datasets = _string_list(runtime.get("datasets"), "datasets")
        if candidate_kind == "endpoint" and runtime.get("models") is None:
            models: tuple[str, ...] = ()
        else:
            models = _string_list(runtime.get("models"), "models")
        command = runtime.get("command")
        if command is None:
            # run.py is a file in the source tree: setup.py packages only
            # vlmeval* and declares no console_scripts, so there is no command
            # to call and no -m runner either.
            command = [str(runtime.get("python") or sys.executable), str(runtime["script"]),
                       "--data", *datasets]
            if models:
                command.extend(["--model", *models])
            command.extend(["--work-dir", "{results_dir}",
                       "--mode", str(runtime.get("mode", "all")),
                       "--judge", str(runtime["judge"]),
                       # run.py appends /chat/completions to this itself.
                       "--judge-base-url", str(runtime["judge_base_url"]),
                       # NOT --judge-key: the key goes through the environment.
                       "--judge-timeout", str(runtime.get("judge_timeout", 600))])
            if runtime.get("judge_args"):
                command.extend(["--judge-args", json.dumps(
                    thaw_json(freeze_json(runtime["judge_args"])),
                    sort_keys=True, allow_nan=False)])
            for option, flag in (("api_nproc", "--api-nproc"), ("retry", "--retry"),
                                 ("judge_api_nproc", "--judge-api-nproc"),
                                 ("judge_retry", "--judge-retry")):
                value = runtime.get(option)
                if value is not None:
                    if type(value) is not int or value <= 0:
                        raise VlmevalkitConfigurationError(
                            option + " must be a positive integer")
                    command.extend([flag, str(value)])
            for name in _FLAGS:
                if name in runtime and type(runtime[name]) is not bool:
                    raise VlmevalkitConfigurationError(name + " must be boolean")
                if runtime.get(name) is True:
                    command.append("--" + name)
        elif not isinstance(command, (list, tuple)) or not command:
            raise VlmevalkitRuntimeError("evaluator_runtime.command must be a non-empty list")
        pins = dict(runtime.get("dependencies", {}))
        return cls(
            evaluator_fingerprint=expected,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env={str(k): str(v) for k, v in environment.items()},
            expected_versions=pins,
            judge={"model": runtime["judge"], "base_url": runtime["judge_base_url"],
                   "args": thaw_json(freeze_json(runtime.get("judge_args", {}))),
                   "timeout_s": runtime.get("judge_timeout", 600)},
            api_key_env=(str(runtime["api_key_env"]).strip() if runtime.get("api_key_env") else None),
            allow_unauthenticated_judge=allow_unauth,
            candidate_kind=candidate_kind,
            datasets=datasets, models=models,
            lmudata=(str(runtime["lmudata"]) if runtime.get("lmudata") else None),
        )

    # -------------------------------------------------------------- internals
    def _verify_versions(self, run: Path, env: Mapping[str, str]) -> dict[str, str]:
        if not self.expected_versions:
            return {}
        script = ("import json,sys;from importlib.metadata import version;"
                  "print(json.dumps({name:version(name) for name in json.loads(sys.argv[1])}))")
        try:
            result = subprocess.run(
                [self.command[0], "-c", script, json.dumps(sorted(self.expected_versions))],
                cwd=str(run), env=dict(env), capture_output=True, text=True,
                timeout=min(self.timeout_s, 60), check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise VlmevalkitRuntimeError(
                "vlmevalkit dependency version probe failed") from error
        if result.returncode != 0:
            raise VlmevalkitRuntimeError("vlmevalkit declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise VlmevalkitRuntimeError(
                "vlmevalkit dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise VlmevalkitRuntimeError(
                "vlmevalkit dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _argv(self, *, results_dir: Path,
              endpoint_override: tuple[str, str] | None = None) -> list[str]:
        argv: list[str] = []
        for index, token in enumerate(self.command):
            argv.append(str(results_dir)
                        if token == "{results_dir}" and index > 0 and self.command[index - 1] == "--work-dir"
                        else token)
        if endpoint_override is not None:
            cand_model, cand_base_url = endpoint_override
            cleaned: list[str] = []
            idx = 0
            while idx < len(argv):
                tok = argv[idx]
                if tok == "--model":
                    idx += 1
                    while idx < len(argv) and not argv[idx].startswith("--"):
                        idx += 1
                    continue
                if tok == "--base-url":
                    idx += 2
                    continue
                cleaned.append(tok)
                idx += 1
            cleaned.extend(["--model", cand_model, "--base-url", cand_base_url])
            argv = cleaned
        return argv

    def score(self, candidate: object, target: Mapping[str, object], *,
              run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        if protocol_fingerprint(target) != self.evaluator_fingerprint:
            raise VlmevalkitRuntimeError("vlmevalkit protected protocol changed")
        candidate_digest = _candidate_digest(candidate)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise VlmevalkitRuntimeError("vlmevalkit candidate differs from frozen submission")
        endpoint_override: tuple[str, str] | None = None
        if self.candidate_kind == "endpoint":
            if candidate is not None:
                cand_model, cand_base_url = read_endpoint_candidate(
                    candidate, error=VlmevalkitRuntimeError)
                if cand_base_url.rstrip("/").endswith("/chat/completions"):
                    raise VlmevalkitRuntimeError(
                        "endpoint candidate base_url must be the API root: run.py appends "
                        "/chat/completions itself")
                endpoint_override = (cand_model, cand_base_url)
            elif not self.models:
                raise VlmevalkitRuntimeError(
                    "vlmevalkit endpoint evaluation requires a candidate JSON with model and "
                    "base_url when runtime omits static models")
        key = ""
        if self.api_key_env:
            key = os.environ.get(str(self.api_key_env), "").strip()
            if not key:
                raise VlmevalkitRuntimeError(
                    "the judge key environment variable " + str(self.api_key_env)
                    + " is not set on the Host")
        elif not self.allow_unauthenticated_judge:
            raise VlmevalkitRuntimeError("the judge key environment variable is not configured")

        def _redact(raw: str | None) -> str:
            text = raw or ""
            return text.replace(key, "<redacted>") if (self.api_key_env and key) else text

        target_path = self.prepare(target, run_dir=run)
        results_dir = run / "vlmevalkit_outputs"
        results_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(self.env)
        # The one place the key is handled, and it is a child environment rather
        # than an argv element or anything written to disk.
        env[KEY_VARIABLE] = key if key else "EMPTY"
        temp_lmu: tempfile.TemporaryDirectory | None = None
        if self.lmudata:
            lmu_src = Path(self.lmudata)
            if lmu_src.is_dir():
                # VLMEvalKit writes decoded images under $LMUData/images/<dataset>/.
                # Stage a temporary writable copy outside run_dir so immutable HEVAL
                # assets stay untouched and decoded images are not uploaded back.
                temp_lmu = tempfile.TemporaryDirectory(prefix="vlmevalkit_lmudata_")
                lmu_work = Path(temp_lmu.name) / "LMUData"
                shutil.copytree(lmu_src, lmu_work)
                env[DATA_VARIABLE] = str(lmu_work)
            else:
                env[DATA_VARIABLE] = self.lmudata
        try:
            observed_versions = self._verify_versions(run, env)
            try:
                proc = subprocess.run(
                    self._argv(results_dir=results_dir, endpoint_override=endpoint_override),
                    cwd=str(run), env=env, capture_output=True, text=True,
                    timeout=self.timeout_s, check=False)
            except subprocess.TimeoutExpired as exc:
                for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
                    (run / name).write_text(_redact(text), encoding="utf-8")
                raise VlmevalkitRuntimeError(
                    f"VLMEvalKit timed out after {self.timeout_s}s") from exc
        finally:
            if temp_lmu is not None:
                temp_lmu.cleanup()
            _strip_symlinks(results_dir)
        combined = (proc.stdout or "") + (proc.stderr or "")
        for name, text in (("stdout.log", proc.stdout), ("stderr.log", proc.stderr)):
            (run / name).write_text(_redact(text), encoding="utf-8")
        if proc.returncode != 0:
            tail = _redact((proc.stderr or proc.stdout or "")[-1000:])
            raise VlmevalkitRuntimeError(f"VLMEvalKit exited {proc.returncode}: {tail}")
        if JUDGE_FELL_BACK in combined:
            # exit 0, artifacts named after the judge, and no judged number in
            # them. See the module docstring.
            raise VlmevalkitRuntimeError(
                "VLMEvalKit's judge did not answer and it fell back to " + RULE_BASED
                + ", which writes an empty accuracy table on this benchmark. The run exited 0 "
                "and its files are still named after the judge, so this is read out of the "
                "library's own warning rather than out of the results")
        tables = _accuracy_files(results_dir)
        merged: dict[str, float] = {}
        bodies = []
        for path in tables:
            prefix = next((name for name in self.datasets if name in path.name),
                          path.name.replace("_acc.csv", ""))
            bodies.append({"table": path.name, "dataset": prefix})
            merged.update(_accuracy_metrics(path, prefix=prefix))
        results_path = run / "results.json"
        results_path.write_text(json.dumps(
            {"accuracy_tables": [p.name for p in tables], "metrics": merged},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise VlmevalkitRuntimeError(
                "vlmevalkit dependency versions changed during scoring")
        metadata: dict[str, object] = {
            "library": "vlmevalkit", "returncode": proc.returncode,
            # The judge decides the number, so a receipt that did not name it
            # would be claiming more than it measured.
            "judge": thaw_json(self.judge),
            "datasets_requested": list(self.datasets),
            "models_requested": [endpoint_override[0]] if endpoint_override else list(self.models),
            "accuracy_tables": bodies,
            "target": str(target_path),
        }
        if endpoint_override is not None:
            metadata["evaluated_endpoint"] = {
                "model": endpoint_override[0],
                "base_url": endpoint_override[1],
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

    def receipt(self) -> EvaluationReceipt | None:
        return self._last_receipt

    def project_feedback(self, receipt: EvaluationReceipt, *,
                         policy: Mapping[str, object]) -> Mapping[str, object]:
        allowed = policy.get("metrics")
        if isinstance(allowed, (list, tuple, set)):
            names = {str(item) for item in allowed}
            metrics = {key: value for key, value in receipt.metrics.items() if key in names}
        else:
            metrics = dict(receipt.metrics)
        return {"metrics": metrics}


__all__ = ["VlmevalkitAdapter", "VlmevalkitRuntimeError", "VlmevalkitConfigurationError",
           "DISTRIBUTION", "KEY_VARIABLE", "DATA_VARIABLE", "JUDGE_FELL_BACK", "RULE_BASED",
           "protocol_fingerprint"]
