"""Host-only adapter for EvolvingLMMs-Lab lmms-eval.

The adapter does not import ``lmms_eval``. The evaluator image supplies the
library and runs the configured command; this module standardizes the result
JSON into the platform receipt and feedback contracts, the same way the
lm-evaluation-harness bridge does for the text-only harness.

lmms-eval began as a fork of lm-evaluation-harness, so the family resemblance
is real -- and it is exactly why this is a separate module rather than a
subclass. Five differences in its 0.7.4 command line are load-bearing, and each
one was read out of the wheel rather than assumed from the sibling:

``--model_args`` is a comma-separated ``key=value`` string, not JSON. Its own
help says ``pretrained=EleutherAI/pythia-160m,dtype=float32``. So a value
containing a comma or an equals sign cannot be passed at all, and this module
refuses one instead of emitting a command line that would silently parse into
different arguments than the configuration asked for.

``--apply_chat_template`` is ``store_true`` and takes no template name. The
text harness accepts a name after it; passing one here would be read as the
next positional argument.

``--gen_kwargs`` is the same comma-separated form, not JSON.

There is no ``--samples``. The text harness can be given explicit document
indices per task; lmms-eval selects a window with ``--limit`` and ``--offset``
instead, so a configuration that names samples is refused with that said
rather than having the option dropped.

The aggregated result does not land at a predictable path. The library writes
``<output_path>/<model_name_sanitized>/<datetime>_results.json``, so a
``results*.json`` glob -- which is what finds the text harness's output --
matches nothing here.

One thing a configuration must supply itself: a task that reads its data from
disk. On a base whose ``datasets`` raises ``OfflineModeIsEnabled`` rather than
falling back to its cache, an unmodified task cannot resolve its hub id in a
job with no network. ``include_path`` is how a run names a copied task that
points at local shards, and ``include_path_sha256`` is what stops that copy
from drifting: the digest is checked before the library starts and again after
it finishes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.monitor import payload_digest


class LmmsEvalRuntimeError(RuntimeError):
    pass


#: Configuration this bridge reads. Anything else is a configuration error, so
#: a misspelled option cannot be silently ignored.
_RUNTIME_FIELDS = frozenset({
    "fingerprint", "image", "python", "model", "model_args", "tasks", "limit", "offset",
    "batch_size", "num_fewshot", "seed", "apply_chat_template", "fewshot_as_multiturn",
    "log_samples", "timeout_s", "env", "version", "dependencies", "command",
    "gen_kwargs", "include_path", "include_path_sha256", "device", "system_instruction",
    "trust_remote_code", "process_with_media", "predict_only", "max_tokens", "verbosity"})

#: The distribution name, which is not the module name. ``importlib.metadata``
#: is asked for the distribution, and a pin written as ``lmms_eval`` would not
#: resolve.
DISTRIBUTION = "lmms-eval"

#: ``store_true`` flags: present or absent, never a value.
_FLAGS = ("apply_chat_template", "fewshot_as_multiturn", "log_samples",
          "trust_remote_code", "process_with_media", "predict_only")

#: Options whose value is one comma-separated ``key=value`` string.
_PAIR_OPTIONS = ("model_args", "gen_kwargs")


def render_pair_option(value, label: str, *, error: type = None) -> str:
    """Render a mapping the way lmms-eval's own parser reads it.

    A comma or an equals sign inside a key or a value would change where the
    parser splits, so it is refused rather than escaped: there is no escape
    this command line supports.

    This is public and shared because it is not particular to lmms-eval.
    lighteval's ``--model-args`` is documented with the same grammar
    (``model_name={},base_url={},provider={}``), and the escaping rule being
    refused here is upstream's, not ours -- so one copy of it, not two that can
    drift. The error messages name the option through *label*, so a refusal
    still says which library and which option it came from -- and so does the
    exception type, through *error*: a caller passes its own error class, so a
    lighteval configuration mistake does not surface as an LmmsEvalRuntimeError
    and send the reader to the wrong module.
    """
    error = LmmsEvalRuntimeError if error is None else error
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        raise error(label + " must be an object with nonempty string keys")
    parts = []
    for key, item in thaw_json(freeze_json(value)).items():
        if isinstance(item, bool):
            rendered = "True" if item else "False"
        elif isinstance(item, (int, float)):
            if not math.isfinite(item):
                raise error(label + " must contain finite values")
            rendered = repr(item) if isinstance(item, float) else str(item)
        elif isinstance(item, str):
            rendered = item
        else:
            raise error(
                label + " values must be strings, numbers or booleans: this option is parsed as "
                "comma-separated key=value, so a nested object cannot be expressed")
        if any(character in key or character in rendered for character in (",", "=")):
            raise error(
                label + " cannot contain a comma or an equals sign in " + key
                + ": this option is split on both and there is no escape for them")
        parts.append(key + "=" + rendered)
    return ",".join(parts)


def _native_options(runtime: Mapping) -> None:
    # Before the unknown-field check: this is the option most likely to be
    # carried over from the text harness, so it is told why rather than being
    # lumped in with a typo.
    if "samples" in runtime:
        raise LmmsEvalRuntimeError(
            "lmms-eval has no --samples option; select a window with limit and offset")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise LmmsEvalRuntimeError("unknown native lmms-eval runtime fields: "
                                   + ", ".join(sorted(unknown)))
    for name in ("python", "model", "device", "system_instruction", "verbosity"):
        if name in runtime and (not isinstance(runtime[name], str) or not runtime[name].strip()):
            raise LmmsEvalRuntimeError(name + " must be a nonempty string")
    for name in _FLAGS:
        if name in runtime and type(runtime[name]) is not bool:
            # The text harness accepts a template name after
            # --apply_chat_template. This one does not: it is store_true, and a
            # name would be read as the next positional argument.
            raise LmmsEvalRuntimeError(name + " must be boolean: lmms-eval takes it as a flag")
    if runtime.get("fewshot_as_multiturn") and not runtime.get("apply_chat_template"):
        raise LmmsEvalRuntimeError("fewshot_as_multiturn requires apply_chat_template")
    limit = runtime.get("limit")
    if limit is not None and (type(limit) not in (int, float) or not math.isfinite(limit)
                              or limit <= 0 or (limit >= 1 and int(limit) != limit)):
        raise LmmsEvalRuntimeError(
            "limit must be a positive integer count or a fraction between zero and one")
    offset = runtime.get("offset")
    if offset is not None and (type(offset) is not int or offset < 0):
        raise LmmsEvalRuntimeError("offset must be a nonnegative integer")
    count = runtime.get("num_fewshot")
    if count is not None and (type(count) is not int or count < 0):
        raise LmmsEvalRuntimeError("num_fewshot must be a nonnegative integer")
    tokens = runtime.get("max_tokens")
    if tokens is not None and (type(tokens) is not int or tokens <= 0):
        raise LmmsEvalRuntimeError("max_tokens must be a positive integer")
    batch = runtime.get("batch_size")
    if batch is not None and not (type(batch) is int and batch > 0
                                  or isinstance(batch, str)
                                  and re.fullmatch(r"auto(?::[1-9][0-9]*)?", batch)):
        raise LmmsEvalRuntimeError(
            "batch_size must be a positive integer, auto or auto:<positive integer>")
    seed = runtime.get("seed")
    if seed is not None:
        parts = str(seed).split(",")
        if (type(seed) not in (int, str) or len(parts) not in (1, 3, 4)
                or any(not re.fullmatch(r"-?[0-9]+|None", part.strip()) for part in parts)):
            raise LmmsEvalRuntimeError(
                "seed must be an integer or three or four integer/None seed values")
    include = runtime.get("include_path")
    digest = runtime.get("include_path_sha256")
    if include is not None or digest is not None:
        if (not isinstance(include, str) or not include.strip() or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)):
            raise LmmsEvalRuntimeError("include_path requires its configured include_path_sha256")
    for name in _PAIR_OPTIONS:
        if name in runtime:
            render_pair_option(runtime[name], name)


def _numeric_metrics(results: Mapping) -> dict[str, float]:
    out: dict[str, float] = {}
    for task, values in results.items():
        if not isinstance(values, Mapping):
            continue
        for metric, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            out[f"{task}.{metric}"] = float(value)
    return out


#: Names inside a task directory that are the interpreter's, not the task's.
#: lmms-eval imports the task's ``utils.py`` through ``--include_path``, so
#: CPython writes a bytecode cache into the directory while the library runs.
#: A digest that counted it would see the task source change underneath its own
#: evaluation and refuse the run it had just started -- which is what happened
#: on the first real GPU lease.
_NOT_TASK_SOURCE = ("__pycache__",)


def task_source_digest(path_like: object) -> str:
    """Identify a task directory by its source, ignoring bytecode caches.

    This is deliberately not ``payload_digest``: that hashes everything under a
    path, and everything under this path includes a ``__pycache__`` the library
    itself creates. What pins a task is the files a human wrote, so the digest
    is taken over the task's own files -- relative path and bytes, sorted --
    and a ``.pyc`` is excluded whether or not it existed when the digest was
    configured.
    """
    root = Path(path_like)
    if not root.is_dir():
        raise LmmsEvalRuntimeError("lmms-eval include_path must be a task directory")
    digest = hashlib.sha256()
    members = []
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root)
        if any(part in _NOT_TASK_SOURCE for part in relative.parts) or item.suffix == ".pyc":
            continue
        if item.is_symlink():
            raise LmmsEvalRuntimeError("lmms-eval task source cannot contain a symlink")
        if item.is_dir():
            continue
        if not item.is_file():
            raise LmmsEvalRuntimeError("lmms-eval task source contains an unsafe file type")
        members.append((relative.as_posix(), item))
    if not members:
        raise LmmsEvalRuntimeError("lmms-eval task directory holds no task files")
    for relative, item in members:
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(item.read_bytes()).digest())
    return digest.hexdigest()


def _tree_digest(path_like: object, *, kind: str, required: bool) -> str | None:
    """The digest of a checkpoint directory or a task-source directory.

    Symlinks are refused rather than followed: the confined transfer refuses
    them too, so a candidate that contains one cannot be moved to a unit, and
    a digest that followed one would not describe what was evaluated.
    """
    path = Path(path_like) if isinstance(path_like, (str, os.PathLike)) else None
    if path is None or not path.exists():
        if required:
            raise LmmsEvalRuntimeError("lmms-eval candidate is missing")
        return None
    if path.is_symlink():
        raise LmmsEvalRuntimeError("lmms-eval candidate cannot be a symlink")
    if path.is_dir():
        files = 0
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise LmmsEvalRuntimeError("lmms-eval candidate contains an unsafe file type")
            files += item.is_file()
        if not files:
            raise LmmsEvalRuntimeError("lmms-eval candidate is empty")
    elif not path.is_file():
        raise LmmsEvalRuntimeError("lmms-eval candidate is not a regular file or directory")
    return payload_digest(kind=kind, answers={}, path=path)


@dataclass
class LmmsEvalAdapter:
    """lmms-eval driven over its own command line against a frozen checkpoint."""

    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "lmms_eval"
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    native_cli: bool = False
    expected_versions: Mapping[str, str] = field(default_factory=dict)
    native_model_args: Mapping[str, object] = field(default_factory=dict)
    include_path: str | None = None
    include_path_sha256: str | None = None
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "@sha256:" not in str(self.evaluator_fingerprint):
            raise ValueError("lmms-eval evaluator_fingerprint must be digest-pinned")
        if not self.command:
            raise ValueError("lmms-eval command is required")
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("lmms-eval timeout_s must be a positive integer")
        if not isinstance(self.expected_versions, Mapping) or any(
                not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or not isinstance(version, str) or not version.strip()
                for name, version in self.expected_versions.items()):
            raise ValueError(
                "lmms-eval dependency versions must be explicit package/version strings")
        object.__setattr__(self, "native_model_args", freeze_json(self.native_model_args))
        render_pair_option(self.native_model_args, "model_args")
        if "pretrained" in self.native_model_args:
            raise LmmsEvalRuntimeError("pretrained is bound to the submitted candidate")

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "LmmsEvalAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise LmmsEvalRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        native_cli = command is None
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise LmmsEvalRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise LmmsEvalRuntimeError("env must map nonempty names to strings")
        if native_cli:
            _native_options(runtime)
            if "pretrained" in (runtime.get("model_args") or {}):
                raise LmmsEvalRuntimeError("pretrained is bound to the submitted candidate")
            command = [str(runtime.get("python") or sys.executable), "-m", "lmms_eval",
                       "--model", str(runtime.get("model") or "hf"),
                       "--model_args", "{model_args}",
                       "--tasks", "{suite}",
                       "--output_path", "{results_dir}"]
            for option in ("limit", "offset", "batch_size", "num_fewshot", "seed", "max_tokens"):
                if runtime.get(option) is not None:
                    command.extend(["--" + option, str(runtime[option])])
            for option in _FLAGS:
                if runtime.get(option) is True:
                    command.append("--" + option)
            for option in ("include_path", "device", "system_instruction", "verbosity"):
                if runtime.get(option) is not None:
                    command.extend(["--" + option, str(runtime[option])])
            if runtime.get("gen_kwargs") is not None:
                command.extend(["--gen_kwargs", render_pair_option(runtime["gen_kwargs"], "gen_kwargs")])
        elif not isinstance(command, (list, tuple)) or not command:
            raise LmmsEvalRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise LmmsEvalRuntimeError("evaluator fingerprint or image is required")
        dependencies = runtime.get("dependencies", {})
        if not isinstance(dependencies, Mapping):
            raise LmmsEvalRuntimeError("lmms-eval dependencies must be a version mapping")
        pins = dict(dependencies)
        if "version" in runtime:
            version = runtime["version"]
            if not isinstance(version, str) or not version.strip():
                raise LmmsEvalRuntimeError("lmms-eval version must be explicit")
            if pins.get(DISTRIBUTION, version) != version:
                raise LmmsEvalRuntimeError("lmms-eval library version declarations conflict")
            pins[DISTRIBUTION] = version
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env=dict(environment),
            native_cli=native_cli,
            expected_versions=pins,
            native_model_args=runtime.get("model_args", {}) if native_cli else {},
            include_path=runtime.get("include_path") if native_cli else None,
            include_path_sha256=runtime.get("include_path_sha256") if native_cli else None,
        )

    # -------------------------------------------------------------- internals
    def _verify_task_source(self) -> str | None:
        if self.include_path is None:
            return None
        digest = task_source_digest(self.include_path)
        if digest != self.include_path_sha256:
            raise LmmsEvalRuntimeError("lmms-eval custom task source differs from configured identity")
        return digest

    def _verify_versions(self, run: Path, env: Mapping[str, str]) -> dict[str, str]:
        if not self.expected_versions:
            return {}
        # The same interpreter the command will use. Reading distribution
        # metadata never imports the library or any model code.
        script = ("import json,sys;from importlib.metadata import version;"
                  "print(json.dumps({name:version(name) for name in json.loads(sys.argv[1])}))")
        try:
            result = subprocess.run(
                [self.command[0], "-c", script, json.dumps(sorted(self.expected_versions))],
                cwd=str(run), env=dict(env), capture_output=True, text=True,
                timeout=min(self.timeout_s, 60), check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise LmmsEvalRuntimeError("lmms-eval dependency version probe failed") from error
        if result.returncode != 0:
            raise LmmsEvalRuntimeError("lmms-eval declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise LmmsEvalRuntimeError(
                "lmms-eval dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise LmmsEvalRuntimeError(
                "lmms-eval dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, results_path: Path,
              run_dir: Path, target: Mapping[str, object], results_dir: Path) -> list[str]:
        replacements = {
            "{candidate}": str(candidate),
            "{target}": str(target_path),
            "{results}": str(results_path),
            "{results_dir}": str(results_dir),
            "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
            "{model_args}": render_pair_option(
                {"pretrained": str(candidate), **thaw_json(self.native_model_args)}, "model_args"),
        }
        official = self.native_cli and self.command[1:3] == ("-m", "lmms_eval")
        argv: list[str] = []
        for index, token in enumerate(self.command):
            if official:
                # Only the three generated option values are templates. User
                # text and directory names stay literal, so a checkpoint path
                # containing braces is not reinterpreted.
                previous = self.command[index - 1] if index else None
                marker = {"--model_args": "{model_args}", "--tasks": "{suite}",
                          "--output_path": "{results_dir}"}.get(previous)
                argv.append(replacements[marker] if marker == token else token)
                continue
            argv.append(re.sub(
                r"\{(?:candidate|target|results|results_dir|run_dir|suite|split|model_args)\}",
                lambda match: replacements[match.group()], token))
        return argv

    @staticmethod
    def _aggregated_result(results_dir: Path) -> Path:
        """Find the one aggregated result lmms-eval wrote.

        It lands at ``<output_path>/<model_name_sanitized>/<datetime>_results.json``
        -- the model directory is named by the library, and the file by a clock
        -- so neither component can be predicted and a ``results*.json`` glob
        matches nothing. The library's own rule is "results" in the name and a
        ``.json`` extension (``lmms_eval.utils.get_results_filenames``), and
        more than one match is refused rather than picked between.
        """
        if not results_dir.is_dir():
            raise LmmsEvalRuntimeError("lmms-eval wrote no output directory")
        found = sorted(item for item in results_dir.rglob("*.json")
                       if "results" in item.name and "_samples_" not in item.name)
        if len(found) != 1:
            raise LmmsEvalRuntimeError(
                f"lmms-eval did not write one unambiguous aggregated results JSON ({len(found)} found)")
        return found[0]

    def score(self, candidate: object, target: Mapping[str, object], *,
              run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        task_source_digest = self._verify_task_source()
        candidate_digest = _tree_digest(candidate, kind="final_model", required=self.native_cli)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise LmmsEvalRuntimeError("lmms-eval candidate differs from frozen submission")
        target_path = self.prepare(target, run_dir=run)
        results_path = run / "results.json"
        results_path.unlink(missing_ok=True)
        results_dir = run / ("lmms_eval_output_" + uuid.uuid4().hex[:12])
        env = os.environ.copy()
        env.update(self.env)
        observed_versions = self._verify_versions(run, env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           results_path=results_path, run_dir=run, target=target,
                           results_dir=results_dir),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_bytes(
                    value if isinstance(value, bytes) else (value or "").encode("utf-8"))
            raise LmmsEvalRuntimeError(f"lmms-eval timed out after {self.timeout_s}s") from exc
        (run / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (run / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0:
            raise LmmsEvalRuntimeError(
                f"lmms-eval exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}")
        if not results_path.is_file():
            results_path.write_bytes(self._aggregated_result(results_dir).read_bytes())
        try:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LmmsEvalRuntimeError("invalid lmms-eval results JSON") from exc
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, Mapping):
            raise LmmsEvalRuntimeError("lmms-eval results JSON needs a results object")
        if candidate_digest is not None and _tree_digest(
                candidate, kind="final_model", required=True) != candidate_digest:
            raise LmmsEvalRuntimeError("lmms-eval candidate changed during evaluation")
        metrics = _numeric_metrics(results)
        if not metrics:
            raise LmmsEvalRuntimeError("lmms-eval results contain no numeric metrics")
        if task_source_digest is not None:
            self._verify_task_source()
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise LmmsEvalRuntimeError("lmms-eval dependency versions changed during scoring")
        # Like the text harness, lmms-eval picks splits through task
        # definitions and has no --split flag. Read what it actually ran
        # instead of restating what the target declared.
        actual_splits: dict[str, object] = {}
        if self.native_cli:
            configs = raw.get("configs") or {}
            for task in results:
                config = configs.get(task)
                if not isinstance(config, Mapping):
                    raise LmmsEvalRuntimeError(
                        "lmms-eval results lack the executed task configuration")
                actual = config.get("test_split") or config.get("validation_split")
                actual_splits[str(task)] = actual
                if target.get("split") and actual != target["split"]:
                    raise LmmsEvalRuntimeError(
                        f"lmms-eval task {task} executed split={actual!r}, "
                        f"expected {target['split']!r}")
        metadata: dict[str, object] = {
            "library": "lmms-eval", "returncode": proc.returncode,
            "samples": raw.get("n-samples", {}), "task_versions": raw.get("versions", {}),
            "actual_splits": actual_splits,
            "model_name": raw.get("model_name"),
        }
        if task_source_digest is not None:
            metadata["custom_task_source_sha256"] = task_source_digest
        if observed_versions:
            metadata["dependency_versions"] = observed_versions
        receipt_path = run / "receipt.json"
        receipt_path.write_text(json.dumps({
            "schema": "multivac_rsi.evaluator_receipt.v1",
            "adapter": self.name,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "model_fingerprint": candidate_digest,
            "metrics": metrics,
            "source_results": str(results_path),
            "metadata": metadata,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        receipt = EvaluationReceipt(
            adapter=self.name,
            evaluator_fingerprint=self.evaluator_fingerprint,
            model_fingerprint=candidate_digest,
            metrics=metrics,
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


__all__ = ["LmmsEvalAdapter", "LmmsEvalRuntimeError", "DISTRIBUTION",
           "render_pair_option", "task_source_digest"]
