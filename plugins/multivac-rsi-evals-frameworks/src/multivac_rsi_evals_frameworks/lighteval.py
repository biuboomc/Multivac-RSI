"""Host-only adapter for Hugging Face lighteval, endpoint backend.

The adapter does not import ``lighteval``. The evaluator image supplies the
library and runs the configured command; this module standardizes its result
JSON into the platform receipt and feedback contracts.

What it measures is not a checkpoint. ``lighteval endpoint litellm`` asks a
served, OpenAI-compatible model the benchmark's questions and scores the
answers with the task's own metric, so the real model the result depends on is
the endpoint -- the way DeepEval's is the judge endpoint.

That has a consequence for what a receipt can promise, and it is worth being
exact about rather than implying more than is true. This bridge takes its
``fingerprint`` from the configuration, as the other command-line bridges do,
and it does NOT compute a protocol fingerprint over the endpoint's identity the
way the DeepEval and Ragas bridges do over their judge's. What it does instead
is record the served model -- ``model_name``, ``base_url``, ``provider`` -- in
the receipt's metadata as ``served_model``, and require ``model_name`` and
``base_url`` to be configured so that field can never be empty. So a score here
is attributable after the fact, but it is not *pinned*: moving the endpoint does
not move the fingerprint, and a configuration that wants that has to put the
endpoint in the fingerprint it supplies. A score from one served model is not a
score from another, and this is the weaker of the two guarantees.

A candidate path is optional, because an endpoint evaluation has no local
artefact to hash. When one is given it is hashed and checked against the frozen
submission, the way the lm-evaluation-harness bridge does.

Four facts about lighteval 0.13.0 are encoded here, and every one was read out
of the wheel or out of this library's own lock rather than assumed:

``--model-args`` is a comma-separated ``key=value`` string -- its own help says
``model_name={},base_url={},provider={}`` -- so this bridge renders it through
the same validated helper lmms-eval's does, and refuses a value containing a
comma or an equals sign instead of emitting a command line that would parse
into different arguments than the configuration asked for. The library also
accepts a config *file* in that position; that is the way to carry a value
with a comma in it, and it is deliberately not offered here because the comma
form is what this library's lock actually measured.

Task names are bare in 0.13.0. They are not the four-part
``suite|task|fewshot|truncate`` older versions took, and ``gsm8k|0`` is
``task|fewshot``.

``save_details`` is refused. It needs a git binary, through GitPython, and the
prepared image has none. For the same reason ``GIT_PYTHON_REFRESH=quiet`` is
set by default in the environment the command runs in -- GitPython refuses to
*import* without a git binary ("Bad git executable"), and lighteval imports it
on the main path, so without this the run dies before it asks a question. A
configuration may override it.

The aggregated result does not land at a predictable path. The library writes
``<output_dir>/results/<model_name>/results_<ISO timestamp>.json`` -- the model
directory is named by the library and the file by a clock -- so neither can be
predicted and a fixed filename finds nothing.

One thing a configuration cannot fix, recorded because it decides what this
adapter can be pointed at: constructing lighteval's task registry imports all
646 default task modules, and at least one of them downloads a file at import
time. An image with no egress cannot even list lighteval's tasks, so this
bridge is for a lease with the egress proxy, not an air-gapped one.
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
from multivac_rsi_evals_frameworks.lmms_eval import render_pair_option
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_frameworks._candidate_binding import (
    read_endpoint_candidate,
    read_prompt_candidate,
    validate_endpoint_url,
)


class LightevalRuntimeError(RuntimeError):
    pass


#: The distribution name, which the module name happens to match.
DISTRIBUTION = "lighteval"

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "fingerprint", "image", "python", "model_args", "tasks", "max_samples", "num_fewshot_seeds",
    "dataset_loading_processes", "custom_tasks", "remove_reasoning_tags", "reasoning_tags",
    "timeout_s", "env", "version", "dependencies", "command", "api_key_env",
    "load_tasks_multilingual", "job_id"})

#: The model-args keys this bridge requires a configuration to give, because
#: each one is part of what the receipt has to be able to say.
_REQUIRED_MODEL_ARGS = ("model_name", "base_url")

#: ``store_true``-style flags: present or absent, never a value.
_FLAGS = ("load_tasks_multilingual", "remove_reasoning_tags")

#: GitPython refuses to import without a git binary and lighteval imports it on
#: the main path, so an image without git dies before it asks a question. A
#: configuration may override this.
_ENV_DEFAULTS = {
    "GIT_PYTHON_REFRESH": "quiet",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "DO_NOT_TRACK": "1",
}


def _native_options(runtime: Mapping, *, candidate_kind: str = "") -> None:
    # Before the unknown-field check: this is the option whose failure mode is
    # least obvious, so it is told why rather than lumped in with a typo.
    if runtime.get("save_details"):
        raise LightevalRuntimeError(
            "save_details needs a git binary through GitPython and the prepared image has none; "
            "it is refused rather than left to fail after the model has answered every sample")
    if "save_details" in runtime:
        raise LightevalRuntimeError("save_details is not offered: the image has no git")
    for name in ("push_to_hub", "push_to_tensorboard", "results_org", "wandb", "public_run"):
        if name in runtime:
            raise LightevalRuntimeError(
                name + " is not offered: this bridge writes a platform receipt and publishes "
                "nothing")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise LightevalRuntimeError("unknown native lighteval runtime fields: "
                                    + ", ".join(sorted(unknown)))
    tasks = runtime.get("tasks")
    if tasks is not None and (not isinstance(tasks, str) or not tasks.strip()):
        raise LightevalRuntimeError("tasks must be a nonempty string")
    if isinstance(tasks, str) and tasks.count("|") > 1:
        # Older lighteval took suite|task|fewshot|truncate. 0.13.0 does not.
        raise LightevalRuntimeError(
            "lighteval 0.13.0 task names are bare or task|fewshot, not "
            "suite|task|fewshot|truncate")
    for name in ("python", "custom_tasks", "job_id", "api_key_env"):
        if name in runtime and (not isinstance(runtime[name], str) or not runtime[name].strip()):
            raise LightevalRuntimeError(name + " must be a nonempty string")
    for name in _FLAGS:
        if name in runtime and type(runtime[name]) is not bool:
            raise LightevalRuntimeError(name + " must be boolean")
    samples = runtime.get("max_samples")
    if samples is not None and (type(samples) is not int or samples <= 0):
        raise LightevalRuntimeError("max_samples must be a positive integer")
    for name in ("num_fewshot_seeds", "dataset_loading_processes"):
        value = runtime.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise LightevalRuntimeError(name + " must be a positive integer")
    model_args = runtime.get("model_args")
    is_endpoint_cand = candidate_kind == "endpoint"
    if model_args is None and is_endpoint_cand:
        model_args = {}
    if not isinstance(model_args, Mapping) or (not model_args and not is_endpoint_cand):
        raise LightevalRuntimeError(
            "model_args must be an object naming at least " + " and ".join(_REQUIRED_MODEL_ARGS))
    if not is_endpoint_cand:
        missing = [name for name in _REQUIRED_MODEL_ARGS if not str(model_args.get(name, "")).strip()]
        if missing:
            raise LightevalRuntimeError("model_args must name " + ", ".join(missing)
                                        + ": the receipt has to be able to say which served model "
                                          "answered")
    if model_args:
        if model_args.get("base_url") is not None:
            validate_endpoint_url(model_args["base_url"], error=LightevalRuntimeError)
        render_pair_option(model_args, "model_args", error=LightevalRuntimeError)
    tags = runtime.get("reasoning_tags")
    if tags is not None and not isinstance(tags, str):
        raise LightevalRuntimeError("reasoning_tags must be the library's own string form")


def _numeric_metrics(results: Mapping) -> dict[str, float]:
    out: dict[str, float] = {}
    for task, values in results.items():
        if not isinstance(values, Mapping):
            continue
        for metric, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if isinstance(value, float) and not math.isfinite(value):
                continue
            out[f"{task}.{metric}"] = float(value)
    return out


def _candidate_digest(candidate: object, *, required: bool) -> str | None:
    """The digest of an optional candidate.

    An endpoint evaluation has no local artefact to hash -- the model is
    served -- so a candidate is optional here. When one is given it is hashed
    and checked, so a configuration that does freeze something (a prompt set, a
    served-model descriptor) still gets the frozen-submission guarantee.
    """
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        if required:
            raise LightevalRuntimeError("lighteval candidate is missing")
        return None
    if path.is_symlink():
        raise LightevalRuntimeError("lighteval candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise LightevalRuntimeError("lighteval candidate contains an unsafe file type")
    elif not path.is_file():
        raise LightevalRuntimeError("lighteval candidate is not a regular file or directory")
    return payload_digest(kind="code", answers={}, path=path)


@dataclass
class LightevalAdapter:
    """lighteval's endpoint backend driven over its own command line."""

    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "lighteval"
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    native_cli: bool = False
    expected_versions: Mapping[str, str] = field(default_factory=dict)
    served_model: Mapping[str, object] = field(default_factory=dict)
    api_key_env: str | None = None
    candidate_kind: str = ""
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "@sha256:" not in str(self.evaluator_fingerprint):
            raise ValueError("lighteval evaluator_fingerprint must be digest-pinned")
        if not self.command:
            raise ValueError("lighteval command is required")
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("lighteval timeout_s must be a positive integer")
        if not isinstance(self.expected_versions, Mapping) or any(
                not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or not isinstance(version, str) or not version.strip()
                for name, version in self.expected_versions.items()):
            raise ValueError("lighteval dependency versions must be explicit package/version strings")
        object.__setattr__(self, "served_model", freeze_json(self.served_model))

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "LightevalAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise LightevalRuntimeError("target.evaluator_runtime is required")
        if "api_key" in runtime:
            raise LightevalRuntimeError(
                "the endpoint key is named by api_key_env, never written into the target: "
                "the target is written to the run directory")
        command = runtime.get("command")
        native_cli = command is None
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise LightevalRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise LightevalRuntimeError("env must map nonempty names to strings")
        candidate_kind = str(target.get("candidate_kind") or "")
        if native_cli:
            _native_options(runtime, candidate_kind=candidate_kind)
            if not str(runtime.get("tasks") or "").strip():
                raise LightevalRuntimeError("tasks is required")
            command = [str(runtime.get("python") or sys.executable), "-m", "lighteval",
                       "endpoint", "litellm",
                       "{model_args}", str(runtime["tasks"]),
                       "--output-dir", "{results_dir}"]
            for option, flag in (("max_samples", "--max-samples"),
                                 ("num_fewshot_seeds", "--num-fewshot-seeds"),
                                 ("dataset_loading_processes", "--dataset-loading-processes"),
                                 ("custom_tasks", "--custom-tasks"),
                                 ("reasoning_tags", "--reasoning-tags"),
                                 ("job_id", "--job-id")):
                if runtime.get(option) is not None:
                    command.extend([flag, str(runtime[option])])
            for option, flag in (("load_tasks_multilingual", "--load-tasks-multilingual"),
                                 ("remove_reasoning_tags", "--remove-reasoning-tags")):
                if runtime.get(option) is True:
                    command.append(flag)
        elif not isinstance(command, (list, tuple)) or not command:
            raise LightevalRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise LightevalRuntimeError("evaluator fingerprint or image is required")
        dependencies = runtime.get("dependencies", {})
        if not isinstance(dependencies, Mapping):
            raise LightevalRuntimeError("lighteval dependencies must be a version mapping")
        pins = dict(dependencies)
        if "version" in runtime:
            version = runtime["version"]
            if not isinstance(version, str) or not version.strip():
                raise LightevalRuntimeError("lighteval version must be explicit")
            if pins.get(DISTRIBUTION, version) != version:
                raise LightevalRuntimeError("lighteval library version declarations conflict")
            pins[DISTRIBUTION] = version
        merged = dict(_ENV_DEFAULTS)
        merged.update({str(k): str(v) for k, v in environment.items()})
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env=merged,
            native_cli=native_cli,
            expected_versions=pins,
            served_model=dict(runtime.get("model_args") or {}) if native_cli else {},
            api_key_env=(str(runtime["api_key_env"]) if runtime.get("api_key_env") else None),
            candidate_kind=candidate_kind,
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
            raise LightevalRuntimeError("lighteval dependency version probe failed") from error
        if result.returncode != 0:
            raise LightevalRuntimeError("lighteval declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise LightevalRuntimeError(
                "lighteval dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise LightevalRuntimeError(
                "lighteval dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, results_path: Path,
              run_dir: Path, target: Mapping[str, object], results_dir: Path,
              model_args_override: str | None = None) -> list[str]:
        rendered_model_args = (
            model_args_override
            if model_args_override is not None
            else (render_pair_option(thaw_json(self.served_model), "model_args",
                                     error=LightevalRuntimeError)
                  if self.served_model else "")
        )
        replacements = {
            "{candidate}": str(candidate),
            "{target}": str(target_path),
            "{results}": str(results_path),
            "{results_dir}": str(results_dir),
            "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
            "{model_args}": rendered_model_args,
        }
        official = self.native_cli and self.command[1:5] == ("-m", "lighteval",
                                                             "endpoint", "litellm")
        argv: list[str] = []
        for index, token in enumerate(self.command):
            if official:
                # The model-args value is the one generated template; task
                # names and directory names stay literal.
                argv.append(replacements["{model_args}"] if token == "{model_args}"
                            else (replacements["{results_dir}"]
                                  if token == "{results_dir}"
                                  and self.command[index - 1] == "--output-dir" else token))
                continue
            argv.append(re.sub(
                r"\{(?:candidate|target|results|results_dir|run_dir|suite|split|model_args)\}",
                lambda match: replacements[match.group()], token))
        return argv

    @staticmethod
    def _aggregated_result(results_dir: Path) -> Path:
        """Find the one aggregated result lighteval wrote.

        It lands at ``<output_dir>/results/<model_name>/results_<ISO
        timestamp>.json``: the model directory is named by the library and the
        file by a clock, so neither component can be predicted.
        """
        if not results_dir.is_dir():
            raise LightevalRuntimeError("lighteval wrote no output directory")
        found = sorted(results_dir.rglob("results_*.json"))
        if len(found) != 1:
            raise LightevalRuntimeError(
                f"lighteval did not write one unambiguous results JSON ({len(found)} found)")
        return found[0]

    def score(self, candidate: object, target: Mapping[str, object], *,
              run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        candidate_digest = _candidate_digest(candidate, required=False)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise LightevalRuntimeError("lighteval candidate differs from frozen submission")
        if self.api_key_env and not os.environ.get(self.api_key_env, "").strip():
            raise LightevalRuntimeError(
                "the endpoint key environment variable " + self.api_key_env
                + " is not set on the Host")
        effective_model_args = dict(thaw_json(self.served_model)) if self.native_cli else {}
        model_args_override: str | None = None
        prompt_sha256: str | None = None
        if self.native_cli:
            if self.candidate_kind == "endpoint":
                if candidate is not None:
                    cand_model, cand_url = read_endpoint_candidate(candidate, error=LightevalRuntimeError)
                    effective_model_args["model_name"] = cand_model
                    effective_model_args["base_url"] = cand_url
                    model_args_override = render_pair_option(
                        effective_model_args, "model_args", error=LightevalRuntimeError
                    )
                elif not effective_model_args.get("model_name") or not effective_model_args.get("base_url"):
                    raise LightevalRuntimeError(
                        "lighteval endpoint evaluation requires a candidate JSON with model and base_url "
                        "when runtime omits model_args.model_name/base_url")
            elif self.candidate_kind == "code":
                prompt_text = read_prompt_candidate(candidate, error=LightevalRuntimeError)
                prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
                # Valid JSON is valid YAML 1.2 (parsed by yaml.safe_load in LiteLLMModelConfig.from_path)
                # with zero YAML injection surface.
                model_yaml = run / "lighteval_model.yaml"
                run.mkdir(parents=True, exist_ok=True)
                model_yaml.write_text(
                    json.dumps(
                        {"model_parameters": {**effective_model_args, "system_prompt": prompt_text}},
                        ensure_ascii=False, indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )
                model_args_override = str(model_yaml)
        target_path = self.prepare(target, run_dir=run)
        results_path = run / "results.json"
        results_path.unlink(missing_ok=True)
        results_dir = run / ("lighteval_output_" + uuid.uuid4().hex[:12])
        env = os.environ.copy()
        env.update(self.env)
        if self.native_cli and not self.api_key_env:
            env["OPENAI_API_KEY"] = "EMPTY"
        observed_versions = self._verify_versions(run, env)
        try:
            proc = subprocess.run(
                self._argv(candidate=candidate, target_path=target_path,
                           results_path=results_path, run_dir=run, target=target,
                           results_dir=results_dir,
                           model_args_override=model_args_override),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_bytes(
                    value if isinstance(value, bytes) else (value or "").encode("utf-8"))
            raise LightevalRuntimeError(f"lighteval timed out after {self.timeout_s}s") from exc
        (run / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (run / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0:
            raise LightevalRuntimeError(
                f"lighteval exited {proc.returncode}: {(proc.stderr or proc.stdout)[-1000:]}")
        if not results_path.is_file():
            results_path.write_bytes(self._aggregated_result(results_dir).read_bytes())
        try:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LightevalRuntimeError("invalid lighteval results JSON") from exc
        results = raw.get("results") if isinstance(raw, Mapping) else None
        if not isinstance(results, Mapping):
            raise LightevalRuntimeError("lighteval results JSON needs a results object")
        metrics = _numeric_metrics(results)
        if not metrics:
            raise LightevalRuntimeError("lighteval results contain no numeric metrics")
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise LightevalRuntimeError("lighteval dependency versions changed during scoring")
        config_general = raw.get("config_general") if isinstance(raw, Mapping) else {}
        metadata: dict[str, object] = {
            "library": "lighteval", "returncode": proc.returncode,
            "task_versions": raw.get("versions", {}),
            "served_model": (effective_model_args if self.native_cli else thaw_json(self.served_model)),
            "tasks_executed": sorted(str(task) for task in results),
        }
        if isinstance(config_general, Mapping):
            for key in ("model_name", "total_evaluation_time_secondes", "num_fewshot_seeds"):
                if config_general.get(key) is not None:
                    metadata[key] = config_general[key]
        if observed_versions:
            metadata["dependency_versions"] = observed_versions
        if prompt_sha256 is not None:
            metadata["candidate_system_prompt_sha256"] = prompt_sha256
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


__all__ = ["LightevalAdapter", "LightevalRuntimeError", "DISTRIBUTION"]
