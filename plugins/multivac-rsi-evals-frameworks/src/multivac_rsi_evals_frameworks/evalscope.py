"""Host-only adapter for ModelScope evalscope, openai_api (endpoint) eval type.

The adapter does not import ``evalscope``. The evaluator image supplies the
library and runs the configured command; this module standardizes its report
JSON into the platform receipt and feedback contracts.

Like the lighteval bridge, what it measures is a served OpenAI-compatible model
rather than a checkpoint, so the served model's identity is recorded in the
receipt and ``model`` plus ``api_url`` are required in order that it cannot be
empty. A candidate path is optional and checked against the frozen submission
when one is given.

Seven things about evalscope 1.14.1 are encoded here, each read out of the
wheel or out of a real report rather than assumed, and the first is the one
that matters most.

**The key stays out of the command line.** ``evalscope``'s openai-compatible
model does ``self.api_key = api_key or os.environ.get('EVALSCOPE_API_KEY')``,
so there is an environment path -- but ``TaskConfig.api_key`` defaults to
``SecretStr('EMPTY')``, and ``get_secret_value`` turns that into the truthy
string ``"EMPTY"``, which wins the ``or`` and makes the environment variable
dead on the default path. Passing ``--api-key`` with an *empty* value is what
re-enables it: ``get_secret_value(SecretStr(''))`` is ``''``, which is falsy.
So this bridge always passes an empty ``--api-key`` and exports
``EVALSCOPE_API_KEY`` into the child's environment from the variable the
configuration names. The key is therefore never an argv element, never in the
target written to the run directory, and ``api_key`` in the target is refused
outright.

``--dataset-args`` is JSON (``type=json.loads``), not the comma-separated
``key=value`` that lmms-eval's and lighteval's model options take. Two
libraries in this family, two grammars; this one gets a JSON document and the
bridge validates it is finite JSON rather than rendering pairs.

Reading the report is not a flatten.  A ``schema_version: 2`` report declares
its own shape -- ``metrics[].identity``, the ``categories[].subsets[]`` beneath
each one, and a ``primary_metric_identity`` naming the metric that is the
headline -- and a generic walk over it loses that shape.  A single
``general_qa`` report holds thirteen metrics whose ``identity.name`` is only
``bleu`` or ``rouge``, so flattening on names collapses them; flattening on the
subset names below them collapses all thirteen onto one key and reports whichever
was written last.  This bridge reads the declared structure instead, labels each
metric by its full identity, and reports the primary metric the library names
rather than choosing one itself.

A metric the library failed to compute is dropped, not reported as its score.
``general_qa`` computes BLEU through NLTK, which fetches ``punkt_tab`` on first
use; in an offline image that raises on every item, and the library records the
exception per sample while still aggregating the metric as ``0.0``.  That zero
is indistinguishable from a model that genuinely scored zero, so the per-sample
``metric_errors`` are read and the affected metrics are moved out of the metrics
and into ``metadata["metric_errors"]`` with the item count.  An auxiliary metric
failing this way is recorded and the run still scores; the primary metric
failing this way is refused, because then there is no score.

``--eval-type`` is ``openai_api``, and this is a correction to this library's
own lock record. That record says the value is ``server`` -- it is not, and
``server`` is not one of the choices 1.14.1 offers at all. The enum is
``evalscope.constants.EvalType`` and for an OpenAI-compatible endpoint the
member is ``OPENAI_API = 'openai_api'``; the full choice list the CLI prints on
a bad value is ``llm_ckpt, openai_api, systemone_api, autotrust_api,
openai_responses_api, anthropic_api, litellm, mock_llm, text2image,
text2speech, image_editing, custom``. The lock was right that 1.14.1 refuses a
wrong value loudly and names the alternatives, which is how this was found
again; it was wrong about which value to use. It is hard-coded here rather than
configurable because ``openai_api`` is the one that has been driven; the
others exist and none has been.

``--no-timestamp`` is passed always. Without it evalscope appends a timestamped
subdirectory to ``work_dir``, which would make the report path unpredictable in
the same way lmms-eval's and lighteval's are. With it the report is under
``<work_dir>/reports/``, so this is the one bridge in the set that does not
have to hunt for a clock-named file.

The library ships no ``evalscope/__main__.py``, so ``python -m evalscope``
fails with "'evalscope' is a package and cannot be directly executed". Its
console script is ``evalscope.cli.cli:run_cmd`` and that module has its own
``__main__`` guard, so this bridge runs ``-m evalscope.cli.cli`` -- the
library's own entry point, reached through the interpreter the configuration
chose rather than through a console script whose path would have to be guessed
from the interpreter's.

``use_cache`` is refused. It replays a previous output directory instead of
asking the model, so a run that set it would produce a number without
measuring anything -- the failure mode being that it looks like a successful
evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_frameworks._candidate_binding import (
    read_endpoint_candidate,
    read_prompt_candidate,
    validate_endpoint_url,
)


class EvalscopeRuntimeError(RuntimeError):
    pass


#: The distribution name, which the module name happens to match.
DISTRIBUTION = "evalscope"

#: The environment variable evalscope's openai-compatible model reads.
KEY_VARIABLE = "EVALSCOPE_API_KEY"

#: Child-process sitecustomize shim for Landlock ABI 1 workers.
#: Landlock ABI 1 has no ACCESS_FS_REFER, so every cross-directory os.replace()
#: fails with EXDEV even inside one writable root. evalscope 1.14.1's
#: TaskConfig.dump_yaml() writes configs/.task-config-*/task_config.yaml and
#: calls os.replace() into configs/task_config.yaml, which dies immediately
#: with Errno 18 under Landlock. On EXDEV for a regular file (without dir_fd
#: args), this shim writes a sibling temp file in the destination directory and
#: performs a Landlock-permitted same-directory atomic os.replace(), then
#: unlinks the source file.
_LANDLOCK_REPLACE_SHIM = """import errno
import os
import shutil
import uuid

_orig_replace = os.replace


def _landlock_safe_replace(src, dst, *args, **kwargs):
    try:
        return _orig_replace(src, dst, *args, **kwargs)
    except OSError as exc:
        if exc.errno != errno.EXDEV or args or kwargs:
            raise
        src_str = os.fspath(src)
        dst_str = os.fspath(dst)
        if os.path.islink(src_str) or not os.path.isfile(src_str):
            raise
        dst_dir = os.path.dirname(os.path.abspath(dst_str))
        tmp_same = os.path.join(dst_dir, f".rsi-replace-{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
        try:
            shutil.copyfile(src_str, tmp_same)
            _orig_replace(tmp_same, dst_str)
            os.unlink(src_str)
        except BaseException:
            try:
                os.unlink(tmp_same)
            except OSError:
                pass
            raise


os.replace = _landlock_safe_replace
"""

#: ``evalscope.constants.EvalType.OPENAI_API``. Not ``server``, which this
#: library's lock record names and 1.14.1 does not define.
EVAL_TYPE = "openai_api"

#: The ``schema_version`` of the report layout this bridge reads.
REPORT_SCHEMA = 2

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "fingerprint", "image", "python", "model", "model_id", "api_url", "api_key_env",
    "datasets", "dataset_args", "dataset_dir", "generation_config", "eval_batch_size",
    "limit", "repeats", "seed", "timeout_s", "env", "version", "dependencies", "command",
    "collect_perf", "ignore_errors", "analysis_report", "allow_unauthenticated_endpoint"})

#: Options this bridge does not offer, and why.
_REFUSED = {
    "use_cache": "it replays a previous output directory instead of asking the model, so the "
                 "run would report a number without measuring anything",
    "rerun_review": "it only means anything with use_cache, which is refused",
    "sandbox": "this bridge does not run sandboxed code evaluations",
    "use_sandbox": "this bridge does not run sandboxed code evaluations",
    "sandbox_type": "this bridge does not run sandboxed code evaluations",
    "agent_config": "this bridge does not run agent evaluations",
    "judge": "no judged benchmark has been verified through this bridge; configuring one would "
             "be a dependency on another model that nothing here has measured",
    "eval_backend": "only the native backend is offered",
    "eval_config": "a backend config file is not offered; the configuration is the target",
}

#: ``store_true``-style flags.
_FLAGS = ("ignore_errors", "analysis_report")


def _json_option(value, label: str) -> str:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        raise EvalscopeRuntimeError(label + " must be an object with nonempty string keys")
    try:
        return json.dumps(thaw_json(freeze_json(value)), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError) as error:
        raise EvalscopeRuntimeError(label + " must contain finite JSON values") from error


def _pairs_option(value, label: str) -> str:
    """``--model-args`` and ``--generation-config`` take comma-separated pairs."""
    from multivac_rsi_evals_frameworks.lmms_eval import render_pair_option
    return render_pair_option(value, label, error=EvalscopeRuntimeError)


def _native_options(runtime: Mapping, *, candidate_kind: str = "") -> None:
    for name, why in _REFUSED.items():
        if name in runtime:
            raise EvalscopeRuntimeError(name + " is not offered: " + why)
    if "api_key" in runtime:
        raise EvalscopeRuntimeError(
            "the endpoint key is named by api_key_env, never written into the target: the "
            "target is written to the run directory, and this bridge keeps the key out of the "
            "command line too")
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise EvalscopeRuntimeError("unknown native evalscope runtime fields: "
                                    + ", ".join(sorted(unknown)))
    allow_unauth = runtime.get("allow_unauthenticated_endpoint", False)
    if type(allow_unauth) is not bool:
        raise EvalscopeRuntimeError("allow_unauthenticated_endpoint must be boolean")
    is_endpoint_cand = candidate_kind == "endpoint"
    required_fields = () if is_endpoint_cand else (
        ("model", "api_url") if allow_unauth else ("model", "api_url", "api_key_env")
    )
    for name in required_fields:
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise EvalscopeRuntimeError(
                name + " is required: an endpoint evaluation has to say which served model "
                "answered and where")
    for name in ("model", "api_url", "api_key_env"):
        if name in runtime and runtime[name] is not None:
            if not isinstance(runtime[name], str) or not runtime[name].strip():
                raise EvalscopeRuntimeError(name + " must be a nonempty string")
    if isinstance(runtime.get("api_url"), str) and runtime["api_url"].strip():
        validate_endpoint_url(runtime["api_url"].strip(), error=EvalscopeRuntimeError)
    for name in ("model_id", "dataset_dir", "python"):
        if name in runtime and (not isinstance(runtime[name], str) or not runtime[name].strip()):
            raise EvalscopeRuntimeError(name + " must be a nonempty string")
    datasets = runtime.get("datasets")
    if (not isinstance(datasets, (list, tuple)) or not datasets
            or any(not isinstance(item, str) or not item.strip() for item in datasets)):
        raise EvalscopeRuntimeError("datasets must be a nonempty list of benchmark names")
    for name in _FLAGS:
        if name in runtime and type(runtime[name]) is not bool:
            raise EvalscopeRuntimeError(name + " must be boolean")
    if "collect_perf" in runtime and type(runtime["collect_perf"]) is not bool:
        raise EvalscopeRuntimeError("collect_perf must be boolean")
    limit = runtime.get("limit")
    if limit is not None and (type(limit) not in (int, float) or not math.isfinite(limit)
                              or limit <= 0):
        raise EvalscopeRuntimeError("limit must be a positive number")
    for name in ("eval_batch_size", "repeats"):
        value = runtime.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise EvalscopeRuntimeError(name + " must be a positive integer")
    seed = runtime.get("seed")
    if seed is not None and type(seed) is not int:
        raise EvalscopeRuntimeError("seed must be an integer")
    if runtime.get("dataset_args") is not None:
        _json_option(runtime["dataset_args"], "dataset_args")
    if runtime.get("generation_config") is not None:
        _pairs_option(runtime["generation_config"], "generation_config")


def _metric_label(identity: Mapping) -> str:
    """A unique, stable name for one evalscope metric.

    ``identity`` is ``{name, aggregation, dimensions}``, and the name alone does
    not identify a metric: one ``general_qa`` report carries four ``bleu`` rows
    and nine ``rouge`` rows that differ only in their dimensions.  Keying on
    ``name`` collapses those thirteen onto two, and keying on the
    ``subsets[].name`` beneath them collapses all thirteen onto one -- whereupon
    whichever happens to be written last becomes the score.  The dimensions are
    sorted so the label does not depend on the report's key order.
    """
    name = identity.get("name")
    if not isinstance(name, str) or not name.strip():
        raise EvalscopeRuntimeError("evalscope metric identity carries no name")
    parts = [name.strip()]
    aggregation = identity.get("aggregation")
    if isinstance(aggregation, str) and aggregation.strip():
        parts.append(aggregation.strip())
    dimensions = identity.get("dimensions")
    if isinstance(dimensions, Mapping) and dimensions:
        parts.append(",".join(f"{key}={dimensions[key]}" for key in sorted(dimensions)))
    return "/".join(parts)


def _metric_errors(results_dir: Path) -> dict[str, dict[str, object]]:
    """Metrics evalscope recorded an error for and still aggregated as ``0.0``.

    ``general_qa`` computes BLEU through NLTK, and NLTK fetches its ``punkt_tab``
    tokenizer on first use.  Inside an offline image that lookup raises on every
    item; the library files the exception under the sample's ``metric_errors``,
    scores the sample zero, and the aggregate reads a clean ``0.0``.  A model
    that scored zero and a metric that never ran produce the same number, so the
    count of items that errored is the only thing that separates them -- which is
    why this is read from the per-sample reviews rather than from the aggregate.
    """
    out: dict[str, dict[str, object]] = {}
    reviews = results_dir / "reviews"
    if not reviews.is_dir():
        return out
    for path in sorted(reviews.rglob("*.jsonl")):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise EvalscopeRuntimeError("unreadable evalscope review: " + path.name) from exc
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalscopeRuntimeError(
                    "invalid evalscope review JSON: " + path.name) from exc
            if not isinstance(row, Mapping):
                continue
            sample = row.get("sample_score")
            score = sample.get("score") if isinstance(sample, Mapping) else None
            meta = score.get("metadata") if isinstance(score, Mapping) else None
            errors = meta.get("metric_errors") if isinstance(meta, Mapping) else None
            if not isinstance(errors, Mapping):
                continue
            for display_name, message in errors.items():
                entry = out.setdefault(str(display_name), {"items": 0, "error": ""})
                entry["items"] = int(entry["items"]) + 1
                if not entry["error"]:
                    entry["error"] = " ".join(str(message).split())[:200]
    return out


def _report_metrics(report: Mapping, *, prefix: str,
                    failed: Mapping[str, object]) -> tuple[dict[str, float], str | None]:
    """Read one evalscope report through its declared schema.

    Returns the metrics, keyed ``<dataset>.<metric>`` at the dataset level and
    ``<dataset>.<subset>.<metric>`` beneath it, together with the key of the
    metric the report itself names in ``primary_metric_identity``.  Metrics named
    in ``failed`` are left out rather than recorded as the zero the library gives
    them; see :func:`_metric_errors`.
    """
    schema = report.get("schema_version")
    if schema != REPORT_SCHEMA:
        raise EvalscopeRuntimeError(
            f"evalscope report schema {schema!r} is not the one this bridge reads "
            f"({REPORT_SCHEMA}); the metric layout it reads is schema-specific")
    summary = report.get("execution_summary")
    if isinstance(summary, Mapping):
        if summary.get("incomplete"):
            raise EvalscopeRuntimeError("evalscope reports an incomplete evaluation")
        errored = summary.get("errored")
        if isinstance(errored, (int, float)) and not isinstance(errored, bool) and errored:
            raise EvalscopeRuntimeError(
                f"evalscope errored on {errored} of {summary.get('requested')} items")
    reason = report.get("primary_metric_unavailable_reason")
    if reason:
        raise EvalscopeRuntimeError("evalscope could not compute its primary metric: "
                                    + " ".join(str(reason).split())[:200])
    metrics = report.get("metrics")
    if not isinstance(metrics, (list, tuple)) or not metrics:
        raise EvalscopeRuntimeError("evalscope report carries no metrics")
    primary = report.get("primary_metric_identity")
    primary_label = _metric_label(primary) if isinstance(primary, Mapping) else None
    out: dict[str, float] = {}
    primary_key = None
    for entry in metrics:
        if not isinstance(entry, Mapping):
            raise EvalscopeRuntimeError("evalscope metric entry is not an object")
        identity = entry.get("identity")
        if not isinstance(identity, Mapping):
            raise EvalscopeRuntimeError("evalscope metric entry carries no identity")
        label = _metric_label(identity)
        semantics = entry.get("semantics")
        display = semantics.get("metric_name") if isinstance(semantics, Mapping) else None
        if isinstance(display, str) and display in failed:
            if label == primary_label:
                raise EvalscopeRuntimeError(
                    f"evalscope's primary metric {display} errored on "
                    f"{failed[display]['items']} items and was aggregated as a score: "
                    + str(failed[display]["error"]))
            continue
        score = entry.get("score")
        if (isinstance(score, (int, float)) and not isinstance(score, bool)
                and math.isfinite(float(score))):
            key = ".".join([prefix, label]) if prefix else label
            out[key] = float(score)
            if label == primary_label:
                primary_key = key
        for category in entry.get("categories") or ():
            if not isinstance(category, Mapping):
                continue
            for subset in category.get("subsets") or ():
                if not isinstance(subset, Mapping):
                    continue
                name = subset.get("name")
                value = subset.get("score")
                if (isinstance(name, str) and name and isinstance(value, (int, float))
                        and not isinstance(value, bool) and math.isfinite(float(value))):
                    out[".".join([part for part in (prefix, name, label) if part])] = float(value)
    return out, primary_key


def _candidate_digest(candidate: object) -> str | None:
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        return None
    if path.is_symlink():
        raise EvalscopeRuntimeError("evalscope candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise EvalscopeRuntimeError("evalscope candidate contains an unsafe file type")
    elif not path.is_file():
        raise EvalscopeRuntimeError("evalscope candidate is not a regular file or directory")
    return payload_digest(kind="code", answers={}, path=path)


@dataclass
class EvalscopeAdapter:
    """evalscope's openai_api eval type driven over its own command line."""

    evaluator_fingerprint: str
    command: tuple[str, ...]
    name: str = "evalscope"
    timeout_s: int = 7200
    env: Mapping[str, str] = field(default_factory=dict)
    native_cli: bool = False
    expected_versions: Mapping[str, str] = field(default_factory=dict)
    served_model: Mapping[str, object] = field(default_factory=dict)
    api_key_env: str | None = None
    benchmarks: tuple[str, ...] = ()
    candidate_kind: str = ""
    allow_unauthenticated_endpoint: bool = False
    dataset_args: Mapping[str, object] | None = None
    _last_receipt: EvaluationReceipt | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if "@sha256:" not in str(self.evaluator_fingerprint):
            raise ValueError("evalscope evaluator_fingerprint must be digest-pinned")
        if not self.command:
            raise ValueError("evalscope command is required")
        if type(self.timeout_s) is not int or self.timeout_s <= 0:
            raise ValueError("evalscope timeout_s must be a positive integer")
        if not isinstance(self.expected_versions, Mapping) or any(
                not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                or not isinstance(version, str) or not version.strip()
                for name, version in self.expected_versions.items()):
            raise ValueError("evalscope dependency versions must be explicit package/version strings")
        object.__setattr__(self, "served_model", freeze_json(self.served_model))
        if self.dataset_args is not None:
            object.__setattr__(self, "dataset_args", freeze_json(self.dataset_args))

    @classmethod
    def from_target(cls, target: Mapping[str, object]) -> "EvalscopeAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise EvalscopeRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        native_cli = command is None
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise EvalscopeRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise EvalscopeRuntimeError("env must map nonempty names to strings")
        if KEY_VARIABLE in environment:
            raise EvalscopeRuntimeError(
                KEY_VARIABLE + " is set by this bridge from api_key_env, not by configuration: "
                "a key written into env would be a key in the target on disk")
        candidate_kind = str(target.get("candidate_kind") or "")
        benchmarks: tuple[str, ...] = ()
        raw_dataset_args = None
        if native_cli:
            _native_options(runtime, candidate_kind=candidate_kind)
            benchmarks = tuple(str(item) for item in runtime["datasets"])
            raw_dataset_args = runtime.get("dataset_args")
            # NOT "-m evalscope": the distribution ships no evalscope/__main__.py
            # and python refuses a package without one. Its console script is
            # evalscope.cli.cli:run_cmd, and that module carries its own
            # __main__ guard, so -m on the module is the library's own entry
            # point reached through the interpreter this configuration chose.
            static_model = str(runtime["model"]).strip() if runtime.get("model") else "{model}"
            static_api_url = str(runtime["api_url"]).strip() if runtime.get("api_url") else "{api_url}"
            command = [str(runtime.get("python") or sys.executable),
                       "-m", "evalscope.cli.cli", "eval",
                       "--model", static_model,
                       "--api-url", static_api_url,
                       # Empty on purpose: a truthy api_key beats the
                       # EVALSCOPE_API_KEY environment path inside the library.
                       "--api-key", "",
                       # EvalType.OPENAI_API. See the module docstring: the
                       # library lock records "server", which 1.14.1 does not
                       # have at all.
                       "--eval-type", EVAL_TYPE,
                       "--datasets", *benchmarks,
                       "--work-dir", "{results_dir}",
                       # Without this evalscope appends a timestamp to work_dir
                       # and the report path stops being predictable.
                       "--no-timestamp"]
            if runtime.get("model_id") is not None:
                command.extend(["--model-id", str(runtime["model_id"])])
            if runtime.get("dataset_args") is not None:
                command.extend(["--dataset-args", _json_option(runtime["dataset_args"],
                                                               "dataset_args")])
            if runtime.get("generation_config") is not None:
                command.extend(["--generation-config",
                                _pairs_option(runtime["generation_config"], "generation_config")])
            for option, flag in (("dataset_dir", "--dataset-dir"), ("limit", "--limit"),
                                 ("repeats", "--repeats"), ("seed", "--seed"),
                                 ("eval_batch_size", "--eval-batch-size")):
                if runtime.get(option) is not None:
                    command.extend([flag, str(runtime[option])])
            for name in _FLAGS:
                if runtime.get(name) is True:
                    command.append("--" + name.replace("_", "-"))
            if runtime.get("collect_perf") is False:
                command.append("--no-collect-perf")
        elif not isinstance(command, (list, tuple)) or not command:
            raise EvalscopeRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise EvalscopeRuntimeError("evaluator fingerprint or image is required")
        dependencies = runtime.get("dependencies", {})
        if not isinstance(dependencies, Mapping):
            raise EvalscopeRuntimeError("evalscope dependencies must be a version mapping")
        pins = dict(dependencies)
        if "version" in runtime:
            version = runtime["version"]
            if not isinstance(version, str) or not version.strip():
                raise EvalscopeRuntimeError("evalscope version must be explicit")
            if pins.get(DISTRIBUTION, version) != version:
                raise EvalscopeRuntimeError("evalscope library version declarations conflict")
            pins[DISTRIBUTION] = version
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env={str(k): str(v) for k, v in environment.items()},
            native_cli=native_cli,
            expected_versions=pins,
            served_model=({"model": runtime.get("model"), "api_url": runtime.get("api_url"),
                           "model_id": runtime.get("model_id")} if native_cli else {}),
            api_key_env=(str(runtime["api_key_env"]) if runtime.get("api_key_env") else None),
            benchmarks=benchmarks,
            candidate_kind=candidate_kind,
            allow_unauthenticated_endpoint=bool(runtime.get("allow_unauthenticated_endpoint", False)),
            dataset_args=raw_dataset_args,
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
            raise EvalscopeRuntimeError("evalscope dependency version probe failed") from error
        if result.returncode != 0:
            raise EvalscopeRuntimeError("evalscope declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise EvalscopeRuntimeError(
                "evalscope dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise EvalscopeRuntimeError(
                "evalscope dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping[str, object], *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _argv(self, *, candidate: object, target_path: Path, run_dir: Path,
              target: Mapping[str, object], results_dir: Path,
              endpoint_override: tuple[str, str] | None = None,
              dataset_args_override: Mapping[str, object] | None = None) -> list[str]:
        replacements = {
            "{candidate}": str(candidate), "{target}": str(target_path),
            "{results_dir}": str(results_dir), "{run_dir}": str(run_dir),
            "{suite}": str(target.get("suite") or ""),
            "{split}": str(target.get("split") or ""),
        }
        argv: list[str] = []
        replaced_dataset_args = False
        for index, token in enumerate(self.command):
            if self.native_cli:
                prev = self.command[index - 1] if index > 0 else ""
                if token == "{results_dir}" and prev == "--work-dir":
                    argv.append(replacements["{results_dir}"])
                elif endpoint_override is not None and prev == "--model":
                    argv.append(endpoint_override[0])
                elif endpoint_override is not None and prev == "--api-url":
                    argv.append(endpoint_override[1])
                elif dataset_args_override is not None and prev == "--dataset-args":
                    argv.append(_json_option(dataset_args_override, "dataset_args"))
                    replaced_dataset_args = True
                else:
                    argv.append(token)
                continue
            argv.append(re.sub(r"\{(?:candidate|target|results_dir|run_dir|suite|split)\}",
                               lambda match: replacements[match.group()], token))
        if self.native_cli and dataset_args_override is not None and not replaced_dataset_args:
            argv.extend(["--dataset-args", _json_option(dataset_args_override, "dataset_args")])
        return argv

    def _report_files(self, results_dir: Path) -> list[Path]:
        """evalscope's reports, under a path ``--no-timestamp`` keeps stable."""
        reports = results_dir / "reports"
        if not reports.is_dir():
            raise EvalscopeRuntimeError(
                "evalscope wrote no reports directory; without --no-timestamp it would be under "
                "a timestamped subdirectory, which this bridge always suppresses")
        found = sorted(path for path in reports.rglob("*.json"))
        if not found:
            raise EvalscopeRuntimeError("evalscope wrote no report JSON")
        return found

    def score(self, candidate: object, target: Mapping[str, object], *,
              run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        candidate_digest = _candidate_digest(candidate)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise EvalscopeRuntimeError("evalscope candidate differs from frozen submission")
        effective_served = dict(thaw_json(self.served_model)) if self.native_cli else {}
        endpoint_override: tuple[str, str] | None = None
        dataset_args_override: dict[str, object] | None = None
        prompt_sha256: str | None = None
        if self.native_cli:
            if self.candidate_kind == "endpoint":
                if candidate is not None:
                    endpoint_override = read_endpoint_candidate(candidate, error=EvalscopeRuntimeError)
                    effective_served["model"] = endpoint_override[0]
                    effective_served["api_url"] = endpoint_override[1]
                elif not effective_served.get("model") or not effective_served.get("api_url"):
                    raise EvalscopeRuntimeError(
                        "evalscope endpoint evaluation requires a candidate JSON with model and base_url "
                        "when runtime omits static model/api_url")
            elif self.candidate_kind == "code":
                prompt_text = read_prompt_candidate(candidate, error=EvalscopeRuntimeError)
                prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
                merged_ds_args = dict(thaw_json(self.dataset_args)) if self.dataset_args is not None else {}
                for ds_name in self.benchmarks:
                    existing = merged_ds_args.get(ds_name)
                    if existing is None:
                        merged_ds_args[ds_name] = {"system_prompt": prompt_text}
                    elif isinstance(existing, Mapping):
                        merged_ds_args[ds_name] = {**existing, "system_prompt": prompt_text}
                    else:
                        raise EvalscopeRuntimeError(
                            f"evalscope dataset_args.{ds_name} must be an object to bind system_prompt")
                dataset_args_override = merged_ds_args
        key = ""
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise EvalscopeRuntimeError(
                    "the endpoint key environment variable " + self.api_key_env
                    + " is not set on the Host")
        target_path = self.prepare(target, run_dir=run)
        env = os.environ.copy()
        env.update(self.env)
        if key:
            # The one place the key is handled, and it is a child environment
            # rather than an argv element or anything written to disk.
            env[KEY_VARIABLE] = key
        elif self.native_cli and (self.allow_unauthenticated_endpoint or self.candidate_kind == "endpoint"):
            env[KEY_VARIABLE] = "EMPTY"
            env["OPENAI_API_KEY"] = "EMPTY"
        observed_versions = self._verify_versions(run, env)
        results_dir = run / ("evalscope_output_" + uuid.uuid4().hex[:12])
        with tempfile.TemporaryDirectory(prefix="evalscope_compat_") as compat_tmp:
            compat_dir = Path(compat_tmp)
            (compat_dir / "sitecustomize.py").write_text(_LANDLOCK_REPLACE_SHIM, encoding="utf-8")
            child_env = dict(env)
            existing_pp = child_env.get("PYTHONPATH", "")
            child_env["PYTHONPATH"] = (
                f"{compat_dir}{os.pathsep}{existing_pp}" if existing_pp else str(compat_dir)
            )
            try:
                proc = subprocess.run(
                    self._argv(candidate=candidate, target_path=target_path, run_dir=run,
                               target=target, results_dir=results_dir,
                               endpoint_override=endpoint_override,
                               dataset_args_override=dataset_args_override),
                    cwd=str(run), env=child_env, capture_output=True, text=True,
                    timeout=self.timeout_s, check=False)
            except subprocess.TimeoutExpired as exc:
                for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                    (run / name).write_bytes(
                        value if isinstance(value, bytes) else (value or "").encode("utf-8"))
                raise EvalscopeRuntimeError(f"evalscope timed out after {self.timeout_s}s") from exc
        for name, text in (("stdout.log", proc.stdout), ("stderr.log", proc.stderr)):
            body = text or ""
            if key:
                body = body.replace(key, "<redacted>")
            (run / name).write_text(body, encoding="utf-8")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout)[-1000:]
            if key:
                tail = tail.replace(key, "<redacted>")
            raise EvalscopeRuntimeError(f"evalscope exited {proc.returncode}: {tail}")
        reports = self._report_files(results_dir)
        failed = _metric_errors(results_dir)
        merged: dict[str, float] = {}
        bodies = []
        primaries: dict[str, str] = {}
        for path in reports:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise EvalscopeRuntimeError("invalid evalscope report JSON: " + path.name) from exc
            dataset = str(raw.get("dataset_name") or path.stem)
            bodies.append({"report": path.name, "dataset_name": raw.get("dataset_name")})
            found, primary_key = _report_metrics(raw, prefix=dataset, failed=failed)
            merged.update(found)
            if primary_key:
                primaries[dataset] = primary_key
        if not merged:
            raise EvalscopeRuntimeError("evalscope reports contain no numeric metrics")
        results_path = run / "results.json"
        results_path.write_text(json.dumps(
            {"reports": [p.name for p in reports], "metrics": merged},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise EvalscopeRuntimeError("evalscope dependency versions changed during scoring")
        metadata: dict[str, object] = {
            "library": "evalscope", "returncode": proc.returncode,
            "served_model": effective_served if self.native_cli else thaw_json(self.served_model),
            "benchmarks_requested": list(self.benchmarks),
            "reports": bodies,
        }
        if primaries:
            metadata["primary_metrics"] = dict(sorted(primaries.items()))
        if failed:
            # Left out of the metrics on purpose: the library scored these zero.
            metadata["metric_errors"] = {name: dict(sorted(body.items()))
                                         for name, body in sorted(failed.items())}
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


__all__ = ["EvalscopeAdapter", "EvalscopeRuntimeError", "DISTRIBUTION",
           "EVAL_TYPE", "KEY_VARIABLE", "REPORT_SCHEMA"]
