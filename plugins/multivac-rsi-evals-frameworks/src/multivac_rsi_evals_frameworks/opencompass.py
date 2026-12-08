r"""Host-only adapter for OpenCompass, its OpenAISDK model over a custom dataset.

The adapter does not import ``opencompass``. The evaluator image supplies the
library and runs the configured command; this module standardizes OpenCompass's
own summary table into the platform receipt and feedback contracts.

Six things about opencompass 0.5.4 are encoded here, each read out of the
installed package rather than assumed.

**OpenCompass is configured in Python, and the config is not an ordinary
Python file.** Its command line takes a config *module* as its positional
argument, and the only command-line shortcuts for a model are the Hugging Face
ones (``--hf-path`` and friends), which build a local model -- there is no
option that points it at an OpenAI-compatible endpoint. So an endpoint
evaluation needs a Python config.

That config is loaded by ``mmengine``'s ``Config.fromfile``, which for a file
with no ``_base_`` parses the module's AST in *lazy import* mode rather than
simply executing it. Lazy mode allows the ``from opencompass... import ...``
lines and plain assignments, and ``Config._get_base_modules`` rejects any
``with`` block whose context manager is not ``read_base`` --
``ConfigParsingError: Only 'read_base' context manager can be used in the
config``. The first version of this bridge had the config read its values from
a JSON sidecar with ``with open(...)``, and that is what mmengine refused. A
config here therefore cannot open a file, so the configured values have to be
*in* the config.

They are put there as a **single JSON literal** and nothing else, which is why
this is not string interpolation into code. :func:`render_config` serialises the
spec with ``json.dumps(..., ensure_ascii=True)`` and assigns it to one name. A
JSON document is also a valid Python literal expression for the types this spec
is restricted to -- ``str``, ``int``, ``float``, ``list`` and ``dict``, which
:func:`render_config` checks before rendering -- and JSON string escaping means
no configured string can terminate its own quote. The check that this holds is
not an argument but a test the bridge runs on every render: the rendered text is
parsed with ``ast.parse`` and the literal is read back with
``ast.literal_eval`` and compared to the spec, so a rendering that did not mean
exactly the spec fails before the library is started. Everything *around* the
literal is :data:`CONFIG_TEMPLATE`, which is fixed;
:data:`CONFIG_TEMPLATE_SHA256` is its digest and the rendered file's own digest
goes into the receipt beside it.

**The work directory is not where the results are.** ``main.py`` always does
``cfg['work_dir'] = osp.join(cfg.work_dir, dir_time_str)`` with ``dir_time_str``
a ``%Y%m%d_%H%M%S`` stamp, so what ``-w`` names is the *parent* and the run
lands in a clock-named child of it. The summary is then written by
``DefaultSummarizer`` to ``<work_dir>/<stamp>/summary/summary_<time>.csv``, with
two clock-named components in the path and no option to suppress either. A
bridge that looked for ``<work_dir>/summary`` would find nothing, so the summary
is found by searching, and finding more than one is an error rather than a
guess.

**``--debug`` is always passed, and not for debugging.** Without it OpenCompass
hands each task to a partitioner that spawns it as a separate process and logs
the failure to a file instead of failing, so a run whose inference never
happened still exits 0. With it the tasks run inline and a failure is the
command's failure.

**The key stays out of the command line and out of the config.** ``OpenAISDK``'s
``key`` parameter defaults to the sentinel string ``'ENV'``, which is what makes
it read the key from ``OPENAI_API_KEY`` rather than from the configuration. The
template therefore always passes ``key='ENV'`` -- it is not configurable -- and
the bridge exports the variable into the child from the variable the
configuration names. The key is never an argv element and never in the spec
written to the run directory, and ``key`` or ``api_key`` in a target is refused
outright.

``CustomDataset.load`` reads ``.jsonl`` or ``.csv`` and nothing else, with
``utf-8-sig``, and turns each row into a dataset column; which columns are the
prompt and which is the reference is ``reader_cfg``'s job. So the benchmark here
is a file the configuration points at, the same shape as the local dataset the
evalscope bridge takes, and a path that is neither ``.jsonl`` nor ``.csv`` is
refused before the library is started.

**A reasoning model needs its reasoning stripped before an exact match.** The
served model returns its thinking in the same content field as its answer, so
scoring it with ``EMEvaluator`` directly scores the thinking too. The
postprocessor is ``think_pred_postprocess(prediction, re_pattern)`` and the
pattern that worked on this endpoint is ``</think>\s*(.*)``. It is required
rather than defaulted: a bridge that silently applied no postprocessor to a
reasoning model would report a near-zero score that looked like a bad model.
"""
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Mapping

from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.evaluation_runtime import EvaluationReceipt
from multivac_rsi.monitor import payload_digest
from multivac_rsi_evals_frameworks._candidate_binding import (
    read_endpoint_candidate,
    read_prompt_candidate,
    validate_endpoint_url,
)

#: The distribution name pip knows.
DISTRIBUTION = "opencompass"

#: The environment variable OpenAISDK's key='ENV' sentinel reads.
KEY_VARIABLE = "OPENAI_API_KEY"

#: The sentinel that sends OpenAISDK to the environment for its key.
KEY_FROM_ENV = "ENV"

#: Dataset file formats CustomDataset.load accepts, and no others.
DATASET_SUFFIXES = (".jsonl", ".csv")

#: Configuration this bridge reads. Anything else is a configuration error.
_RUNTIME_FIELDS = frozenset({
    "version", "dependencies", "python", "command", "fingerprint", "timeout_s", "env",
    "model", "model_abbr", "api_base", "api_key_env", "dataset_path", "dataset_abbr",
    "input_columns", "output_column", "prompt", "think_re_pattern", "max_seq_len",
    "max_out_len", "query_per_second", "retry", "temperature", "max_num_workers",
    "dump_eval_details", "allow_unauthenticated_endpoint", "tokenizer_path"})

_REFUSED = {
    "key": "the endpoint key is named by api_key_env and reaches the library through "
           "OpenAISDK's key='ENV' sentinel; a key in the configuration would be a key in the "
           "spec written to the run directory",
    "api_key": "the endpoint key is named by api_key_env, never written into the target",
    "config": "the config module is written by this bridge from a fixed template it owns; a "
              "configured config file would be configuration turned into code",
    "hf_path": "the Hugging Face model shortcuts build a local model, and the subject here is "
               "a served endpoint",
    "hf_type": "the Hugging Face model shortcuts build a local model, and the subject here is "
               "a served endpoint",
    "slurm": "this bridge runs the library in the lease it was given, not through another "
             "scheduler",
    "dlc": "this bridge runs the library in the lease it was given, not through another "
           "scheduler",
    "reuse": "it replays a previous work directory instead of asking the model, so the run "
             "would report a number without measuring anything",
    "summarizer": "the default summarizer is the one whose output this bridge reads",
}

#: The config module, byte for byte, every run. Everything a target chooses
#: travels beside it in opencompass_spec.json; nothing from a target is ever
#: Python source. See the module docstring.
CONFIG_TEMPLATE = '''\
"""Written by multivac_rsi's opencompass bridge. Do not edit; it is generated.

Everything below the SPEC line is identical for every run. The SPEC itself is
one JSON literal, which mmengine's lazy-import config loader accepts as plain
data; this file cannot open a sidecar because that loader rejects a `with`
block whose context manager is not `read_base`.
"""
from opencompass.datasets import CustomDataset
from opencompass.models import OpenAISDK
from opencompass.openicl.icl_evaluator import EMEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.utils.text_postprocessors import think_pred_postprocess

SPEC = %(spec)s

_model = SPEC["model"]
_dataset = SPEC["dataset"]

models = [
    dict(
        type=OpenAISDK,
        abbr=_model["abbr"],
        path=_model["path"],
        openai_api_base=_model["api_base"],
        # Not configurable. OpenAI.__init__ does: if key == 'ENV', then
        # self.keys = os.getenv('OPENAI_API_KEY').split(','). This sentinel is
        # what sends it to the environment instead of to this file.
        key="ENV",
        max_seq_len=_model["max_seq_len"],
        max_out_len=_model["max_out_len"],
        query_per_second=_model["query_per_second"],
        retry=_model["retry"],
        temperature=_model["temperature"],
        tokenizer_path=_model.get("tokenizer_path"),
        batch_size=1,
        run_cfg=dict(num_gpus=0, num_procs=1),
    )
]

datasets = [
    dict(
        type=CustomDataset,
        abbr=_dataset["abbr"],
        path=_dataset["path"],
        reader_cfg=dict(
            input_columns=_dataset["input_columns"],
            output_column=_dataset["output_column"],
        ),
        infer_cfg=dict(
            prompt_template=dict(
                type=PromptTemplate,
                template=dict(
                    round=(
                        ([dict(role="SYSTEM", prompt=_dataset["system_prompt"])]
                         if "system_prompt" in _dataset else [])
                        + [dict(role="HUMAN", prompt=_dataset["prompt"])]
                    )
                ),
            ),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer, max_out_len=_model["max_out_len"]),
        ),
        eval_cfg=dict(
            evaluator=dict(type=EMEvaluator),
            # The served model returns its reasoning in the same content field
            # as its answer, so an exact match without this scores the
            # reasoning too.
            pred_postprocessor=dict(
                type=think_pred_postprocess,
                re_pattern=_dataset["think_re_pattern"],
            ),
        ),
    )
]
'''

#: The types a spec may hold. A JSON document of only these is also a valid
#: Python literal expression, which is what makes the rendering below safe.
SPEC_TYPES = (str, int, float, list, dict)


def _check_spec_types(node, trail="spec"):
    """Every value is one JSON-and-Python-literal type, or the render stops.

    ``bool`` and ``None`` are excluded on purpose: JSON writes them as ``true``,
    ``false`` and ``null``, which are not Python, so a spec holding one would
    render a config that does not parse. Nothing in this bridge's spec needs
    them.
    """
    if isinstance(node, bool) or node is None:
        raise OpencompassConfigurationError(
            trail + " is " + repr(node) + ": a boolean or null renders as JSON's true/false/"
            "null, which is not Python, so it cannot go into the config literal")
    if not isinstance(node, SPEC_TYPES):
        raise OpencompassConfigurationError(
            trail + " is a " + type(node).__name__ + ", which is not one of "
            + ", ".join(item.__name__ for item in SPEC_TYPES))
    if isinstance(node, float) and not math.isfinite(node):
        raise OpencompassConfigurationError(
            trail + " is not finite, and JSON's Infinity and NaN are not Python literals")
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                raise OpencompassConfigurationError(trail + " has a non-string key")
            _check_spec_types(value, trail + "." + key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _check_spec_types(value, trail + "[" + str(index) + "]")


def render_config(spec: Mapping) -> str:
    """The config text for one spec, with the spec as a single JSON literal.

    The round trip at the end is the guarantee: the rendered text is parsed and
    the literal read back, so a rendering that does not mean exactly ``spec``
    raises here rather than running.
    """
    _check_spec_types(dict(spec))
    literal = json.dumps(spec, ensure_ascii=True, sort_keys=True, indent=4, allow_nan=False)
    text = CONFIG_TEMPLATE % {"spec": literal}
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        raise OpencompassConfigurationError(
            "the rendered opencompass config does not parse") from error
    assigned = [node for node in tree.body
                if isinstance(node, ast.Assign)
                and any(getattr(t, "id", None) == "SPEC" for t in node.targets)]
    if len(assigned) != 1:
        raise OpencompassConfigurationError(
            "the rendered opencompass config does not carry exactly one SPEC assignment")
    try:
        read_back = ast.literal_eval(assigned[0].value)
    except (ValueError, SyntaxError) as error:
        raise OpencompassConfigurationError(
            "the rendered opencompass SPEC is not a literal") from error
    if read_back != json.loads(json.dumps(spec, allow_nan=False)):
        raise OpencompassConfigurationError(
            "the rendered opencompass SPEC does not read back as the spec it was given")
    # No with-block anywhere: mmengine rejects any context manager that is not
    # read_base, which is what the first version of this bridge tripped over.
    if any(isinstance(node, (ast.With, ast.AsyncWith)) for node in ast.walk(tree)):
        raise OpencompassConfigurationError(
            "the rendered opencompass config contains a with block, which mmengine's config "
            "loader refuses unless its context manager is read_base")
    return text


#: The digest of the fixed part. The rendered file's own digest goes into the
#: receipt beside it, because the spec literal differs per run.
CONFIG_TEMPLATE_SHA256 = hashlib.sha256(CONFIG_TEMPLATE.encode("utf-8")).hexdigest()


class OpencompassRuntimeError(RuntimeError):
    """OpenCompass could not be driven as configured."""


class OpencompassConfigurationError(ValueError):
    """The configuration cannot be executed as written."""


def _native_options(runtime: Mapping, *, candidate_kind: str = "") -> None:
    for name, why in _REFUSED.items():
        if name in runtime:
            raise OpencompassConfigurationError(name + " is not offered: " + why)
    unknown = set(runtime) - _RUNTIME_FIELDS
    if unknown:
        raise OpencompassConfigurationError(
            "unknown native opencompass runtime fields: " + ", ".join(sorted(unknown)))
    allow_unauth = runtime.get("allow_unauthenticated_endpoint", False)
    if type(allow_unauth) is not bool:
        raise OpencompassConfigurationError("allow_unauthenticated_endpoint must be boolean")
    is_endpoint_cand = candidate_kind == "endpoint"
    req_names = ["dataset_path", "output_column", "prompt", "think_re_pattern"]
    if not is_endpoint_cand:
        req_names = ["model", "api_base"] + ([] if allow_unauth else ["api_key_env"]) + req_names
    for name in req_names:
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise OpencompassConfigurationError(name + " is required")
    for name in ("model", "api_base", "api_key_env"):
        if name in runtime and runtime[name] is not None:
            if not isinstance(runtime[name], str) or not runtime[name].strip():
                raise OpencompassConfigurationError(name + " must be a nonempty string")
    if isinstance(runtime.get("api_base"), str) and runtime["api_base"].strip():
        validate_endpoint_url(runtime["api_base"].strip(), error=OpencompassConfigurationError)
    suffix = Path(runtime["dataset_path"]).suffix.lower()
    if suffix not in DATASET_SUFFIXES:
        raise OpencompassConfigurationError(
            "dataset_path must be one of " + ", ".join(DATASET_SUFFIXES)
            + ": CustomDataset.load reads those two formats and raises on anything else")
    columns = runtime.get("input_columns")
    if (not isinstance(columns, (list, tuple)) or not columns
            or any(not isinstance(item, str) or not item.strip() for item in columns)):
        raise OpencompassConfigurationError(
            "input_columns must be a nonempty list of column names")
    for name in columns:
        if "{" + name + "}" not in runtime["prompt"]:
            raise OpencompassConfigurationError(
                "input column " + name + " is not used by the prompt, so the library would "
                "read a column it never shows the model")
    try:
        re.compile(runtime["think_re_pattern"])
    except re.error as error:
        raise OpencompassConfigurationError(
            "think_re_pattern must be a valid regular expression") from error
    for name in ("max_seq_len", "max_out_len", "query_per_second", "retry",
                 "max_num_workers"):
        value = runtime.get(name)
        if value is not None and (type(value) is not int or value <= 0):
            raise OpencompassConfigurationError(name + " must be a positive integer")
    temperature = runtime.get("temperature")
    if temperature is not None and (isinstance(temperature, bool)
                                    or not isinstance(temperature, (int, float))
                                    or not math.isfinite(temperature) or temperature < 0):
        raise OpencompassConfigurationError("temperature must be a non-negative number")
    if "dump_eval_details" in runtime and type(runtime["dump_eval_details"]) is not bool:
        raise OpencompassConfigurationError("dump_eval_details must be boolean")
    if "tokenizer_path" in runtime and runtime["tokenizer_path"] is not None:
        tok = runtime["tokenizer_path"]
        if (not isinstance(tok, str) or not tok.strip()
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in tok)):
            raise OpencompassConfigurationError(
                "tokenizer_path must be a nonempty string without control characters")


def _summary_file(work_dir: Path) -> Path:
    """The one summary CSV, under two clock-named path components.

    ``main.py`` appends a ``%Y%m%d_%H%M%S`` stamp to whatever ``-w`` named, and
    ``DefaultSummarizer`` then writes ``summary/summary_<time>.csv`` inside it.
    Both names are the library's, so the file is found by searching rather than
    by construction -- and two of them means two runs wrote into one work
    directory, which is a condition to report and not to pick a winner from.
    """
    found = sorted(path for path in Path(work_dir).rglob("summary/summary_*.csv"))
    if not found:
        raise OpencompassRuntimeError(
            "OpenCompass wrote no summary CSV; DefaultSummarizer writes "
            "<work_dir>/<stamp>/summary/summary_<time>.csv, so none means summarizing did "
            "not finish")
    if len(found) > 1:
        raise OpencompassRuntimeError(
            "OpenCompass wrote " + str(len(found)) + " summary CSVs into one work directory: "
            + ", ".join(path.name for path in found))
    return found[0]


def _summary_metrics(path: Path, *, prefix: str) -> dict[str, float]:
    """One summary table, read as DefaultSummarizer writes it.

    The table is ``','.join(row)`` per line, with ``dataset, version, metric,
    mode`` and then one column per model. A cell that is not a number is the
    library's own ``-`` for a metric that did not apply.
    """
    try:
        rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OpencompassRuntimeError("unreadable OpenCompass summary: " + path.name) from exc
    if len(rows) < 2:
        raise OpencompassRuntimeError(
            "OpenCompass's summary " + path.name + " has no data rows, so nothing was scored")
    header = [cell.strip() for cell in rows[0]]
    try:
        metric_at = header.index("metric")
    except ValueError as exc:
        raise OpencompassRuntimeError(
            "OpenCompass's summary has no metric column: " + ", ".join(header)) from exc
    out: dict[str, float] = {}
    for row in rows[1:]:
        if len(row) <= metric_at:
            continue
        dataset = row[0].strip() or prefix
        metric = row[metric_at].strip()
        for index in range(metric_at + 1, min(len(row), len(header))):
            model = header[index].strip()
            raw = row[index].strip()
            if not raw or raw == "-" or not metric:
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                out[".".join(part for part in (dataset, model, metric) if part)] = value
    if not out:
        raise OpencompassRuntimeError(
            "OpenCompass's summary " + path.name + " carries no numeric score; a table of "
            "only '-' is what it writes when every metric was skipped")
    return out


def _candidate_digest(candidate: object) -> str | None:
    path = Path(candidate) if isinstance(candidate, (str, os.PathLike)) else None
    if path is None or not path.exists():
        return None
    if path.is_symlink():
        raise OpencompassRuntimeError("opencompass candidate cannot be a symlink")
    if path.is_dir():
        for item in path.rglob("*"):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise OpencompassRuntimeError(
                    "opencompass candidate contains an unsafe file type")
    elif not path.is_file():
        raise OpencompassRuntimeError(
            "opencompass candidate is not a regular file or directory")
    return payload_digest(kind="code", answers={}, path=path)


class OpencompassAdapter:
    """OpenCompass's OpenAISDK model over a custom dataset, scored by EMEvaluator."""

    def __init__(self, *, evaluator_fingerprint: str, command: tuple, name: str = "opencompass",
                 timeout_s: int = 7200, env: Mapping = None, native_cli: bool = False,
                 expected_versions: Mapping = None, spec: Mapping = None,
                 api_key_env: str = None, python: str = None,
                 candidate_kind: str = "", allow_unauthenticated_endpoint: bool = False) -> None:
        if "@sha256:" not in str(evaluator_fingerprint):
            raise ValueError("opencompass evaluator_fingerprint must be digest-pinned")
        if not command:
            raise ValueError("opencompass command is required")
        if type(timeout_s) is not int or timeout_s <= 0:
            raise ValueError("opencompass timeout_s must be a positive integer")
        self.evaluator_fingerprint = str(evaluator_fingerprint)
        self.command = tuple(str(token) for token in command)
        self.name = str(name)
        self.timeout_s = timeout_s
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.native_cli = bool(native_cli)
        self.expected_versions = dict(expected_versions or {})
        self.spec = freeze_json(spec or {})
        self.api_key_env = api_key_env
        self.python = str(python or self.command[0])
        self.candidate_kind = str(candidate_kind or "")
        self.allow_unauthenticated_endpoint = bool(allow_unauthenticated_endpoint)
        self._config_sha256 = None
        self._last_receipt = None

    @classmethod
    def from_target(cls, target: Mapping) -> "OpencompassAdapter":
        runtime = target.get("evaluator_runtime")
        if not isinstance(runtime, Mapping):
            raise OpencompassRuntimeError("target.evaluator_runtime is required")
        command = runtime.get("command")
        native_cli = command is None
        timeout = runtime.get("timeout_s", 7200)
        if type(timeout) is not int or timeout <= 0:
            raise OpencompassRuntimeError("timeout_s must be a positive integer")
        environment = runtime.get("env", {})
        if not isinstance(environment, Mapping) or any(
                not isinstance(key, str) or not key or not isinstance(value, str)
                for key, value in environment.items()):
            raise OpencompassRuntimeError("env must map nonempty names to strings")
        if KEY_VARIABLE in environment:
            raise OpencompassRuntimeError(
                KEY_VARIABLE + " is set by this bridge from api_key_env, not by configuration: "
                "a key written into env would be a key in the target on disk")
        python = str(runtime.get("python") or sys.executable)
        candidate_kind = str(target.get("candidate_kind") or "")
        spec = {}
        if native_cli:
            _native_options(runtime, candidate_kind=candidate_kind)
            static_model = str(runtime.get("model") or "").strip()
            static_api_base = str(runtime.get("api_base") or "").strip()
            spec = {
                "model": {
                    "abbr": str(runtime.get("model_abbr") or static_model),
                    "path": static_model,
                    "api_base": static_api_base,
                    "max_seq_len": int(runtime.get("max_seq_len", 16384)),
                    "max_out_len": int(runtime.get("max_out_len", 2048)),
                    "query_per_second": int(runtime.get("query_per_second", 1)),
                    "retry": int(runtime.get("retry", 2)),
                    "temperature": (float(runtime["temperature"])
                                    if runtime.get("temperature") is not None else 0.0),
                },
                "dataset": {
                    "abbr": str(runtime.get("dataset_abbr")
                                or Path(runtime["dataset_path"]).stem),
                    "path": str(runtime["dataset_path"]),
                    "input_columns": [str(item) for item in runtime["input_columns"]],
                    "output_column": str(runtime["output_column"]),
                    "prompt": str(runtime["prompt"]),
                    "think_re_pattern": str(runtime["think_re_pattern"]),
                },
            }
            if runtime.get("tokenizer_path") is not None:
                spec["model"]["tokenizer_path"] = runtime["tokenizer_path"].strip()
            # main.py carries its own __main__ guard, so -m on the CLI module is
            # the library's own console entry point reached through the
            # interpreter this configuration chose.
            command = [python, "-m", "opencompass.cli.main", "{config}",
                       "-w", "{results_dir}",
                       # Always: without it a task that never ran still exits 0.
                       "--debug"]
            if runtime.get("max_num_workers") is not None:
                command.extend(["--max-num-workers", str(runtime["max_num_workers"])])
            if runtime.get("dump_eval_details") is True:
                command.append("--dump-eval-details")
        elif not isinstance(command, (list, tuple)) or not command:
            raise OpencompassRuntimeError("evaluator_runtime.command must be a non-empty list")
        fingerprint = str(runtime.get("fingerprint") or runtime.get("image") or "").strip()
        if not fingerprint:
            raise OpencompassRuntimeError("evaluator fingerprint or image is required")
        dependencies = runtime.get("dependencies", {})
        if not isinstance(dependencies, Mapping):
            raise OpencompassRuntimeError("opencompass dependencies must be a version mapping")
        pins = dict(dependencies)
        if "version" in runtime:
            version = runtime["version"]
            if not isinstance(version, str) or not version.strip():
                raise OpencompassRuntimeError("opencompass version must be explicit")
            if pins.get(DISTRIBUTION, version) != version:
                raise OpencompassRuntimeError(
                    "opencompass library version declarations conflict")
            pins[DISTRIBUTION] = version
        return cls(
            evaluator_fingerprint=fingerprint,
            command=tuple(str(token) for token in command),
            timeout_s=timeout,
            env={str(k): str(v) for k, v in environment.items()},
            native_cli=native_cli,
            expected_versions=pins,
            spec=spec,
            api_key_env=(str(runtime["api_key_env"]) if runtime.get("api_key_env") else None),
            python=python,
            candidate_kind=candidate_kind,
            allow_unauthenticated_endpoint=bool(runtime.get("allow_unauthenticated_endpoint", False)),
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
            raise OpencompassRuntimeError(
                "opencompass dependency version probe failed") from error
        if result.returncode != 0:
            raise OpencompassRuntimeError("opencompass declared dependency is unavailable")
        try:
            observed = json.loads(result.stdout)
        except ValueError as error:
            raise OpencompassRuntimeError(
                "opencompass dependency probe returned invalid metadata") from error
        if observed != dict(self.expected_versions):
            raise OpencompassRuntimeError(
                "opencompass dependency version differs from configured protocol")
        return observed

    def prepare(self, target: Mapping, *, run_dir: Path) -> Path:
        run = Path(run_dir)
        run.mkdir(parents=True, exist_ok=True)
        path = run / "evaluation_target.json"
        path.write_text(json.dumps(thaw_json(target), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _write_config(self, run: Path, *, spec_override: Mapping | None = None) -> Path:
        """The rendered config. It holds the spec and never the key."""
        spec = thaw_json(spec_override if spec_override is not None else self.spec)
        if not spec:
            raise OpencompassRuntimeError(
                "opencompass config can only be written for the native CLI path")
        config = run / "opencompass_config.py"
        config.write_text(render_config(spec), encoding="utf-8")
        # Written beside it for a reader, and read by nothing: mmengine will
        # not let the config open it.
        (run / "opencompass_spec.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        self._config_sha256 = hashlib.sha256(config.read_bytes()).hexdigest()
        return config

    def _argv(self, *, config_path: Path, results_dir: Path) -> list:
        argv = []
        for index, token in enumerate(self.command):
            if token == "{config}":
                argv.append(str(config_path))
            elif token == "{results_dir}" and self.command[index - 1] in ("-w", "--work-dir"):
                argv.append(str(results_dir))
            else:
                argv.append(token)
        return argv

    def score(self, candidate: object, target: Mapping, *, run_dir: Path) -> EvaluationReceipt:
        run = Path(run_dir)
        self._last_receipt = None
        candidate_digest = _candidate_digest(candidate)
        context = target.get("execution_context")
        if (candidate_digest is not None and isinstance(context, Mapping)
                and context.get("candidate_sha256") is not None
                and context["candidate_sha256"] != candidate_digest):
            raise OpencompassRuntimeError(
                "opencompass candidate differs from frozen submission")
        key = ""
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "").strip()
            if not key:
                raise OpencompassRuntimeError(
                    "the endpoint key environment variable " + self.api_key_env
                    + " is not set on the Host")
        effective_spec = thaw_json(self.spec) if self.native_cli else {}
        prompt_sha256: str | None = None
        if self.native_cli:
            if self.candidate_kind == "endpoint":
                if candidate is not None:
                    cand_model, cand_url = read_endpoint_candidate(candidate, error=OpencompassRuntimeError)
                    effective_spec["model"]["path"] = cand_model
                    effective_spec["model"]["api_base"] = cand_url
                    if not effective_spec["model"].get("abbr"):
                        effective_spec["model"]["abbr"] = "candidate"
                elif not effective_spec["model"].get("path") or not effective_spec["model"].get("api_base"):
                    raise OpencompassRuntimeError(
                        "opencompass endpoint evaluation requires a candidate JSON with model and base_url "
                        "when runtime omits static model/api_base")
            elif self.candidate_kind == "code":
                prompt_text = read_prompt_candidate(candidate, error=OpencompassRuntimeError)
                prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
                effective_spec["dataset"]["system_prompt"] = prompt_text
        target_path = self.prepare(target, run_dir=run)
        config_path = self._write_config(run, spec_override=effective_spec) if self.native_cli else run
        results_dir = run / "opencompass_work"
        results_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(self.env)
        if key:
            # The one place the key is handled: a child environment, which is
            # also the only place OpenAISDK's key='ENV' sentinel looks.
            env[KEY_VARIABLE] = key
        elif self.native_cli and (self.allow_unauthenticated_endpoint or self.candidate_kind == "endpoint"):
            env[KEY_VARIABLE] = "EMPTY"
        observed_versions = self._verify_versions(run, env)
        try:
            proc = subprocess.run(
                self._argv(config_path=config_path, results_dir=results_dir),
                cwd=str(run), env=env, capture_output=True, text=True,
                timeout=self.timeout_s, check=False)
        except subprocess.TimeoutExpired as exc:
            for name, value in (("stdout.log", exc.stdout), ("stderr.log", exc.stderr)):
                (run / name).write_bytes(
                    value if isinstance(value, bytes) else (value or "").encode("utf-8"))
            raise OpencompassRuntimeError(
                f"OpenCompass timed out after {self.timeout_s}s") from exc
        for name, text in (("stdout.log", proc.stdout), ("stderr.log", proc.stderr)):
            body = text or ""
            if key:
                body = body.replace(key, "<redacted>")
            (run / name).write_text(body, encoding="utf-8")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1000:]
            if key:
                tail = tail.replace(key, "<redacted>")
            raise OpencompassRuntimeError(f"OpenCompass exited {proc.returncode}: {tail}")
        summary = _summary_file(results_dir)
        spec = effective_spec if self.native_cli else thaw_json(self.spec)
        prefix = str((spec.get("dataset") or {}).get("abbr") or "")
        merged = _summary_metrics(summary, prefix=prefix)
        results_path = run / "results.json"
        results_path.write_text(json.dumps(
            {"summary": str(summary.relative_to(run)), "metrics": merged},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if observed_versions and self._verify_versions(run, env) != observed_versions:
            raise OpencompassRuntimeError(
                "opencompass dependency versions changed during scoring")
        metadata = {
            "library": "opencompass", "returncode": proc.returncode,
            "served_model": {"model": (spec.get("model") or {}).get("path"),
                             "api_base": (spec.get("model") or {}).get("api_base")},
            "dataset": spec.get("dataset"),
            "summary": str(summary.relative_to(run)),
            # The config is generated, so its digest is what says which config
            # produced this number; the template digest says which bridge
            # rendered it.
            "config_sha256": getattr(self, "_config_sha256", None),
            "config_template_sha256": CONFIG_TEMPLATE_SHA256,
            "target": str(target_path),
        }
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


__all__ = ["OpencompassAdapter", "OpencompassRuntimeError", "OpencompassConfigurationError",
           "DISTRIBUTION", "KEY_VARIABLE", "KEY_FROM_ENV", "DATASET_SUFFIXES",
           "CONFIG_TEMPLATE", "CONFIG_TEMPLATE_SHA256", "SPEC_TYPES", "render_config"]
