r"""The OpenCompass bridge's contract, with the library stubbed.

These cover what a served model is not needed for: the places opencompass
0.5.4's config loader and output layout would be got wrong quietly, the options
the bridge refuses, the safety of rendering a Python config from configuration,
and one score end to end through a stub ``opencompass.cli.main`` on the worker's
PYTHONPATH that writes the two clock-named path components the real library
writes.

The rendering tests are the load-bearing ones. OpenCompass configs are Python,
and mmengine parses them rather than executing them: a ``with`` block that is
not ``read_base`` is refused outright, which is what the first version of this
bridge tripped over, so the configured values have to live inside the config as
data. They go in as one JSON literal, and the test that this cannot become code
is a hostile prompt that tries to close its own quote.
"""
import ast
import json
from importlib.metadata import version
from pathlib import Path
import textwrap

import pytest

from multivac_rsi_evals_frameworks.opencompass import (CONFIG_TEMPLATE, CONFIG_TEMPLATE_SHA256,
                                            DATASET_SUFFIXES, DISTRIBUTION, KEY_FROM_ENV,
                                            KEY_VARIABLE, OpencompassAdapter,
                                            OpencompassConfigurationError,
                                            OpencompassRuntimeError, _summary_file,
                                            _summary_metrics, render_config)
from multivac_rsi.evaluation_runtime import default_evaluation_registry

PINNED = {"pytest": version("pytest")}

#: A stub reached the way the bridge reaches the library, ``-m
#: opencompass.cli.main``, which is the module with the __main__ guard. It
#: writes the summary under the two clock-named components the real library
#: uses and scores from its real inputs.
STUB = '''
import argparse, json, os, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("config")
parser.add_argument("-w", "--work-dir", dest="work_dir")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--max-num-workers", dest="max_num_workers", type=int, default=None)
parser.add_argument("--dump-eval-details", dest="dump_eval_details", action="store_true")
args = parser.parse_args()

if not args.debug:
    raise SystemExit("without --debug a task that never ran still exits 0")

# Read the config the way mmengine would refuse to: this stub only checks that
# the bridge put the spec in as data and left no with-block behind.
text = Path(args.config).read_text(encoding="utf-8")
tree = ast.parse(text) if (ast := __import__("ast")) else None
if any(isinstance(n, ast.With) for n in ast.walk(tree)):
    raise SystemExit("mmengine refuses a with block that is not read_base")
spec = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "SPEC" for t in node.targets):
        spec = ast.literal_eval(node.value)
if spec is None:
    raise SystemExit("no SPEC in the config")

mode = os.environ.get("MULTIVAC_RSI_STUB_MODE", "score")
stamp = "20261104_142500"
out = Path(args.work_dir) / stamp / "summary"
out.mkdir(parents=True, exist_ok=True)
model = spec["model"]["abbr"]
dataset = spec["dataset"]["abbr"]
# Depends on the real inputs rather than being a constant.
score = round(len(spec["model"]["path"]) * 2.5, 1)
(Path(args.work_dir) / stamp / "seen.json").write_text(json.dumps({
    "spec": spec, "max_num_workers": args.max_num_workers,
    "dump_eval_details": args.dump_eval_details,
    "key_len": len(os.environ.get("OPENAI_API_KEY", "")),
    "key_in_argv": any("sekrit" in t for t in sys.argv),
}), encoding="utf-8")

if mode == "no_summary":
    pass
elif mode == "header_only":
    (out / "summary_20261104_142500.csv").write_text(
        "dataset,version,metric,mode,%s\\n" % model, encoding="utf-8")
elif mode == "all_dashes":
    (out / "summary_20261104_142500.csv").write_text(
        "dataset,version,metric,mode,%s\\n%s,abc,accuracy,gen,-\\n" % (model, dataset),
        encoding="utf-8")
elif mode == "two_summaries":
    for name in ("summary_20261104_142500.csv", "summary_20261104_142600.csv"):
        (out / name).write_text(
            "dataset,version,metric,mode,%s\\n%s,abc,accuracy,gen,1.0\\n" % (model, dataset),
            encoding="utf-8")
else:
    (out / "summary_20261104_142500.csv").write_text(
        "dataset,version,metric,mode,%s\\n%s,abc,accuracy,gen,%s\\n" % (model, dataset, score),
        encoding="utf-8")
'''


@pytest.fixture
def stub_site(tmp_path):
    site = tmp_path / "stub_site"
    cli = site / "opencompass" / "cli"
    cli.mkdir(parents=True)
    (site / "opencompass" / "__init__.py").write_text("", encoding="utf-8")
    (cli / "__init__.py").write_text("", encoding="utf-8")
    (cli / "main.py").write_text(textwrap.dedent(STUB), encoding="utf-8")
    return site


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "arith.jsonl"
    rows = [{"question": "What is 2 plus 2?", "answer": ["4"]},
            {"question": "What is 7 times 6?", "answer": ["42"]}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def body(dataset_path, **extra):
    out = {"version": "0.5.4",
           "dependencies": dict(PINNED),
           "model": "a-served-model",
           "api_base": "https://endpoint.example/v1",
           "api_key_env": "MULTIVAC_RSI_TEST_OPENCOMPASS_KEY",
           "dataset_path": str(dataset_path),
           "dataset_abbr": "arith",
           "input_columns": ["question"],
           "output_column": "answer",
           "prompt": "{question}",
           "think_re_pattern": r"</think>\s*(.*)",
           "fingerprint": "opencompass@sha256:" + "a" * 64,
           "timeout_s": 300}
    out.update(extra)
    return out


def adapter(dataset_path, **extra):
    return OpencompassAdapter.from_target({"evaluator_runtime": body(dataset_path, **extra)})


def unpinned(dataset_path, **extra):
    """A runtime with no version pin, for the runs that execute the stub.

    `version` becomes a dependency pin of its own, so leaving it in would send
    the version probe looking for a real opencompass in this interpreter.
    """
    runtime = body(dataset_path, **extra)
    runtime.pop("version")
    runtime["dependencies"] = {}
    return {"evaluator_runtime": runtime}


SPEC = {"model": {"abbr": "m", "path": "a-served-model", "api_base": "https://e/v1",
                  "max_seq_len": 16384, "max_out_len": 2048, "query_per_second": 1,
                  "retry": 2, "temperature": 0.0},
        "dataset": {"abbr": "arith", "path": "/x/arith.jsonl",
                    "input_columns": ["question"], "output_column": "answer",
                    "prompt": "{question}", "think_re_pattern": r"</think>\s*(.*)"}}


# ---------------------------------------------- rendering a config safely
def test_a_hostile_prompt_cannot_become_code():
    """The whole reason the spec goes in as one JSON literal."""
    spec = json.loads(json.dumps(SPEC))
    spec["dataset"]["prompt"] = '{question}"\nimport os\nos.system("touch /tmp/pwned")\n#'
    text = render_config(spec)
    tree = ast.parse(text)
    # Nothing executable came in: the only calls are the dict()/type ones the
    # template itself writes, and there is no import of os anywhere.
    assert "os.system" not in [getattr(n.func, "attr", "") for n in ast.walk(tree)
                               if isinstance(n, ast.Call)]
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert all(str(m).startswith("opencompass") for m in imported)
    # And the prompt survived intact as data.
    assigned = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "SPEC" for t in n.targets))
    assert ast.literal_eval(assigned.value)["dataset"]["prompt"] == spec["dataset"]["prompt"]


def test_the_rendered_spec_reads_back_as_the_spec_it_was_given():
    text = render_config(SPEC)
    assigned = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "SPEC" for t in n.targets))
    assert ast.literal_eval(assigned.value) == SPEC


def test_the_rendered_config_has_no_with_block():
    """mmengine refuses any context manager that is not read_base."""
    text = render_config(SPEC)
    assert not [n for n in ast.walk(ast.parse(text))
                if isinstance(n, (ast.With, ast.AsyncWith))]


def test_the_rendered_config_never_carries_a_key():
    text = render_config(SPEC)
    assert 'key="ENV"' in text
    assert KEY_FROM_ENV == "ENV"


@pytest.mark.parametrize("value", [True, False, None])
def test_a_boolean_or_null_in_the_spec_is_refused(value):
    """JSON writes those three as true/false/null, which are not Python."""
    spec = json.loads(json.dumps(SPEC))
    spec["model"]["temperature"] = value
    with pytest.raises(OpencompassConfigurationError, match="not Python"):
        render_config(spec)


def test_a_non_finite_number_in_the_spec_is_refused():
    spec = json.loads(json.dumps(SPEC))
    spec["model"]["temperature"] = float("inf")
    with pytest.raises(OpencompassConfigurationError, match="not finite"):
        render_config(spec)


def test_the_fixed_part_of_the_config_has_a_recorded_digest():
    assert len(CONFIG_TEMPLATE_SHA256) == 64
    assert "%(spec)s" in CONFIG_TEMPLATE


# --------------------------------------------------------- the command line
def test_the_module_run_is_the_cli_module(dataset):
    argv = list(adapter(dataset).command)
    assert argv[1:3] == ["-m", "opencompass.cli.main"]


def test_debug_is_always_passed(dataset):
    """Without it a task that never ran still exits 0."""
    assert "--debug" in adapter(dataset).command


def test_the_config_and_work_dir_are_the_only_templates(dataset):
    argv = list(adapter(dataset).command)
    assert "{config}" in argv
    assert argv[argv.index("-w") + 1] == "{results_dir}"
    assert sum(t in ("{config}", "{results_dir}") for t in argv) == 2


def test_the_optional_flags_render(dataset):
    argv = list(adapter(dataset, max_num_workers=2, dump_eval_details=True).command)
    assert argv[argv.index("--max-num-workers") + 1] == "2"
    assert "--dump-eval-details" in argv


# ------------------------------------------------------------- refusals
@pytest.mark.parametrize("name", ["key", "api_key", "config", "hf_path", "hf_type", "slurm",
                                  "dlc", "reuse", "summarizer"])
def test_the_options_this_bridge_does_not_offer_are_refused(dataset, name):
    with pytest.raises(OpencompassConfigurationError, match="not offered"):
        adapter(dataset, **{name: "x"})


def test_an_unknown_runtime_field_is_refused(dataset):
    with pytest.raises(OpencompassConfigurationError, match="unknown native opencompass"):
        adapter(dataset, api_bse="typo")


@pytest.mark.parametrize("name", ["model", "api_base", "api_key_env", "dataset_path",
                                  "output_column", "prompt", "think_re_pattern"])
def test_the_required_fields_are_required(dataset, name):
    runtime = body(dataset)
    runtime.pop(name)
    with pytest.raises(OpencompassConfigurationError, match=name):
        OpencompassAdapter.from_target({"evaluator_runtime": runtime})


def test_a_dataset_the_library_cannot_read_is_refused_before_it_starts(dataset, tmp_path):
    """CustomDataset.load reads .jsonl and .csv and raises on anything else."""
    other = tmp_path / "rows.parquet"
    other.write_bytes(b"")
    with pytest.raises(OpencompassConfigurationError, match="dataset_path must be one of"):
        adapter(other)
    assert DATASET_SUFFIXES == (".jsonl", ".csv")


def test_an_input_column_the_prompt_never_shows_is_refused(dataset):
    with pytest.raises(OpencompassConfigurationError, match="not used by the prompt"):
        adapter(dataset, input_columns=["question", "hint"])


def test_a_think_pattern_that_is_not_a_regex_is_refused(dataset):
    with pytest.raises(OpencompassConfigurationError, match="valid regular expression"):
        adapter(dataset, think_re_pattern="</think>\\s*(")


@pytest.mark.parametrize("name", ["max_seq_len", "max_out_len", "query_per_second", "retry",
                                  "max_num_workers"])
def test_the_counts_must_be_positive_integers(dataset, name):
    with pytest.raises(OpencompassConfigurationError, match="positive integer"):
        adapter(dataset, **{name: 0})


def test_a_negative_temperature_is_refused(dataset):
    with pytest.raises(OpencompassConfigurationError, match="non-negative"):
        adapter(dataset, temperature=-1.0)


def test_the_key_variable_cannot_be_set_through_env(dataset):
    with pytest.raises(OpencompassRuntimeError, match=KEY_VARIABLE):
        adapter(dataset, env={KEY_VARIABLE: "sekrit"})


# ------------------------------------------------- finding and reading output
def test_the_summary_is_found_under_two_clock_named_components(tmp_path):
    out = tmp_path / "20261104_142500" / "summary"
    out.mkdir(parents=True)
    wanted = out / "summary_20261104_142500.csv"
    wanted.write_text("dataset,version,metric,mode,m\na,b,accuracy,gen,1.0\n", encoding="utf-8")
    assert _summary_file(tmp_path) == wanted


def test_no_summary_is_an_error_not_an_empty_result(tmp_path):
    with pytest.raises(OpencompassRuntimeError, match="wrote no summary CSV"):
        _summary_file(tmp_path)


def test_two_summaries_are_reported_rather_than_one_being_picked(tmp_path):
    out = tmp_path / "20261104_142500" / "summary"
    out.mkdir(parents=True)
    for name in ("summary_a.csv", "summary_b.csv"):
        (out / name).write_text("dataset,version,metric,mode,m\na,b,accuracy,gen,1.0\n",
                                encoding="utf-8")
    with pytest.raises(OpencompassRuntimeError, match="2 summary CSVs"):
        _summary_file(tmp_path)


def test_the_summary_is_keyed_by_dataset_model_and_metric(tmp_path):
    path = tmp_path / "summary_x.csv"
    path.write_text("dataset,version,metric,mode,one-model,another\n"
                    "arith,abc,accuracy,gen,80.0,60.0\n", encoding="utf-8")
    found = _summary_metrics(path, prefix="arith")
    assert found == {"arith.one-model.accuracy": 80.0, "arith.another.accuracy": 60.0}


def test_a_dash_is_not_a_score(tmp_path):
    """The library writes '-' for a metric that did not apply."""
    path = tmp_path / "summary_x.csv"
    path.write_text("dataset,version,metric,mode,m\narith,abc,accuracy,gen,-\n",
                    encoding="utf-8")
    with pytest.raises(OpencompassRuntimeError, match="carries no numeric score"):
        _summary_metrics(path, prefix="arith")


def test_a_header_with_no_rows_is_not_a_score(tmp_path):
    path = tmp_path / "summary_x.csv"
    path.write_text("dataset,version,metric,mode,m\n", encoding="utf-8")
    with pytest.raises(OpencompassRuntimeError, match="no data rows"):
        _summary_metrics(path, prefix="arith")


# --------------------------------------------------------------- end to end
def test_one_score_through_the_stub_library(dataset, stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_OPENCOMPASS_KEY", "sekrit-not-a-real-key")
    document = unpinned(dataset, env={"PYTHONPATH": str(stub_site)}, max_num_workers=1)
    built = OpencompassAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, document, run_dir=run)
    # 35.0 is len("a-served-model") * 2.5: scored from the real input.
    assert receipt.metrics["arith.a-served-model.accuracy"] == 35.0
    assert receipt.metadata["served_model"]["model"] == "a-served-model"
    assert receipt.metadata["config_template_sha256"] == CONFIG_TEMPLATE_SHA256
    assert len(receipt.metadata["config_sha256"]) == 64
    assert Path(receipt.artifact).is_file()


def test_the_key_reaches_the_child_environment_and_nothing_else(
        dataset, stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_OPENCOMPASS_KEY", "sekrit-not-a-real-key")
    document = unpinned(dataset, env={"PYTHONPATH": str(stub_site)})
    built = OpencompassAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    built.score(None, document, run_dir=run)
    seen = json.loads(next(run.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["key_len"] == len("sekrit-not-a-real-key")
    assert seen["key_in_argv"] is False
    for name in ("opencompass_config.py", "opencompass_spec.json",
                 "evaluation_target.json"):
        assert "sekrit-not-a-real-key" not in (run / name).read_text(encoding="utf-8")


def test_a_missing_key_on_the_host_is_refused_before_the_library_runs(
        dataset, tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVAC_RSI_TEST_OPENCOMPASS_KEY", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    document = unpinned(dataset)
    with pytest.raises(OpencompassRuntimeError, match="is not set on the Host"):
        OpencompassAdapter.from_target(document).score(None, document, run_dir=run)


@pytest.mark.parametrize("mode,match", [
    ("no_summary", "wrote no summary CSV"),
    ("header_only", "no data rows"),
    ("all_dashes", "carries no numeric score"),
    ("two_summaries", "summary CSVs"),
])
def test_the_output_conditions_that_are_not_a_score(
        dataset, stub_site, tmp_path, monkeypatch, mode, match):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_OPENCOMPASS_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", mode)
    document = unpinned(dataset, env={"PYTHONPATH": str(stub_site)})
    built = OpencompassAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(OpencompassRuntimeError, match=match):
        built.score(None, document, run_dir=run)


def test_feedback_is_filtered_by_the_policy(dataset, stub_site, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_OPENCOMPASS_KEY", "sekrit-not-a-real-key")
    document = unpinned(dataset, env={"PYTHONPATH": str(stub_site)})
    built = OpencompassAdapter.from_target(document)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, document, run_dir=run)
    key = "arith.a-served-model.accuracy"
    assert built.project_feedback(receipt, policy={"metrics": [key]}) == {
        "metrics": {key: 35.0}}
    assert built.receipt() is receipt


def test_the_registry_offers_opencompass_as_both_kinds():
    names = set(default_evaluation_registry().names())
    assert {"evaluation:opencompass", "evaluation_backend:opencompass"} <= names


def test_the_distribution_name_is_the_one_pip_knows():
    assert DISTRIBUTION == "opencompass"
