"""The VLMEvalKit bridge's contract, with the library stubbed.

The real number needs a GPU, a 7GB VLM checkpoint and a benchmark TSV, so these
cover everything that does not: the places commit ``e6fcedaf``'s ``run.py``
would be got wrong quietly, the options the bridge refuses and why, and one
score end to end through a stub ``run.py`` that writes the accuracy table
``report_acc`` writes.

Two of these guard the same hazard from both sides.  On an MCQ benchmark a judge
that does not answer makes ``evaluate_heuristic`` warn and fall back to
``exact_matching``, which writes an accuracy table with a header and no rows --
and the run still exits 0 with its files still named after the judge that never
ran.  So the bridge refuses the library's warning *and* refuses the empty table.
"""
import json
from pathlib import Path
import textwrap

import pytest

from multivac_rsi_evals_frameworks.vlmevalkit import (DATA_VARIABLE, DISTRIBUTION, JUDGE_FELL_BACK,
                                           KEY_VARIABLE, RULE_BASED, VlmevalkitAdapter,
                                           VlmevalkitConfigurationError, VlmevalkitRuntimeError,
                                           protocol_fingerprint)
from multivac_rsi.evaluation_runtime import default_evaluation_registry

#: A stub standing where run.py stands: a plain file, because setup.py declares
#: no console_scripts and packages only vlmeval*. It writes the accuracy table
#: report_acc writes, and scores from its real inputs, so a mis-rendered option
#: shows up as the wrong number.
STUB = """
import argparse, json, os, sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--data", nargs="+")
parser.add_argument("--model", nargs="+")
parser.add_argument("--work-dir", dest="work_dir")
parser.add_argument("--mode")
parser.add_argument("--judge")
parser.add_argument("--judge-base-url", dest="judge_base_url")
parser.add_argument("--judge-key", dest="judge_key", default=None)
parser.add_argument("--judge-args", dest="judge_args", default=None)
parser.add_argument("--judge-timeout", dest="judge_timeout", type=int, default=600)
parser.add_argument("--judge-api-nproc", dest="judge_api_nproc", type=int, default=None)
parser.add_argument("--judge-retry", dest="judge_retry", type=int, default=None)
parser.add_argument("--api-nproc", dest="api_nproc", type=int, default=None)
parser.add_argument("--retry", type=int, default=None)
parser.add_argument("--reuse", action="store_true")
parser.add_argument("--verbose", action="store_true")
args = parser.parse_args()

if args.judge_key is not None:
    raise SystemExit("--judge-key would put the key in argv")
if args.judge == "exact_matching":
    raise SystemExit("the bridge should never configure the rule-based judge")

mode = os.environ.get("MULTIVAC_RSI_STUB_MODE", "score")
work = Path(args.work_dir) / args.model[0]
work.mkdir(parents=True, exist_ok=True)
seen = {"data": args.data, "model": args.model, "mode": args.mode, "judge": args.judge,
        "judge_base_url": args.judge_base_url, "judge_args": args.judge_args,
        "judge_timeout": args.judge_timeout, "judge_api_nproc": args.judge_api_nproc,
        "judge_retry": args.judge_retry, "api_nproc": args.api_nproc, "retry": args.retry,
        "reuse": args.reuse, "verbose": args.verbose,
        # The key's presence, never its value.
        "key_len": len(os.environ.get("OPENAI_API_KEY", "")),
        "lmudata": os.environ.get("LMUData", ""),
        "key_in_argv": any("sekrit" in token for token in sys.argv)}
(Path(args.work_dir) / "seen.json").write_text(json.dumps(seen), encoding="utf-8")

name = args.model[0] + "_" + args.data[0]
table = work / (name + "_acc.csv")
if mode == "judge_unreachable":
    # The library's own words, on a run that still exits 0.
    sys.stderr.write("UserWarning: OPENAI API is not working properly, "
                     "%s\\n" % "WILLUSEEXACT")
    table.write_text('"split","Overall"\\n', encoding="utf-8")
elif mode == "empty_table":
    table.write_text('"split","Overall"\\n', encoding="utf-8")
elif mode == "no_table":
    pass
elif mode == "two_splits":
    table.write_text('split,Overall\\ndev,0.5\\ntest,0.25\\n', encoding="utf-8")
else:
    # Depends on the real inputs rather than being a constant.
    overall = round(len(args.judge) / 100, 4)
    table.write_text("split,Overall,coarse perception\\nnone,%s,0.5\\n" % overall,
                     encoding="utf-8")
"""


@pytest.fixture
def script(tmp_path):
    path = tmp_path / "run.py"
    path.write_text(textwrap.dedent(STUB).replace("WILLUSEEXACT", JUDGE_FELL_BACK),
                    encoding="utf-8")
    return path


def body(script_path, **extra):
    out = {"version": "0.1.0",
           "commit": "e6fcedaf159a88bc504c7a6d2da947282ba0896f",
           "dependencies": {},
           "script": str(script_path),
           "datasets": ["MMBench_dev_en_first300"],
           "models": ["Qwen2.5-VL-3B-Instruct"],
           "judge": "a-reachable-judge",
           "judge_base_url": "https://endpoint.example/v1",
           "api_key_env": "MULTIVAC_RSI_TEST_VLMEVALKIT_KEY",
           "timeout_s": 300}
    out.update(extra)
    return out


def target(script_path, **extra):
    runtime = body(script_path, **extra)
    document = {"suite": "mmbench", "split": "dev", "evaluator_runtime": runtime}
    runtime["fingerprint"] = protocol_fingerprint(document)
    return document


def adapter(script_path, **extra):
    return VlmevalkitAdapter.from_target(target(script_path, **extra))


# ------------------------------------------------- the protocol fingerprint
def test_the_judge_model_is_inside_the_fingerprint(script):
    """The judge decides the number, so it cannot sit beside the fingerprint."""
    one = protocol_fingerprint(target(script))
    two = protocol_fingerprint(target(script, judge="a-different-judge"))
    assert one != two
    assert one.startswith("vlmevalkit@sha256:")


def test_the_judge_endpoint_is_inside_the_fingerprint(script):
    assert (protocol_fingerprint(target(script))
            != protocol_fingerprint(target(script, judge_base_url="https://other.example/v1")))


def test_the_benchmark_and_subject_are_inside_the_fingerprint(script):
    base = protocol_fingerprint(target(script))
    assert base != protocol_fingerprint(target(script, datasets=["MMBench_dev_en"]))
    assert base != protocol_fingerprint(target(script, models=["another-vlm"]))


def test_a_target_whose_fingerprint_does_not_match_is_refused(script):
    document = target(script)
    document["evaluator_runtime"]["fingerprint"] = "vlmevalkit@sha256:" + "0" * 64
    with pytest.raises(VlmevalkitRuntimeError, match="protocol fingerprint differs"):
        VlmevalkitAdapter.from_target(document)


def test_the_protocol_is_rechecked_at_score_time(script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    built = adapter(script)
    moved = target(script, judge="a-different-judge")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(VlmevalkitRuntimeError, match="protected protocol changed"):
        built.score(None, moved, run_dir=run)


@pytest.mark.parametrize("name", ["version", "commit", "script", "api_key_env", "judge",
                                  "judge_base_url"])
def test_the_fields_that_identify_the_measurement_are_required(script, name):
    runtime = body(script)
    runtime.pop(name)
    with pytest.raises(VlmevalkitConfigurationError, match=name):
        protocol_fingerprint({"suite": "mmbench", "evaluator_runtime": runtime})


# ------------------------------------------------------------- refusals
def test_the_rule_based_judge_is_refused_because_it_cannot_produce_a_number(script):
    """Not a cheaper path to the same score: a path to no score."""
    with pytest.raises(VlmevalkitConfigurationError, match="empty accuracy table"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, judge=RULE_BASED)})


def test_a_judge_base_url_that_already_has_the_path_is_refused(script):
    """run.py appends /chat/completions itself."""
    with pytest.raises(VlmevalkitConfigurationError, match="API root"):
        protocol_fingerprint({"suite": "mmbench", "evaluator_runtime": body(
            script, judge_base_url="https://endpoint.example/v1/chat/completions")})


@pytest.mark.parametrize("name", ["judge_key", "use_verifier", "use_vllm", "config",
                                  "data_config", "api_mode", "base_url", "model_class", "key"])
def test_the_options_this_bridge_does_not_offer_are_refused(script, name):
    with pytest.raises(VlmevalkitConfigurationError, match="not offered"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, **{name: "x"})})


def test_the_judge_cannot_also_be_named_in_judge_args(script):
    with pytest.raises(VlmevalkitConfigurationError, match="named by judge"):
        protocol_fingerprint({"suite": "mmbench", "evaluator_runtime": body(
            script, judge_args={"model": "a-third-judge"})})


def test_an_unknown_runtime_field_is_refused(script):
    with pytest.raises(VlmevalkitConfigurationError, match="unknown vlmevalkit"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, judge_bse_url="typo")})


def test_infer_only_cannot_satisfy_an_evaluation(script):
    with pytest.raises(VlmevalkitConfigurationError, match="no score"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, mode="infer")})


def test_an_unknown_mode_is_refused(script):
    with pytest.raises(VlmevalkitConfigurationError, match="mode must be"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, mode="score")})


@pytest.mark.parametrize("name", [KEY_VARIABLE, DATA_VARIABLE])
def test_the_variables_this_bridge_owns_cannot_be_set_through_env(script, name):
    with pytest.raises(VlmevalkitRuntimeError, match=name):
        adapter(script, env={name: "x"})


@pytest.mark.parametrize("field", ["datasets", "models"])
def test_the_benchmark_and_the_subject_must_be_named(script, field):
    with pytest.raises(VlmevalkitConfigurationError, match="nonempty list"):
        protocol_fingerprint({"suite": "mmbench",
                              "evaluator_runtime": body(script, **{field: []})})


# ------------------------------------------------------- the command line
def test_the_judge_key_option_is_never_emitted(script):
    """An argv element is visible in process listings and in anything logging it."""
    assert "--judge-key" not in adapter(script).command


def test_the_judge_base_url_is_passed_as_the_root(script):
    argv = list(adapter(script).command)
    assert argv[argv.index("--judge-base-url") + 1] == "https://endpoint.example/v1"


def test_the_script_is_a_file_argument_not_a_module(script):
    """setup.py declares no console_scripts, so there is nothing to -m."""
    argv = list(adapter(script).command)
    assert argv[1] == str(script)
    assert "-m" not in argv


def test_the_work_dir_is_the_only_template_token(script):
    argv = list(adapter(script).command)
    assert argv[argv.index("--work-dir") + 1] == "{results_dir}"
    assert sum(token == "{results_dir}" for token in argv) == 1


def test_the_optional_counts_render_as_their_own_flags(script):
    argv = list(adapter(script, api_nproc=8, retry=2, judge_api_nproc=4,
                        judge_retry=3).command)
    for flag, value in (("--api-nproc", "8"), ("--retry", "2"),
                        ("--judge-api-nproc", "4"), ("--judge-retry", "3")):
        assert argv[argv.index(flag) + 1] == value


def test_a_count_that_is_not_a_positive_integer_is_refused(script):
    with pytest.raises(VlmevalkitConfigurationError, match="positive integer"):
        adapter(script, api_nproc=0)


def test_the_boolean_flags_take_no_value(script):
    argv = list(adapter(script, reuse=True, verbose=True).command)
    assert "--reuse" in argv and "--verbose" in argv


def test_a_flag_that_is_not_boolean_is_refused(script):
    with pytest.raises(VlmevalkitConfigurationError, match="must be boolean"):
        adapter(script, reuse="yes")


# --------------------------------------------------------------- end to end
def test_one_score_through_the_stub_library(script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    built = adapter(script, lmudata="/data/LMUData")
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, target(script, lmudata="/data/LMUData"), run_dir=run)

    # 0.17 is len("a-reachable-judge") / 100: scored from the real input.
    assert receipt.metrics["MMBench_dev_en_first300.Overall"] == 0.17
    assert receipt.metrics["MMBench_dev_en_first300.coarse perception"] == 0.5
    # The judge is named in the receipt, not only in the fingerprint.
    assert receipt.metadata["judge"]["model"] == "a-reachable-judge"
    assert receipt.metadata["judge"]["base_url"] == "https://endpoint.example/v1"
    assert Path(receipt.artifact).is_file()


def test_the_key_reaches_the_child_environment_and_never_the_command_line(
        script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    built = adapter(script, lmudata="/data/LMUData")
    run = tmp_path / "run"
    run.mkdir()
    built.score(None, target(script, lmudata="/data/LMUData"), run_dir=run)
    seen = json.loads(next(run.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["key_len"] == len("sekrit-not-a-real-key")
    assert seen["key_in_argv"] is False
    assert seen["lmudata"] == "/data/LMUData"
    assert "sekrit-not-a-real-key" not in (run / "evaluation_target.json").read_text("utf-8")


def test_a_missing_key_on_the_host_is_refused_before_the_library_runs(
        script, tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", raising=False)
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(VlmevalkitRuntimeError, match="is not set on the Host"):
        adapter(script).score(None, target(script), run_dir=run)


def test_the_judge_falling_back_is_refused_although_the_run_exited_zero(
        script, tmp_path, monkeypatch):
    """The library warns, sets model=None and carries on. exit 0, no judged score."""
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", "judge_unreachable")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(VlmevalkitRuntimeError, match="fell back to " + RULE_BASED):
        adapter(script).score(None, target(script), run_dir=run)


def test_an_accuracy_table_with_a_header_and_no_rows_is_refused(
        script, tmp_path, monkeypatch):
    """The documented 18-byte acc.csv: nothing was scored."""
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", "empty_table")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(VlmevalkitRuntimeError, match="header and no rows"):
        adapter(script).score(None, target(script), run_dir=run)


def test_no_accuracy_table_at_all_is_refused(script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", "no_table")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(VlmevalkitRuntimeError, match="wrote no accuracy table"):
        adapter(script).score(None, target(script), run_dir=run)


def test_a_table_with_several_splits_keys_each_one(script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    monkeypatch.setenv("MULTIVAC_RSI_STUB_MODE", "two_splits")
    run = tmp_path / "run"
    run.mkdir()
    receipt = adapter(script).score(None, target(script), run_dir=run)
    assert receipt.metrics["MMBench_dev_en_first300.dev.Overall"] == 0.5
    assert receipt.metrics["MMBench_dev_en_first300.test.Overall"] == 0.25


def test_feedback_is_filtered_by_the_policy(script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    built = adapter(script)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, target(script), run_dir=run)
    key = "MMBench_dev_en_first300.Overall"
    assert built.project_feedback(receipt, policy={"metrics": [key]}) == {"metrics": {key: 0.17}}
    assert built.receipt() is receipt


def test_the_registry_offers_vlmevalkit_as_both_kinds():
    names = set(default_evaluation_registry().names())
    assert {"evaluation:vlmevalkit", "evaluation_backend:vlmevalkit"} <= names


def test_the_distribution_name_is_the_one_pip_knows():
    """The project is VLMEvalKit; the package and distribution are vlmeval."""
    assert DISTRIBUTION == "vlmeval"
