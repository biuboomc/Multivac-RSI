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
parser.add_argument("--base-url", dest="base_url", default=None)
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
        "judge_base_url": args.judge_base_url, "base_url": args.base_url,
        "judge_args": args.judge_args,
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


# -------------------------------------------- compute HEVAL & endpoint binding
def test_allow_unauthenticated_judge_for_isolated_compute_and_no_empty_redaction(
        script, tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", raising=False)
    doc = target(script, allow_unauthenticated_judge=True)
    doc["evaluator_runtime"].pop("api_key_env")
    doc["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(doc)
    built = VlmevalkitAdapter.from_target(doc)
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(None, doc, run_dir=run)
    assert receipt.metrics["MMBench_dev_en_first300.Overall"] == 0.17
    seen = json.loads(next(run.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["key_len"] == len("EMPTY")
    # Empty key must never corrupt logs with <redacted> between every character
    assert "<redacted>" not in (run / "stdout.log").read_text(encoding="utf-8")
    assert "<redacted>" not in (run / "stderr.log").read_text(encoding="utf-8")


def test_allow_unauthenticated_judge_moves_fingerprint_and_rejects_non_bool(script):
    a = target(script)
    b = target(script, allow_unauthenticated_judge=True)
    assert protocol_fingerprint(a) != protocol_fingerprint(b)
    with pytest.raises(VlmevalkitConfigurationError, match="allow_unauthenticated_judge"):
        target(script, allow_unauthenticated_judge="yes")


def test_endpoint_candidate_binds_model_and_base_url_without_static_models(
        script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    doc = target(script)
    doc["candidate_kind"] = "endpoint"
    doc["evaluator_runtime"].pop("models")
    doc["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(doc)
    built = VlmevalkitAdapter.from_target(doc)

    cand = tmp_path / "cand.json"
    cand.write_text(json.dumps({
        "model": "MiniCPM-o-4_5-served",
        "base_url": "http://127.0.0.1:18080/v1",
    }), encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    receipt = built.score(cand, doc, run_dir=run)
    seen = json.loads(next(run.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["model"] == ["MiniCPM-o-4_5-served"]
    assert seen["base_url"] == "http://127.0.0.1:18080/v1"
    assert receipt.metadata["models_requested"] == ["MiniCPM-o-4_5-served"]
    assert receipt.metadata["evaluated_endpoint"] == {
        "model": "MiniCPM-o-4_5-served",
        "base_url": "http://127.0.0.1:18080/v1",
    }


def test_endpoint_candidate_overrides_static_models_and_rejects_chat_completions_suffix(
        script, tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVAC_RSI_TEST_VLMEVALKIT_KEY", "sekrit-not-a-real-key")
    doc = target(script)
    doc["candidate_kind"] = "endpoint"
    doc["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(doc)
    built = VlmevalkitAdapter.from_target(doc)

    bad_cand = tmp_path / "bad_cand.json"
    bad_cand.write_text(json.dumps({
        "model": "served-vlm",
        "base_url": "http://127.0.0.1:18080/v1/chat/completions",
    }), encoding="utf-8")
    with pytest.raises(VlmevalkitRuntimeError, match="API root"):
        built.score(bad_cand, doc, run_dir=tmp_path / "run_bad")

    good_cand = tmp_path / "good_cand.json"
    good_cand.write_text(json.dumps({
        "model": "served-vlm-v2",
        "base_url": "http://127.0.0.1:18080/v1",
    }), encoding="utf-8")
    run_good = tmp_path / "run_good"
    run_good.mkdir()
    receipt = built.score(good_cand, doc, run_dir=run_good)
    seen = json.loads(next(run_good.rglob("seen.json")).read_text(encoding="utf-8"))
    assert seen["model"] == ["served-vlm-v2"]
    assert seen["base_url"] == "http://127.0.0.1:18080/v1"


def test_vlmevalkit_task_group_compute_heval_and_eval_broker_end_to_end(tmp_path):
    """Full EvalBroker.submit_attempt -> VlmevalkitTaskGroup(execution=compute) -> HEVAL lease."""
    import hashlib
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from multivac_rsi.adapters import ArtifactStoreAdapter, ComputeClientAdapter
    from multivac_rsi.compute.backends.local import LocalProcessBackend
    from multivac_rsi.compute.lease import Requester
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.evaluation_execution import _identity
    from multivac_rsi.evaluation_runtime import (
        EvaluationRuntimeContext, default_evaluation_registry, evaluation_backend_from_config,
    )
    from multivac_rsi.host import Host
    from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table
    from multivac_rsi.task_evaluation import load_task_evaluation

    # Real local HTTP OpenAI-compatible VLM + Judge endpoint (zero external network)
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model = body.get("model", "")
            if model == "local-judge":
                content = "A" if "correct-answer" in json.dumps(body) else "B"
            elif model == "vlm-v2":
                content = "A. correct-answer"
            else:
                content = "B. wrong-answer"
            payload = json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # Micro dataset staged as an immutable asset
        lmu_dir = tmp_path / "lmu_asset"
        lmu_dir.mkdir()
        (lmu_dir / "VLMColorMicro_v1.tsv").write_text(
            "index\tquestion\tA\tB\tanswer\n0\tPick A\tRed\tBlue\tA\n",
            encoding="utf-8",
        )
        # Script simulating real run.py calling both --base-url (subject) and --judge-base-url (judge)
        runner = tmp_path / "run.py"
        runner.write_text("\n".join([
            "import argparse, json, os, urllib.request",
            "from pathlib import Path",
            "p = argparse.ArgumentParser()",
            'p.add_argument("--data", nargs="+")',
            'p.add_argument("--model", nargs="+")',
            'p.add_argument("--work-dir", dest="work_dir")',
            'p.add_argument("--mode")',
            'p.add_argument("--judge")',
            'p.add_argument("--judge-base-url", dest="judge_base_url")',
            'p.add_argument("--judge-timeout", type=int, default=600)',
            'p.add_argument("--base-url", dest="base_url")',
            "args = p.parse_args()",
            'tsv = Path(os.environ["LMUData"]) / f"{args.data[0]}.tsv"',
            'assert tsv.is_file(), f"missing {tsv}"',
            '(Path(os.environ["LMUData"]) / "images" / args.data[0]).mkdir(parents=True, exist_ok=True)',
            '(Path(os.environ["LMUData"]) / "images" / args.data[0] / "0.jpg").write_bytes(b"img")',
            "def call(root_url, model, prompt):",
            "    req = urllib.request.Request(",
            '        root_url.rstrip("/") + "/chat/completions",',
            '        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),',
            '        headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")},',
            "    )",
            "    with urllib.request.urlopen(req, timeout=10) as r:",
            '        return json.loads(r.read())["choices"][0]["message"]["content"]',
            'pred = call(args.base_url, args.model[0], "What color?")',
            'judged = call(args.judge_base_url, args.judge, f"Answer: {pred}")',
            'score = 1.0 if judged.strip() == "A" else 0.0',
            "out = Path(args.work_dir) / args.model[0] / \"T20261210_test\"",
            "out.mkdir(parents=True, exist_ok=True)",
            'acc_file = out / f"{args.model[0]}_{args.data[0]}_acc.csv"',
            'acc_file.write_text(f"split,Overall\\nnone,{score}\\n", encoding="utf-8")',
            '# Simulate run.py:1056 top-level convenience symlink',
            '(out.parent / acc_file.name).symlink_to(Path(out.name) / acc_file.name)',
        ]) + "\n", encoding="utf-8")

        digest = "a" * 64
        plugin = load_task_evaluation("vlmevalkit:VLMColorMicro_v1", {
            "execution": "compute",
            "image": f"registry.example/vlmevalkit@sha256:{digest}",
            "python": sys.executable,
            "version": "0.1.0",
            "metrics": ["VLMColorMicro_v1.Overall"],
            "lease": {"gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 120},
            "timeout_s": 60,
            "ready_timeout_s": 30,
            "assets": {
                "lmudata": {"source": str(lmu_dir), "sha256": _identity(lmu_dir)},
                "runner": {"source": str(runner), "sha256": _identity(runner)},
            },
            "vlmevalkit": {
                "commit": "e6fcedaf159a88bc504c7a6d2da947282ba0896f",
                "script": "{asset:runner}",
                "lmudata": "{asset:lmudata}",
                "judge": "local-judge",
                "judge_base_url": f"http://127.0.0.1:{port}/v1",
            },
        })
        assert plugin.execution == "compute"

        class _Intent:
            def to_dict(self):
                return {"evaluation": {"metrics": [{"id": "VLMColorMicro_v1.Overall", "direction": "maximize"}]}}
        class _HostPkg:
            run_intent = _Intent()
        class _Pkg:
            host = _HostPkg()
        class _Ctx:
            package = _Pkg()

        target_doc = plugin.prepare(_Ctx())
        assert target_doc["evaluator_runtime"]["allow_unauthenticated_judge"] is True
        assert "execution" in target_doc["evaluator_runtime"]

        # Wire EvalBroker with real LocalProcessBackend (isolated HEVAL lease simulation)
        spec = TaskSpec(
            task_id="t-vlm", run_id="r-vlm", goal="vlm test", domain="vlm",
            feedback=FeedbackGranularity.AGGREGATE, compute_mode=ComputeMode.INTERACTIVE_WORKER,
            budget=BudgetSpec(wall_s=300, gpu_s=0, llm_tokens=1000, lease_count=10, max_concurrent_leases=2),
            roles=dev_open_role_table(train_gpu=0), isolation_label="dev-open",
        )
        run_root = tmp_path / "broker_run"
        workroot = tmp_path / "workspace"
        workroot.mkdir()
        backend_proc = LocalProcessBackend(tmp_path / "units")
        host = Host.create(spec, backend_proc, run_root)
        runtime_ctx = EvaluationRuntimeContext(
            compute=ComputeClientAdapter(host.host_compute()),
            artifacts=ArtifactStoreAdapter(host.artifacts),
            journal=host.trajectory_journal(),
            run_dir=host.run_dir,
        )
        eval_backend = evaluation_backend_from_config(
            target_doc,
            registry=default_evaluation_registry(),
            runtime_context=runtime_ctx,
        )
        broker = EvalBroker.open(
            None, workroot=workroot, run_dir=run_root,
            evaluation_backend=eval_backend, evaluation_target=target_doc,
            artifact_adapter=ArtifactStoreAdapter(host.artifacts),
        )
        try:
            # Round 1: weak VLM endpoint -> score 0.0
            (workroot / "cand_v1.json").write_text(json.dumps({
                "model": "vlm-v1", "base_url": f"http://127.0.0.1:{port}/v1",
            }), encoding="utf-8")
            r1 = broker.submit_attempt({
                "kind": "endpoint", "path": "cand_v1.json", "async": False,
                "rationale": "baseline endpoint", "changed_surface": "cand_v1.json",
            }, requester=Requester.HOST)
            assert r1["status"] == "completed", r1
            res1 = broker.last_result()
            assert res1["metrics"]["VLMColorMicro_v1.Overall"] == 0.0

            # Round 2: improved VLM endpoint -> score 1.0
            (workroot / "cand_v2.json").write_text(json.dumps({
                "model": "vlm-v2", "base_url": f"http://127.0.0.1:{port}/v1",
            }), encoding="utf-8")
            r2 = broker.submit_attempt({
                "kind": "endpoint", "path": "cand_v2.json", "async": False,
                "rationale": "improved endpoint", "changed_surface": "cand_v2.json",
            }, requester=Requester.HOST)
            assert r2["status"] == "completed", r2
            res2 = broker.last_result()
            assert res2["metrics"]["VLMColorMicro_v1.Overall"] == 1.0
            assert r1["attempt_id"] != r2["attempt_id"]
        finally:
            broker.close()
            host.close()
    finally:
        server.shutdown()


def test_micro_dataset_generator_and_vlm_judge_helpers(tmp_path):
    import base64
    import csv
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    ds_spec = importlib.util.spec_from_file_location(
        "vlmevalkit_micro_dataset",
        root / "examples/adapter_smoke/vlmevalkit_micro_dataset.py",
    )
    ds_mod = importlib.util.module_from_spec(ds_spec)
    ds_spec.loader.exec_module(ds_mod)

    tsv1 = ds_mod.write_micro_dataset(tmp_path / "a")
    tsv2 = ds_mod.write_micro_dataset(tmp_path / "b")
    assert tsv1.read_bytes() == tsv2.read_bytes()

    rows = list(csv.DictReader(tsv1.open(encoding="utf-8"), delimiter="\t"))
    assert len(rows) == 4
    assert [r["answer"] for r in rows] == ["A", "B", "C", "D"]
    for row in rows:
        raw = base64.b64decode(row["image"])
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    sm_spec = importlib.util.spec_from_file_location(
        "vlmevalkit_gate_smoke",
        root / "examples/adapter_smoke/vlmevalkit_gate_smoke.py",
    )
    sm_mod = importlib.util.module_from_spec(sm_spec)
    sm_spec.loader.exec_module(sm_mod)

    assert sm_mod._judge_mcq_prompt("hello") == "Hello! Judge endpoint ready."
    prompt = (
        "Example 3: \n"
        "Question: What is the dominant color?\n"
        "Options: A. Red\nB. Blue\nC. Green\nD. Yellow\n"
        "Answer: Looking at the image, the dominant color is Green.\n"
        "Your output: "
    )
    assert sm_mod._judge_mcq_prompt(prompt) == "C"
    assert sm_mod._classify_color((220, 20, 20), improved=False) == "Red"
    assert sm_mod._classify_color((20, 180, 40), improved=False) == "Red"
    assert sm_mod._classify_color((20, 180, 40), improved=True) == "Green"
    assert sm_mod._classify_color((235, 215, 20), improved=True) == "Yellow"
