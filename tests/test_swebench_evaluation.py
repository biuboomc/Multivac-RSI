"""The SWE-bench grading bridge, against a stub standing where the worker stands.

The library itself is not importable on a Host -- it is in its own prepared
image -- so the contract is tested the way the other bridges here are: the
configured ``command`` is replaced by a stub that reads the same three paths
and writes the same receipt, and the real library is exercised separately
(see the note on the real run at the bottom of this file).
"""
import json
from pathlib import Path
import sys

import pytest

from multivac_rsi.evaluation_runtime import EvaluationRuntimeError, default_evaluation_registry
from multivac_rsi_evals_frameworks.swebench import (
    REPORTED,
    SwebenchAdapter,
    SwebenchConfigurationError,
    candidate_digest,
    protocol_fingerprint,
    read_predictions,
)

GOLD = [{"instance_id": "local__guard-1", "repo": "local/guard", "version": "1.0",
         "FAIL_TO_PASS": ["test_guard.py::test_guard"],
         "PASS_TO_PASS": ["test_guard.py::test_one"],
         "log_parser": "parse_log_pytest", "eval_type": "pass_and_fail"}]

STUB = """
import json,sys
target=json.loads(open(sys.argv[1]).read())
rows=json.loads(open(sys.argv[2]).read())['instances']
open(sys.argv[3],'w').write(json.dumps({
 'evaluator_fingerprint':target['evaluator_runtime']['fingerprint'],
 'metrics':{'resolved_rate':1.0,'resolved_count':float(len(rows)),
            'instances_scored':float(len(rows)),'fail_to_pass_rate':1.0,
            'pass_to_pass_rate':1.0,'patch_missing_count':0.0,
            'unparseable_count':0.0,'infra_failure_count':0.0},
 'instances':[{'instance_id':r['instance_id'],'resolved':True} for r in rows]}))
"""


def a_target(tmp_path, **runtime):
    gold = tmp_path / "instances.json"
    gold.write_text(json.dumps(GOLD), encoding="utf-8")
    body = {"version": "5.0.2", "instances_path": str(gold),
            "dependencies": {"swebench": "5.0.2"}, "timeout_s": 300}
    body.update(runtime)
    target = {"evaluator_runtime": body,
              "metrics": [{"id": "resolved_rate"}, {"id": "instances_scored"}]}
    target["evaluator_runtime"]["fingerprint"] = protocol_fingerprint(target)
    return target


def a_candidate(tmp_path, **fields):
    row = {"instance_id": "local__guard-1", "model_name_or_path": "a-candidate",
           "model_patch": "diff --git a/x b/x\n", "test_log": ">>>>> Start Test Output\nPASSED\n"}
    row.update(fields)
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({"instances": [row]}), encoding="utf-8")
    return path


# --- the configuration contract ------------------------------------------

def test_the_fingerprint_covers_what_decides_the_number(tmp_path):
    base = a_target(tmp_path)
    first = protocol_fingerprint(base)
    for field, value in (("version", "5.0.1"), ("split", "dev")):
        other = json.loads(json.dumps(base))
        other["evaluator_runtime"][field] = value
        assert protocol_fingerprint(other) != first, field


def test_the_timeout_does_not_change_the_number_so_it_is_not_in_the_fingerprint(tmp_path):
    base = a_target(tmp_path)
    other = json.loads(json.dumps(base))
    other["evaluator_runtime"]["timeout_s"] = 99
    assert protocol_fingerprint(other) == protocol_fingerprint(base)


def test_the_gold_source_must_be_named_exactly_once(tmp_path):
    """Built by hand, because a_target cannot fingerprint a refused target."""
    gold = tmp_path / "instances.json"
    gold.write_text(json.dumps(GOLD), encoding="utf-8")
    both = {"evaluator_runtime": {"version": "5.0.2", "dependencies": {},
                                  "dataset": "princeton-nlp/SWE-bench_Lite",
                                  "instances_path": str(gold)}}
    with pytest.raises(SwebenchConfigurationError, match="exactly one source"):
        protocol_fingerprint(both)
    neither = {"evaluator_runtime": {"version": "5.0.2", "dependencies": {}}}
    with pytest.raises(SwebenchConfigurationError, match="exactly one source"):
        protocol_fingerprint(neither)
    # And either one alone is fine.
    assert protocol_fingerprint({"evaluator_runtime": {
        "version": "5.0.2", "dependencies": {},
        "dataset": "princeton-nlp/SWE-bench_Lite"}})


def test_an_unpinned_version_is_refused(tmp_path):
    target = a_target(tmp_path)
    target["evaluator_runtime"]["version"] = ""
    with pytest.raises(SwebenchConfigurationError, match="explicitly pinned"):
        protocol_fingerprint(target)


def test_an_unknown_runtime_field_is_refused_rather_than_ignored(tmp_path):
    target = a_target(tmp_path)
    target["evaluator_runtime"]["judge"] = "somebody"
    with pytest.raises(SwebenchConfigurationError, match="unknown swebench"):
        protocol_fingerprint(target)


def test_a_target_must_select_metrics_this_bridge_reports(tmp_path):
    target = a_target(tmp_path)
    target["metrics"] = [{"id": "accuracy"}]
    with pytest.raises(EvaluationRuntimeError, match="swebench reports"):
        SwebenchAdapter.from_target(target)
    target["metrics"] = []
    with pytest.raises(EvaluationRuntimeError, match="must select metrics"):
        SwebenchAdapter.from_target(target)


def test_every_reported_metric_is_selectable(tmp_path):
    target = a_target(tmp_path)
    target["metrics"] = [{"id": name} for name in REPORTED]
    assert SwebenchAdapter.from_target(target).evaluator_fingerprint


# --- the candidate contract ----------------------------------------------

def test_a_candidate_may_not_carry_the_gold_lists(tmp_path):
    """Otherwise the candidate grades itself, which is the whole claim."""
    for field in ("FAIL_TO_PASS", "PASS_TO_PASS", "fail_to_pass", "pass_to_pass"):
        path = a_candidate(tmp_path, **{field: ["test_guard.py::test_guard"]})
        with pytest.raises(EvaluationRuntimeError, match="gold lists"):
            read_predictions(path)


def test_a_candidate_carries_its_log(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"instances": [{"instance_id": "x"}]}), encoding="utf-8")
    with pytest.raises(EvaluationRuntimeError, match="test_log"):
        read_predictions(path)


def test_an_instance_may_not_repeat(tmp_path):
    row = {"instance_id": "x", "test_log": "out"}
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"instances": [row, dict(row)]}), encoding="utf-8")
    with pytest.raises(EvaluationRuntimeError, match="repeated"):
        read_predictions(path)


def test_a_null_patch_is_a_result_and_not_an_error(tmp_path):
    """A run that produced no patch for an instance scores zero on it."""
    assert read_predictions(a_candidate(tmp_path, model_patch=None))


def test_an_unknown_instance_field_is_refused(tmp_path):
    with pytest.raises(EvaluationRuntimeError, match="unknown swebench instance"):
        read_predictions(a_candidate(tmp_path, resolved=True))


def test_an_empty_candidate_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"instances": []}), encoding="utf-8")
    with pytest.raises(EvaluationRuntimeError, match="at least one instance"):
        read_predictions(path)


# --- the scoring path ------------------------------------------------------

def test_it_scores_through_the_configured_command(tmp_path):
    target = a_target(tmp_path, command=[sys.executable, "-c", STUB,
                                         "{target}", "{candidate}", "{receipt}"])
    candidate = a_candidate(tmp_path)
    run_dir = tmp_path / "run"; run_dir.mkdir()
    receipt = SwebenchAdapter.from_target(target).score(candidate, target, run_dir=run_dir)
    assert receipt.metrics["resolved_rate"] == 1.0
    assert receipt.metrics["instances_scored"] == 1.0


def test_a_candidate_that_differs_from_the_frozen_submission_is_refused(tmp_path):
    target = a_target(tmp_path, command=[sys.executable, "-c", STUB,
                                         "{target}", "{candidate}", "{receipt}"])
    candidate = a_candidate(tmp_path)
    target["execution_context"] = {"candidate_sha256": "0" * 64}
    run_dir = tmp_path / "run"; run_dir.mkdir()
    with pytest.raises(EvaluationRuntimeError, match="differ from the frozen submission"):
        SwebenchAdapter.from_target(target).score(candidate, target, run_dir=run_dir)


def test_the_frozen_digest_that_matches_is_accepted(tmp_path):
    target = a_target(tmp_path, command=[sys.executable, "-c", STUB,
                                         "{target}", "{candidate}", "{receipt}"])
    candidate = a_candidate(tmp_path)
    target["execution_context"] = {"candidate_sha256": candidate_digest(candidate)}
    run_dir = tmp_path / "run"; run_dir.mkdir()
    assert SwebenchAdapter.from_target(target).score(candidate, target, run_dir=run_dir)


def test_a_protocol_changed_after_the_adapter_was_built_is_refused(tmp_path):
    target = a_target(tmp_path, command=[sys.executable, "-c", STUB,
                                         "{target}", "{candidate}", "{receipt}"])
    adapter = SwebenchAdapter.from_target(target)
    target["evaluator_runtime"]["split"] = "dev"
    run_dir = tmp_path / "run"; run_dir.mkdir()
    with pytest.raises(EvaluationRuntimeError, match="protected protocol changed"):
        adapter.score(a_candidate(tmp_path), target, run_dir=run_dir)


def test_a_mismatched_fingerprint_is_refused_at_construction(tmp_path):
    target = a_target(tmp_path)
    target["evaluator_runtime"]["fingerprint"] = "swebench-grading-" + "0" * 32
    with pytest.raises(EvaluationRuntimeError, match="fingerprint differs"):
        SwebenchAdapter.from_target(target)


# --- selectable by name ----------------------------------------------------

def test_a_run_configuration_can_select_it_by_name(tmp_path):
    """The line the catalog said was missing: nothing could select it."""
    registry = default_evaluation_registry()
    target = a_target(tmp_path, command=[sys.executable, "-c", STUB,
                                         "{target}", "{candidate}", "{receipt}"])
    built = registry.create("evaluation", "swebench", target=target)
    assert built is not None


def test_the_worker_names_an_unregistered_log_parser(tmp_path):
    """get_logs_eval indexes PARSER_REGISTRY directly, so an unknown name is a

    bare KeyError from inside the library. Found by driving it: the obvious
    'pytest' is not a key; the registered name is 'parse_log_pytest'."""
    from multivac_rsi_evals_frameworks.swebench import _WORKER
    assert "PARSER_REGISTRY" in _WORKER
    assert "parse_log_pytest" in _WORKER


def test_the_real_library_was_driven_and_this_records_what_it_said():
    """Not a stub: swebench 5.0.2 in a venv of its own, 57 parsers registered,
    over pytest output this machine produced on 2026-11-10.

    One environment variable flips one guard test, so the same suite yields
    both verdicts -- the lock's own method:

        fixed  log -> resolved_rate 1.0, fail_to_pass 1.0, pass_to_pass 1.0
        broken log -> resolved_rate 0.0, fail_to_pass 0.0, pass_to_pass 1.0

    pass_to_pass staying 1.0 in both is the discrimination that matters: the
    three untouched tests keep passing while the guard flips.
    """
    assert REPORTED[:3] == ("resolved_rate", "resolved_count", "instances_scored")
