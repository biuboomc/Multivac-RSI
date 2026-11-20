"""How much context a step really used is measured, not estimated.

Three screenshots of history plus the current one is four images in every
request, and the two smoke arms differ by 65536 against 131072 tokens of
context. Whether a setting fits one card is therefore a number the run has to
produce, and the server already produces it: the chat-completions response
carries ``usage``, which this loop ignored.

The tally is attribution and never score: an endpoint that reports no usage
leaves it empty rather than ending the task.
"""
import importlib
import json

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


loop = _module("unit_loop")
runner = _module("runner")


def parsed(**fields):
    body = {"score": 1, "scored": True, "steps": 1, "error": None, **fields}
    return runner.parse_loop_result(loop.RESULT_MARKER + json.dumps(body))


def test_a_well_formed_tally_comes_through():
    value = parsed(tokens={"prompt_tokens_peak": 48213, "completion_tokens_total": 900})
    assert value["tokens"] == {"completion_tokens_total": 900, "prompt_tokens_peak": 48213}


def test_an_endpoint_that_reports_no_usage_leaves_it_empty():
    assert parsed()["tokens"] == {}
    assert parsed(tokens=None)["tokens"] == {}
    assert parsed(tokens="lots")["tokens"] == {}


@pytest.mark.parametrize("value", [{"prompt_tokens_peak": -1}, {"prompt_tokens_peak": "many"},
                                    {"prompt_tokens_peak": 1.5}, {"other": 3}])
def test_a_malformed_entry_is_dropped_and_does_not_end_the_task(value):
    """It is attribution, so a bad tally costs the tally and not the score."""
    result = parsed(tokens=value)
    assert result["tokens"] == {}
    assert result["score"] == 1.0 and result["scored"] is True


def test_the_task_record_carries_the_tally():
    result = runner.TaskResult(category="os", task_id="t1", score=1.0, scored=True, steps=2,
                               elapsed_s=1.0, tokens={"prompt_tokens_peak": 12})
    assert runner.task_record(result)["tokens"] == {"prompt_tokens_peak": 12}


def test_a_result_without_a_tally_records_an_empty_one():
    result = runner.TaskResult(category="os", task_id="t1", score=0.0, scored=True, steps=1,
                               elapsed_s=1.0)
    assert runner.task_record(result)["tokens"] == {}


def test_the_round_reports_the_peak_over_its_tasks_and_the_sum_of_the_rest():
    """The peak is what has to fit; the completions are what the hour was spent on."""
    import inspect

    weights = _module("weights_evaluation")
    source = inspect.getsource(weights.OsWorldWeightsAdapter.score)
    assert '"prompt_tokens_peak": max(' in source
    assert '"completion_tokens_total": sum(' in source


def test_the_request_asks_for_the_usage_it_then_reads():
    """The loop reads ``usage`` off the response; nothing has to be enabled for it."""
    import inspect

    source = inspect.getsource(loop.request_action)
    assert 'usage = value.get("usage")' in source
    assert "prompt_tokens" in source and "completion_tokens" in source
