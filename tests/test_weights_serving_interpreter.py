"""Which interpreter starts a weights candidate's vLLM server, on every serve path.

``multivac_rsi_serving_builtin.vllm.build_vllm_serve_argv`` writes a bare ``python``. A vLLM
serving image has no ``python`` on its PATH, so a server started with it exits
at once ("env: 'python': No such file or directory"): pkasmoke07-20261129a's
pristine reference failed three times that way, on the solvers plugin's plan
weights backend, while the harness-support serve path had always replaced it.
The two paths now ask one helper, and a configuration that names no
interpreter is refused when the plugin is built, which ``--check-only`` does.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from multivac_rsi_evals_harness_support import served_weights
from multivac_rsi_evals_solvers import plan_weights_backend as weights_module
from test_plan_weights_evaluation import bound, plugin
from test_solver_checker_evaluation import IMAGE

PYTHON = "/usr/bin/python3.12"
ROOT = Path(__file__).resolve().parents[1]


def _command(argv):
    """The server command after the environment prefix: what ``env`` executes."""
    at = argv.index("-m")
    return argv[at - 1:]


def test_the_plan_weights_candidate_is_served_by_the_configured_interpreter(tmp_path):
    evaluation = plugin(tmp_path, candidate_service={"image": IMAGE, "python": PYTHON, "cpu": 2, "mem_gb": 8})
    bound(tmp_path, evaluation)
    try:
        scorer = evaluation.scorer
        for adapter, rank in ((None, None), (Path("/job/candidate_adapter"), 8)):
            argv = scorer._serve_argv(Path("/job/base_model"), adapter, rank, served="plan-candidate")
            assert _command(argv)[0] == PYTHON
            assert "python" not in argv[:argv.index("-m")]
    finally:
        evaluation.close(None)


@pytest.mark.parametrize("value", [None, "python", "python3", "bin/python3", "", 3])
def test_a_plan_weights_service_without_an_absolute_interpreter_is_refused(tmp_path, value):
    service = {"image": IMAGE, "cpu": 2, "mem_gb": 8}
    if value is not None:
        service["python"] = value
    with pytest.raises(ValueError, match=r"candidate_service\.python"):
        plugin(tmp_path, candidate_service=service)


def test_both_serve_paths_resolve_the_interpreter_through_one_helper(tmp_path, monkeypatch):
    seen = []
    real = served_weights.vllm_serve_command

    def spy(python, weights, **options):
        seen.append(python)
        return real(python, weights, **options)

    monkeypatch.setattr(served_weights, "vllm_serve_command", spy)
    settings = served_weights.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64, context=4096,
                                            served_model="target", python="/opt/venv/bin/python")
    argv = served_weights.serve_argv(settings, weights="/job/weights", adapter=None, rank=None, environment={})
    assert _command(argv)[0] == "/opt/venv/bin/python"
    evaluation = plugin(tmp_path, candidate_service={"image": IMAGE, "python": PYTHON, "cpu": 2, "mem_gb": 8})
    bound(tmp_path, evaluation)
    try:
        evaluation.scorer._serve_argv(Path("/job/base_model"), None, None, served="plan-candidate")
    finally:
        evaluation.close(None)
    assert seen == ["/opt/venv/bin/python", PYTHON]


def test_the_shared_helper_refuses_a_bare_interpreter():
    with pytest.raises(ValueError, match="absolute"):
        served_weights.vllm_serve_command("python", "/job/weights", port=8000)


def _example_configs():
    for path in sorted((ROOT / "examples" / "run_configs").glob("*.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))


def _candidate_services(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "candidate_service" and isinstance(value, dict):
                yield value
            else:
                yield from _candidate_services(value)
    elif isinstance(node, list):
        for value in node:
            yield from _candidate_services(value)


def test_every_example_candidate_service_names_its_interpreter():
    named = {}
    for path, raw in _example_configs():
        for service in _candidate_services(raw):
            named[path.name] = service.get("python")
    # Two pins: the walk reached the configs it is about, and each names one.
    assert {"aisle_pka_estimation_self_weights.json", "aisle_color_001_self_weights.json"} <= set(named)
    assert {name: value for name, value in named.items() if not str(value or "").startswith("/")} == {}
    assert named["aisle_pka_estimation_self_weights.json"] == PYTHON
