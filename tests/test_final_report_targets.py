"""final.report_targets: held-out sets measured on the final candidates and reported beside, never in, the metrics."""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import _options, _package, plugin  # noqa: F401  (fixture)


def _run(tmp_path, final, *, evaluator=None):
    config, package = _package(tmp_path)
    if evaluator is not None:
        # The fixture evaluator scores a constant; a test about what pairs with
        # what needs a different number per measurement.
        (tmp_path / "evaluate.py").write_text(evaluator, encoding="utf-8")
    options = _options(tmp_path)
    options["final"] = final
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir, defer_evaluation=True)
    try:
        setup.prepare_agent(host, package)
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        (mount / "solver.txt").write_text("improved solver")
        ack = host._eval_broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"
        host._eval_broker.request_final({"attempt_id": ack["attempt_id"]})
        return setup.finalize(host, package, {"ok": True}), host
    finally:
        host.close()
        setup.close(host)


def test_a_report_target_is_scored_on_every_final_label_and_kept_out_of_the_metrics(tmp_path, plugin):
    final, host = _run(tmp_path, {"candidates": ["initial", "selected"],
                                  "report_targets": {"held_out": {"suite": "report-set"}}})
    assert final["ok"] is True
    assert final["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    report = final["report_metrics"]["held_out"]
    assert "split" in report
    assert report["metrics"] == {"initial": {"score": 0.75}, "selected": {"score": 0.75}}
    assert (host.run_dir / "report_targets/held_out/final_evaluation").is_dir()
    events = [json.loads(line) for line in (host.run_dir / "trajectory.jsonl").read_text().splitlines()
              if '"final_report_target_completed"' in line] if (host.run_dir / "trajectory.jsonl").is_file() else []
    assert all(e.get("report_target") == "held_out" for e in events)


def test_without_report_targets_the_final_result_has_no_report_metrics(tmp_path, plugin):
    final, _host = _run(tmp_path, {"candidates": ["initial", "selected"]})
    assert "report_metrics" not in final


@pytest.mark.parametrize("targets, message", [
    ({"Held": {"split": "test"}}, "short lower-case names"),
    ({"held": {}}, "overlays the run's evaluation target"),
    ({"held": "test"}, "overlays the run's evaluation target"),
])
def test_invalid_report_targets_are_refused_before_the_plugin_loads(tmp_path, plugin, targets, message):
    options = _options(tmp_path)
    options["final"] = {"candidates": ["selected"], "report_targets": targets}
    with pytest.raises(ValueError, match=message):
        ConfiguredTaskSetup(**options)
