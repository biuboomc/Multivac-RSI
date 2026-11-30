"""The external harness entry: a caller's config in, one result file and one artifact out."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from multivac_rsi import inbound, run_control
from multivac_rsi.monitor import payload_digest
from multivac_rsi.run_result import RESULT_FILE, SCHEMA_VERSION, derive_result, read_result, write_result
from tests.test_launch_example import ROOT, SITE, _staged_launch, launcher, site as bound_site

EPFL6 = "epfl_lut6_synthesis_configured"


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (dict, list)):
        payload = json.dumps(payload)
    path.write_text(payload, encoding="utf-8")
    return path


def _jsonl(path: Path, rows) -> None:
    _write(path, "".join(json.dumps(row) + "\n" for row in rows))


# ---- E1: a caller's config is launched exactly as an example ----------------
def test_a_caller_config_binds_exactly_as_the_same_example_would(tmp_path):
    module = launcher()
    text = (ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8")
    as_example = module.derive_launch(bound_site(tmp_path), ROOT, EPFL6, "run-x")
    as_caller = module.derive_launch(bound_site(tmp_path), ROOT, None, "run-x", config_text=text)
    assert as_caller == as_example


def test_a_caller_config_that_is_not_an_object_is_refused(tmp_path):
    with pytest.raises(ValueError):
        launcher().derive_launch(bound_site(tmp_path), ROOT, None, "run-x", config_text="[1, 2]")


def test_a_config_launch_keeps_the_text_it_was_given(tmp_path, monkeypatch):
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path, started=[])
    text = (ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8")
    caller = _write(tmp_path / "elsewhere" / "mine.json", text)
    assert module.main(["--site", str(SITE), "--config", str(caller), "run-cfg"]) == 0
    record = Path(profile["records_root"]) / "run-cfg"
    assert (record / "caller_config.json").read_text(encoding="utf-8") == text
    inputs = json.loads((record / "launch_inputs.json").read_text(encoding="utf-8"))
    assert inputs["example"] is None and inputs["config"] == "caller_config.json"
    assert len(inputs["config_sha256"]) == 64
    assert json.loads((record / "launch.json").read_text(encoding="utf-8"))["run_dir"].endswith("run-cfg")


def test_a_config_can_arrive_on_stdin_and_a_check_only_leaves_nothing(tmp_path, monkeypatch):
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path)
    text = (ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8")
    monkeypatch.setattr(module.sys, "stdin", io.StringIO(text))
    assert module.main(["--site", str(SITE), "--config", "-", "run-stdin", "--check-only"]) == 0
    records = Path(profile["records_root"])
    assert not records.exists() or list(records.iterdir()) == []


@pytest.mark.parametrize("argv", [["--config", "x.json", "an_example", "run-id"], ["only-an-example"]])
def test_an_ambiguous_or_incomplete_launch_is_a_usage_error(tmp_path, monkeypatch, argv):
    module = launcher()
    _staged_launch(module, monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as stopped:
        module.main(["--site", str(SITE)] + argv)
    assert stopped.value.code == 2


def test_the_console_plans_a_config_launch_and_refuses_one_that_is_not_json(tmp_path):
    site = {"runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}
    good = _write(tmp_path / "c.json", {"package": "x"})
    assert run_control.plan_launch(site, None, "fresh", config_path=good)["config_path"] == str(good)
    with pytest.raises(run_control.ControlError, match="not readable JSON"):
        run_control.plan_launch(site, None, "fresh", config_path=_write(tmp_path / "bad.json", "{"))
    with pytest.raises(run_control.ControlError, match="not both"):
        run_control.plan_launch(site, "demo", "fresh", config_path=good)


def test_repeating_a_config_launch_relaunches_the_kept_text(tmp_path, monkeypatch):
    site = {"runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}
    record = Path(site["records_root"]) / "from-config"
    _write(record / "launch_inputs.json", {"example": None, "config": "caller_config.json", "patches": []})
    seen = {}
    monkeypatch.setattr(run_control, "launch",
                        lambda site_path, site_data, example, run_id, **kw: seen.update(example=example, **kw))
    run_control.clone(Path("site.json"), site, "from-config", "again", check_only=True)
    assert seen["example"] is None and seen["config_path"] == record / "caller_config.json"


# ---- E2: the result file ----------------------------------------------------
def flat_run(root: Path, *, tamper: bool = False) -> Path:
    run = root / "flat-run"
    solver = run / "heval/frozen_candidates/att-1/solver"
    _write(solver / "run.sh", "echo solve\n")
    digest = payload_digest(kind="", answers=None, path=solver)
    if tamper:
        _write(solver / "run.sh", "echo something else\n")
    _write(run / "control/monitor_result.json", {
        "schema_version": "multivac_rsi.monitor.result.v1", "ok": True, "stop": "selected",
        "task_finalization": {"ok": True, "selected_attempt_id": "att-1",
                              "metrics": {"baseline-solver": {"ratio": 2.0}, "selected": {"ratio": 1.5}},
                              "scope": "held-out"}})
    receipt = {"metrics": {"ratio": 1.5}, "model_fingerprint": digest, "evaluator_fingerprint": "ev",
               "metadata": {"split": "test", "instances": 7, "score": "ratio", "per_task": {"a": 1}}}
    _write(run / "final_evaluation/selected/receipt.json", receipt)
    _write(run / "final_evaluation/baseline-solver/receipt.json", {**receipt, "metrics": {"ratio": 2.0}})
    _write(run / "heval/evaluation_runs/att-1/receipt.json",
           {**receipt, "metrics": {"ratio": 1.2}, "metadata": {"split": "validation", "instances": 5}})
    _write(run / "heval/candidate_selection.json", {"attempt_id": "att-1", "kind": "solver_program", "selected": True})
    _jsonl(run / "monitor_trajectory.jsonl", [
        {"event": "last_result", "attempt_id": "att-1", "aggregate": 1.2, "improved": True},
        {"event": "request_final", "attempt_id": "att-1", "ok": True},
        {"event": "task_fixed_final_protocol", "attempt_id": "att-1", "candidate_sha256": digest,
         "initiator": "configured_protocol", "research_owner": "agent"}])
    return run


def test_a_finished_run_says_what_it_delivered_from_its_own_records(tmp_path):
    result = derive_result(flat_run(tmp_path))
    assert result["schema_version"] == SCHEMA_VERSION and result["ended"] is True
    assert result["verdict"] == {"run": ".", "recorded": True, "ok": True, "stop": "selected", "level": "run"}
    candidate = result["candidate"]
    assert candidate["path"] == "heval/frozen_candidates/att-1/solver" and candidate["digest_verified"] is True
    assert result["candidate_kind"] == candidate["kind"] == "harness"
    held = result["held_out"]
    assert held["selected"]["metrics"] == {"ratio": 1.5}
    # The scale travels with the number, and nothing nested comes along.
    assert held["selected"]["scale"] == {"split": "test", "instances": 7, "score": "ratio"}
    assert held["baselines"][0]["label"] == "baseline-solver" and held["baselines"][0]["metrics"] == {"ratio": 2.0}
    acceptance = result["acceptance"]
    assert acceptance["gate"]["metrics"] == {"ratio": 1.2} and acceptance["gate"]["scale"]["split"] == "validation"
    assert acceptance["selected_by"] == "agent" and acceptance["final_requested"] is True
    assert acceptance["gate_feedback"] == {"aggregate": 1.2, "improved": True}
    assert result["strategy"] is None and result["layered"] is False


def test_candidate_bytes_that_are_not_the_ones_scored_are_reported(tmp_path):
    candidate = derive_result(flat_run(tmp_path, tamper=True))["candidate"]
    assert candidate["digest_verified"] is False and candidate["digest"] != candidate["recorded_digest"]


def test_a_candidate_whose_evaluation_built_weights_is_a_weights_candidate(tmp_path):
    run = flat_run(tmp_path)
    monitor = json.loads((run / "control/monitor_result.json").read_text(encoding="utf-8"))
    monitor["task_finalization"]["artifact_provenance"] = {"candidate": {"weight_hashes": {"ckpt-1": "ab"}}}
    _write(run / "control/monitor_result.json", monitor)
    result = derive_result(run)
    assert result["candidate_kind"] == "weights" and result["candidate"]["weight_hashes"] == {"ckpt-1": "ab"}


def layered_run(root: Path) -> Path:
    top = root / "stack"
    _write(top / "control/monitor_result.json", {"ok": False, "stop": "task_finalization_failed",
                                                 "task_finalization": {"ok": False}})
    _write(top / "control/layer/history.json", {"index": 1, "rounds": [{"round": 1, "attempt_id": "att-9",
                                                                        "score": 1.4}]})
    _jsonl(top / "control/layer/objects/decisions.jsonl", [
        {"decision_id": "L0:a001", "outcome": "selected", "selected": "L0-loop@v0001", "considered": ["v000"],
         "grounds": "restore evolve"}])
    loop_root = top / "workspace/layer/a001/lower_loop"
    _write(loop_root / "loop.json", {"operations": []})
    _jsonl(top / "control/layer/objects/versions.jsonl", [
        {"version_id": "L0-loop@v0001", "manifest": {"kind": "loop", "root": str(loop_root),
                                                     "manifest_digest": "c" * 64}}])
    child = top / "children/l001-x"
    _write(child / "child.json", {"schema_version": "multivac_rsi.child_run.v1", "purpose": "layer",
                                  "state": "failed", "started_at": 1.0, "run_dir": str(child / "run")})
    _write(child / "run/control/monitor_result.json", {"ok": False, "stop": None, "task_finalization": None})
    _write(child / "run/control/runtime_failure.json", {"error_type": "LeaseRejected", "message": "secret-ish"})
    return top


def test_a_layer_stack_reports_its_l0_verdict_and_the_strategy_it_selected(tmp_path):
    result = derive_result(layered_run(tmp_path))
    assert result["layered"] is True
    assert result["verdict"]["level"] == "L0" and result["verdict"]["ok"] is False
    assert result["verdict"]["failure_type"] == "LeaseRejected" and result["verdict"]["child_state"] == "failed"
    assert "secret-ish" not in json.dumps(result)
    assert result["run_verdict"]["stop"] == "task_finalization_failed"
    assert result["candidate"] is None and result["candidate_kind"] == "strategy"
    strategy = result["strategy"]
    assert strategy["version"] == "L0-loop@v0001" and strategy["path"] == "workspace/layer/a001/lower_loop"
    assert result["acceptance"]["layers"][0]["decision"]["grounds"] == "restore evolve"


def test_the_result_is_written_into_control_and_read_back(tmp_path):
    run = flat_run(tmp_path)
    assert write_result(run) == run / RESULT_FILE
    assert read_result(run)["candidate"]["attempt_id"] == "att-1"
    assert write_result(tmp_path / "never-made") is None
    assert not (tmp_path / "never-made").exists()


def test_a_runs_own_summary_is_written_before_it_lets_its_directory_go(tmp_path, monkeypatch):
    """``control/result.json`` is the run's own last write, and no longer ``main``'s.

    ``main`` used to write it after ``_run_from_config`` had already released
    ownership of the directory, and ``write_result`` is an ``os.replace``: a
    successor controller that had started in between would have had its summary
    replaced by its predecessor's. So the run writes it in its own ``finally``,
    while it still holds the directory, and ``main`` writes nothing -- not even
    on the error paths, where it had been writing into a live run it had just
    been refused.
    """
    from multivac_rsi import run_config
    run = flat_run(tmp_path)

    class Config:
        run_dir = run

    monkeypatch.setattr(run_config.RunConfig, "load", classmethod(lambda cls, path, overlay=None: Config()))
    monkeypatch.setattr(run_config, "_install_stop_signals", lambda: None)

    monkeypatch.setattr(run_config, "run_from_config", lambda config, resume=None: {"ok": True})
    assert run_config.main([str(tmp_path / "launch.json")]) == 0
    assert not (run / RESULT_FILE).exists(), "main does not summarise a run it did not hold"

    def summarise_unheld(config, resume=None):
        run_config._record_run_result(config)  # the directory was never claimed
        return {"ok": True}

    monkeypatch.setattr(run_config, "run_from_config", summarise_unheld)
    assert run_config.main([str(tmp_path / "launch.json")]) == 0
    assert not (run / RESULT_FILE).exists(), "nor does a run that does not hold the directory"

    def run_and_summarise(config, resume=None):
        # What the run's own ``finally`` does, in the state it does it in: the
        # directory claimed. The summary goes in under the ownership lock and
        # only while the record on disk is still this process's.
        from multivac_rsi.run_takeover import claim_ownership, release_ownership
        claim_ownership(config.run_dir)
        try:
            run_config._record_run_result(config)
        finally:
            release_ownership(config.run_dir)
        return {"ok": True}

    monkeypatch.setattr(run_config, "run_from_config", run_and_summarise)
    assert run_config.main([str(tmp_path / "launch.json")]) == 0
    assert json.loads((run / RESULT_FILE).read_text(encoding="utf-8"))["schema_version"] == SCHEMA_VERSION


# ---- E3: submit, status, fetch ---------------------------------------------
def test_budget_and_deadline_only_tighten(tmp_path):
    config = {"package": "../task_packages/epfl_lut6_synthesis", "task_setup": {"options": {}}}
    examples = ROOT / "examples/run_configs"
    tight, changes = inbound.tighten(config, budget={"lease_count": 50}, deadline_s=3600, examples_dir=examples)
    assert tight["task_setup"]["options"]["overrides"]["budget"] == {"lease_count": 50, "wall_s": 3600}
    # The deadline is the whole wall; a quarter of it is kept from the Agent session for final evaluation.
    assert tight["task_setup"]["options"]["overrides"]["final_reserve_s"] == 900
    assert changes["wall_s"]["from"] == 172800 and "overrides" not in config["task_setup"]["options"]
    with pytest.raises(inbound.InboundError, match="only tighten"):
        inbound.tighten(config, budget={"lease_count": 500}, examples_dir=examples)
    # A deadline later than the config's own wall budget changes nothing.
    small = {"task_setup": {"options": {"overrides": {"budget": {"wall_s": 60}}}}}
    tight, changes = inbound.tighten(small, deadline_s=3600, examples_dir=examples)
    assert tight["task_setup"]["options"]["overrides"]["budget"]["wall_s"] == 60
    # llm_tokens None is uncapped, so any number tightens it.
    tight, _ = inbound.tighten({"task_setup": {"options": {"overrides": {"budget": {"llm_tokens": None}}}}},
                               budget={"llm_tokens": 1000}, examples_dir=examples)
    assert tight["task_setup"]["options"]["overrides"]["budget"]["llm_tokens"] == 1000


def test_budget_fields_and_deadlines_are_parsed_strictly():
    assert inbound.parse_budget(["wall_s=10", "gpu_s=1.5"]) == {"wall_s": 10, "gpu_s": 1.5}
    for bad in (["nonsense=1"], ["wall_s"], ["wall_s=-1"], ["wall_s=soon"]):
        with pytest.raises(inbound.InboundError):
            inbound.parse_budget(bad)
    assert inbound.parse_deadline("90", now=0) == 90
    assert inbound.parse_deadline("1970-01-01T01:00:00+00:00", now=0) == 3600
    with pytest.raises(inbound.InboundError, match="passed"):
        inbound.parse_deadline("1970-01-01T00:00:00+00:00", now=10)


def _site(tmp_path):
    site = {"runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}
    for name in ("runs_root", "records_root"):
        Path(site[name]).mkdir(parents=True, exist_ok=True)
    return site


def test_submit_launches_the_tightened_config_and_records_what_was_asked(tmp_path, monkeypatch):
    site = _site(tmp_path)
    monkeypatch.setattr(run_control, "site_profile", lambda path=None, repo=None: (Path("site.json"), site))
    seen = {}

    def fake_launch(site_path, site_data, example, run_id, **kw):
        seen.update(example=example, run_id=run_id, text=Path(kw["config_path"]).read_text(encoding="utf-8"), **kw)
        (Path(site["records_root"]) / run_id).mkdir()
        return {"ok": True, "check_ok": True, "recorded": True, "pid": 7, "run_dir": "r"}

    config = json.dumps({"task_setup": {"options": {"overrides": {"budget": {"wall_s": 7200}}}}})
    report = inbound.submit(config, run_id="inb-a", deadline_s=7200, launch=fake_launch)
    assert report["ok"] and report["run_id"] == "inb-a" and report["pid"] == 7
    assert seen["example"] is None
    sent = json.loads(seen["text"])["task_setup"]["options"]["overrides"]
    assert sent["budget"]["wall_s"] == 7200 and sent["final_reserve_s"] == 1800
    record = json.loads((Path(site["records_root"]) / "inb-a" / inbound.SUBMIT_RECORD).read_text(encoding="utf-8"))
    assert record["deadline_s"] == 7200 and record["tightened"]["final_reserve_s"]["to"] == 1800


def test_status_reads_the_controller_and_the_runs_outcome(tmp_path):
    site = _site(tmp_path)
    assert inbound.status(site, "nothing")["state"] == "unknown"
    _write(Path(site["records_root"]) / "live/controller.json", {"pid": os.getpid()})
    assert inbound.status(site, "live")["state"] == "running"
    _write(Path(site["records_root"]) / "gone/controller.json", {"pid": 999_999_998})
    # A controller that died before it made its run directory never started the run.
    assert inbound.status(site, "gone")["state"] == "not_started"
    (Path(site["runs_root"]) / "gone").mkdir()
    assert inbound.status(site, "gone")["state"] == "stopped_without_result"
    flat_run(Path(site["runs_root"])).rename(Path(site["runs_root"]) / "done")
    ended = inbound.status(site, "done")
    assert ended["state"] == "ended" and ended["verdict"]["ok"] is True


def test_fetch_copies_the_result_and_the_candidate_and_checks_its_digest(tmp_path):
    site = _site(tmp_path)
    flat_run(Path(site["runs_root"])).rename(Path(site["runs_root"]) / "done")
    out = inbound.fetch(site, "done", tmp_path / "mine")
    assert out["candidate"]["digest_matches"] is True
    assert (tmp_path / "mine/candidate/solver/run.sh").is_file()
    assert json.loads((tmp_path / "mine/result.json").read_text(encoding="utf-8"))["candidate_kind"] == "harness"
    # Nothing was written into the run.
    assert not (Path(site["runs_root"]) / "done" / RESULT_FILE).exists()
    with pytest.raises(inbound.InboundError, match="not empty"):
        inbound.fetch(site, "done", tmp_path / "mine")


def test_fetch_refuses_a_run_that_has_not_ended(tmp_path):
    site = _site(tmp_path)
    _write(Path(site["records_root"]) / "live/controller.json", {"pid": os.getpid()})
    with pytest.raises(inbound.InboundError, match="still running"):
        inbound.fetch(site, "live", tmp_path / "out")
    (Path(site["runs_root"]) / "half").mkdir()
    with pytest.raises(inbound.InboundError, match="no recorded outcome"):
        inbound.fetch(site, "half", tmp_path / "out")


def test_the_result_command_never_writes_into_the_run(tmp_path, capsys):
    run = flat_run(tmp_path)
    assert inbound.main(["result", str(run), "--out", str(run / "control/x.json")]) == 1
    assert not (run / "control/x.json").exists()
    assert inbound.main(["result", str(run), "--out", str(tmp_path / "x.json")]) == 0
    assert json.loads((tmp_path / "x.json").read_text(encoding="utf-8"))["run_id"] == "flat-run"


def test_the_final_evaluation_need_is_read_from_the_config_and_warned_about():
    """inb-e4-epfl6-20261112c: the old need (one solver run per final candidate,
    1320 s) left out the Gate evaluation the Host waits for when the session
    ends (16 min there) and the rounds a shard runs (7 test instances on 4
    shards: two solver runs each); the selected candidate alone took 19 min."""
    config = json.loads((ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8"))
    # Two final candidates and the Gate evaluation still running, one round
    # each when the split sizes are unknown: 3 x (600 + 60 + 120 s of leases).
    assert inbound.final_evaluation_need_s(config) == 2340
    # Seven instances on four shards: two solver runs per shard.
    assert inbound.final_evaluation_need_s(config, split_sizes={"test": 7, "validation": 5}) == 4320
    examples = ROOT / "examples/run_configs"
    tight, changes = inbound.tighten(config, deadline_s=7200, examples_dir=examples)
    assert tight["task_setup"]["options"]["overrides"]["final_reserve_s"] == 2340
    assert inbound.budget_warnings(tight, changes) == []
    # A short deadline: the reserve grows to the need, at most half the deadline.
    tight, changes = inbound.tighten(config, deadline_s=3000, examples_dir=examples)
    assert tight["task_setup"]["options"]["overrides"]["final_reserve_s"] == 1500
    warned = inbound.budget_warnings(tight, changes)
    assert any("leaves little" in w for w in warned) and any("below the final" in w for w in warned)
    # ... and a wall tightened with no reserve at all is warned about by name.
    tight, changes = inbound.tighten(config, budget={"wall_s": 5000}, examples_dir=examples)
    assert any("no final_reserve_s" in w for w in inbound.budget_warnings(tight, changes))
    assert inbound.final_evaluation_need_s({"task_setup": {"options": {}}}) is None


def test_the_need_reads_split_sizes_from_the_site_resolved_source(tmp_path):
    config = json.loads((ROOT / "examples/run_configs" / f"{EPFL6}.json").read_text(encoding="utf-8"))
    source = tmp_path / "sources" / "epfl"
    source.mkdir(parents=True)
    (source / "splits.json").write_text(json.dumps({"test": list("abcdefg"), "validation": list("abcde")}))
    options = config["task_setup"]["options"]
    options["sources"]["data"]["path"] = "{site:rsi_root}/sources/epfl"
    examples = ROOT / "examples/run_configs"
    tight, changes = inbound.tighten(config, deadline_s=7200, examples_dir=examples,
                                     site={"values": {"rsi_root": str(tmp_path)}})
    # 4320 s needed, capped at half the deadline -- and said so.
    assert tight["task_setup"]["options"]["overrides"]["final_reserve_s"] == 3600
    assert any("below the final" in w for w in inbound.budget_warnings(tight, changes, site={"values": {"rsi_root": str(tmp_path)}}))
    # An unreadable source falls back to one round per evaluation.
    tight, _ = inbound.tighten(config, deadline_s=7200, examples_dir=examples, site={})
    assert tight["task_setup"]["options"]["overrides"]["final_reserve_s"] == 2340
