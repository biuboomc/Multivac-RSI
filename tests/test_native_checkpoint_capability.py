"""Native checkpoint support is an engine declaration, not ``engine == "dsh"``.

trace_retention.py named DSH twice to decide whether a worker's checkpoint is
worth retaining, and the runner named it twice more to decide whether one can
be exported. Each engine now declares ``native_checkpoint_export`` beside
``native_trace_export`` and ``prompt_delivery``; the answers for the five
shipped engines are unchanged, and an engine registered from outside gets the
same treatment as DSH by saying so.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.harness_engine import (BUILTIN_ENGINES, exports_native_checkpoint, harness_engine_class,
                                    harness_engine_classes, harness_engines, register_harness_engine)
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
from multivac_rsi.trace_retention import pull_native_checkpoint_snapshot, retain_worker_native_checkpoint

#: Phase 1 engines declaring native checkpoint export: DSH, Codex, Claude Code.
BEFORE = {name: name in {"dsh", "codex", "claude-code"} for name in BUILTIN_ENGINES}


def test_the_five_shipped_engines_answer_as_the_name_check_did():
    assert set(BUILTIN_ENGINES) == {"claude-code", "codex", "dsh", "opencode", "pi"}
    engines = harness_engines()
    for name, expected in BEFORE.items():
        assert engines[name].native_checkpoint_export is expected, name
        assert engines[name].requirements()["native_checkpoint_export"] is expected, name
        assert exports_native_checkpoint(name) is expected, name
        # The live adapter reports what its class declares.
        assert harness_engine_class(name)().capabilities().native_checkpoint_export is expected, name
    assert exports_native_checkpoint("no-such-engine") is False


class Files:
    """A compute whose files are a directory; records every path it is asked for."""

    def __init__(self, root: Path):
        self.root, self.asked = root, []

    def get(self, lease, path):
        self.asked.append(path)
        found = self.root / Path(path).relative_to("/w")
        if not found.exists():
            raise FileNotFoundError(path)
        return found


def worker(tmp_path, engine):
    from multivac_rsi.runner.native_checkpoint import RECEIPT_REL, STREAM_RECEIPT_REL
    root = tmp_path / engine / "worker"
    for rel in (RECEIPT_REL, STREAM_RECEIPT_REL):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(json.dumps({"ok": True, "engine": engine, "session_id": "s"}), encoding="utf-8")
    return Files(root)


@pytest.mark.parametrize("engine", sorted(BEFORE))
def test_retention_reads_the_archive_only_from_an_engine_that_exports_one(tmp_path, engine):
    compute = worker(tmp_path, engine)
    spec = AgentEvidenceSpec(native_checkpoint="optional")
    result = retain_worker_native_checkpoint(compute, None, workdir="/w", destination=tmp_path / engine / "out",
                                             engine=engine, session_id="s", spec=spec, resolver=lambda p: p)
    assert result["retained"] is False
    # DSH reads its receipt and goes on to the (absent) archive; an engine without
    # checkpoints is not asked for anything: there is nothing to retain.
    assert len(compute.asked) == (2 if BEFORE[engine] else 0), compute.asked
    if BEFORE[engine]:
        assert result["error_type"] == "FileNotFoundError"
    else:
        assert result["status"] == "not_applicable" and result["ok"] is True

    compute.asked.clear()
    assert pull_native_checkpoint_snapshot(compute, None, workdir="/w", destination=tmp_path / engine / "snap",
                                           engine=engine, session_id="s", spec=spec,
                                           resolver=lambda p: p) is None
    assert bool(compute.asked) is BEFORE[engine]


def test_an_outside_engine_that_declares_checkpoints_is_retained_like_dsh(tmp_path):
    class Outside:
        native_checkpoint_export = True

    register_harness_engine("outside-checkpointer", Outside)
    try:
        assert harness_engines()["outside-checkpointer"].native_checkpoint_export is True
        compute = worker(tmp_path, "outside-checkpointer")
        spec = AgentEvidenceSpec(native_checkpoint="optional")
        retain_worker_native_checkpoint(compute, None, workdir="/w", destination=tmp_path / "out",
                                        engine="outside-checkpointer", session_id="s", spec=spec,
                                        resolver=lambda p: p)
        assert len(compute.asked) == 2
    finally:
        harness_engine_classes().pop("outside-checkpointer", None)


def test_the_runner_refuses_a_required_checkpoint_by_the_declaration(tmp_path):
    from multivac_rsi.runner.native_checkpoint import export_native_checkpoint
    from multivac_rsi.runner.trace_evidence import TraceEvidenceError
    pi = harness_engine_class("pi")()
    with pytest.raises(TraceEvidenceError, match="unsupported by this harness"):
        export_native_checkpoint(pi, session_id="s", destination=tmp_path / "x.tar.gz", max_bytes=1)


# -- an engine that declares no native checkpoint: not applicable, never a failure --

@pytest.mark.parametrize("engine", ["pi", "opencode"])
def test_optional_retention_on_an_engine_without_checkpoints_is_not_applicable(tmp_path, engine):
    """Layered runs with a pi or opencode lower engine recorded native_checkpoint_retained: FAIL."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.agent_process import AgentProcessSpec, finish_session
    from multivac_rsi.monitor import TrajectoryJournal
    spec = AgentEvidenceSpec(native_trace="disabled", native_checkpoint="optional")
    result = retain_worker_native_checkpoint(worker(tmp_path, engine), None, workdir="/w",
                                             destination=tmp_path / "out", engine=engine, session_id="s",
                                             spec=spec, resolver=lambda p: p)
    assert result["status"] == "not_applicable" and "error_type" not in result
    assert "does not export native checkpoints" in result["reason"]
    receipt = json.loads((tmp_path / "out/retention_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == "not_applicable"

    (tmp_path / "evidence").mkdir()
    journal = TrajectoryJournal(tmp_path / "trajectory.jsonl")
    process = AgentProcessSpec(harness=engine, session_id="s", evidence=spec,
                               driver=AgentDriverSpec(base_url="http://driver/v1", model="m"))
    report = finish_session(journal, tmp_path / "evidence", process, {"ok": True, "stop": "agent"},
                            checkpoint=result)
    assert report["ok"] is True and report["stop"] == "agent"
    assert report["native_checkpoint"]["status"] == "not_applicable"
    rows = [row for row in journal.load() if row["event"] == "native_checkpoint_retained"]
    assert len(rows) == 1 and rows[0]["status"] == "not_applicable" and "ok" not in rows[0]
    rendered = (tmp_path / "trajectory.md").read_text(encoding="utf-8")
    line = next(text for text in rendered.splitlines() if "native_checkpoint_retained" in text)
    assert "FAIL" not in line and "status=not_applicable" in line


def test_the_runner_records_not_applicable_without_attempting_an_export(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from multivac_rsi.runner.harness import HarnessCapabilities
    from multivac_rsi.runner.main import _run_harness
    from multivac_rsi.runner.native_checkpoint import RECEIPT_REL
    turn = SimpleNamespace(status="ok", error=None, error_kind=None, messages=[])
    fake = SimpleNamespace(capabilities=lambda: HarnessCapabilities("pi", True),
                           start=lambda **kwargs: None, stop=lambda: None,
                           run_turn=lambda prompt, session_id=None: turn, trace_sources=lambda session_id: ())
    monkeypatch.setattr("multivac_rsi.runner.main.load_harness", lambda name: fake)
    monkeypatch.setattr("multivac_rsi.runner.native_checkpoint.export_native_checkpoint",
                        lambda *a, **k: pytest.fail("an engine without checkpoints was asked for one"))
    monkeypatch.delenv("RSI_AGENT_RUNTIME_CONFIG", raising=False)
    monkeypatch.delenv("RSI_AGENT_BASE_URL", raising=False)
    args = SimpleNamespace(harness="pi", session_id="one", prompt="task")
    assert _run_harness(args, tmp_path, evidence=AgentEvidenceSpec(native_checkpoint="optional")) == 0
    receipt = json.loads((tmp_path / RECEIPT_REL).read_text(encoding="utf-8"))
    assert receipt["ok"] is True and receipt["status"] == "not_applicable"


def required_config(tmp_path, harness):
    from test_run_config import setup_config
    path, raw = setup_config(tmp_path)
    raw["agent"] = {**raw["agent"], "harness": harness, "evidence": {"native_checkpoint": "required"}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("harness", ["pi", "opencode"])
def test_preflight_refuses_a_required_checkpoint_the_engine_cannot_export(tmp_path, harness):
    from multivac_rsi.harness_engine import native_checkpoint_refusal
    from multivac_rsi.run_config import RunConfig
    assert native_checkpoint_refusal(harness, {"native_checkpoint": "optional"}) is None
    for supported in ("dsh", "codex", "claude-code"):
        assert native_checkpoint_refusal(supported, {"native_checkpoint": "required"}) is None
    assert "pi" in native_checkpoint_refusal("pi", {"native_checkpoint": "required"})
    with pytest.raises(ValueError, match="declares no native checkpoint export"):
        RunConfig.load(required_config(tmp_path, harness)).check()


def test_preflight_refuses_it_in_a_layers_lower_run_too():
    from multivac_rsi.run_config import _check_layer_lower_runs
    options = {"evaluation": {"plugin": "layer", "options": {"base_config": {
        "agent": {"harness": "pi", "transport": "compute_worker", "evidence": {"native_checkpoint": "required"}},
        "compute": {"backend": "local"}}}}}
    with pytest.raises(ValueError, match="lower run: agent.evidence.native_checkpoint is required"):
        _check_layer_lower_runs(options)
    options["evaluation"]["options"]["base_config"]["agent"]["evidence"]["native_checkpoint"] = "optional"
    _check_layer_lower_runs(options)
