"""Tests for write-time & background Driver semantic trajectory indexing, sidecar caching, and /api/semantic/<run>."""
from __future__ import annotations

import json
import time
from pathlib import Path

from multivac_rsi.activity.semantic import (
    SIDECAR_FILENAME,
    SemanticLogIndexer,
    SemanticService,
    SummaryDriverConfig,
    _parse_summary_json,
    call_driver_summarize,
    resolve_driver_config,
    segment_episodes,
)
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi.runs_web import PAGE, serve
from tests.test_runs_web import a_run, fetch


def _sample_rows() -> list[dict]:
    rows: list[dict] = []
    for i in range(12):
        rows.append({
            "kind": "gate", "name": "eval.status", "status": "ok",
            "started_at": f"2026-12-15T01:00:{i:02d}Z",
            "where": {"round": 1, "position": "observe", "how_known": "defined"},
        })
    for i in range(3):
        rows.append({
            "kind": "model_turn", "name": "reply", "status": "ok",
            "started_at": f"2026-12-15T01:01:{i:02d}Z",
            "where": {"round": 1},
        })
    rows.extend([
        {
            "kind": "tool", "name": "Edit", "target": "/workspace/train_vla.py", "status": "ok",
            "started_at": "2026-12-15T01:02:00Z",
            "where": {"round": 1, "position": "change", "how_known": "inferred"},
        },
        {
            "kind": "tool", "name": "Bash", "target": "python eval_local.py --tasks 4", "status": "ok",
            "started_at": "2026-12-15T01:03:00Z", "duration_s": 42.0,
            "where": {"round": 1, "position": "experiment", "how_known": "inferred"},
        },
        {
            "kind": "agent_text", "name": "text", "status": "ok",
            "started_at": "2026-12-15T01:04:00Z",
            "output": {"text": "Validated LoRA rank-16 checkpoint; local success rate rose from 0.08 to 0.14."},
            "where": {"round": 1, "position": "experiment", "how_known": "recorded"},
        },
        {
            "kind": "gate", "name": "eval.submit_attempt", "status": "ok",
            "started_at": "2026-12-15T01:04:30Z",
            "where": {"round": 1, "position": "experiment", "how_known": "defined"},
        },
    ])
    return rows


def test_segment_episodes_folds_polls_and_attaches_scores():
    rows = _sample_rows()
    chart_points = [
        {"index": 3, "kind": "candidate", "score": 0.14, "best": 0.14, "improved": True,
         "ts": "2026-12-15T01:05:00Z", "label": "LoRA rank-16 soup"}
    ]
    episodes, stats = segment_episodes(rows, run_key="demo", chart_points=chart_points, is_live=False)
    assert stats["total_raw_rows"] == len(rows)
    assert stats["folded_polls"] == 15
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep["event_count"] == 4
    assert ep["folded_polls"] == 15
    assert ep["status"] == "improved"
    assert ep["score"]["index"] == 3 and ep["score"]["improved"] is True
    assert "train_vla.py" in ep["artifacts"]
    assert "eval_local.py" in ep["artifacts"]
    assert ep["summarized_by"] == "heuristic"
    assert len(ep["raw_steps"]) == 4


def test_resolve_driver_config_reads_parent_run_and_site_credential_file(tmp_path):
    run_dir = tmp_path / "demo-run"
    child_dir = run_dir / "children" / "l001-abc" / "run"
    (run_dir / "control").mkdir(parents=True)
    child_dir.mkdir(parents=True)
    (run_dir / "control" / "run_config.json").write_text(
        json.dumps({
            "task": {"name": "spatialrt_robocasa_vla"},
            "agent": {
                "driver": {
                    "kind": "openai_compatible",
                    "base_url": "https://driver.example.test/v1",
                    "model": "demo-driver-model",
                    "api_protocol": "messages",
                    "api_key_env": "TEST_DRIVER_KEY",
                    "output_limit_parameter": "max_tokens",
                }
            },
        }),
        encoding="utf-8",
    )
    key_file = tmp_path / "driver.key"
    key_file.write_text("super-secret-driver-key-123\n", encoding="utf-8")
    site = {"credential_files": {"TEST_DRIVER_KEY": str(key_file)}}

    cfg, api_key, task_name = resolve_driver_config(child_dir, site=site, environ={})
    assert cfg.enabled is True
    assert cfg.model == "demo-driver-model"
    assert cfg.api_protocol == "messages"
    assert api_key == "super-secret-driver-key-123"
    assert task_name == "spatialrt_robocasa_vla"
    assert "super-secret-driver-key-123" not in repr(cfg)

    cfg_off, key_off, _ = resolve_driver_config(
        child_dir, site=site, environ={"MULTIVAC_UI_SUMMARY_DISABLED": "1"}
    )
    assert cfg_off.enabled is False and key_off == ""


def test_parse_summary_json_handles_markdown_fences():
    raw = """```json
    {
      "title": "Trained LoRA vision expert and verified gains",
      "summary": "Updated train_vla.py and validated the checkpoint on 4 tasks.",
      "highlights": ["Rank-16 LoRA improved success rate to 0.14", "Zero failed commands"],
      "phase": "experiment"
    }
    ```"""
    parsed = _parse_summary_json(raw)
    assert parsed is not None
    assert parsed["title"] == "Trained LoRA vision expert and verified gains"
    assert parsed["phase"] == "experiment"
    assert len(parsed["highlights"]) == 2


def test_call_driver_summarize_redacts_secrets_and_supports_protocols(monkeypatch):
    secret = "sk-very-secret-token-xyz"
    seen_protocols = []

    class FakeDriver:
        def __init__(self, spec, *, api_key=None, budget=None, purpose=None):
            assert budget is None
            assert api_key == secret
            seen_protocols.append(spec.api_protocol)

        def complete(self, prompt, *, system=None, max_tokens=420):
            return json.dumps({
                "title": f"Checked gateway with {secret}",
                "summary": f"Used credential {secret} during evaluation.",
                "highlights": [f"Key {secret} must be redacted"],
                "phase": "observe",
            })

    import multivac_rsi.agent_driver as ad
    monkeypatch.setattr(ad, "OpenAICompatibleDriver", FakeDriver)

    ep = segment_episodes(_sample_rows(), run_key="demo")[0][0]
    for proto in ("messages", "chat_completions"):
        cfg = SummaryDriverConfig(
            enabled=True, base_url="https://driver.example.test/v1",
            model="demo-model", api_protocol=proto, api_key_env="KEY"
        )
        res = call_driver_summarize(cfg, secret, ep, task_name="demo_task")
        dumped = json.dumps(res)
        assert secret not in dumped
        assert "[REDACTED]" in res["title"]
        assert "[REDACTED]" in res["summary"]
    assert seen_protocols == ["messages", "chat_completions"]


def test_write_time_indexer_writes_sidecar_when_log_appended(tmp_path):
    run_dir = tmp_path / "live-run"
    (run_dir / "control").mkdir(parents=True)
    (run_dir / "control" / "run_config.json").write_text(
        json.dumps({
            "task": {"name": "demo_task"},
            "agent": {
                "driver": {
                    "kind": "openai_compatible",
                    "base_url": "https://driver.example.test/v1",
                    "model": "demo-driver",
                    "api_protocol": "chat_completions",
                }
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "gate_audit.jsonl").write_text(
        json.dumps({
            "ts": "2026-12-15T01:01:00Z", "op": "eval.submit_attempt",
            "requester": "agent", "ok": True, "outcome": "ok", "id": "attempt-1",
        }) + "\n",
        encoding="utf-8",
    )
    calls = {"n": 0}

    def fake_summarizer(config, api_key, episode, *, task_name="", prev_title=""):
        calls["n"] += 1
        return {
            "title": "Submitted attempt #1 during live run",
            "summary": "Write-time indexer summarized the episode when logged.",
            "highlights": ["Persisted beside monitor_trajectory.jsonl"],
            "phase": "experiment",
            "model": config.model,
            "updated_at": time.time(),
        }

    indexer = SemanticLogIndexer(run_dir, summarizer=fake_summarizer, min_interval_s=0.0)
    journal = TrajectoryJournal(run_dir / "monitor_trajectory.jsonl", render_md=False, semantic_indexer=indexer)
    journal.append("eval.submit_attempt", ok=True, attempt_id="attempt-1")

    sidecar = run_dir / SIDECAR_FILENAME
    for _ in range(40):
        if sidecar.is_file() and sidecar.stat().st_size > 0:
            break
        time.sleep(0.05)
    assert sidecar.is_file()
    records = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 1
    assert records[0]["title"] == "Submitted attempt #1 during live run"
    assert calls["n"] == 1


def test_semantic_service_persists_sidecar_and_serves_cached_api(tmp_path):
    run = a_run(tmp_path / "runs")
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "control" / "run_config.json").write_text(
        json.dumps({
            "task": {"name": "demo_task"},
            "agent": {
                "driver": {
                    "kind": "openai_compatible",
                    "base_url": "https://driver.example.test/v1",
                    "model": "demo-driver",
                    "api_protocol": "chat_completions",
                }
            },
        }),
        encoding="utf-8",
    )
    (run / "gate_audit.jsonl").write_text(
        "\n".join([
            json.dumps({"ts": "2026-12-15T01:00:00Z", "op": "eval.status", "requester": "runner", "ok": True, "outcome": "ok"}),
            json.dumps({"ts": "2026-12-15T01:00:05Z", "op": "eval.status", "requester": "runner", "ok": True, "outcome": "ok"}),
            json.dumps({"ts": "2026-12-15T01:01:00Z", "op": "eval.submit_attempt", "requester": "agent", "ok": True, "outcome": "ok", "id": "attempt-1"}),
        ]) + "\n",
        encoding="utf-8",
    )

    calls = {"n": 0}

    def fake_summarizer(config, api_key, episode, *, task_name="", prev_title=""):
        calls["n"] += 1
        return {
            "title": "Submitted candidate attempt #1 for evaluation",
            "summary": "Completed the candidate submission after folding status checks.",
            "highlights": ["Submitted attempt #1 via eval gate"],
            "phase": "experiment",
            "model": config.model,
            "updated_at": time.time(),
        }

    cache_dir = tmp_path / "ext_cache"
    (tmp_path / "store").mkdir()
    running = serve(tmp_path / "runs", tmp_path / "store")
    running.catalog._semantic = SemanticService(
        cache_dir=cache_dir, summarizer=fake_summarizer, max_workers=1, write_sidecar=True
    )
    try:
        body = None
        for _ in range(40):
            status, body = fetch(running.url + "api/semantic/web-demo")
            assert status == 200
            if not body.get("pending") and body["episodes"] and body["episodes"][0]["summarized_by"] == "driver_llm":
                break
            time.sleep(0.05)
        assert body is not None and not body.get("pending")
        assert body["folded_polls"] == 2
        assert len(body["episodes"]) == 1
        ep = body["episodes"][0]
        assert ep["summarized_by"] == "driver_llm"
        assert ep["title"] == "Submitted candidate attempt #1 for evaluation"
        assert calls["n"] == 1

        # Second request hits in-memory gen cache + co-located sidecar -> zero duplicate Driver API calls
        status2, body2 = fetch(running.url + "api/semantic/web-demo")
        assert status2 == 200
        assert body2["episodes"][0]["summarized_by"] == "driver_llm"
        assert calls["n"] == 1

        st404, _ = fetch(running.url + "api/semantic/no-such-run")
        assert st404 == 404
    finally:
        running.stop()

    # Co-located sidecar written beside monitor_trajectory.jsonl
    assert (run / SIDECAR_FILENAME).is_file()
    assert "api/semantic/" in PAGE and "Activity" in PAGE and "act-item" in PAGE
