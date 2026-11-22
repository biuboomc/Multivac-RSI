"""Opening brief hard step: harness start must feed brief naming inventory."""

from __future__ import annotations

from pathlib import Path
import json
from types import SimpleNamespace
import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host
from multivac_rsi.initialization import (
    INVENTORY_REL,
    OPENING_BRIEF_INJECTED_REL,
    OPENING_BRIEF_REL,
    build_opening_brief,
    prepare_turn_prompt,
)
from multivac_rsi.runner.loop_exec import HarnessExecutor
from multivac_rsi.targets import TargetDescriptor

from conftest import make_task


@pytest.mark.parametrize("engine", ["double", "dsh", "codex", "opencode", "pi", "custom-plugin"])
def test_startup_skill_delivered_with_custom_brief_once(tmp_path, engine):
    from multivac_rsi.runner.skills import PLATFORM_STARTUP_SKILL, load_platform_skill

    (tmp_path / ".rsi").mkdir()
    task = "User-selected research objective."
    (tmp_path / OPENING_BRIEF_REL).write_text(task, encoding="utf-8")
    body = load_platform_skill(PLATFORM_STARTUP_SKILL).strip()
    first = prepare_turn_prompt(tmp_path, "initial input", engine_id=engine)
    assert first.startswith(task)
    assert first.count(body) == 1
    assert first.endswith("initial input")
    assert (tmp_path / "docs/skill" / PLATFORM_STARTUP_SKILL).read_text(encoding="utf-8").strip() == body
    assert (tmp_path / OPENING_BRIEF_REL).read_text(encoding="utf-8") == task
    continuation = "Agent-authored next research action"
    assert prepare_turn_prompt(tmp_path, continuation, engine_id=engine) == continuation


def test_custom_dsh_brief_carries_continuation_examples_accepted_by_runtime(tmp_path):
    from multivac_rsi.runner.own_loop import continuation_from_turn
    workspace = tmp_path/'custom'
    (workspace/'.rsi').mkdir(parents=True)
    (workspace/OPENING_BRIEF_REL).write_text('User-defined task without runtime boilerplate.')
    prompt = prepare_turn_prompt(workspace, None, engine_id='dsh')
    for example, state in [(' {"prompt": "your own next input"}', 'continue'),
                           (' {"stop": true}', 'stop')]:
        value = json.loads(example)
        assert example.strip() in prompt
        (workspace/'.rsi/agent_next.json').write_text(json.dumps(value))
        decision = continuation_from_turn(SimpleNamespace(messages=()), workspace)
        assert decision.state == state
    assert prepare_turn_prompt(workspace, 'Agent-authored next input', engine_id='dsh') == 'Agent-authored next input'


def _host(tmp_path: Path) -> Host:
    return Host.create(
        make_task(strict=False),
        LocalProcessBackend(tmp_path / "u"),
        tmp_path / "r",
    )


def test_build_opening_brief_names_inventory():
    text = build_opening_brief(goal="demo goal", engine_id="double")
    assert ".rsi/inventory.json" in text
    assert "harness/double/skills/" in text
    assert "docs/skill/" in text


def test_workplace_initializer_writes_opening_brief(tmp_path: Path):
    host = _host(tmp_path)
    result = host.bootstrap_workplace(
        targets=(TargetDescriptor("code", kind="algorithm"),),
        features=("image.build",),
    )
    assert result.ready is True
    ws = host.agent_context().workspace
    assert (ws / INVENTORY_REL).is_file()
    assert (ws / OPENING_BRIEF_REL).is_file()
    brief = (ws / OPENING_BRIEF_REL).read_text(encoding="utf-8")
    assert ".rsi/inventory.json" in brief
    assert result.state.get("opening_brief_path") == str(OPENING_BRIEF_REL)
    host.close()


def test_harness_executor_first_turn_user_message_contains_brief(tmp_path: Path):
    host = _host(tmp_path)
    host.bootstrap_workplace(targets=(TargetDescriptor("code", kind="algorithm"),))
    ctx = host.agent_context()
    marker = ctx.workspace / OPENING_BRIEF_INJECTED_REL
    if marker.is_file():
        marker.unlink()

    ex = HarnessExecutor("double")
    result = ex.run_turn(ctx, "caller follow-up")
    assert result.status == "ok"
    assert result.messages
    first = result.messages[0]
    assert first.role == "user"
    assert ".rsi/inventory.json" in first.content
    assert "caller follow-up" in first.content

    result2 = ex.run_turn(ctx, "second-only")
    assert result2.status == "ok"
    assert result2.messages[0].role == "user"
    assert result2.messages[0].content == "second-only"
    ex.stop()
    host.close()


def test_prepare_turn_prompt_once(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    first = prepare_turn_prompt(ws, None, goal="g", engine_id="double")
    assert ".rsi/inventory.json" in first
    second = prepare_turn_prompt(ws, "next", engine_id="double")
    assert second == "next"


def test_dsh_tool_protocol_does_not_rewrite_agent_continuation_or_task(tmp_path):
    workspace=tmp_path/'dsh';(workspace/'.rsi').mkdir(parents=True)
    task='Task-specific frozen research objective.'
    (workspace/OPENING_BRIEF_REL).write_text(task,encoding='utf-8')
    first=prepare_turn_prompt(workspace,None,engine_id='dsh')
    assert first.startswith(task)
    assert 'omit the optional sandbox_permissions' in first
    assert (workspace/OPENING_BRIEF_REL).read_text(encoding='utf-8')==task
    continuation='Agent decision: inspect my pending evaluation and adapt my method.'
    assert prepare_turn_prompt(workspace,continuation,engine_id='dsh')==continuation


def test_runner_main_injects_brief(tmp_path: Path, capsys):
    from multivac_rsi.runner.main import main

    ws = tmp_path / "ws"
    ws.mkdir()
    rc = main(["--harness", "double", "--workdir", str(ws), "--prompt", "ping-brief"])
    assert rc == 0
    out = capsys.readouterr().out
    assert ".rsi/inventory.json" in out
    assert (ws / OPENING_BRIEF_REL).is_file()
