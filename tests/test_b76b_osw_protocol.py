"""Batch 76b: OSWorld VLM protocol docs, TrajectoryWriter prompt export, seed profile,
python_method alternative adapter, min_attempts=10, and observations.json reuse.
"""
from __future__ import annotations

from collections import deque
import importlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from multivac_rsi.layer_link import LayerLink
from multivac_rsi.loop_operations.layer import declare
from multivac_rsi.loop_patch import digest as structure_digest
from multivac_rsi.observation import load_package_declaration, resolve_plan
from multivac_rsi.observation.derived import DerivedChannelError, DerivedChannels
from multivac_rsi.task_package import load_task_package
from multivac_rsi.training_runtime import default_training_registry
from multivac_rsi.training_launch import configured_training_adapters, parse_training_launch

ROOT = Path(__file__).resolve().parents[1]
OSW_PKG = ROOT / "examples/task_packages/osworld_harness"
RUN_CONFIGS = ROOT / "examples/run_configs"
SEED_PROFILE = ROOT / "examples/self_iteration/osworld_outer_dsh_gen0/AGENTS.md"

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
FORBIDDEN_LEAK = re.compile(
    r"(rjob|pjlab|brainpp|rlaunch|private_machine|placeholder_max_s|/mnt/|https?://|\b\d{1,3}(?:\.\d{1,3}){3}\b)",
    re.IGNORECASE,
)


def _adapter(name: str):
    return importlib.import_module("examples.task_packages.osworld_harness.adapters." + name)


def test_agent_protocol_weights_documents_vlm_conditioning_prompt_wrapper_and_python_method():
    text = (OSW_PKG / "agent_protocol_weights.md").read_text(encoding="utf-8")
    low = text.lower()
    assert "nothing you train changes how the pixels are read" not in low
    assert "one step per turn" not in low
    assert "eval request-final --attempt-id eval-1" not in low

    for expected in (
        "data/trajectories/",
        "python_method",
        "train_method/",
        "adapter_config.json",
        "Allowed schemas are:",
        "TARGET HARNESS:",
        "Screenshot before earlier step",
        "Task instruction:",
        "Recent action kinds:",
        "system_prompt",
        "user_prompt",
        "messages",
        "images",
    ):
        assert expected in text, f"missing {expected!r} in agent_protocol_weights.md"
    assert FORBIDDEN_LEAK.search(text) is None


def test_trajectory_writer_exports_rendered_prompt_structure_without_base64(tmp_path, monkeypatch):
    unit_loop = _adapter("unit_loop")
    runner = _adapter("runner")

    # 1. Backwards-compatible direct step() call + guard against past_replies > step index
    direct = unit_loop.TrajectoryWriter(tmp_path / "direct")
    direct.step(
        instruction="align slides",
        harness="Check alignment visually.",
        recent_actions=["click", "type"],
        screenshot=PNG,
        reply='{"action":"wait"}',
        past_replies=['{"action":"click","x":1,"y":2}'],
    )
    doc0 = json.loads((tmp_path / "direct/step-000.json").read_text(encoding="utf-8"))
    assert doc0["schema"] == unit_loop.TRAJECTORY_SCHEMA
    assert doc0["screenshot"] == "step-000.png"
    assert doc0["images"] == ["step-000.png"]
    assert doc0["system_prompt"] == unit_loop.system_prompt("Check alignment visually.")
    assert doc0["user_prompt"] == "Task instruction:\nalign slides\nRecent action kinds: click, type"
    assert doc0["messages"][0] == {"role": "system", "content": doc0["system_prompt"]}
    assert doc0["messages"][-1]["role"] == "user"
    assert "data:image/png;base64," not in json.dumps(doc0)
    assert set(direct.facts()) == {"steps", "bytes", "truncated"}
    assert "align slides" not in json.dumps(direct.facts())

    # 2. Multi-step request_action() matches /chat/completions prompt text verbatim
    sent_payloads: list[dict] = []
    replies = iter(['{"action":"click","x":10,"y":20}', '{"action":"done"}'])

    class _Resp:
        def __init__(self, body: str):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": self._body}}]}).encode("utf-8")

    class _Opener:
        def open(self, req, timeout=None):
            sent_payloads.append(json.loads(req.data.decode("utf-8")))
            return _Resp(next(replies))

    monkeypatch.setattr(unit_loop, "build_opener", lambda *args, **kwargs: _Opener())
    traj_dir = tmp_path / "multi"
    writer = unit_loop.TrajectoryWriter(traj_dir)
    past = deque(maxlen=3)
    model = {"model": "m", "base_url": "http://127.0.0.1:1/v1", "api_key": "k"}

    unit_loop.request_action(
        model, harness="H", instruction="do task", screenshot=PNG, recent_actions=[],
        max_tokens=32, width=1920, height=1080, timeout_s=5, past=past, trajectory=writer,
    )
    unit_loop.request_action(
        model, harness="H", instruction="do task", screenshot=PNG, recent_actions=["click"],
        max_tokens=32, width=1920, height=1080, timeout_s=5, past=past, trajectory=writer,
    )

    step1 = json.loads((traj_dir / "step-001.json").read_text(encoding="utf-8"))
    sent1 = sent_payloads[1]["messages"]
    assert step1["images"] == ["step-000.png", "step-001.png"]
    assert len(step1["messages"]) == len(sent1) == 4
    assert step1["messages"][0] == sent1[0]
    assert step1["messages"][1]["content"][0] == sent1[1]["content"][0]
    assert step1["messages"][1]["content"][1] == {"type": "image", "image": "step-000.png"}
    assert step1["messages"][2] == sent1[2] == {"role": "assistant", "content": '{"action":"click","x":10,"y":20}'}
    assert step1["messages"][3]["content"][0] == sent1[3]["content"][0]
    assert step1["messages"][3]["content"][1] == {"type": "image", "image": "step-001.png"}
    assert "data:image/png;base64," not in json.dumps(step1)

    facts = runner.validate_trajectory_export(traj_dir)
    assert facts["steps"] == 2 and facts["files"] == 4


def test_seed_profile_osworld_outer_dsh_gen0_has_no_bounded_smoke_mismatch():
    text = SEED_PROFILE.read_text(encoding="utf-8")
    low = text.lower()
    for stale in ("bounded smoke", "one-shot", "1-turn", "submit it immediately"):
        assert stale not in low, f"stale smoke language {stale!r} still in {SEED_PROFILE.name}"
    assert len(text) <= 4500
    assert "Do-Not-Repeat" in text
    assert "python_method" in text
    assert "data/trajectories/" in text
    assert FORBIDDEN_LEAK.search(text) is None


def test_osworld_configs_min_attempts_and_declaration_digest_preserved():
    for fname in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json"):
        cfg = json.loads((RUN_CONFIGS / fname).read_text(encoding="utf-8"))
        stop = cfg["task_setup"]["options"]["overrides"]["stop"]
        assert stop["min_attempts"] == 10 and stop["max_attempts"] == 30

    for fname in (
        "accept_05_osworld_layer2_weights_qwen27b_dsh.json",
        "accept_06_osworld_layer2_harness_qwen27b_dsh.json",
    ):
        cfg = json.loads((RUN_CONFIGS / fname).read_text(encoding="utf-8"))
        ev_opts = cfg["task_setup"]["options"]["evaluation"]["options"]
        stop = ev_opts["base_patch"][2]["task_setup"]["options"]["overrides"]["stop"]
        assert stop["min_attempts"] == 10 and stop["max_attempts"] == 30
        declared = declare(ev_opts["layers"])
        assert structure_digest(declared).split(":")[1][:8] == "3f237e4e"


def test_osworld_weights_enables_python_method_alongside_trl():
    cfg = json.loads((RUN_CONFIGS / "self_osworld_weights_27b.json").read_text(encoding="utf-8"))
    tr = cfg["training"]
    assert tr["adapter_config"]["adapter"] == "trl"
    assert "data" in tr["data_roots"] and "train_method" in tr["data_roots"]
    alts = tr.get("alternative_adapters") or []
    assert len(alts) == 1
    pm = alts[0]
    assert pm["adapter_config"]["adapter"] == "python_method"
    assert pm["adapter_config"]["entrypoint"] == "run.py"
    assert pm["adapter_config"]["output_subdir"] == "adapter"
    assert pm["adapter_config"]["required_output_files"] == ["adapter_config.json"]
    assert pm["adapter_config"]["nonempty_output_globs"] == ["*.safetensors"]
    assert pm["recipe"]["max_length"] == tr["recipe"]["max_length"] == 65536
    assert "/max_length" not in pm["mutable_fields"]

    # Validate through platform training launch + adapter registry
    expanded = json.loads(
        json.dumps(tr)
        .replace("{site:trl_peft_train_image}", "registry.example/train@sha256:" + "a" * 64)
        .replace("{self_base}", "/models/base")
        .replace("{self_base_sha256}", "b" * 64)
        .replace("{self_adapter}", "")
        .replace("{self_adapter_sha256}", "")
    )
    parsed = parse_training_launch(expanded, RUN_CONFIGS)
    adapters = configured_training_adapters(parsed, default_training_registry())
    assert set(adapters) == {"trl", "python_method"}
    assert "weights" in adapters["python_method"].capabilities().candidate_kinds


def test_osworld_observations_json_wires_cleanly_for_upper_layer_status_and_fail_closed_patch(tmp_path):
    pkg = load_task_package(OSW_PKG)
    decl = load_package_declaration(OSW_PKG, pkg.host.manifest)
    plan = resolve_plan(decl)

    run_dir = tmp_path / "run"
    stage_dir = tmp_path / "stage"
    run_dir.mkdir()
    stage_dir.mkdir()

    class _Journal:
        def __init__(self):
            self.rows = []

        def append(self, event, **fields):
            self.rows.append({"event": event, **fields})

    journal = _Journal()
    derived = DerivedChannels(run_dir=run_dir, plan=plan, stage=stage_dir, layer_index=0, journal=journal)
    host = SimpleNamespace(trajectory_journal=lambda: journal, run_dir=run_dir)
    link = LayerLink(host, SimpleNamespace(version="v000"), index=0)
    link.attach_observation(derived)

    obs_view = link.status()["observation"]
    assert obs_view["digest"] == plan.digest
    assert obs_view["version"] == "v0000"
    assert obs_view["visible"] == [
        {"id": "practice_videos", "origin": "workspace_files", "paths": ["data/trajectories/*/*/trajectory.mp4"]}
    ]
    assert set(obs_view) == {"version", "digest", "layer", "visible", "channels", "limits", "template", "protocol"}

    # Patch referencing inner-only source must fail closed
    bad_patch = {
        "schema_version": "multivac_rsi.loop_patch.v1",
        "base_version": obs_view["digest"],
        "ops": [
            {
                "op": "define_channel",
                "channel": {
                    "id": "bad_inner_read",
                    "modality": "text",
                    "description": "attempt inner-only read",
                    "inputs": ["screenshot"],
                    "transform": {"files": {"main.py": "print('x')\n"}, "entry": "main.py", "cpu": 1, "mem_gb": 1, "timeout_s": 60},
                    "note": "must fail closed",
                },
            }
        ],
    }
    with pytest.raises(DerivedChannelError) as exc:
        derived.install(bad_patch, author="L1", author_layer=1, round_=1)
    assert exc.value.code == "not_visible"
