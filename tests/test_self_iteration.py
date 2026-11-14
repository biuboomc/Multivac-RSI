import json
from types import SimpleNamespace

import pytest

from rsiplat import self_iteration
from rsiplat.artifacts import path_identity
from rsiplat.generation import GenerationRegistry
from rsiplat.run_config import RunConfig
from test_run_config import setup_config

SKILL = "---\nname: careful-answers\ndescription: Answer multiple-choice questions.\n---\nCheck each option.\n"


def _harness(root, text="Reason step by step."):
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text(text)
    (root / "skills/careful-answers.md").write_text(SKILL)
    return root


def _model(root):
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}")
    return {"path": str(root), "sha256": path_identity(root)["sha256"]}


class Journal:
    def __init__(self):
        self.events = []

    def append(self, event, **fields):
        self.events.append((event, fields))


def _host(run_dir):
    journal = Journal()
    host = SimpleNamespace(run_dir=run_dir, generations=GenerationRegistry(), journal=journal,
                           trajectory_journal=lambda: journal)
    host.set_rsi_id = host.generations.set_rsi_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return host


def _section(tmp_path, subject="harness", parent=None, mode="after_final"):
    model = _model(tmp_path / "model") if not (tmp_path / "model").exists() else {
        "path": str(tmp_path / "model"), "sha256": path_identity(tmp_path / "model")["sha256"]}
    if not (tmp_path / "harness0").exists():
        _harness(tmp_path / "harness0")
    raw = {"subject": subject, "initial": {"model": model, "harness": "harness0"}, "parent": parent,
           "promotion": {"mode": mode, "reference": "generation", "metric": "accuracy"}}
    return self_iteration.parse_section(raw, tmp_path)


@pytest.mark.parametrize("change, message", [
    (lambda root: (root / "notes.txt").write_text("x"), "only AGENTS.md"),
    (lambda root: (root / "AGENTS.md").unlink(), "requires AGENTS.md"),
    (lambda root: (root / "skills/bare.md").write_text("no frontmatter"), "frontmatter"),
    (lambda root: (root / "skills/link.md").symlink_to(root / "AGENTS.md"), "links"),
    (lambda root: (root / "skills/nested").mkdir(), "only AGENTS.md"),
])
def test_harness_candidates_are_only_instructions_and_skills(tmp_path, change, message):
    root = _harness(tmp_path / "h")
    assert self_iteration.validate_harness(root) == ["AGENTS.md", "skills/careful-answers.md"]
    change(root)
    with pytest.raises(ValueError, match=message):
        self_iteration.validate_harness(root)


@pytest.mark.parametrize("raw, message", [
    ({"subject": "weights"}, "subject"),
    ({"subject": "harness", "initial": {"model": {"path": "m", "sha256": "0" * 64}}}, "initial harness"),
    ({"subject": "driver_weights", "initial": {"model": {"path": "m"}}}, "path and sha256"),
    ({"subject": "driver_weights", "initial": {"model": {"path": "m", "sha256": "0" * 64}},
      "promotion": {"mode": "after_final"}}, "reference label"),
    ({"subject": "driver_weights", "initial": {"model": {"path": "m", "sha256": "0" * 64}},
      "promotion": {"mode": "sometimes"}}, "never, after_final or always"),
    ({"subject": "driver_weights", "initial": {"model": {"path": "m", "sha256": "0" * 64}},
      "promotion": {"mode": "always", "min_delta": 0.1}}, "no min_delta"),
    ({"subject": "driver_weights", "initial": {"model": {"path": "m", "sha256": "0" * 64}},
      "promotion": {"mode": "always", "metric": "accuracy"}}, "together or neither"),
    ({"subject": "driver_weights", "initial": {"driver": {"base_url": "http://x/v1", "model": "m"}}}, "initial model"),
    ({"subject": "harness", "initial": {"model": {"path": "m", "sha256": "0" * 64},
      "driver": {"base_url": "http://x/v1", "model": "m"}, "harness": "h"}}, "exactly one"),
    ({"subject": "harness", "initial": {"driver": {"base_url": "http://x/v1"}, "harness": "h"}}, "base_url and model"),
])
def test_invalid_sections_are_rejected(tmp_path, raw, message):
    with pytest.raises(ValueError, match=message):
        self_iteration.parse_section(raw, tmp_path)


def _finished_parent(tmp_path, *, promoted):
    section = _section(tmp_path)
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "runs/parent")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Answer with FINAL: X after checking units.")
    metrics = {"selected": {"accuracy": 0.6 if promoted else 0.4}, "generation": {"accuracy": 0.5}}
    record = self_iteration.promote(host, section, state, {"ok": True, "metrics": metrics,
                                                           "selected_attempt_id": "a1"}, candidate)
    return host, record


def test_initial_generation_and_lineage(tmp_path):
    section = _section(tmp_path)
    state = self_iteration.resolve_generation(section)
    assert state["generation"]["index"] == 0 and state["parent"] is None
    values = self_iteration.placeholders(state)
    assert values["{self_harness}"] == str(tmp_path / "harness0")
    host = _host(tmp_path / "runs/r0")
    lineage = self_iteration.begin(host, section, state)
    saved = json.loads((host.run_dir / "control/self_iteration/lineage.json").read_text())
    assert saved == lineage and saved["depth"] == 0
    assert host.generations.get("gen0").weight_dir == str(tmp_path / "model")
    assert host.journal.events[0][0] == "self_iteration_generation"


def test_changed_model_is_refused_when_the_run_begins(tmp_path):
    section = _section(tmp_path)
    state = self_iteration.resolve_generation(section)
    (tmp_path / "model/config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="model differs"):
        self_iteration.begin(_host(tmp_path / "runs/r0"), section, state)


def test_promoted_harness_becomes_the_child_generation(tmp_path):
    parent, record = _finished_parent(tmp_path, promoted=True)
    assert record["promoted"] is True and record["gain"] == pytest.approx(0.1)
    promoted = parent.run_dir / "self_iteration/generation/harness"
    assert (promoted / "AGENTS.md").read_text().startswith("Answer with FINAL")
    child = self_iteration.resolve_generation(_section(tmp_path, parent=str(parent.run_dir)))
    assert child["generation"]["index"] == 1 and child["generation"]["origin"] == "promoted"
    assert child["generation"]["harness"]["path"] == str(promoted)
    assert child["parent"] == {"run_dir": str(parent.run_dir), "run_id": "parent", "generation_index": 0,
                               "promoted": True}
    assert child["depth"] == 1
    (promoted / "AGENTS.md").write_text("tampered")
    with pytest.raises(ValueError, match="recorded identity"):
        self_iteration.resolve_generation(_section(tmp_path, parent=str(parent.run_dir)))


def test_unpromoted_parent_keeps_its_generation(tmp_path):
    parent, record = _finished_parent(tmp_path, promoted=False)
    assert record["promoted"] is False and "min_delta" in record["reason"]
    assert not (parent.run_dir / "self_iteration").exists()
    child = self_iteration.resolve_generation(_section(tmp_path, parent=str(parent.run_dir)))
    assert child["generation"]["index"] == 0 and child["generation"]["origin"] == "inherited"
    assert child["generation"]["harness"]["path"] == str(tmp_path / "harness0")


def test_parent_without_a_decision_cannot_start_a_child(tmp_path):
    section = _section(tmp_path)
    host = _host(tmp_path / "runs/parent")
    self_iteration.begin(host, section, self_iteration.resolve_generation(section))
    with pytest.raises(ValueError, match="promotion decision"):
        self_iteration.resolve_generation(_section(tmp_path, parent=str(host.run_dir)))


def test_promoted_weights_replace_only_the_model(tmp_path):
    section = _section(tmp_path, subject="driver_weights")
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "runs/w0")
    self_iteration.begin(host, section, state)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"trained")
    record = self_iteration.promote(host, section, state, {"ok": True, "metrics": {
        "selected": {"accuracy": 0.4}, "generation": {"accuracy": 0.3}}}, checkpoint)
    assert record["artifact"]["sha256"] == path_identity(checkpoint)["sha256"]
    child_section = _section(tmp_path, subject="driver_weights", parent=str(host.run_dir))
    child = self_iteration.resolve_generation(child_section)
    assert child["generation"]["model"]["path"] == str(host.run_dir / "self_iteration/generation/model")
    assert child["generation"]["harness"]["path"] == str(tmp_path / "harness0")
    child_host = _host(tmp_path / "runs/w1")
    self_iteration.begin(child_host, child_section, child)
    assert child_host.generations.get("gen1") is not None


def test_promotion_needs_the_metric_and_respects_never(tmp_path):
    section = _section(tmp_path)
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "runs/r0")
    self_iteration.begin(host, section, state)
    with pytest.raises(ValueError, match="promotion metric"):
        self_iteration.promote(host, section, state, {"ok": True, "metrics": {"selected": {"accuracy": 1}}},
                               tmp_path / "harness0")
    record = self_iteration.promote(host, section, state, {"ok": False}, None)
    assert record["promoted"] is False and record["reason"] == "no finalized selected candidate"
    never = _section(tmp_path, mode="never")
    assert self_iteration.promote(host, never, state, {"ok": True}, tmp_path / "harness0")["reason"] == "promotion disabled"


def test_generation_harness_is_the_agents_own_dsh_profile(tmp_path):
    state = self_iteration.resolve_generation(_section(tmp_path))
    mount = tmp_path / "mount"
    files = self_iteration.seed_harness(state, mount, "dsh")
    assert files == ["AGENTS.md", "skills/careful-answers.md"]
    assert (mount / "harness/dsh/profile/AGENTS.md").read_text() == "Reason step by step."
    for directory in ("harness", "harness/dsh", "harness/dsh/profile", "harness/dsh/profile/skills"):
        assert (mount / directory).stat().st_mode & 0o777 == 0o777
    assert (mount / "harness/dsh/profile/skills/careful-answers.md").stat().st_mode & 0o777 == 0o666
    # OpenCode reads a profile too, but this generation's profile is DSH's.
    with pytest.raises(ValueError, match="must match agent.harness"):
        self_iteration.seed_harness(state, mount, "opencode")


def test_target_harness_runtime_is_evaluator_owned_not_platform_whitelisted(tmp_path):
    target = tmp_path / "osworld-target"
    target.mkdir()
    (target / "AGENTS.md").write_text("Use visual observations carefully.\n")
    section = self_iteration.parse_section({
        "subject": "harness",
        "initial": {"driver": dict(EXTERNAL), "harness": {
            "path": "osworld-target", "scope": "target_agent", "runtime": "osworld"}},
        "promotion": {"mode": "always"},
    }, tmp_path)
    state = self_iteration.resolve_generation(section)
    assert self_iteration.validate_harness(target, runtime="osworld", scope="target_agent") == []
    assert self_iteration.placeholders(state)["{self_harness_runtime}"] == "osworld"
    target = tmp_path / "codex-target"
    target.mkdir()
    # This is intentionally not an outer profile: a Codex target evaluator
    # owns its file layout, image, and mount contract.
    (target / "config.toml").write_text("approval_policy = 'never'\n")
    section = self_iteration.parse_section({
        "subject": "harness",
        "initial": {"driver": dict(EXTERNAL),
                    "harness": {"path": "codex-target", "scope": "target_agent", "runtime": "codex"}},
        "promotion": {"mode": "always"},
    }, tmp_path)
    state = self_iteration.resolve_generation(section)
    assert self_iteration.validate_harness(target, runtime="codex", scope="target_agent") == []
    assert self_iteration.placeholders(state)["{self_harness_runtime}"] == "codex"
    assert self_iteration.seed_harness(state, tmp_path / "outer-mount", "dsh") == []


def test_managed_driver_must_serve_the_generation_model(tmp_path):
    section = _section(tmp_path, subject="driver_weights")
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "runs/r0")
    self_iteration.begin(host, section, state)
    service = SimpleNamespace(served_model=lambda: {"lease_id": "L1", "weight_dir": str(tmp_path / "model"),
                                                    "serve_url": "http://10.0.0.1:8000/v1"})
    self_iteration.attach_driver(host, service, state)
    record = host.generations.get("gen0")
    assert record.served and record.harness_attached and record.serve_url == "http://10.0.0.1:8000/v1"
    other = SimpleNamespace(served_model=lambda: {"lease_id": "L2", "weight_dir": str(tmp_path),
                                                  "serve_url": "http://10.0.0.2:8000/v1"})
    with pytest.raises(ValueError, match="generation model"):
        self_iteration.attach_driver(host, other, state)


def test_run_config_expands_generation_placeholders_and_requires_managed_driver(tmp_path):
    path, raw = setup_config(tmp_path)
    model = _model(tmp_path / "model")
    _harness(tmp_path / "harness0")
    raw["self_iteration"] = {"subject": "harness", "initial": {"model": model, "harness": "harness0"},
                             "promotion": {"mode": "after_final", "reference": "generation", "metric": "accuracy"}}
    raw["driver_service"] = {"plugin": "managed-vllm", "options": {"model_source": "{self_model}",
                                                                  "note": "{self_model_sha256}"}}
    raw["task_setup"] = {"plugin": "configured", "options": {"sources": {"harness": {"path": "{self_harness}"}}}}
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    assert config.driver_service["options"]["model_source"] == model["path"]
    assert config.driver_service["options"]["note"] == model["sha256"]
    assert config.task_setup_options["sources"]["harness"]["path"] == str(tmp_path / "harness0")
    assert config.to_dict()["self_iteration"]["state"]["generation"]["index"] == 0
    with pytest.raises(ValueError, match="requires a Compute worker"):
        config.check()


def test_main_path_hooks_accept_the_frozen_run_config_state(tmp_path):
    from rsiplat.config_snapshot import thaw_json
    path, raw = setup_config(tmp_path)
    model = _model(tmp_path / "model")
    _harness(tmp_path / "harness0")
    raw["self_iteration"] = {"subject": "harness", "initial": {"model": model, "harness": "harness0"},
                             "promotion": {"mode": "after_final", "reference": "generation", "metric": "accuracy"}}
    path.write_text(json.dumps(raw))
    frozen = RunConfig.load(path).self_iteration
    section, state = thaw_json(frozen["section"]), thaw_json(frozen["state"])
    host = _host(tmp_path / "runs/r0")
    assert self_iteration.begin(host, section, state)["generation"]["index"] == 0
    assert self_iteration.seed_harness(state, tmp_path / "mount", "dsh") == ["AGENTS.md", "skills/careful-answers.md"]
    record = self_iteration.promote(host, section, state, {"ok": False}, None)
    assert json.loads((host.run_dir / "control/self_iteration/promotion.json").read_text())["promoted"] is record["promoted"] is False


EXTERNAL = {"base_url": "http://gateway.test:3888/v1", "model": "external-model"}


def _external_section(tmp_path, promotion=None):
    if not (tmp_path / "harness0").exists():
        _harness(tmp_path / "harness0")
    raw = {"subject": "harness", "initial": {"driver": dict(EXTERNAL), "harness": "harness0"},
           "promotion": promotion or {"mode": "after_final", "reference": "generation", "metric": "accuracy"}}
    return self_iteration.parse_section(raw, tmp_path)


def test_external_driver_generation_drives_harness_iteration(tmp_path):
    section = _external_section(tmp_path)
    state = self_iteration.resolve_generation(section)
    assert state["generation"]["model"] is None and state["generation"]["driver"] == EXTERNAL
    assert self_iteration.placeholders(state) == {"{self_driver_base_url}": EXTERNAL["base_url"],
        "{self_driver_model}": EXTERNAL["model"], "{self_harness}": str(tmp_path / "harness0"),
        "{self_harness_scope}": "outer_rsi_agent", "{self_harness_runtime}": "dsh"}
    host = _host(tmp_path / "runs/r0")
    lineage = self_iteration.begin(host, section, state)
    assert lineage["generation"]["driver"] == EXTERNAL and host.generations.get("gen0").weight_dir is None
    agent = SimpleNamespace(base_url=EXTERNAL["base_url"] + "/", model=EXTERNAL["model"])
    self_iteration.check_driver(state, managed=False, driver=agent)
    with pytest.raises(ValueError, match="generation's external Driver"):
        self_iteration.check_driver(state, managed=False, driver=SimpleNamespace(base_url=EXTERNAL["base_url"], model="other"))
    with pytest.raises(ValueError, match="does not use a managed Driver"):
        self_iteration.check_driver(state, managed=True, driver=agent)
    self_iteration.attach_external_driver(host, state)
    assert host.generations.get("gen0").harness_attached
    assert host.journal.events[-1] == ("self_iteration_driver_attached",
        {"generation_id": "gen0", "kind": "external", "driver_model": "external-model"})
    candidate = _harness(tmp_path / "candidate", "Answer with FINAL: X.")
    record = self_iteration.promote(host, section, state, {"ok": True, "selected_attempt_id": "round-1",
        "metrics": {"selected": {"accuracy": 0.8}, "generation": {"accuracy": 0.7}}}, candidate)
    assert record["promoted"] is True
    child = self_iteration.resolve_generation({**section, "parent": str(host.run_dir)})
    assert child["generation"]["driver"] == EXTERNAL and child["generation"]["index"] == 1
    assert child["generation"]["harness"]["path"] == str(host.run_dir / "self_iteration/generation/harness")


def test_served_generation_model_requires_the_managed_service(tmp_path):
    state = self_iteration.resolve_generation(_section(tmp_path, subject="driver_weights"))
    self_iteration.check_driver(state, managed=True, driver=None)
    with pytest.raises(ValueError, match="served by the managed Driver service"):
        self_iteration.check_driver(state, managed=False, driver=None)


def test_always_promotion_promotes_a_finalized_candidate_and_records_metrics(tmp_path):
    section = _external_section(tmp_path, {"mode": "always", "reference": "generation", "metric": "accuracy"})
    state = self_iteration.resolve_generation(section)
    host = _host(tmp_path / "runs/r0")
    self_iteration.begin(host, section, state)
    candidate = _harness(tmp_path / "candidate", "Shorter.")
    record = self_iteration.promote(host, section, state, {"ok": True, "selected_attempt_id": "round-1",
        "metrics": {"selected": {"accuracy": 0.4}, "generation": {"accuracy": 0.5}}}, candidate)
    assert record["promoted"] is True and record["reason"] == "always promotion: selected candidate finalized"
    assert record["gain"] == pytest.approx(-0.1) and "min_delta" not in record
    assert self_iteration.promote(host, section, state, {"ok": False}, None)["promoted"] is False
    bare = _external_section(tmp_path, {"mode": "always"})
    other = _host(tmp_path / "runs/r1")
    self_iteration.begin(other, bare, state)
    record = self_iteration.promote(other, bare, state, {"ok": True, "selected_attempt_id": "x"}, candidate)
    assert record["promoted"] is True and "gain" not in record


def test_run_config_names_the_external_driver_once(tmp_path):
    path, raw = setup_config(tmp_path)
    _harness(tmp_path / "harness0")
    raw["self_iteration"] = {"subject": "harness", "initial": {"driver": dict(EXTERNAL), "harness": "harness0"}}
    raw["agent"]["driver"] = {**raw["agent"]["driver"], "kind": "openai_compatible",
                              "base_url": "{self_driver_base_url}", "model": "{self_driver_model}"}
    path.write_text(json.dumps(raw))
    config = RunConfig.load(path)
    assert config.agent["driver"]["base_url"] == EXTERNAL["base_url"]
    assert config.agent["driver"]["model"] == EXTERNAL["model"]


def _chain_config(tmp_path, generations, mode="always"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    path, raw = setup_config(tmp_path)
    _harness(tmp_path / "harness0")
    raw["self_iteration"] = {"subject": "harness", "initial": {"driver": dict(EXTERNAL), "harness": "harness0"},
                             "promotion": {"mode": mode, "reference": "generation", "metric": "accuracy"}
                             if mode == "after_final" else {"mode": mode}, "generations": generations}
    path.write_text(json.dumps(raw))
    return RunConfig.load(path)


def _fake_generation(tmp_path, promote_until):
    """A configured run of one generation: begin, edit the harness, promote."""
    from rsiplat.config_snapshot import thaw_json
    seen = []

    def run(config, *, adapter_registry=None, resume=None):
        assert resume is None and not config.run_dir.exists()
        section, state = thaw_json(config.self_iteration["section"]), thaw_json(config.self_iteration["state"])
        host = _host(config.run_dir)
        self_iteration.begin(host, section, state)
        index = state["generation"]["index"]
        seen.append((index, state["generation"]["harness"]["path"], section["parent"]))
        if isinstance(promote_until, Exception) and index == 1:
            raise promote_until
        candidate = _harness(tmp_path / f"candidate{index}", f"Generation {index + 1} instructions.")
        finalization = {"ok": isinstance(promote_until, Exception) or index < promote_until, "selected_attempt_id": "a"}
        record = self_iteration.promote(host, section, state, finalization, candidate)
        return {"ok": True, "self_iteration": {key: record.get(key) for key in ("generation_id", "promoted", "reason")}}
    return run, seen


def test_a_run_iterates_its_generations_without_another_launch(tmp_path, monkeypatch):
    from rsiplat import run_config
    config = _chain_config(tmp_path, 3)
    run, seen = _fake_generation(tmp_path, promote_until=99)
    monkeypatch.setattr(run_config, "_run_from_config", run)
    report = run_config.run_from_config(config)
    root = config.run_dir / "generations"
    assert [index for index, _, _ in seen] == [0, 1, 2]
    assert seen[0][1:] == (str(tmp_path / "harness0"), None)
    assert seen[1][1:] == (str(root / "gen0/self_iteration/generation/harness"), str(root / "gen0"))
    assert seen[2][1:] == (str(root / "gen1/self_iteration/generation/harness"), str(root / "gen1"))
    assert (root / "gen1/self_iteration/generation/harness/AGENTS.md").read_text() == "Generation 2 instructions."
    chain = json.loads((config.run_dir / "control/self_iteration/chain.json").read_text())
    assert chain["stop"] == report["stop"] == "max_generations" and report["ok"] is True
    assert [entry["generation_id"] for entry in chain["generations"]] == ["gen0", "gen1", "gen2"]
    assert all(entry["promoted"] for entry in chain["generations"])


def test_the_chain_stops_at_the_first_generation_without_promotion(tmp_path, monkeypatch):
    from rsiplat import run_config
    config = _chain_config(tmp_path, 5)
    run, seen = _fake_generation(tmp_path, promote_until=2)
    monkeypatch.setattr(run_config, "_run_from_config", run)
    report = run_config.run_from_config(config)
    assert [index for index, _, _ in seen] == [0, 1, 2]
    chain = report["self_iteration_chain"]
    assert chain["stop"] == "not_promoted" and chain["generations"][-1]["reason"] == "no finalized selected candidate"
    with pytest.raises(ValueError, match="not empty"):
        run_config.run_from_config(config)


def test_a_failed_generation_is_recorded_and_stops_the_chain(tmp_path, monkeypatch):
    from rsiplat import run_config
    config = _chain_config(tmp_path, 3)
    run, _ = _fake_generation(tmp_path, promote_until=RuntimeError("worker lost"))
    monkeypatch.setattr(run_config, "_run_from_config", run)
    with pytest.raises(RuntimeError, match="worker lost"):
        run_config.run_from_config(config)
    chain = json.loads((config.run_dir / "control/self_iteration/chain.json").read_text())
    assert chain["stop"] == "generation_failed"
    assert chain["generations"][-1] == {"generation_id": "gen1", "run_dir": str(config.run_dir / "generations/gen1"),
                                        "parent": str(config.run_dir / "generations/gen0"), "error_type": "RuntimeError"}


def test_a_chain_needs_promotion_and_is_not_resumed(tmp_path):
    from rsiplat import run_config
    with pytest.raises(ValueError, match="requires a promotion mode"):
        _chain_config(tmp_path / "a", 2, mode="never")
    for value in (0, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            _chain_config(tmp_path / f"b{value}", value)
    with pytest.raises(ValueError, match="not resumed"):
        run_config.run_from_config(_chain_config(tmp_path / "c", 2), resume=object())
