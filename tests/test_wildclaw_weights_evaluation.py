"""WildClawBench scoring of a weights candidate: what it declares and what it refuses.

The harness variant of this task scores a tree the Agent edited. This one
scores weights the Agent trained, which do not exist when the configuration is
written, so the evaluation serves them itself on a card of its own and the
OpenClaw target reaches that server through the Host's own metered proxy. The
task, the containers and the grader are the harness variant's, unchanged.

What these tests hold is everything about that which does not need a card: the
declarations a launch check reads before anything is leased (a weights
candidate, produced only by the run's training service, one deploy card plus
the task units), the two disjoint splits, the refusals that must happen *before*
a card is held rather than after a pass has been paid for, and the arithmetic
of the paired gain -- the candidate's pass against the base pass measured in
the same round, over the tasks both of them scored.
"""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _module():
    return importlib.import_module(
        "multivac_rsi_evals_wildclaw.weights_evaluation")


def _sibling():
    return importlib.import_module(
        "multivac_rsi_evals_wildclaw.evaluation")


def _runner():
    return importlib.import_module(
        "multivac_rsi_evals_wildclaw.runner")


PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/wildclawbench_openclaw"
GATE = "gate_n1_v1"
FINAL = "domains_n2_v1"


def _driver():
    """What a weights configuration names: a placeholder the round replaces.

    The served target does not exist when the configuration is written, so the
    base URL is unroutable on purpose and the model name is the name the server
    will be started under.
    """
    return {"kind": "openai_compatible", "base_url": "http://wildclaw-target.invalid/v1",
            "model": "wildclaw-target", "timeout_s": 60, "api_protocol": "chat_completions",
            "output_limit_parameter": "max_tokens"}


def _transport():
    return {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
            "options": {"max_output_tokens": 4096}, "listen_host": "0.0.0.0",
            "advertise_host": "host.docker.internal", "port": 0}


def _serve():
    return {"image": "vllm@sha256:" + "d" * 64, "context": 32768, "gpu": 1,
            "max_lora_rank": 8, "symmetric_lora": True}


class _ContainerDevice:
    def __init__(self, devices=frozenset({"container"})):
        self.devices = devices

    def capabilities(self):
        from multivac_rsi.compute.backend import Capabilities

        return Capabilities(name="containers-test", devices=self.devices)


def _resolver():
    return SimpleNamespace(create=lambda config: _ContainerDevice())


def _plugin(**overrides):
    module = _module()
    fields = {
        "source": "wildclawbench",
        "harness_source": "target_harness",
        "base_model": "/does/not/exist",
        "split": GATE,
        "task_profiles": (GATE, FINAL),
        "package_root": PACKAGE,
        "image": "wildclaw@sha256:" + "3" * 64,
        "proxy_advertise_host": "host.docker.internal",
        "serve": _serve(),
        "driver": _driver(),
        "driver_transport": _transport(),
        "container_compute": {"backend": "containers-test"},
        "container_unit": {"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16,
                           "wall_s": 28800},
    }
    return module.WildClawBenchWeightsEvaluation(**{**fields, **overrides})


# ------------------------------------------- what a launch check reads first
def test_the_candidate_is_weights_and_only_training_may_produce_them():
    module = _module()
    plugin = _plugin()
    assert module.evaluation_fields()["candidate_kind"] == "weights"
    assert plugin.evaluation_capabilities().candidate_kinds == frozenset({"weights"})
    # Declared, so a run configured without a training service is refused
    # before it is launched rather than at the first train.evaluate.
    assert plugin.required_candidate_producer() == "training_service"


def test_one_deploy_card_is_declared_beside_the_task_units():
    """The serving lease is held across both passes, so it overlaps the units."""
    plugin = _plugin(concurrency=2)
    leases = plugin.required_gpu_leases()
    assert [lease["role"] for lease in leases] == ["deploy", "heval", "heval"]
    assert leases[0]["gpu"] == 1 and all(lease["gpu"] == 0 for lease in leases[1:])


def test_the_gate_split_must_be_one_of_the_bound_profiles():
    with pytest.raises(ValueError, match="must be one of its profiles"):
        _plugin(split="all_tasks_v1", task_profiles=(GATE, FINAL))


def test_a_candidate_that_cannot_be_paired_is_refused_at_configuration_time():
    with pytest.raises(ValueError, match="pair_base must be a boolean"):
        _plugin(pair_base="yes")


# ------------------------------------------------------------ the two splits
def _profile(profile_id, task_paths):
    return {"id": profile_id, "task_paths": tuple(task_paths), "upstream_git_commit": "abc",
            "upstream_dataset_revision": "def", "selection_scope": "fixed",
            "coverage": {"task_count": len(task_paths), "domain_counts": {}},
            "sha256": "0" * 64}


def _source(tmp_path, task_paths):
    source = tmp_path / "wildclaw"
    for relative in task_paths:
        task_path = source / relative
        domain, task_id = Path(relative).parts[1], task_path.stem
        workspace = source / "workspace" / domain / task_id
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(
            "---\nid: %s\ntimeout_seconds: 60\n---\n"
            "## Prompt\n\nWrite the requested artifact.\n"
            "## Automated Checks\n\n```python\ndef grade(**kwargs):\n    return {'overall_score': 1.0}\n```\n"
            "## Workspace Path\n\n```\n%s\n```\n" % (task_id, workspace.relative_to(source)),
            encoding="utf-8")
        (workspace / "exec").mkdir(parents=True)
        (workspace / "exec/visible.txt").write_text("before\n", encoding="utf-8")
    (source / "src/utils").mkdir(parents=True)
    (source / "src/utils/transcript_loader.py").write_text("def load_transcript(_): return []\n",
                                                           encoding="utf-8")
    return source


GATE_PATHS = ("tasks/01_Productivity_Flow/gate_one.md", "tasks/02_Code_Intelligence/gate_two.md")
FINAL_PATHS = ("tasks/01_Productivity_Flow/final_one.md", "tasks/02_Code_Intelligence/final_two.md")


def test_two_splits_that_share_a_task_are_refused(tmp_path):
    """The attempt set and the set that decides the run may not overlap."""
    module = _module()
    source = _source(tmp_path, (*GATE_PATHS, *FINAL_PATHS))
    sets = module.TaskSets({"gate": _profile("gate", GATE_PATHS),
                            "final": _profile("final", (GATE_PATHS[0], *FINAL_PATHS))}, gate="gate")
    with pytest.raises(ValueError, match="share a task: an attempt split and a held-out split"):
        sets.parse(source)


def test_disjoint_splits_are_parsed_and_pinned_one_by_one(tmp_path):
    module = _module()
    source = _source(tmp_path, (*GATE_PATHS, *FINAL_PATHS))
    sets = module.TaskSets({"gate": _profile("gate", GATE_PATHS),
                            "final": _profile("final", FINAL_PATHS)}, gate="gate")
    sets.parse(source)
    assert len(sets.of("gate")) == 2 and len(sets.of("final")) == 2
    assert sets.manifest("gate") != sets.manifest("final")
    protocol = sets.protocol()
    assert protocol["gate"] == "gate"
    assert sorted(protocol["profiles"]) == ["final", "gate"]
    assert sorted(protocol["input_manifests"]) == ["final", "gate"]
    assert sets.freeze_record() == {"gate_split": "gate", "task_counts": {"final": 2, "gate": 2}}
    with pytest.raises(ValueError, match="binds no task set for split"):
        sets.of("nothing")


def test_the_two_profiles_this_package_ships_are_disjoint_and_bound_together():
    """The shipped pair, read through the package's own loader."""
    module = _module()
    sets = module.TaskSets.load((GATE, FINAL), gate=GATE, package_root=PACKAGE)
    assert sets.gate == GATE and sorted(sets.splits) == sorted((GATE, FINAL))
    assert sets.upstream_commit()
    gate = set(sets.profiles[GATE]["task_paths"])
    final = set(sets.profiles[FINAL]["task_paths"])
    assert gate and final and not gate & final


# ------------------------------- refusals that must come before a card is held
class _Host:
    """A Host that fails the test if the round reaches it."""

    def __init__(self):
        self.asked = []

    def host_compute(self):
        self.asked.append("host_compute")
        raise AssertionError("the round took a card before it had checked the candidate")

    def request_deploy(self, *args, **options):  # pragma: no cover - the test asserts it is not reached
        raise AssertionError("the round requested a deploy lease")


def _scorer(tmp_path, *, pair_base=True, host=None):
    module = _module()
    source = _source(tmp_path, (*GATE_PATHS, *FINAL_PATHS))
    sets = module.TaskSets({"gate": _profile("gate", GATE_PATHS),
                            "final": _profile("final", FINAL_PATHS)}, gate="gate")
    sets.parse(source)
    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "AGENTS.md").write_text("Be careful.\n", encoding="utf-8")
    base = _checkpoint(tmp_path / "base")
    settings = _runner().RunnerSettings(image="wildclaw@sha256:" + "3" * 64,
                                        proxy_advertise_host="host.docker.internal")
    return module.WildClawBenchWeightsScorer(
        host or _Host(), source_root=source, task_sets=sets, settings=settings,
        serve=module.ServeSettings(image="vllm@sha256:" + "d" * 64, context=32768,
                                   served_model="wildclaw-target"),
        driver=_driver(), driver_transport=_transport(), harness_path=harness, base_model=base,
        candidate_authorizer=lambda provenance, path: provenance, harness_sha256="a" * 64,
        container_unit={"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16, "wall_s": 28800},
        pair_base=pair_base)


def _checkpoint(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return path


def _adapter_dir(path: Path, rank: int = 8) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": rank, "lora_alpha": 16, "target_modules": ["q_proj"]}),
        encoding="utf-8")
    (path / "adapter_model.safetensors").write_bytes(b"adapter")
    return path


def test_a_full_checkpoint_candidate_is_refused_before_a_card_is_held(tmp_path):
    """A pass costs a card-hour; the reason it cannot be scored is known first."""
    scorer = _scorer(tmp_path)
    candidate = _checkpoint(tmp_path / "candidate")
    with pytest.raises(ValueError, match="needs a PEFT adapter candidate served over that base"):
        scorer(candidate, baseline=False, run_dir=tmp_path / "round", split="gate",
               provenance={"request_id": "round-1"})


def test_a_candidate_without_its_training_provenance_is_refused_before_a_card(tmp_path):
    scorer = _scorer(tmp_path)
    candidate = _adapter_dir(tmp_path / "candidate")
    with pytest.raises(ValueError, match="requires the run's training provenance"):
        scorer(candidate, baseline=False, run_dir=tmp_path / "round", split="gate", provenance=None)


def test_a_reference_round_must_be_the_host_bound_base_checkpoint(tmp_path):
    scorer = _scorer(tmp_path)
    other = _checkpoint(tmp_path / "other")
    with pytest.raises(ValueError, match="must be the Host-bound base checkpoint"):
        scorer(other, baseline=True, run_dir=tmp_path / "round", split="gate")


def test_the_live_agent_tree_is_never_the_thing_scored(tmp_path):
    scorer = _scorer(tmp_path)
    scorer.forbidden_agent_root = tmp_path / "workspace"
    candidate = _adapter_dir(tmp_path / "workspace" / "self" / "adapter")
    with pytest.raises(ValueError, match="never the live Agent tree"):
        scorer(candidate, baseline=False, run_dir=tmp_path / "round", split="gate",
               provenance={"request_id": "round-1"})


def test_a_split_this_evaluator_does_not_bind_is_refused(tmp_path):
    scorer = _scorer(tmp_path)
    candidate = _adapter_dir(tmp_path / "candidate")
    with pytest.raises(ValueError, match="binds no task set for split"):
        scorer(candidate, baseline=False, run_dir=tmp_path / "round", split="nothing",
               provenance={"request_id": "round-1"})


# --------------------------------------------------- the paired gain, on disk
def _result(task_id, score, *, scored=True):
    return _runner().TaskResult(task_id, score, scored, 0, False, None if scored else "failed", 1.0)


def _records(round_dir: Path, scores):
    """Per-task records where a pass leaves them, which is what the pairing reads."""
    for task_id, (score, scored) in scores.items():
        task = round_dir / ("task-" + task_id)
        task.mkdir(parents=True, exist_ok=True)
        (task / _sibling().TASK_RECORD_FILE).write_text(json.dumps(
            {"task_id": task_id, "overall_score": score, "scored": scored}), encoding="utf-8")
    return round_dir


class _FakeScorer:
    """Returns the two passes a round would have measured, and writes their records."""

    def __init__(self, *, candidate, base, facts=None):
        self.candidate, self.base = candidate, base
        self.facts = facts or {"form": "adapter_over_base", "adapter_rank": 8,
                               "served_model": "wildclaw-target", "gpu": 1,
                               "fixed_harness_sha256": "a" * 64}
        self.calls = []

    def candidate_digest(self, path):
        return "sha256:candidate"

    def __call__(self, candidate, *, baseline, run_dir, split, provenance=None):
        self.calls.append({"baseline": baseline, "split": split, "provenance": provenance})
        run_dir = Path(run_dir)
        _records(run_dir, {task: (score, True) for task, score in self.candidate.items()})
        if self.base is None:
            return [_result(task, score) for task, score in self.candidate.items()], None, self.facts
        _records(run_dir / _module().PAIRED_BASE_DIR,
                 {task: (score, True) for task, score in self.base.items()})
        return ([_result(task, score) for task, score in self.candidate.items()],
                [_result(task, score) for task, score in self.base.items()], self.facts)


def _adapter(tmp_path, scorer, **fields):
    module = _module()
    return module.WildClawBenchWeightsAdapter(
        scorer, fingerprint="wildclawbench-openclaw-weights@sha256:" + "f" * 64,
        splits=("gate", "final"), gate_split="gate",
        baseline_receipt_path=tmp_path / "heval" / "baseline_receipt.json", **fields)


def _target(split="gate", **context):
    return {"adapter": _module().ADAPTER, "candidate_kind": "weights", "split": split,
            "execution_context": context}


def test_a_reference_round_reports_no_gain_and_leaves_the_receipt_others_read(tmp_path):
    module = _module()
    scorer = _FakeScorer(candidate={"one": 0.5, "two": 0.25}, base=None)
    adapter = _adapter(tmp_path, scorer)
    receipt = adapter.score(_checkpoint(tmp_path / "base"), _target(purpose="reference"),
                            run_dir=tmp_path / "round-0")
    assert scorer.calls == [{"baseline": True, "split": "gate", "provenance": None}]
    assert receipt.metrics["overall_score"] == pytest.approx(0.375)
    # The arm everything else is measured against: its own gain is zero by
    # construction, not a measurement.
    assert receipt.metrics["overall_score_gain"] == 0.0
    assert receipt.metrics[module.PAIRED_GAIN] == 0.0
    assert receipt.metadata["purpose"] == "reference" and receipt.metadata["pairing"] == "reference"
    assert (tmp_path / "heval" / "baseline_receipt.json").is_file()
    assert (tmp_path / "round-0" / "receipt.json").is_file()


def test_a_candidate_round_pairs_against_the_base_it_measured_in_the_same_round(tmp_path):
    module = _module()
    reference = _FakeScorer(candidate={"one": 0.5, "two": 0.25}, base=None)
    _adapter(tmp_path, reference).score(_checkpoint(tmp_path / "base"),
                                        _target(purpose="reference"), run_dir=tmp_path / "round-0")
    # The candidate scores better than its own base by 0.2 on one task and
    # 0.1 on the other; the pre-Agent reference round is a different thing.
    scorer = _FakeScorer(candidate={"one": 0.9, "two": 0.6}, base={"one": 0.7, "two": 0.5})
    receipt = _adapter(tmp_path, scorer).score(
        _adapter_dir(tmp_path / "candidate"),
        _target(purpose="candidate", artifact_source={"request_id": "round-1"}),
        run_dir=tmp_path / "round-1")
    assert scorer.calls[0]["provenance"] == {"request_id": "round-1"}
    assert receipt.metrics[module.PAIRED_GAIN] == pytest.approx(0.15)
    # The headline gain is against the pre-Agent reference round: 0.75 - 0.375.
    assert receipt.metrics["overall_score_gain"] == pytest.approx(0.375)
    assert receipt.metadata["pairing"] == "same_round_base"
    assert receipt.metadata["paired_scored_tasks"] == 2
    assert receipt.metadata["paired_base"]["overall_score"] == pytest.approx(0.6)
    assert receipt.metadata["served"]["form"] == "adapter_over_base"
    assert receipt.metadata["fixed_harness_sha256"] == "a" * 64


def test_a_round_whose_two_passes_share_no_scored_task_is_refused_not_reported_as_zero(tmp_path):
    """A paired gain of 0.0 would read as "no change"; the comparison was not made."""
    _adapter(tmp_path, _FakeScorer(candidate={"one": 0.5}, base=None)).score(
        _checkpoint(tmp_path / "base"), _target(purpose="reference"), run_dir=tmp_path / "round-0")

    class _Disjoint(_FakeScorer):
        def __call__(self, candidate, *, baseline, run_dir, split, provenance=None):
            run_dir = Path(run_dir)
            _records(run_dir, {"one": (0.9, True)})
            _records(run_dir / _module().PAIRED_BASE_DIR, {"two": (0.5, True)})
            return ([_result("one", 0.9)], [_result("two", 0.5)], self.facts)

    with pytest.raises(ValueError, match="nothing to compare"):
        _adapter(tmp_path, _Disjoint(candidate={}, base={})).score(
            _adapter_dir(tmp_path / "candidate"),
            _target(purpose="candidate", artifact_source={"request_id": "round-1"}),
            run_dir=tmp_path / "round-1")


def test_pairing_turned_off_refuses_rather_than_comparing_across_rounds(tmp_path):
    _adapter(tmp_path, _FakeScorer(candidate={"one": 0.5}, base=None)).score(
        _checkpoint(tmp_path / "base"), _target(purpose="reference"), run_dir=tmp_path / "round-0")
    scorer = _FakeScorer(candidate={"one": 0.9}, base=None)
    with pytest.raises(ValueError, match="pair_base is off"):
        _adapter(tmp_path, scorer).score(
            _adapter_dir(tmp_path / "candidate"),
            _target(purpose="candidate", artifact_source={"request_id": "round-1"}),
            run_dir=tmp_path / "round-1")


def test_a_candidate_round_without_a_reference_receipt_is_refused(tmp_path):
    scorer = _FakeScorer(candidate={"one": 0.9}, base={"one": 0.7})
    with pytest.raises(ValueError, match="requires a completed reference receipt"):
        _adapter(tmp_path, scorer).score(
            _adapter_dir(tmp_path / "candidate"),
            _target(purpose="candidate", artifact_source={"request_id": "round-1"}),
            run_dir=tmp_path / "round-1")


def test_a_reference_receipt_from_another_protocol_is_refused(tmp_path):
    path = tmp_path / "heval" / "baseline_receipt.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"evaluator_fingerprint": "something-else",
                                "metrics": {"overall_score": 0.1}}), encoding="utf-8")
    scorer = _FakeScorer(candidate={"one": 0.9}, base={"one": 0.7})
    with pytest.raises(ValueError, match="measured under a different protocol"):
        _adapter(tmp_path, scorer).score(
            _adapter_dir(tmp_path / "candidate"),
            _target(purpose="candidate", artifact_source={"request_id": "round-1"}),
            run_dir=tmp_path / "round-1")


# ------------------------------------------------------------- registration
class _Registry:
    def __init__(self):
        self.registered = {}

    def register(self, group, name, factory):
        self.registered[(group, name)] = factory


def _register(tmp_path):
    module = _module()
    registry = _Registry()
    scorer = _FakeScorer(candidate={"one": 0.5}, base={"one": 0.4})
    fingerprint = module.register_wildclawbench_weights_evaluation(
        registry, scorer=scorer, fingerprint="wildclaw@sha256:" + "e" * 64,
        splits=("gate", "final"), gate_split="gate",
        baseline_receipt_path=tmp_path / "heval" / "baseline_receipt.json")
    return registry, fingerprint


def _bound_target(fingerprint, **changes):
    target = {"adapter": _module().ADAPTER, "candidate_kind": "weights", "split": "gate",
              "evaluator_runtime": {"fingerprint": fingerprint},
              "metrics": [{"id": "overall_score"}, {"id": "paired_scored_gain"}]}
    return {**target, **changes}


def test_the_bound_evaluator_accepts_only_its_own_protocol(tmp_path):
    module = _module()
    registry, fingerprint = _register(tmp_path)
    factory = registry.registered[("evaluation", module.ADAPTER)]
    assert isinstance(factory(_bound_target(fingerprint)), module.WildClawBenchWeightsAdapter)
    for changes, message in (
            ({"adapter": "something_else"}, "adapter differs"),
            ({"candidate_kind": "agent_harness"}, "candidate kind differs"),
            ({"split": "all_tasks_v1"}, "split differs"),
            ({"evaluator_runtime": {"fingerprint": "other"}}, "fingerprint differs"),
            ({"metrics": [{"id": "something_else"}]}, "unsupported WildClaw metric"),
    ):
        with pytest.raises(ValueError, match=message):
            factory(_bound_target(fingerprint, **changes))


def test_the_asynchronous_backend_declares_the_weights_candidate_kind(tmp_path):
    module = _module()
    registry, fingerprint = _register(tmp_path)
    backend = registry.registered[("evaluation_backend", module.ADAPTER)](_bound_target(fingerprint))
    assert backend.capabilities().candidate_kinds == frozenset({"weights"})
    assert backend.capabilities().modalities == frozenset({"agent"})


# ------------------------------------------------- prepare, freeze and the guard
def _prepared(tmp_path):
    """A plugin that has prepared over both shipped splits, with its context."""
    module = _module()
    gate = module._load_task_profile(GATE, package_root=PACKAGE)
    final = module._load_task_profile(FINAL, package_root=PACKAGE)
    source = _source(tmp_path, (*gate["task_paths"], *final["task_paths"]))
    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "AGENTS.md").write_text("Be careful.\n", encoding="utf-8")
    base = _checkpoint(tmp_path / "base")
    plugin = _plugin(base_model=str(base), concurrency=2,
                     container_unit={"image": "unit@sha256:" + "c" * 64, "cpu": 8, "mem_gb": 16,
                                     "wall_s": 28800})
    evaluation = {"split": GATE, "metrics": [{"id": "overall_score", "direction": "maximize"}]}
    context = SimpleNamespace(
        sources={"wildclawbench": source, "target_harness": harness},
        source_pins={"wildclawbench": {"git_commit": gate["upstream_git_commit"]}},
        package=SimpleNamespace(host=SimpleNamespace(run_intent=SimpleNamespace(evaluation=evaluation))))
    plugin.configure_compute(_resolver())
    return plugin, plugin.prepare(context), context


def test_prepare_pins_the_splits_the_harness_and_the_serving_and_declares_the_reference(tmp_path):
    module = _module()
    plugin, fields, _context = _prepared(tmp_path)
    assert fields["candidate_kind"] == "weights"
    assert fields["split"] == GATE
    assert fields["evaluator_runtime"]["gate_split"] == GATE
    assert sorted(fields["evaluator_runtime"]["task_profiles"]) == sorted((GATE, FINAL))
    assert fields["evaluator_runtime"]["serve_image"] == "vllm@sha256:" + "d" * 64
    # The reference is the base model, not a harness generation.
    assert fields["baseline"] == {"required": True, "reference_id": "pristine_model",
                                  "comparison": "matched_base_model", "metric": "overall_score"}
    assert plugin.fingerprint.startswith("wildclawbench-openclaw-weights@sha256:")
    # How the gain is measured is part of the protocol.
    assert (module.evaluator_fingerprint({"pair_base": True})
            != module.evaluator_fingerprint({"pair_base": False}))


def test_freeze_registers_the_final_split_with_the_training_guard_and_not_the_gate(tmp_path, monkeypatch):
    """The gate is a steering signal the Agent is scored on; the final split is the verdict."""
    module = _module()
    plugin, _fields, context = _prepared(tmp_path)
    recorded = {}

    def record_fingerprints(run_dir, fingerprints, *, source):
        recorded["splits"] = sorted({entry["split"] for entry in fingerprints})
        recorded["count"] = len(fingerprints)
        recorded["source"] = source

    import multivac_rsi.heldout_guard as guard

    monkeypatch.setattr(guard, "record_fingerprints", record_fingerprints)
    private = tmp_path / "private"
    private.mkdir()
    frozen = plugin.freeze(SimpleNamespace(private_dir=private, host=SimpleNamespace(run_dir=tmp_path),
                                           package=context.package))
    assert frozen["candidate_kind"] == "weights"
    assert frozen["generation_reference"] == "pristine_model"
    assert frozen["fixed_harness"] is True
    assert frozen["gate_split"] == GATE
    assert recorded["splits"] == [FINAL], recorded
    assert recorded["count"] == len(module._load_task_profile(FINAL, package_root=PACKAGE)["task_paths"])
    protocol = json.loads((private / "wildclawbench_weights_protocol.json").read_text(encoding="utf-8"))
    assert protocol["fingerprint"] == plugin.fingerprint
    assert sorted(protocol["splits"]["profiles"]) == sorted((GATE, FINAL))
    assert protocol["serve"]["served_model"] == "wildclaw-target"


# -------------------------------- configurations that cannot produce a round
def test_pairing_turned_off_is_refused_where_the_configuration_is_read(tmp_path):
    """A legal-looking option that costs a card and a whole split before it fails.

    ``score()`` refuses a round with no base pass, which is right -- but it
    refuses after the split has run with the serving lease held throughout.
    Nothing about that outcome depends on the run: this evaluation reports the
    difference against the base measured inside the same round, and with
    pairing off there is no such base. So it is a configuration error, and it
    belongs where the configuration is read.
    """
    with pytest.raises(ValueError, match="pair_base"):
        _plugin(pair_base=False)


def test_the_full_checkpoint_refusal_does_not_recommend_a_configuration_that_cannot_run(tmp_path):
    """It used to recommend ``pair_base false``, which the line above refuses.

    Two messages in one file disagreeing is worse than either alone: an
    operator who follows this one gets the other, one card and one split
    later. The advice has to be the thing that works -- train an adapter.
    """
    module = _module()
    scorer = _scorer(tmp_path)
    full = _checkpoint(tmp_path / "merged")
    with pytest.raises(ValueError) as refusal:
        scorer(full, baseline=False, run_dir=tmp_path / "round", split="gate",
               provenance={"request_id": "round-1"})
    message = str(refusal.value)
    assert "full checkpoint" in message
    assert "pair_base false" not in message and "configure pair_base" not in message
    # What to do instead, in the message itself.
    assert "adapter" in message
    assert module.PAIRED_GAIN == "paired_scored_gain"


def test_the_two_splits_are_named_by_the_configuration_and_not_defaulted():
    """A single profile silently leaves the held-out registration empty.

    ``task_profiles`` defaulted to the gate split alone. ``freeze`` registers
    every split that is not the gate, so with one profile it registers
    nothing -- and the platform does not refuse a weights run with no
    held-out record, it records that no check was performed
    (``performed=False, reason=NO_RECORD``) and lets the training proceed. A
    run configured by omission would then train against its own measurement
    with nothing watching.
    """
    with pytest.raises(ValueError, match="task_profiles"):
        _plugin(task_profiles=None)
    with pytest.raises(ValueError, match="held-out"):
        _plugin(task_profiles=(GATE,))


def test_a_freeze_that_would_register_nothing_refuses_rather_than_trains_unwatched(tmp_path, monkeypatch):
    """The last line of that defence, where the consequence actually lands.

    The configuration is refused above, so this is reachable only if the
    fingerprints of a non-gate split come back empty. The platform's answer to
    no record is to note it and continue, so the refusal has to be here.
    """
    module = _module()
    plugin, _fields, context = _prepared(tmp_path)
    monkeypatch.setattr(module, "held_out_fingerprints", lambda tasks, *, split: [])
    private = tmp_path / "private"
    private.mkdir()
    with pytest.raises(RuntimeError, match="held-out"):
        plugin.freeze(SimpleNamespace(private_dir=private, host=SimpleNamespace(run_dir=tmp_path),
                                      package=context.package))
