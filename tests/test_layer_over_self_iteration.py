"""A layer above a run that iterates on itself: two rules that left no spelling.

The acceptance matrix is the first thing to put a layer over a self-iteration
run: every one of the 27 layered configurations in this repository has a plain
configured run below it. The two runs the pKa lane wrote (#7 and #8) could not
be written at all, because the layer demanded ``agent.harness_profile`` from its
lower run and ``RunConfig.check`` refuses that field on a run whose
self-iteration harness already selects the Agent harness. Both fields name the
same directory, and both are installed into the same place.

Worse than either refusal: the two rules disagreed about which spelling was
wrong. Leaving the field out passed ``--check-only`` and was refused when the
layer bound its lower run, ten minutes into a launch.
"""
import json
from pathlib import Path

import pytest

from test_run_config import setup_config, worker_settings

SKILL = "---\nname: careful-answers\ndescription: Answer multiple-choice questions.\n---\nCheck each option.\n"
#: A promotion a chain of more than one generation is allowed to have.
PROMOTES = {"mode": "after_final", "reference": "generation_harness", "metric": "score",
            "direction": "maximize", "min_delta": 0.0}


def _seed(root: Path) -> Path:
    """A harness directory the platform accepts as an Agent profile."""
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text("Reason step by step.\n", encoding="utf-8")
    (root / "skills/careful-answers.md").write_text(SKILL, encoding="utf-8")
    return root


def _self_iterating(tmp_path, seed: Path, *, name, subject="harness", generations=1,
                    profile=False, promotion=None) -> Path:
    """A lower run that iterates on itself, as #7 and #8 write one.

    ``initial.harness`` in the string shorthand, which is what those two use
    and what ``_parse_harness`` reads as ``scope: outer_rsi_agent`` -- the
    ownership that makes it this run's own Agent harness.
    """
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings()}
    if profile:
        raw["agent"]["harness_profile"] = str(seed)
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    section = {"subject": subject, "generations": generations,
               "promotion": promotion or ({"mode": "never"} if generations == 1 else PROMOTES)}
    if subject == "driver_weights":
        # The adapter form: a fixed base plus an adapter, and so no generation
        # model and no managed Driver service -- the lightest real weights chain.
        base = room / "base"
        base.mkdir()
        (base / "config.json").write_text("{}", encoding="utf-8")
        section["weights"] = {"form": "adapter"}
        section["initial"] = {"harness": str(seed),
                              "base": {"path": str(base), "revision": "r1"}}
        section["promotion"] = promotion or ({"mode": "never"} if generations == 1
                                             else {**PROMOTES, "reference": "generation_weights"})
    else:
        section["initial"] = {"harness": str(seed),
                              "driver": {"base_url": "http://localhost:8000/v1", "model": "controller"}}
    raw["self_iteration"] = section
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _plain(tmp_path, *, name="plain-lower", profile=None) -> Path:
    """A lower run that does not iterate on itself: the shape of all 27 shipped ones."""
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings()}
    if profile is not None:
        raw["agent"]["harness_profile"] = str(profile)
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _upper(tmp_path, base: Path, *, name="upper", layers=1):
    """A loadable configuration whose evaluation is a layer over ``base``."""
    from multivac_rsi.run_config import RunConfig

    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["task_setup"] = {"plugin": "configured", "options": {
        "evaluation": {"plugin": "layer", "options": {
            "base_config": str(base), "layers": [{}] * layers}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return RunConfig.load(path)


def _layer(base: Path, layers=1):
    """The evaluation plugin itself, which is what reads the lower harness at bind."""
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    return LayerEvaluation(base_config=str(base), layers=[{}] * layers)


def test_a_layer_over_a_self_iteration_run_can_be_written_at_all(tmp_path):
    """Both spellings were refused, so there was no configuration to write.

    The field the layer demanded is the field the run is not allowed to carry.
    What the layer wants is the directory the lower Agent reads its harness
    from, and a self-iteration run names that directory too -- in
    ``self_iteration.initial.harness``, resolved into its generation.
    """
    seed = _seed(tmp_path / "seed")

    # Writing agent.harness_profile: refused, and this must stay refused --
    # two fields selecting the Agent harness is the pair the rule is for.
    written = _self_iterating(tmp_path, seed, name="with-field", profile=True)
    with pytest.raises(ValueError, match="both select the Agent harness"):
        _upper(tmp_path, written, name="upper-with")._check_lower_run({})

    # Leaving it out: the layer finds the harness the run seeds its Agent with.
    left_out = _self_iterating(tmp_path, seed, name="without-field")
    assert _layer(left_out)._lower(None)[2] == seed


def test_the_check_and_the_layer_read_the_lower_harness_the_same_way(tmp_path):
    """The spelling that passed the check was the one the bind refused.

    Which is the shape of every expensive failure in this repository: a launch
    that is accepted and then dies where the acceptance did not look. The
    judgement is one function now, so the check cannot pass what bind refuses.
    """
    seed = _seed(tmp_path / "seed")
    lower = _self_iterating(tmp_path, seed, name="lower")
    upper = _upper(tmp_path, lower)

    upper._check_lower_run({})                      # the check
    assert _layer(lower)._lower(None)[2] == seed    # and the bind, on the same file

    # And the asymmetry that survives this fix, pinned so it is a decision and
    # not a surprise: a *plain* lower run naming no harness at all is still
    # refused at bind and not by the check. Asking it of plain lower runs turns
    # six existing tests and the fixtures of 27 shipped layered configurations
    # red -- a change worth making on its own, not inside this one.
    bare = _plain(tmp_path, name="bare")
    with pytest.raises(ValueError, match="must name agent.harness_profile"):
        _layer(bare)._lower(None)
    _upper(tmp_path, bare, name="upper-bare")._check_lower_run({})


@pytest.mark.parametrize("subject", ["harness", "driver_weights"])
def test_a_layer_refuses_a_self_iteration_chain_of_more_than_one_generation(tmp_path, subject):
    """A generation boundary drops the harness the layer installed, silently.

    Each generation is a complete run with its own worker and its own seeded
    Agent, so what the layer installed during generation k is not what
    generation k+1 reads: with ``subject: harness`` the next generation is
    seeded with what the chain promoted, and with ``driver_weights`` it is
    seeded again with the initial harness. Refused rather than run, because a
    layer whose edits disappear reports a result it did not produce.

    Both subjects, because the mechanism is the per-generation seeding and not
    the promotion: the weights chain never promotes a harness and loses the
    layer's harness just the same.
    """
    seed = _seed(tmp_path / "seed")
    lower = _self_iterating(tmp_path, seed, name="chain", subject=subject, generations=3)
    with pytest.raises(ValueError, match="generations to 1"):
        _layer(lower)._lower(None)
    with pytest.raises(ValueError, match="generations to 1"):
        _upper(tmp_path, lower, name="upper-chain")._check_lower_run({})


def test_a_plain_configured_lower_run_is_read_exactly_as_before(tmp_path):
    """The 27 shipped layered configurations, and the four TASR26 acceptance runs.

    None of them iterates on itself, so none of them reaches the new reading;
    what they must keep is the old one, including the refusal when the field is
    absent (pinned in the test above).
    """
    seed = _seed(tmp_path / "seed")
    lower = _plain(tmp_path, profile=seed)
    assert _layer(lower)._lower(None)[2] == seed
    findings: dict = {}
    _upper(tmp_path, lower)._check_lower_run(findings)
    assert findings["layers"]["lower"]["checked"] == "check_plugins"


def test_the_profile_a_self_iteration_run_installs_into_knows_its_seeded_files(tmp_path):
    """Read and write have to be one place, or the layer's harness half-lands.

    ``AgentProfile`` replaces the files it was seeded with and leaves the rest
    alone. Seeded from ``agent.harness_profile`` only, a self-iteration run's
    profile starts empty, and the first harness the layer installs cannot
    remove a file the seed harness left behind -- the Agent then reads a
    harness that is neither.
    """
    from multivac_rsi.run_config import RunConfig

    seed = _seed(tmp_path / "seed")
    lower = RunConfig.load(_self_iterating(tmp_path, seed, name="lower"))
    assert lower.harness_profile is None, "the field it is not allowed to carry"
    assert lower.seeded_harness_profile == seed

    from multivac_rsi.layer_link import AgentProfile
    profile = AgentProfile(object(), "dsh", lower.seeded_harness_profile)
    assert "AGENTS.md" in profile.files and "skills/careful-answers.md" in profile.files


def _skill(name: str) -> str:
    return "---\nname: %s\ndescription: Answer multiple-choice questions.\n---\nCheck each option.\n" % name


def _profile(root: Path, *skills: str, text="Reason step by step.\n") -> Path:
    """A harness directory holding exactly ``skills``."""
    (root / "skills").mkdir(parents=True)
    (root / "AGENTS.md").write_text(text, encoding="utf-8")
    for name in skills:
        (root / "skills" / (name + ".md")).write_text(_skill(name), encoding="utf-8")
    return root


def test_the_cold_start_binds_the_frozen_harness_where_the_lower_run_reads_it(tmp_path):
    """The platform's own child binding was what ``run_config.py`` refused.

    ``ChildRunService.start`` freezes a copy of the harness the layer hands down
    and overlays ``agent.harness_profile`` onto the child's configuration, then
    checks that configuration -- so for a lower run that iterates on itself the
    platform assembled the one pair its own check forbids, and the child was
    rejected before it started (``child configuration rejected``). Reading the
    harness from the right field is not enough on its own: the write has to go
    to the same field, or every cold start is refused.
    """
    from multivac_rsi.run_config import RunConfig

    seed = _seed(tmp_path / "seed")
    source = _self_iterating(tmp_path, seed, name="lower")
    frozen = _seed(tmp_path / "frozen")  # what the copytree in start() leaves

    binding = RunConfig.load(source).harness_overlay(frozen)
    assert "harness_profile" not in json.dumps(binding), binding

    bound = RunConfig.load(source, overlay=[binding])
    bound.check()
    assert bound.seeded_harness_profile == frozen
    # And the lineage says which harness this generation ran under: the one the
    # layer gave it, re-hashed, not the one the configuration was written with.
    recorded = bound.self_iteration["state"]["generation"]["harness"]
    assert recorded["path"] == str(frozen) and recorded["scope"] == "outer_rsi_agent"

    # The binding this replaces, on the same configuration.
    with pytest.raises(ValueError, match="both select the Agent harness"):
        RunConfig.load(source, overlay=[{"agent": {"harness_profile": str(frozen)}}]).check()

    # A plain lower run keeps the binding it had.
    plain = RunConfig.load(_plain(tmp_path, profile=seed))
    assert plain.harness_overlay(frozen) == {"agent": {"harness_profile": str(frozen)}}


def test_the_frozen_harness_is_what_the_worker_is_actually_seeded_with(tmp_path):
    """Binding a field is a claim; what the Agent reads is the measurement.

    ``seed_harness`` installs the resolved generation harness into the worker's
    mount before the Agent's first turn, so this follows the binding through to
    the files on disk -- the layer's copy, not the directory the configuration
    was written with.
    """
    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.self_iteration import seed_harness

    seed = _seed(tmp_path / "seed")
    source = _self_iterating(tmp_path, seed, name="lower")
    frozen = _profile(tmp_path / "frozen", "careful-answers", text="The layer's own revision.\n")

    bound = RunConfig.load(source, overlay=[RunConfig.load(source).harness_overlay(frozen)])
    mount = tmp_path / "mount"
    mount.mkdir()
    files = seed_harness(thaw_json(bound.self_iteration["state"]), mount, "dsh")

    installed = mount / "harness/dsh/profile"
    assert sorted(files) == ["AGENTS.md", "skills/careful-answers.md"]
    assert (installed / "AGENTS.md").read_text(encoding="utf-8") == "The layer's own revision.\n"
    assert (installed / "AGENTS.md").read_text(encoding="utf-8") != (seed / "AGENTS.md").read_text(encoding="utf-8")


def test_a_file_only_the_seed_harness_had_is_removed_when_the_layer_sends_its_own(tmp_path):
    """``AgentProfile`` removes the files it was seeded with, so it has to know them.

    Seeded from ``agent.harness_profile`` alone, a self-iteration run's profile
    starts with an empty list, and ``install`` removes stale files by
    ``set(self.files) - set(files)``. So the first harness the layer sent left
    every file the seed had and the new version lacked sitting in the profile,
    and the Agent read a harness that was neither of them.
    """
    from multivac_rsi.layer_link import AgentProfile
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.self_iteration import install_harness

    seed = _profile(tmp_path / "seed", "careful-answers", "second-opinion")
    source = _self_iterating(tmp_path, seed, name="lower")
    sent = _profile(tmp_path / "sent", "careful-answers", text="The layer's own revision.\n")

    agent_root = tmp_path / "agent"
    agent_root.mkdir()
    run_dir = tmp_path / "host-run"
    run_dir.mkdir()
    (run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(agent_root)}), encoding="utf-8")
    host = type("_Host", (), {"run_dir": run_dir})()
    profile_dir = agent_root / "harness/dsh/profile"

    # The worker is seeded first, as _on_ready does it.
    install_harness(seed, agent_root, "dsh")
    assert (profile_dir / "skills/second-opinion.md").is_file()

    lower = RunConfig.load(source)
    assert lower.harness_profile is None, "the field it is not allowed to carry"
    AgentProfile(host, "dsh", lower.seeded_harness_profile).install(sent, "v1")
    assert (profile_dir / "AGENTS.md").read_text(encoding="utf-8") == "The layer's own revision.\n"
    assert not (profile_dir / "skills/second-opinion.md").exists(), "the seed's file outlived the seed"

    # What a profile that does not know its seeded files leaves behind.
    install_harness(seed, agent_root, "dsh")
    AgentProfile(host, "dsh", None).install(sent, "v2")
    assert (profile_dir / "skills/second-opinion.md").is_file(), "the counterfactual this guards"


def _weights_only(tmp_path, *, name, profile: Path, generations=1) -> Path:
    """Run #5's shape: iterates on weights and names no generation harness at all.

    ``self_iteration.initial`` has no ``harness`` key, so there is no generation
    harness and ``seed_harness`` installs nothing. The outer Agent's profile is
    a separate object, named by ``agent.harness_profile`` -- which is what the
    layer edits.
    """
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings(),
                    "harness_profile": str(profile)}
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    base = room / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    raw["self_iteration"] = {
        "subject": "driver_weights", "generations": generations,
        "weights": {"form": "adapter"},
        "promotion": ({"mode": "never"} if generations == 1
                      else {**PROMOTES, "reference": "generation_weights"}),
        "initial": {"base": {"path": str(base), "revision": "r1"}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _target_agent_harness(tmp_path, *, name, profile: Path, generations=1) -> Path:
    """Run #6's shape: the generation harness belongs to the benchmark's target Agent.

    ``scope: target_agent`` with a runtime the evaluator owns. The platform
    records its identity and installs no profile from it
    (``validate_harness`` returns no files, ``seed_harness`` returns early), so
    again it is not the object a layer above edits.
    """
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], "transport": "compute_worker", "worker": worker_settings(),
                    "harness_profile": str(profile)}
    raw["compute"] = {"backend": "rjob", "options": {"job_prefix": "x"}}
    target = room / "target-harness"
    target.mkdir()
    (target / "runner.py").write_text("# owned by the evaluator\n", encoding="utf-8")
    raw["self_iteration"] = {
        "subject": "harness", "generations": generations,
        "promotion": {"mode": "never"} if generations == 1 else PROMOTES,
        "initial": {"harness": {"path": str(target), "scope": "target_agent", "runtime": "osworld"},
                    "driver": {"base_url": "http://localhost:8000/v1", "model": "controller"}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("shape", ["weights with no generation harness", "a target_agent harness"])
def test_a_self_iteration_lower_whose_harness_is_not_the_layers_object(tmp_path, shape):
    """Not every self-iteration run iterates on the harness the layer edits.

    Run #5 names no generation harness (it iterates on weights), and run #6's
    generation harness has ``scope: target_agent`` -- the benchmark's own Agent,
    whose layout and installation belong to its evaluator. In both the outer
    Agent's profile is a second object, named by ``agent.harness_profile``, and
    ``seed_harness`` installs nothing: it returns early unless the generation
    harness is the outer Agent's.

    So the question a layer asks is about ownership, not about whether the run
    below iterates on itself: the field to read, and the field to write, is the
    one that holds the harness *this run's Agent* reads.
    """
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.self_iteration import seed_harness
    from multivac_rsi.config_snapshot import thaw_json

    seed = _seed(tmp_path / "seed")
    make = _weights_only if shape.startswith("weights") else _target_agent_harness
    lower = RunConfig.load(make(tmp_path, name="lower", profile=seed))

    # Read: the outer Agent's profile, not the generation's business.
    assert lower.seeded_harness_profile == seed
    assert _layer(make(tmp_path, name="for-bind", profile=seed))._lower(None)[2] == seed

    # Write: the same field it was read from, so a cold start binds as before.
    frozen = _seed(tmp_path / "frozen")
    assert lower.harness_overlay(frozen) == {"agent": {"harness_profile": str(frozen)}}

    # And nothing is seeded from the generation, which is the reason for both.
    mount = tmp_path / "mount"
    mount.mkdir()
    assert seed_harness(thaw_json(lower.self_iteration["state"]), mount, "dsh") == []

    # End to end through the check, for the shape a unit fixture can stand up.
    # The weights-adapter shape needs the managed Driver service its generation
    # model is served by, which run #5 has and a fixture here does not; the
    # three readings above are what this shape is being asked about, and they
    # do not go through it.
    if not shape.startswith("weights"):
        _upper(tmp_path, make(tmp_path, name="for-check", profile=seed), name="upper")._check_lower_run({})


@pytest.mark.parametrize("shape", ["weights with no generation harness", "a target_agent harness"])
def test_more_than_one_generation_is_refused_only_where_the_layer_is_a_second_writer(tmp_path, shape):
    """The refusal names a mechanism, so it has to be the mechanism that applies.

    A chain that promotes the outer Agent's own harness re-seeds that harness
    between generations, which makes the layer the second writer of one object.
    Neither of these shapes does that: #5 promotes weights and seeds no harness,
    #6's generation harness is the target Agent's. Refusing them would be a
    refusal for a reason that is not there.

    What does remain for every shape is that each generation leases a fresh
    worker and installs ``agent.harness_profile`` into it (``_on_ready``), so a
    chain of more than one generation starts each one from the copy the layer
    froze at cold start rather than from its latest version. That is a hazard
    of a layer above any chain and it is not this refusal's subject -- it is
    reported as a separate finding, not treated as if the mechanism named here
    applied.
    """
    seed = _seed(tmp_path / "seed")
    make = _weights_only if shape.startswith("weights") else _target_agent_harness
    plugin = _layer(make(tmp_path, name="chain", profile=seed, generations=3))
    assert plugin._lower(None)[2] == seed
