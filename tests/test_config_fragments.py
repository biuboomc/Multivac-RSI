"""Configuration fragments: one dimension each, composed on the command line.

Twelve of the twenty-eight fragments changed two or more unrelated things at
once -- an Agent's model bundled with a task's stop policy, a sixty-line vLLM
image and inference block carried twice because two task setups needed it --
and they had to, because ``--overlay`` took one file. So "opus5 with a score
stop" was a file, and so was every other pair anyone wanted; two pairs were
byte-identical under four names.

``--overlay`` repeats now, and examples/config_fragments/replacements.json says
what to pass instead of each fragment that was split.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.child_runs import merge_overlay
from multivac_rsi.run_config import RunConfig, main
from test_portable_agent_runner_image import can_run, engine_binaries
from test_run_config import setup_config

FRAGMENTS = Path(__file__).parents[1] / "examples/config_fragments"
REPLACEMENTS = FRAGMENTS / "replacements.json"

#: The run-config sections a fragment may patch. One per fragment.
DIMENSIONS = ("agent", "task_setup", "inference", "training", "framework_images", "nodes",
              "fork", "storage", "plugins", "compute", "driver_service", "self_iteration",
              "service_scopes", "service_only_roles", "placement")

#: The fragments that touch two sections, with the reason. Everything else is one
#: section. They are coupled because neither half does anything alone. The six
#: rjob_* fragments that used to be here repeated one placement in every compute
#: section (run, evaluator, OSWorld container, a layer stack's base run) because
#: none inherited the run's; the run-level ``placement`` section reaches all of
#: them now (multivac_rsi.placement), so each is one section.
COUPLED = {
    "research_service_routes": "a service scope is what makes a role service-only",
    "startup_node": "a startup node is recorded from the baseline that runs before the Agent",
}


def fragments() -> list[Path]:
    return sorted(p for p in FRAGMENTS.glob("*.json") if p.name != REPLACEMENTS.name)


@pytest.mark.parametrize("fragment", fragments(), ids=lambda p: p.stem)
def test_a_fragment_changes_one_dimension(fragment: Path):
    """A fragment naming two dimensions cannot be reused for either one alone."""
    patches = json.loads(fragment.read_text(encoding="utf-8"))
    patches = [patches] if isinstance(patches, dict) else patches
    allowed = 2 if fragment.stem in COUPLED else 1
    for patch in patches:
        unknown = set(patch) - set(DIMENSIONS)
        assert not unknown, f"{fragment.name} patches {sorted(unknown)}"
        assert len(patch) <= allowed, f"{fragment.name} bundles {sorted(patch)}"
    if fragment.stem in COUPLED:
        assert COUPLED[fragment.stem], fragment.name


def test_no_two_fragments_are_the_same_file_under_two_names():
    """Four fragments were two: a name per task, with identical contents."""
    seen: dict[str, str] = {}
    for fragment in fragments():
        body = json.dumps(json.loads(fragment.read_text(encoding="utf-8")), sort_keys=True)
        assert body not in seen, f"{fragment.name} repeats {seen[body]}"
        seen[body] = fragment.name


def test_every_replacement_names_fragments_that_are_there():
    raw = json.loads(REPLACEMENTS.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "multivac_rsi.config_fragment_replacements.v1"
    names = {p.name for p in fragments()}
    for old, new in raw["replacements"].items():
        assert old + ".json" not in names, f"{old} was not actually split"
        assert new and all(name in names for name in new), (old, new)


def test_fragments_compose_in_the_order_they_are_named(tmp_path, monkeypatch, capsys):
    """Two fragments, one command, applied left to right."""
    path, _raw = setup_config(tmp_path)
    first = tmp_path / "model.json"
    first.write_text(json.dumps({"agent": {"driver": {"model": "first"}}}), encoding="utf-8")
    second = tmp_path / "later.json"
    second.write_text(json.dumps([{"agent": {"driver": {"model": "second"}}},
                                  {"agent": {"timeout_s": 60}}]), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert main([str(path), "--check", "--overlay", str(first), "--overlay", str(second)]) == 0
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["ok"] and report["driver"]["model"] == "second"


def test_one_overlay_file_still_works_on_its_own(tmp_path):
    path, _raw = setup_config(tmp_path)
    only = tmp_path / "only.json"
    only.write_text(json.dumps({"agent": {"driver": {"model": "alone"}}}), encoding="utf-8")
    config = RunConfig.load(path, overlay=json.loads(only.read_text(encoding="utf-8")))
    assert config.agent["driver"]["model"] == "alone"


def test_a_replacement_set_merges_to_one_object_per_dimension():
    """The split is only safe if the parts cover the whole of what they replace:
    each replacement set merges to an object whose sections are exactly the
    sections its fragments bring, with nothing dropped and nothing shared."""
    raw = json.loads(REPLACEMENTS.read_text(encoding="utf-8"))["replacements"]
    for old, new in raw.items():
        merged: dict = {}
        sections: list[str] = []
        for name in new:
            patch = json.loads((FRAGMENTS / name).read_text(encoding="utf-8"))
            sections.extend(patch)
            merged = merge_overlay(merged, patch)
        if len(new) == 1:
            continue  # a rename, not a split: one fragment under one name
        assert len(sections) == len(set(sections)), f"{old}: {new} patch one section twice"
        assert set(merged) == set(sections), old


def _agent_blocks(obj: object, path: str = ""):
    """Every agent block in a fragment, including the ones inside base_patch."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "agent" and isinstance(value, dict):
                yield path + "agent", value
            yield from _agent_blocks(value, f"{path}{key}.")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _agent_blocks(value, f"{path}{index}.")


@pytest.mark.parametrize("fragment", fragments(), ids=lambda p: p.stem)
def test_selecting_a_harness_also_pins_an_image_that_can_run_it(fragment: Path):
    """A fragment that switches agent.harness must name an image that can run it.

    Pinning an image is no longer the whole of it. One agent-runner serves every
    engine, so a fragment writes ``{site:agent_runner_image}`` and the deployment
    decides which build that is. What a fragment can still get wrong is naming a
    *task's* image, which carries a solver toolchain plus whichever harness that
    build happened to include. So the check is the property the pin was standing in
    for: the image this fragment names is recorded to hold a binary that starts the
    harness it selects, and naming no image still fails, because an image chosen
    for another engine is not a record of anything.

    epfl6_layer_opus55 set harness: claude-code and no image, so the
    layer agents of epfl6-layered-20261102b kept the run config's default
    rsiplat-agent-runner@sha256:e3b81a22 pin, whose /opt/harness/bin
    holds bwrap, codex, node, opencode and pi and no claude. Every turn
    returned "claude-code engine is not installed", so the run spent 120 empty
    turns and three stalled activations and contained no layering at all, while
    recording each stall as an ordinary pass. An image is part of choosing a
    harness, not a separate decision that may be left to whatever the run
    config happened to pin for a different engine.
    """
    patches = json.loads(fragment.read_text(encoding="utf-8"))
    for patch in patches if isinstance(patches, list) else [patches]:
        for where, agent in _agent_blocks(patch):
            harness = agent.get("harness")
            if not harness:
                continue
            image = (agent.get("worker") or {}).get("image")
            assert image, (f"{fragment.name} selects harness {harness!r} at {where} and names "
                           "no image, so it runs on whatever the run config pinned for some "
                           "other engine")
            assert can_run(image, harness), (
                f"{fragment.name} selects harness {harness!r} at {where} on an image recorded "
                f"to hold none of {sorted(engine_binaries(harness))}; see RUNNER_BUILDS and "
                "SOLVER_BUILDS in tests/test_portable_agent_runner_image.py")


#: Fragments that still write a quota or node-selector field as an option of the
#: run's own ``compute`` instead of as the run-level ``placement`` every unit
#: inherits, with why each one was left. A fragment written that way reaches one
#: compute section: on a configuration that has its own ``evaluator_compute``
#: (every ``solver-checker`` task) the evaluation's leases stay on the site
#: default, which is how ``compute_zero_card_cpu_quota`` came to claim it routed
#: 0-card leases and leave the solver and checker behind.
#:
#: The set is **exact**, not a floor: moving one of these fails this test, which
#: is the point -- the note here has to go when the reason does.
PLACEMENT_AT_UNIT_LEVEL = {
    "compute_shared_nodes_ready_1800": "coupled with ready_timeout_s, which is not a placement field,"
                                       " so it cannot move as one file",
    "rjob_split_cpu_gpu_pools": "the same six fields as compute_zero_card_cpu_quota and the same"
                                " defect; nothing references it, and moving it was not in the batch"
                                " that moved compute_zero_card_cpu_quota",
}


def test_only_the_named_fragments_write_a_placement_field_as_a_compute_option():
    """The universe is the fragment directory, so a new one cannot join quietly.

    Anchored at the directory rather than at a list of placement fragments: a
    list says which of the files it names are right and nothing about the file
    added tomorrow.
    """
    from multivac_rsi_runtime_rjob.deployment import OPTION_FIELDS

    found = {}
    for fragment in fragments():
        patches = json.loads(fragment.read_text(encoding="utf-8"))
        for patch in ([patches] if isinstance(patches, dict) else patches):
            options = ((patch.get("compute") or {}).get("options") or {})
            leaked = sorted(set(options) & set(OPTION_FIELDS))
            if leaked:
                found.setdefault(fragment.stem, []).extend(leaked)
    assert sorted(found) == sorted(PLACEMENT_AT_UNIT_LEVEL), (
        "fragments writing a placement field as a compute option: %r. Write it under"
        " `placement` so every unit inherits it, or add it to PLACEMENT_AT_UNIT_LEVEL"
        " with the reason it cannot move." % (found,))
