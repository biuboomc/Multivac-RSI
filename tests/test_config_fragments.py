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

from rsiplat.child_runs import merge_overlay
from rsiplat.run_config import RunConfig, main
from test_run_config import setup_config

FRAGMENTS = Path(__file__).parents[1] / "examples/config_fragments"
REPLACEMENTS = FRAGMENTS / "replacements.json"

#: The run-config sections a fragment may patch. One per fragment.
DIMENSIONS = ("agent", "task_setup", "inference", "training", "framework_images", "nodes",
              "fork", "storage", "plugins", "compute", "driver_service", "self_iteration",
              "service_scopes", "service_only_roles")

#: The fragments that touch two sections because neither half does anything
#: alone, with the reason. Everything else is one section.
COUPLED = {
    "research_service_routes": "a service scope is what makes a role service-only",
    "startup_node": "a startup node is recorded from the baseline that runs before the Agent",
    "rjob_cpu_shared_pool": "an agent pod in one namespace whose evaluator pod stays in another "
                             "submits fine and strands the evaluation hours later",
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
    assert raw["schema_version"] == "rsiplat.config_fragment_replacements.v1"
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
