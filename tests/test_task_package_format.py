"""Every task package has the same shape, so reading one teaches you all of them.

The packages drifted while the tasks were being run: four of them collected
working notes in the package root, three declared monitor rules nothing read,
one had neither a protocol nor a README. None of that was visible from any one
package, only from putting them side by side -- which is what this does.

The shape itself is written down in docs/TASK_PACKAGE_FORMAT.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from multivac_rsi.monitor import load_monitor_rules

ROOT = Path(__file__).parents[1]
PACKAGES = ROOT / "examples/task_packages"
CONFIGS = ROOT / "examples/run_configs"

#: One configuration carries, in another lane, the defect the two guards below
#: were written for: every other color-safety configuration seeds ``solver``,
#: which is where that package's single part lives, and this one seeds
#: ``self/harness`` instead. Whether the wrong half is its root or its seed is
#: a question for whoever owns that configuration, so it is named here rather
#: than changed. The guard asserts the set *equals* this one, so a fix removes
#: this line rather than leaving an exception to rot.
KNOWN_UNSEEDED = {("aisle_color_safety_self_harness.json", "color-safety-solver", "solver")}

#: What a research task carries. A reader opening any of them finds these.
REQUIRED = ("task_spec.json", "manifest.json", "evaluation.json", "targets.json",
            "monitor_rules.json", "opening_brief.md", "agent_protocol.md", "README.md")

#: What platform machinery carries. It has no benchmark, so no evaluation or
#: targets, and the layer wrapper's evaluation is the layer plugin itself.
REQUIRED_CONTROL = ("task_spec.json", "manifest.json", "monitor_rules.json", "opening_brief.md")

#: Fields every task spec declares, and the few a task may add.
SPEC_FIELDS = {"task_id", "run_id", "goal", "domain", "feedback", "compute_mode", "budget",
               "roles", "agent_requestable", "default_image", "isolation_label", "hidden", "extra"}
SPEC_OPTIONAL = {"fixed_recipe_cmd"}

MANIFEST_FIELDS = {"schema_version", "package_kind", "package_id", "task_spec", "opening_brief",
                   "target_scope", "score_backend", "evaluation_config", "monitor_rules",
                   "readable_files", "harness_model", "target_model"}
MANIFEST_OPTIONAL = {"eval_profiles", "improvement_objects", "observations"}

EVALUATION_FIELDS = {"schema_version", "config_id", "benchmark", "ownership", "baseline", "targets"}

#: A root file beyond the format: the source builder the solver tasks share,
#: and the protocol variants a run config may select instead of the default.
ROOT_EXTRA_OK = ("prepare_source.py",)


def packages() -> list[Path]:
    return sorted(p for p in PACKAGES.iterdir() if p.is_dir())


def manifest(package: Path) -> dict:
    return json.loads((package / "manifest.json").read_text(encoding="utf-8"))


def kind(package: Path) -> str:
    return str(manifest(package).get("package_kind") or "task")


def tasks() -> list[Path]:
    return [p for p in packages() if kind(p) == "task"]


def names(package: Path) -> set[str]:
    """Every name the package's own machine-read files and its README mention."""
    text = "\n".join(
        (package / name).read_text(encoding="utf-8", errors="replace")
        for name in ("manifest.json", "task_spec.json", "README.md")
        if (package / name).is_file())
    for config in sorted((ROOT / "examples/run_configs").glob("*.json")):
        text += "\n" + config.read_text(encoding="utf-8", errors="replace")
    return set(text.split())


def test_every_package_declares_what_kind_it_is():
    """A format can only be required of research tasks once they say they are one.

    Before this the layer wrapper, the control smoke and an unfinished draft
    were indistinguishable from a task that had simply lost files.
    """
    declared = {p.name: kind(p) for p in packages()}
    assert set(declared.values()) <= {"task", "control", "draft"}, declared
    assert declared["rsi_layer"] == "control"
    assert declared["demo_control"] == "control"
    assert sum(1 for value in declared.values() if value == "task") >= 20


def test_a_draft_package_cannot_be_launched():
    """Nothing in the loader read ``package_kind``, so a half-built package loaded like a task."""
    from multivac_rsi.task_package import TaskPackageError, load_task_package

    drafts = [p for p in packages() if kind(p) == "draft"]
    assert drafts, "a draft package is what this is about; the kinds above list them"
    unfinished = [p for p in drafts if not manifest(p).get("task_spec")]
    assert unfinished, "a draft with no task_spec is the case this is about"
    for package in unfinished:
        with pytest.raises(TaskPackageError, match="draft"):
            load_task_package(package)
    # The other drafts only lack the format: shipped example configurations run
    # them, so the kind alone must not refuse a run.
    for package in drafts:
        if manifest(package).get("task_spec"):
            assert load_task_package(package).task_spec is not None


def test_the_kind_is_read_as_a_kind_not_as_a_string(tmp_path):
    """``Draft`` and `` draft `` are that kind; a kind nobody knows is not a task."""
    from multivac_rsi.task_package import PACKAGE_KINDS, TaskPackageError, load_task_package

    assert PACKAGE_KINDS == {"task", "control", "draft"}
    for named, message in ((" Draft ", "draft"), ("DRAFT", "draft"), ("sketch", "package_kind"),
                            ("", "task_spec")):
        folder = tmp_path / ("kind-" + (named.strip() or "empty"))
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({"schema_version": "1.0.0", "package_id": "k", "package_kind": named}),
            encoding="utf-8")
        with pytest.raises(TaskPackageError, match=message):
            load_task_package(folder)


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_a_task_package_carries_the_whole_format(package: Path):
    missing = [name for name in REQUIRED if not (package / name).is_file()]
    assert not missing, f"{package.name} is missing {missing}"


@pytest.mark.parametrize("package", [p for p in packages() if kind(p) == "control"],
                         ids=lambda p: p.name)
def test_platform_machinery_still_carries_what_a_run_reads(package: Path):
    missing = [name for name in REQUIRED_CONTROL if not (package / name).is_file()]
    assert not missing, f"{package.name} is missing {missing}"


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_a_task_spec_declares_the_same_fields_everywhere(package: Path):
    spec = json.loads((package / "task_spec.json").read_text(encoding="utf-8"))
    assert SPEC_FIELDS <= set(spec), f"{package.name} lacks {SPEC_FIELDS - set(spec)}"
    assert set(spec) <= SPEC_FIELDS | SPEC_OPTIONAL, f"{package.name} adds {set(spec) - SPEC_FIELDS - SPEC_OPTIONAL}"


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_a_manifest_declares_the_same_fields_everywhere(package: Path):
    data = manifest(package)
    assert MANIFEST_FIELDS <= set(data), f"{package.name} lacks {MANIFEST_FIELDS - set(data)}"
    assert set(data) <= MANIFEST_FIELDS | MANIFEST_OPTIONAL
    # Each pointer names a file that is there, so a package cannot half-exist.
    for field in ("task_spec", "opening_brief", "target_scope", "monitor_rules"):
        assert (package / str(data[field])).is_file(), f"{package.name}.{field}"
    if isinstance(data["evaluation_config"], str):
        assert (package / data["evaluation_config"]).is_file()


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_an_evaluation_config_declares_the_same_fields_everywhere(package: Path):
    data = json.loads((package / "evaluation.json").read_text(encoding="utf-8"))
    assert set(data) == EVALUATION_FIELDS, f"{package.name}: {set(data) ^ EVALUATION_FIELDS}"
    assert data["targets"], f"{package.name} scores nothing"
    for target in data["targets"]:
        assert target.get("metrics"), f"{package.name}: a target with no metric"
        for metric in target["metrics"]:
            assert metric.get("direction") in {"maximize", "minimize"}, (package.name, metric)


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_targets_declare_the_scope_a_run_reads(package: Path):
    data = json.loads((package / "targets.json").read_text(encoding="utf-8"))
    assert {"mode", "fixed_ids"} <= set(data), f"{package.name} lacks mode/fixed_ids"


@pytest.mark.parametrize("package", packages(), ids=lambda p: p.name)
def test_monitor_rules_declare_nothing_the_loader_ignores(package: Path):
    """Three packages carried a rules list for their whole lives, and it was inert.

    The loader refuses an unread key now, so this asserts the files agree with
    it rather than re-listing the vocabulary.
    """
    path = package / "monitor_rules.json"
    if not path.is_file():
        pytest.skip(f"{package.name} declares no monitor rules")
    rules = load_monitor_rules(path)
    if kind(package) == "task":
        # A research task's submission has to carry its reasoning: the control
        # smoke submits nothing anyone reads, so it asks for nothing.
        assert rules.required_submission_fields, f"{package.name} requires no submission field"


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_a_package_root_holds_no_working_notes(package: Path):
    """Notes in the root read as part of the task contract; they are not.

    Four packages had collected twenty-three of them -- receipts, pilot logs,
    status pages, an adaptation diary. They live in development_records/ now.
    """
    allowed = {"README.md", "opening_brief.md"}
    stray = [path.name for path in package.iterdir()
             if path.suffix == ".md" and path.name not in allowed
             and not path.name.startswith("agent_")]
    assert not stray, f"{package.name} keeps working notes in its root: {stray}"


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_every_file_at_a_package_root_is_named_somewhere(package: Path):
    """A file nobody names is one nobody can act on, and nobody will delete either."""
    mentioned = names(package)
    orphans = []
    for path in package.iterdir():
        if path.is_dir() or path.name in REQUIRED or path.name in ROOT_EXTRA_OK:
            continue
        if path.name.startswith("agent_") and path.suffix == ".md":
            continue
        if not any(path.name in word for word in mentioned):
            orphans.append(path.name)
    assert not orphans, f"{package.name} holds files nothing names: {orphans}"


@pytest.mark.parametrize("package", packages(), ids=lambda p: p.name)
def test_development_records_hold_only_records(package: Path):
    """Nothing the format requires may hide in there, or a package would read
    as complete while a run could not load it."""
    records = package / "development_records"
    if not records.is_dir():
        return
    assert not [path.name for path in records.iterdir() if path.name in REQUIRED]
    assert any(records.iterdir()), f"{package.name}: an empty records directory"


def test_the_shape_is_written_down_where_a_reader_will_look():
    doc = ROOT / "docs/TASK_PACKAGE_FORMAT.md"
    assert doc.is_file()
    text = doc.read_text(encoding="utf-8")
    for name in REQUIRED:
        assert name in text, f"the format doc does not mention {name}"
    for value in ("task", "control", "draft"):
        assert f"`{value}`" in text


@pytest.mark.parametrize("package", tasks(), ids=lambda p: p.name)
def test_a_declared_upstream_revision_is_written_in_full(package: Path):
    """``name@rev`` pins the whole revision, never an abbreviation.

    ai4ai_dpo_preference_alignment declared
    ``AI4AI-Bench/tasks/dpo_preference_alignment@5ced1e2`` while its own README
    and development_records carried the full
    ``5ced1e2eb1882baf52e6d928f9257006aa71968c``: the weaker form was the one a
    reader of the spec got. An abbreviation is also not a pin -- it can become
    ambiguous as a repository grows. Image digests are written ``@sha256:...``
    and are not revisions, so they are skipped.
    """
    text = (package / "task_spec.json").read_text(encoding="utf-8")
    short = [match for match in re.findall(r"@(?!sha256:)([0-9a-f]{6,63})\b", text)
             if len(match) != 40]
    assert not short, f"{package.name} pins abbreviated revisions {short}"


def declared_objects(config: Path) -> list[tuple[dict, tuple[str, ...]]]:
    """Every ``improvement_objects`` map in a configuration, with the workspace
    seeds declared beside it.

    The whole document is walked: a layered configuration keeps the lower
    run's task setup inside its own, so a guard reading only the top level
    would see none of them.
    """
    out: list[tuple[dict, tuple[str, ...]]] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            objects = node.get("improvement_objects")
            if isinstance(objects, dict):
                seeds = tuple(
                    str(seed["to"])
                    for seed in ((node.get("workspace") or {}).get("seed") or ())
                    if isinstance(seed, dict) and seed.get("to"))
                out.append((objects, seeds))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(json.loads(config.read_text(encoding="utf-8")))
    return out


def part_locations(package: Path) -> dict[str, list[tuple[str, str]]]:
    """``object_id -> [(part name, location)]`` for one package.

    One package at a time, because an object id is unique inside a package and
    not across them: ``roadef2026_segment_routing`` and its worst-instance
    variant declare the same two ids, so a single map keyed by id would read
    one package's locations against another package's configuration. The
    first version of this guard did exactly that and asserted the opposite.
    """
    path = package / "improvement_objects.json"
    if not path.exists():
        return {}
    return {str(obj["object_id"]): [(str(p["name"]), str(p["location"]))
                                    for p in obj.get("parts", ())]
            for obj in json.loads(path.read_text(encoding="utf-8"))["objects"]}


def named_package(config: Path) -> Path | None:
    """The one task package a run configuration selects, as a path."""
    named = json.loads(config.read_text(encoding="utf-8")).get("package")
    if not isinstance(named, str):
        return None
    return (config.parent / named).resolve()


def test_every_configuration_that_declares_an_object_is_one_the_walk_reaches():
    """The universe, counted at the producer.

    A configuration that declares objects somewhere the walk does not reach is
    checked by nothing, and the guard below would pass by being empty.
    """
    mentioned = {p.name for p in sorted(CONFIGS.glob("*.json"))
                 if "improvement_objects" in p.read_text(encoding="utf-8")}
    walked = {p.name for p in sorted(CONFIGS.glob("*.json")) if declared_objects(p)}
    assert mentioned and mentioned == walked, sorted(mentioned ^ walked)


def test_a_part_declared_under_the_workspace_is_there_before_the_first_round():
    """A part the seeds never create ends the run at setup, not later.

    The Broker versions every declared object before the first round, scanning
    each declared part under its bound root with ``missing_ok`` false. So a
    location nothing materialises is not a dormant declaration: mu-Bench
    declared one at ``harness/tool_protocol.py`` -- where a submitted tool
    protocol sits inside the *artifact*, while the workspace's ``harness/``
    holds the Agent's staged harness profile -- and the first launch anyone
    attempted ended 148 seconds in with ``stop_reason=task_setup_error``,
    before an episode ran. ``--check-only`` passed it, and so did every test:
    the configuration is valid, the package is well formed, and the two
    statements only contradict each other once the workspace exists.

    A seed deeper than the location covers it (``methods/starter`` covers a
    part at ``methods``), and a seed above it does too.
    """
    uncovered, unresolved = set(), set()
    for config in sorted(CONFIGS.glob("*.json")):
        package = named_package(config)
        locations = part_locations(package) if package is not None else {}
        for objects, seeds in declared_objects(config):
            for object_id, root in objects.items():
                if object_id not in locations:
                    unresolved.add((config.name, object_id))
                if not isinstance(root, str) or not root.startswith("workspace"):
                    continue
                prefix = root.partition(":")[2].strip("/")
                prefix = "" if prefix == "." else prefix
                for name, location in locations.get(object_id, ()):
                    full = "/".join(part for part in (prefix, location) if part)
                    if not any(full == seed
                               or full.startswith(seed.rstrip("/") + "/")
                               or seed.startswith(full.rstrip("/") + "/")
                               for seed in seeds):
                        uncovered.add((config.name, object_id, name))
    assert uncovered == KNOWN_UNSEEDED, sorted(uncovered ^ KNOWN_UNSEEDED)
    # And every bound object is declared by the package that configuration
    # selects -- 62 pairs on this tree, none of them resolved by accident
    # through another package's identically named declaration.
    assert unresolved == set(), sorted(unresolved)
