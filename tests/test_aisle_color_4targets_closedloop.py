"""The AISLE color_4targets closed-loop package: source preparation and the equivalence proof.

The upstream clone and the open-loop source here are small fakes built in a temporary folder, so no
recipe-to-colour row from upstream appears in this file.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/aisle_color_4targets_closedloop"
OPEN_LOOP = ROOT / "examples/task_packages/aisle_color_4targets_openloop"
UPSTREAM = "tasks/chemistry/color_4targets"
ASSET = "a" * 64
PUBLISHED = [[72.41, -71.63, 32.26], [70.67, -48.25, 20.2], [66.61, -15.79, -12.81], [64.69, -30.37, 8.42]]


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def prepare():
    return _module(PACKAGE / "prepare_source.py", "aisle_4t_closed_prepare_test")


@pytest.fixture(scope="module")
def equivalence():
    return _module(PACKAGE / "equivalence.py", "aisle_4t_closed_equivalence_test")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _target(name, lab, rgb=None):
    body = {"id": name, "lab": lab}
    if rgb:
        body["rgb"] = rgb
    body.update({"colour_space": "CIELAB", "illuminant": "D65", "observer": "CIE 1931 2 degree",
                 "success_threshold": 1.0})
    return body


def _upstream_input():
    return {"task_id": "color_4targets", "version": "1.0.0",
            "targets": [_target("test_%d" % i, lab, [1, 2, 3] if i else None) for i, lab in enumerate(PUBLISHED)],
            "budget": {"max_attempts": 20, "total_volume_ul": 200},
            "sim": {"asset_sha256": ASSET, "model": "PSI-Bench LightGBM RGBW to Lab",
                    "scientific_validation": "pending"},
            "status": "development_sample",
            "base_colors": [{"name": "Red", "lab": [67.04, 69.02, 46.97]}]}


@pytest.fixture
def clone(tmp_path, prepare):
    repo = tmp_path / "aisle"
    task = repo / UPSTREAM
    for name in prepare.UPSTREAM_FILES:
        path = task / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("upstream " + name + "\n", encoding="utf-8")
    data = prepare.upstream_json(_upstream_input())
    (task / "environment/input.json").write_bytes(data)
    (task / "tests/input.json").write_bytes(data)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "u"],
                   check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    return repo, commit


def _instance(name, split, labs, origin):
    return {"instance_id": name, "split_role": split, "target_origin": origin, "protocol": "open_loop",
            "sim": {"asset_sha256": ASSET, "dump_sha256": None},
            "targets": [{"id": name + "-w%d" % (i + 1), "lab": lab, "colour_space": "CIELAB", "illuminant": "D65",
                         "observer": "CIE 1931 2 degree", "success_threshold": 1.0} for i, lab in enumerate(labs)],
            "upstream": {"task_path": UPSTREAM}}


@pytest.fixture
def source(tmp_path, prepare):
    root = tmp_path / "openloop"
    (root / "checker").mkdir(parents=True)
    shutil.copyfile(OPEN_LOOP / "checker/score.py", root / "checker/score.py")
    model = {"asset_sha256": ASSET, "boosters": {}}
    model["dump_sha256"] = prepare.canonical_digest(model)
    (root / "checker/model_trees.json").write_text(json.dumps(model), encoding="utf-8")
    splits = {"dev": ["aisle-4t-d01", "aisle-4t-d02"], "practice": ["aisle-4t-p01"],
              "validation": ["aisle-4t-f01"], "test": ["aisle-4t-t01"]}
    drawn = [[50.0 + i, 1.0, -1.0] for i in range(4)]
    for split, names in splits.items():
        for name in names:
            published = name == "aisle-4t-d01"
            body = _instance(name, split, PUBLISHED if published else drawn,
                             "upstream_published" if published else "simulator_drawn")
            body["sim"]["dump_sha256"] = model["dump_sha256"]
            if published:
                body["targets"] = [dict(t, id="test_%d" % i) for i, t in enumerate(body["targets"])]
            folder = root / "instances" / name
            folder.mkdir(parents=True)
            (folder / "instance.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
    (root / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    (root / "sealed").mkdir()
    (root / "sealed/selection.json").write_text('{"seed": 1}', encoding="utf-8")
    lines = [_sha(path.read_bytes()) + "  " + path.relative_to(root).as_posix()
             for path in sorted(root.rglob("*")) if path.is_file() and "sealed" not in path.parts]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root, model


def _proof(tmp_path, source, **changes):
    root, model = source
    body = {"schema": "aisle.color_4targets.closedloop.equivalence.v1", "asset_sha256": ASSET,
            "dump_sha256": model["dump_sha256"],
            "dump_file_sha256": _sha((root / "checker/model_trees.json").read_bytes()),
            "walker_sha256": _sha((root / "checker/score.py").read_bytes()),
            "sets": {"published_observations": {"recipes": 3, "max_abs_diff": 0.0}},
            "max_abs_diff": 0.0, "tolerance": 1e-9, "equivalent": True, **changes}
    path = tmp_path / "equivalence.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_the_published_layout_is_upstream_byte_for_byte_and_drawn_ones_differ_only_in_targets(
        prepare, clone, source, tmp_path):
    repo, commit = clone
    out = tmp_path / "closed"
    summary = prepare.build(source[0], repo, commit, _proof(tmp_path, source), out)
    assert summary["instances"] == 5 and summary["splits"] == {"dev": 2, "practice": 1, "validation": 1, "test": 1}
    upstream = (repo / UPSTREAM / "environment/input.json").read_bytes()
    assert (out / "instances/aisle-4t-d01/input.json").read_bytes() == upstream
    drawn = json.loads((out / "instances/aisle-4t-p01/input.json").read_text(encoding="utf-8"))
    template = json.loads(upstream)
    assert list(drawn) == list(template)
    assert {k: v for k, v in drawn.items() if k != "targets"} == {k: v for k, v in template.items() if k != "targets"}
    assert [t["id"] for t in drawn["targets"]] == ["aisle-4t-p01-w%d" % i for i in range(1, 5)]
    record = json.loads((out / "instances/aisle-4t-p01/instance.json").read_text(encoding="utf-8"))
    assert record["protocol"] == "closed_loop" and record["split_role"] == "practice"
    assert record["input_sha256"] == _sha((out / "instances/aisle-4t-p01/input.json").read_bytes())


def test_the_source_copies_upstream_and_the_service_byte_for_byte_and_pins_everything(
        prepare, clone, source, tmp_path):
    repo, commit = clone
    out = tmp_path / "closed"
    prepare.build(source[0], repo, commit, _proof(tmp_path, source), out)
    listed = json.loads((out / "upstream_files.json").read_text(encoding="utf-8"))
    assert listed["commit"] == commit and set(listed["files"]) == set(prepare.UPSTREAM_FILES)
    for name, digest in listed["files"].items():
        assert _sha((out / "upstream" / name).read_bytes()) == digest == _sha((repo / UPSTREAM / name).read_bytes())
    assert (out / "service/checker_score.py").read_bytes() == (OPEN_LOOP / "checker/score.py").read_bytes()
    assert (out / "service/model_trees.json").read_bytes() == (source[0] / "checker/model_trees.json").read_bytes()
    sums = dict(reversed(line.split("  ", 1)) for line in (out / "SHA256SUMS").read_text().splitlines())
    files = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert set(sums) == files
    assert not (out / "sealed").exists()


def test_a_changed_open_loop_source_stops_preparation(prepare, clone, source, tmp_path):
    repo, commit = clone
    path = source[0] / "instances/aisle-4t-f01/instance.json"
    path.write_text(path.read_text() + " ", encoding="utf-8")
    with pytest.raises(SystemExit, match="no longer matches its SHA256SUMS"):
        prepare.build(source[0], repo, commit, _proof(tmp_path, source), tmp_path / "closed")


@pytest.mark.parametrize("changes, message", [
    ({"walker_sha256": "0" * 64}, "walker_sha256"),
    ({"dump_file_sha256": "0" * 64}, "dump_file_sha256"),
    ({"asset_sha256": "b" * 64}, "asset_sha256"),
    ({"equivalent": False}, "within"),
    ({"max_abs_diff": 1e-6}, "within"),
    ({"tolerance": 1e-6}, "within"),
])
def test_an_equivalence_proof_that_does_not_bind_this_source_stops_preparation(
        prepare, clone, source, tmp_path, changes, message):
    repo, commit = clone
    with pytest.raises(SystemExit, match=message):
        prepare.build(source[0], repo, commit, _proof(tmp_path, source, **changes), tmp_path / "closed")


def test_a_published_layout_that_is_not_upstream_s_stops_preparation(prepare, clone, source, tmp_path):
    repo, commit = clone
    path = source[0] / "instances/aisle-4t-d01/instance.json"
    body = json.loads(path.read_text())
    body["targets"][0]["lab"] = [1.0, 2.0, 3.0]
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")
    lines = [_sha(p.read_bytes()) + "  " + p.relative_to(source[0]).as_posix()
             for p in sorted(source[0].rglob("*")) if p.is_file() and p.name != "SHA256SUMS" and "sealed" not in p.parts]
    (source[0] / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="published layout"):
        prepare.build(source[0], repo, commit, _proof(tmp_path, source), tmp_path / "closed")


def test_an_instance_with_a_recipe_fails_the_audit(prepare, tmp_path):
    folder = tmp_path / "instances/x"
    folder.mkdir(parents=True)
    (folder / "input.json").write_text('{"targets": []}', encoding="utf-8")
    (folder / "instance.json").write_text('{"recipe": {"Red": 1}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="recipe"):
        prepare.audit_source(tmp_path)


def test_the_output_folder_must_be_new(prepare, clone, source, tmp_path):
    repo, commit = clone
    out = tmp_path / "closed"
    out.mkdir()
    (out / "x").write_text("", encoding="utf-8")
    with pytest.raises(SystemExit, match="new or empty"):
        prepare.build(source[0], repo, commit, _proof(tmp_path, source), out)


def test_the_recipe_sets_cover_the_simplex_and_are_reproducible(equivalence):
    lattice = equivalence.grid(50)
    assert len(lattice) == 35 and len(set(lattice)) == 35  # compositions of 4 into 4 parts
    assert all(sum(row) == 200 and min(row) >= 0 for row in lattice)
    assert len(equivalence.grid(5)) == 12341
    drawn = equivalence.uniform(500, 7)
    assert drawn == equivalence.uniform(500, 7) and drawn != equivalence.uniform(500, 8)
    assert all(sum(row) == 200 and min(row) >= 0 for row in drawn)
    with pytest.raises(SystemExit):
        equivalence.grid(7)


def test_the_comparison_reports_the_largest_difference_without_any_colour(equivalence):
    recipes = [(200, 0, 0, 0), (0, 200, 0, 0), (0, 0, 0, 200)]

    def reference(rows):
        return [[float(r[0]), float(r[1]), float(r[2])] for r in rows]

    def walk(recipe):
        return [float(recipe["Red"]), float(recipe["Green"]) + (1e-7 if recipe["Green"] else 0.0),
                float(recipe["Blue"])]

    row = equivalence.compare(reference, walk, recipes)
    assert row["recipes"] == 3 and row["worst_index"] == 1
    assert row["max_abs_diff"] == pytest.approx(1e-7)
    assert row["recipes_sha256"] == equivalence.table_digest(recipes)
    assert set(row) == {"recipes", "recipes_sha256", "max_abs_diff", "worst_index"}
    assert equivalence.compare(reference, lambda r: reference([tuple(r.values())])[0], recipes)["max_abs_diff"] == 0.0
