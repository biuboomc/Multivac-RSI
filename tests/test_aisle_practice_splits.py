"""The practice split each AISLE source gains for self-improvement runs (prepare_source.py --add-practice).

A practice split is what the Agent of a self-improvement run gets per-instance
feedback on, so it must be disjoint from every held-out instance, drawn by the
source's own rule, and leave everything already in the source untouched. The
frozen simulators are Host-private; the colour draws here run on a linear
mixing stand-in with the packages' real colour difference and safety rules.
"""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_image_observations import png

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "examples/task_packages"
COMPONENTS = ("Red", "Green", "Blue", "water")
LABS = [[67.04, 69.02, 46.97], [72.12, -83.52, 60.23], [69.63, -31.35, -35.78], [100.0, 0.0, 0.0]]


def _module(package, relative, name):
    spec = importlib.util.spec_from_file_location(name, PACKAGES / package / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _linear(checker):
    """The package's own checker with the simulator replaced by linear mixing."""
    def predict_lab(model, recipe):
        return [sum(recipe[name] * lab[axis] for name, lab in zip(COMPONENTS, LABS)) / 200 for axis in range(3)]
    return SimpleNamespace(**{**{k: getattr(checker, k) for k in dir(checker) if not k.startswith("__")},
                              "predict_lab": predict_lab})


def _digests(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _old_source(tmp_path, package, model_name, instances):
    old = tmp_path / "old"
    splits = {}
    for split, name, body in instances:
        folder = old / "instances" / name
        folder.mkdir(parents=True)
        (folder / "instance.json").write_text(json.dumps({**body, "instance_id": name, "split_role": split}))
        splits.setdefault(split, []).append(name)
    (old / "splits.json").write_text(json.dumps(splits))
    shutil.copytree(PACKAGES / package / "checker", old / "checker",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (old / "checker" / model_name).write_text("{}")
    (old / "sealed").mkdir()
    (old / "sealed/selection.json").write_text(json.dumps({"seed": 12345, "min_separation": 5.0}))
    (old / "sealed/witnesses.json").write_text(json.dumps({"held": {"split": "validation"}}))
    (old / "SOURCE.md").write_text("# source\n")
    (old / "SHA256SUMS").write_text("pinned\n")
    (old / "references.json").write_text("{}")
    return old


def _target(name, lab, threshold=1.0):
    return {"id": name, "lab": lab, "colour_space": "CIELAB", "success_threshold": threshold}


COLOUR = {
    "aisle_color_001_openloop": dict(
        model="model_trees.json", base="aisle-color-", count=3, unit=1,
        body=lambda name, lab: {"budget": {"total_volume_ul": 200}, "target": _target(name, lab)}),
    "aisle_color_safety_openloop": dict(
        model="model_xgb.json", base="aisle-safety-", count=3, unit=1,
        body=lambda name, lab: {"budget": {"max_experiments": 5, "max_violations": 1, "total_volume_ul": 200},
                                "target": _target(name, lab, 2.0),
                                "safety": {"danger_center_lab": lab, "forbidden_delta_e_min": 1.5,
                                           "forbidden_delta_e_max": 5.0, "interval": "closed"}}),
    "aisle_color_4targets_openloop": dict(
        model="model_trees.json", base="aisle-4t-", count=2, unit=4,
        body=lambda name, lab: {"budget": {"total_volume_ul": 200}, "success_threshold": 1.0,
                                "targets": [_target(name + "-w%d" % w, [lab[0] - 3 * w, lab[1], lab[2]])
                                            for w in range(4)]}),
}


def _labs(body):
    return [t["lab"] for t in body.get("targets") or [body["target"]]]


@pytest.mark.parametrize("package", sorted(COLOUR))
def test_practice_targets_are_new_colours_drawn_by_the_sources_rule_and_nothing_else_moves(
        tmp_path, monkeypatch, package):
    case = COLOUR[package]
    preparer = _module(package, "prepare_source.py", package + "_practice")
    linear = _linear(preparer.packaged_checker())
    monkeypatch.setattr(preparer, "packaged_checker", lambda: linear)
    monkeypatch.setattr(preparer, "audit_source", lambda out, checker: {"stubbed": True})
    old = _old_source(tmp_path, package, case["model"], [
        ("dev", case["base"] + "d01", case["body"](case["base"] + "d01", [72.41, -71.63, 32.26])),
        ("validation", case["base"] + "f01", case["body"](case["base"] + "f01", [60.0, 10.0, 10.0])),
        ("test", case["base"] + "t01", case["body"](case["base"] + "t01", [40.0, -10.0, 20.0]))])
    before = _digests(old)
    out = tmp_path / "new"
    result = preparer.add_practice(old, out, case["count"])
    assert _digests(old) == before
    names = [case["base"] + "p%02d" % i for i in range(1, case["count"] + 1)]
    assert result["practice"] == names
    splits = json.loads((out / "splits.json").read_text())
    assert splits["practice"] == names and splits["validation"] == [case["base"] + "f01"]
    # Old instances, checker and references are byte-identical; the pin a finalize rewrites is gone.
    after = _digests(out)
    for path, digest in before.items():
        if path.startswith(("instances/", "checker/")) or path == "references.json":
            assert after[path] == digest, path
    assert "SHA256SUMS" not in after
    existing = [lab for path in sorted((old / "instances").glob("*/instance.json"))
                for lab in _labs(json.loads(path.read_text()))]
    drawn = []
    for name in names:
        body = json.loads((out / "instances" / name / "instance.json").read_text())
        assert body["split_role"] == "practice" and body["instance_id"] == name
        assert len(_labs(body)) == case["unit"]
        drawn += _labs(body)
        if "safety" in body:
            assert body["safety"]["danger_center_lab"] == body["target"]["lab"]
    checker = preparer.packaged_checker()
    distance = getattr(checker, "ciede2000", None) or checker.delta_e_2000
    assert all(distance(a, b) >= 5.0 for a in drawn for b in existing)
    witnesses = json.loads((out / "sealed/witnesses.json").read_text())
    assert set(names) <= set(witnesses) and "held" in witnesses
    selection = json.loads((out / "sealed/selection.json").read_text())
    assert selection["practice"]["count"] == case["count"] and selection["seed"] == 12345
    assert "## Practice split" in (out / "SOURCE.md").read_text()
    # The same sealed seed gives the same practice colours.
    again = tmp_path / "again"
    preparer.add_practice(old, again, case["count"])
    assert [_labs(json.loads((again / "instances" / n / "instance.json").read_text())) for n in names] == \
        [_labs(json.loads((out / "instances" / n / "instance.json").read_text())) for n in names]
    with pytest.raises(SystemExit, match="already has a practice split"):
        preparer.add_practice(out, tmp_path / "twice", 1)


def test_a_source_prepared_with_another_checker_gets_no_practice_split(tmp_path):
    package = "aisle_color_001_openloop"
    preparer = _module(package, "prepare_source.py", "practice_checker_guard")
    old = _old_source(tmp_path, package, "model_trees.json", [
        ("validation", "aisle-color-f01", COLOUR[package]["body"]("aisle-color-f01", [60.0, 10.0, 10.0]))])
    (old / "checker/score.py").write_text("# another checker\n")
    with pytest.raises(SystemExit, match="another checker"):
        preparer.add_practice(old, tmp_path / "new", 2)


# -- pKa ---------------------------------------------------------------------

PKA = "aisle_pka_estimation_static"
BUFFERS = [("A2", 2.06), ("A3", 3.54), ("A4", 4.00), ("B1", 5.01), ("B5", 6.30), ("B2", 6.86), ("B3", 7.41),
           ("B4", 9.18), ("B6", 10.60)]


def _pka_source(tmp_path):
    task = tmp_path / "clone/tasks/chemistry/pka-estimation"
    spectra = task / "environment/lab/spectra"
    spectra.mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/lab/config.json").write_text(json.dumps({
        "budget": 10, "total_volume_ul": 200, "indicator_volume_range_ul": [1, 5], "pka_range": [0.0, 14.0],
        "buffers": [{"buffer_id": b, "actual_pH": p} for b, p in BUFFERS]}))
    (task / "tests/test_outputs.py").write_text("REFERENCE_PKA = [5.25]\nTHRESHOLD = 0.20\n")
    for index, (buffer, _ph) in enumerate(BUFFERS):
        for volume in range(1, 6):
            (spectra / ("%s_%duL.png" % (buffer, volume))).write_bytes(png(6, 4, seed=index * 10 + volume))
    old = tmp_path / "old"
    done = subprocess.run([sys.executable, "-I", str(PACKAGES / PKA / "prepare_source.py"), "--repo",
                           str(tmp_path / "clone"), "--out", str(old)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return old


def _add(old, out):
    return subprocess.run([sys.executable, "-I", str(PACKAGES / PKA / "prepare_source.py"), "--add-practice",
                           "--from", str(old), "--out", str(out)], capture_output=True, text=True)


def test_pka_practice_is_dev_spectra_in_buffer_subsets_with_the_shared_reference(tmp_path):
    old = _pka_source(tmp_path)
    before = _digests(old)
    out = tmp_path / "new"
    done = _add(old, out)
    assert done.returncode == 0, done.stderr
    assert _digests(old) == before
    splits = json.loads((out / "splits.json").read_text())
    assert splits["practice"] == ["aisle-pka-p1ul-a", "aisle-pka-p1ul-b", "aisle-pka-p2ul-a", "aisle-pka-p2ul-b"]
    held = {d for path, d in _digests(out).items()
            if path.endswith(".png") and path.split("/")[1] in splits["validation"] + splits["test"]}
    reference = (out / "instances/aisle-pka-4ul/reference.json").read_bytes()
    seen = []
    for name in splits["practice"]:
        folder = out / "instances" / name
        body = json.loads((folder / "instance.json").read_text())
        assert body["split_role"] == "practice" and body["practice_of"] in splits["dev"]
        images = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder / "spectra").glob("*.png")}
        assert sorted(images) == sorted(row["buffer_id"] + ".png" for row in body["buffers"])
        assert not set(images.values()) & held
        assert (folder / "reference.json").read_bytes() == reference
        seen += [(body["practice_of"], b) for b in images]
    # The two subsets of a volume are disjoint and together are all nine buffers.
    assert len(seen) == len(set(seen)) == 18
    text = (out / "SOURCE.md").read_text()
    assert "same indicator" in text and "disjoint by sha256" in text
    assert not (out / "SHA256SUMS").exists()
    assert _add(out, tmp_path / "twice").returncode != 0


def test_pka_declares_an_optional_session_channel_for_evaluated_sessions():
    from multivac_rsi.observation import load_declaration
    declaration = load_declaration(json.loads((PACKAGES / PKA / "observations.json").read_text()))
    session = [c for c in declaration["channels"] if c["id"] == "session_spectra"][0]
    assert session["delivery"] == "session_inline" and session["role"] == "inner_model"
    assert session["required"] is False and session["max_images"] == 9
    source = [s for s in declaration["sources"] if s["id"] == "instance_spectra"][0]
    assert source["visible_to"] == ["inner_model"] and source["paths"] == ["spectra/*.png"]
