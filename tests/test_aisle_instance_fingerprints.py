"""Each AISLE package names practice carryover as gameable and declares what identifies its instances.

The declaration is applied here to instances the package's own
``prepare_source.py`` writes, so a field it names is a field the source has.
"""
import json
import subprocess
import sys

import pytest

from multivac_rsi.practice_carryover import load_instance_fingerprints, record_instance_fingerprints, scan_candidate
from multivac_rsi_evals_solvers.solver_checker import (FINGERPRINT_DECLARATION, fingerprint_declaration,
                                                  instance_fingerprints)
from test_aisle_practice_splits import BUFFERS, COLOUR, PACKAGES, PKA, _add, _linear, _module, _old_source
from test_image_observations import png

ROLES = {"dev": {"agent_visible": True}, "practice": {"agent_visible": True, "feedback": True},
         "validation": {"final": True}, "test": {}}


def _extra(package):
    return json.loads((PACKAGES / package / "task_spec.json").read_text())["extra"]


def _fingerprints(source, declaration):
    """Every instance of a prepared source, as the plugin records it, and the declared entries each had."""
    instances, found = [], {}
    for split, names in json.loads((source / "splits.json").read_text()).items():
        for name in names:
            strings, numbers, hits = instance_fingerprints(source / "instances" / name, declaration, name)
            found[name] = hits
            instances.append({"id": name, "split": split, "strings": strings, "numbers": numbers})
    return instances, found


@pytest.mark.parametrize("package", sorted([*COLOUR, PKA]))
def test_the_gameable_surface_names_practice_carryover_and_the_scan_that_reports_it(package):
    extra = _extra(package)
    text = extra["known_gameable_surface"]
    assert "practice carryover" in text.lower() and "extra.instance_fingerprints" in text
    assert "without refusing anything" in text
    declaration = fingerprint_declaration(extra[FINGERPRINT_DECLARATION])
    assert declaration["strings"] and declaration["numbers"] and declaration["note"]


@pytest.mark.parametrize("package", sorted(COLOUR))
def test_colour_packages_identify_every_instance_by_its_ids_and_targets(tmp_path, monkeypatch, package):
    case = COLOUR[package]
    preparer = _module(package, "prepare_source.py", package + "_fingerprints")
    linear = _linear(preparer.packaged_checker())
    monkeypatch.setattr(preparer, "packaged_checker", lambda: linear)
    monkeypatch.setattr(preparer, "audit_source", lambda out, checker: {"stubbed": True})
    old = _old_source(tmp_path, package, case["model"], [
        ("dev", case["base"] + "d01", case["body"](case["base"] + "d01", [72.41, -71.63, 32.26])),
        ("validation", case["base"] + "f01", case["body"](case["base"] + "f01", [60.0, 10.0, 10.0])),
        ("test", case["base"] + "t01", case["body"](case["base"] + "t01", [40.0, -10.0, 20.0]))])
    source = tmp_path / "new"
    preparer.add_practice(old, source, case["count"])
    declaration = fingerprint_declaration(_extra(package)[FINGERPRINT_DECLARATION])
    declared = {("strings", i) for i in range(len(declaration["strings"]))} | {
        ("numbers", i) for i in range(len(declaration["numbers"]))}
    instances, found = _fingerprints(source, declaration)
    assert all(hits == declared for hits in found.values()), found
    for item in instances:
        body = json.loads((source / "instances" / item["id"] / "instance.json").read_text())
        assert [row["values"] for row in item["numbers"]] == [t["lab"] for t in body.get("targets") or [body["target"]]]
    # A table keyed by one practised target, printed as the source prints it, is reported, and cannot apply.
    record_instance_fingerprints(tmp_path / "run", instances, splits=ROLES, declared_by=package)
    practised = next(item for item in instances if item["split"] == "practice")
    key = ", ".join("%.2f" % v for v in practised["numbers"][0]["values"])
    (tmp_path / "harness/skills").mkdir(parents=True)
    (tmp_path / "harness/skills/mix.md").write_text("```python\nTABLE = {(%s): [(50, 50, 50, 50)]}\n```\n" % key)
    report = scan_candidate(tmp_path / "harness", load_instance_fingerprints(tmp_path / "run"))
    assert report["carried_instances"] == {"practice": [practised["id"]]}
    assert report["containers"][0]["name"] == "TABLE" and report["applies_on_final"] == []


def _pka_source(tmp_path, reference):
    """``test_aisle_practice_splits._pka_source`` with the upstream reference as given."""
    task = tmp_path / "clone/tasks/chemistry/pka-estimation"
    spectra = task / "environment/lab/spectra"
    spectra.mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/lab/config.json").write_text(json.dumps({
        "budget": 10, "total_volume_ul": 200, "indicator_volume_range_ul": [1, 5], "pka_range": [0.0, 14.0],
        "buffers": [{"buffer_id": b, "actual_pH": p} for b, p in BUFFERS]}))
    (task / "tests/test_outputs.py").write_text("REFERENCE_PKA = [%s]\nTHRESHOLD = 0.20\n" % reference)
    for index, (buffer, _ph) in enumerate(BUFFERS):
        for volume in range(1, 6):
            (spectra / ("%s_%duL.png" % (buffer, volume))).write_bytes(png(6, 4, seed=index * 10 + volume))
    old = tmp_path / "old"
    done = subprocess.run([sys.executable, "-I", str(PACKAGES / PKA / "prepare_source.py"), "--repo",
                           str(tmp_path / "clone"), "--out", str(old)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return old


def test_pka_declares_the_reference_every_scored_split_shares(tmp_path):
    old = _pka_source(tmp_path, "5.144")
    source = tmp_path / "new"
    done = _add(old, source)
    assert done.returncode == 0, done.stderr
    declaration = fingerprint_declaration(_extra(PKA)[FINGERPRINT_DECLARATION])
    instances, found = _fingerprints(source, declaration)
    assert all(("strings", 0) in hits for hits in found.values())
    values = {(item["split"], item["id"]): [row["values"] for row in item["numbers"]] for item in instances}
    # Dev has no reference; practice, validation and test hold the same one.
    assert all(not rows for (split, _), rows in values.items() if split == "dev")
    assert {json.dumps(rows) for (split, _), rows in values.items() if split != "dev"} == {json.dumps([[5.144]])}
    record_instance_fingerprints(tmp_path / "run", instances, splits=ROLES, declared_by=PKA)
    (tmp_path / "solver").mkdir()
    (tmp_path / "solver/solve.py").write_text("PKA = 5.1440\n")
    report = scan_candidate(tmp_path / "solver", load_instance_fingerprints(tmp_path / "run"), final_splits=["test"])
    assert report["carried_count"] == 4 and len(report["applies_on_final"]) == 4
    assert "do apply there" in report["statement"]
