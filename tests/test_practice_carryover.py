"""Practice carryover: what a final candidate keeps of the instances its Agent practised on.

Generation 1 of aisle-color001-gen5cont-20261118a selected a harness whose
skill held ``UNIONS``, a dict keyed by the sixteen dev and practice target
triples, about twenty recipes each. Validation and test hold disjoint targets,
so none of those entries could apply there, and nothing in the run said so.
The scan reports such entries (it never refuses), says where they are, and
tells a value that cannot apply on a final split from one a final split shares.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi import practice_carryover as carryover
from multivac_rsi.monitor import TrajectoryJournal

SRC = Path(__file__).resolve().parents[1] / "src/multivac_rsi"
P01, P02, T01, F01 = [52.35, 10.78, 5.61], [56.29, 1.04, -9.86], [64.62, -43.16, 39.6], [53.43, 18.83, 13.52]
ROLES = {"dev": {"agent_visible": True}, "practice": {"agent_visible": True, "feedback": True},
         "validation": {"final": True}, "test": {}}


def _instance(ident, split, target=None, *, decimals=2, extra_strings=()):
    strings = [{"field": "instance_id", "value": ident}, *({"field": "target.id", "value": s} for s in extra_strings)]
    numbers = [{"field": "instance.json:target", "values": target, "decimals": decimals}] if target else []
    return {"id": ident, "split": split, "strings": strings, "numbers": numbers}


def _record(tmp_path, instances, roles=ROLES):
    carryover.record_instance_fingerprints(tmp_path / "run", instances, splits=roles, declared_by="fixture package")
    return carryover.load_instance_fingerprints(tmp_path / "run")


def _candidate(tmp_path, files):
    root = tmp_path / "candidate"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (root / rel).write_bytes(text)
        else:
            (root / rel).write_text(text, encoding="utf-8")
    return root


COLOURS = [_instance("inst-p01", "practice", P01), _instance("inst-p02", "practice", P02),
           _instance("inst-d01", "dev", [70.67, -48.25, 20.2], extra_strings=("upstream_156",)),
           _instance("inst-f01", "validation", F01), _instance("inst-t01", "test", T01)]

SKILL = """# Mixing

Read the target, then:

```bash
python3 - <<'EOF'
import json
UNIONS = {(52.35, 10.78, 5.61): [(89, 9, 93, 9), (75, 8, 79, 38)],
          (56.29, 1.04, -9.86): [(58, 0, 124, 18)],
          (70.67, -48.25, 20.2): [(10, 90, 50, 50)]}
key = tuple(round(v, 2) for v in json.load(open("instance.json"))["target"]["lab"])
plan = UNIONS.get(key) or FALLBACK
EOF
```
"""


def test_a_table_keyed_by_practised_targets_is_reported_with_its_container_and_keys(tmp_path):
    record = _record(tmp_path, COLOURS)
    report = carryover.scan_candidate(_candidate(tmp_path, {"skills/mixing.md": SKILL, "AGENTS.md": "Plan."}),
                                      record, final_splits=["test"])
    assert report["status"] == "found"
    assert report["carried_instances"] == {"dev": ["inst-d01"], "practice": ["inst-p01", "inst-p02"]}
    assert report["applies_on_final"] == [] and report["final_only"] == {}
    [table] = report["containers"]
    assert (table["name"], table["file"], table["line"]) == ("UNIONS", "skills/mixing.md", 8)
    assert table["as_keys"] == 3 and table["instances"] == 3 and table["by_split"] == {"dev": 1, "practice": 2}
    first = report["locations"][0]
    assert (first["line"], first["role"], first["container"], first["class"]) == (8, "key", "UNIONS", "practice_only")
    assert first["excerpt"].startswith("UNIONS = {(52.35, 10.78, 5.61)")
    # Validation is the record's final split, test is the protocol's report split.
    assert report["final_splits"] == ["validation", "test"]
    assert "cannot apply on a final split" in report["statement"] and "UNIONS in skills/mixing.md" in report["statement"]
    assert report["headline"].startswith("3 practised instances carried (dev 1, practice 2); 3 in UNIONS")
    assert report["not_caught"] == list(carryover.NOT_CAUGHT)


def test_printed_precision_float_noise_and_one_decimal_fewer_match_coarser_rounding_does_not(tmp_path):
    record = _record(tmp_path, COLOURS)
    text = "\n".join([
        "a = [52.350000000001, 10.78, 5.61]",     # float noise: the printed value
        "b = '56.3/1.0/-9.9'",                    # one decimal fewer: coarser than printed
        "c = (64, 11, 1)",                         # whole numbers: not caught
        "d = (52.36, 10.78, 5.61)",                # another value at the printed precision
        "e = (52.4, 10.8)",                        # a pair printed coarser: too ordinary
        "f = −43.16",                         # a lone component is no tuple
    ])
    report = carryover.scan_candidate(_candidate(tmp_path, {"plan.py": text}), record)
    tiers = {(row["line"], row["tier"]) for row in report["locations"]}
    assert tiers == {(1, "printed"), (2, "coarser than printed")}
    assert report["carried_instances"] == {"practice": ["inst-p01", "inst-p02"]}
    assert [row["coarser_than_printed"] for row in report["instances"]] == [0, 1]


def test_identifiers_match_as_whole_words_in_any_case(tmp_path):
    record = _record(tmp_path, COLOURS)
    text = 'NOTES = {"INST-P01": "too red", "inst-p010": "x", "upstream_156": 3}\nsee inst-p02.\n'
    report = carryover.scan_candidate(_candidate(tmp_path, {"notes.py": text}), record)
    rows = [(row["instances"], row["role"], row["container"]) for row in report["locations"]]
    assert rows == [(["practice:inst-p01"], "key", "NOTES"), (["dev:inst-d01"], "key", "NOTES"),
                    (["practice:inst-p02"], "value", None)]


def test_a_value_a_final_split_shares_applies_there_and_the_report_says_so(tmp_path):
    # One indicator in every split: the practised answer is the final answer too.
    shared = [_instance("pka-p1ul-a", "practice", [5.144], decimals=3), _instance("pka-dev-1ul", "dev"),
              _instance("pka-4ul", "validation", [5.144], decimals=3), _instance("pka-3ul", "test", [5.144], decimals=3)]
    record = _record(tmp_path, shared)
    report = carryover.scan_candidate(_candidate(tmp_path, {"solve.py": "PKA = 5.144\nrounded = 5.14\n"}), record,
                                      final_splits=["test"])
    assert report["carried_instances"] == {"practice": ["pka-p1ul-a"]}
    assert report["applies_on_final"] == ["practice:pka-p1ul-a"]
    assert report["instances"][0]["shared_with"] == ["test:pka-3ul", "validation:pka-4ul"]
    assert report["locations"][0]["class"] == "applies_on_final"
    assert "do apply there" in report["statement"] and "cannot apply" not in report["statement"]
    # Rounded below the declared precision, a single number is not caught: the limit is stated.
    assert len(report["locations"]) == 1


def test_a_held_out_value_is_reported_apart_and_never_copied_into_the_report(tmp_path):
    record = _record(tmp_path, COLOURS)
    report = carryover.scan_candidate(_candidate(tmp_path, {"leak.json": json.dumps({"target": T01})}), record,
                                      final_splits=["test"])
    assert report["carried_instances"] == {} and report["final_only"] == {"test": ["inst-t01"]}
    [row] = report["locations"]
    assert row["class"] == "final_only" and "excerpt" not in row
    assert "held-out material" in report["statement"]
    assert "64.62" not in json.dumps(report)


def test_nothing_found_is_not_reported_as_evidence_of_nothing(tmp_path):
    record = _record(tmp_path, COLOURS)
    report = carryover.scan_candidate(_candidate(tmp_path, {"AGENTS.md": "Mix by a fitted model."}), record)
    assert report["status"] == "none" and report["statement"] == carryover.STATEMENT_NONE
    assert "not evidence" in report["headline"]


def test_binary_linked_and_oversized_files_are_skipped_and_listed(tmp_path, monkeypatch):
    record = _record(tmp_path, COLOURS)
    root = _candidate(tmp_path, {"weights.bin": b"\0" + b"52.35 10.78 5.61", "big.txt": "52.35, 10.78, 5.61",
                                 "ok.txt": "nothing"})
    (root / "link.txt").symlink_to(root / "big.txt")
    monkeypatch.setattr(carryover, "MAX_FILE_BYTES", 10)
    report = carryover.scan_candidate(root, record)
    assert report["status"] == "none" and report["files"]["scanned"] == 1
    assert {row["file"]: row["reason"] for row in report["files"]["skipped"]} == {
        "big.txt": "larger than the scan limit", "link.txt": "link", "weights.bin": "larger than the scan limit"}
    monkeypatch.setattr(carryover, "MAX_FILE_BYTES", 1 << 20)
    report = carryover.scan_candidate(root, record)
    assert {row["file"]: row["reason"] for row in report["files"]["skipped"]}["weights.bin"] == "binary"
    assert report["carried_instances"] == {"practice": ["inst-p01"]}


def test_ordinary_numbers_are_not_fingerprints(tmp_path):
    record = _record(tmp_path, [_instance("inst-p01", "practice", [1.0], decimals=1),
                                _instance("inst-p02", "practice", [0, 0, 0], decimals=0),
                                _instance("inst-t01", "test", T01)])
    report = carryover.scan_candidate(_candidate(tmp_path, {"a.py": "x = 1.0\ny = (0, 0, 0)\n"}), record)
    assert report["status"] == "none"
    assert [(row["id"], row["field"]) for row in report["unscanned_fingerprints"]] == [
        ("inst-p01", "instance.json:target"), ("inst-p02", "instance.json:target")]


@pytest.mark.parametrize("instances, roles, message", [
    ([_instance("inst-p01", "nowhere", P01)], ROLES, "one of the record's splits"),
    ([{"id": "inst-p01", "split": "practice", "strings": [{"field": "id", "value": "p01"}]}], ROLES, "4 to 256"),
    ([_instance("inst-p01", "practice", P01, decimals=13)], ROLES, "decimals"),
    ([_instance("inst-p01", "practice", [float("nan")])], ROLES, "finite"),
    ([_instance("../p01", "practice", P01)], ROLES, "instance identifier"),
    ([_instance("inst-p01", "practice", P01)], {"practice": {"seen": True}}, "roles are booleans"),
    ([], ROLES, "at least one instance"),
])
def test_a_malformed_record_is_refused_before_anything_is_written(tmp_path, instances, roles, message):
    with pytest.raises(ValueError, match=message):
        carryover.record_instance_fingerprints(tmp_path / "run", instances, splits=roles, declared_by="x")
    assert not (tmp_path / "run" / carryover.RECORD).exists()


def test_the_final_scan_writes_its_report_beside_the_receipts_and_journals_each_candidate(tmp_path):
    _record(tmp_path, COLOURS)
    run = tmp_path / "run"
    journal = TrajectoryJournal(run / "monitor_trajectory.jsonl")
    selected = _candidate(tmp_path, {"skills/mixing.md": SKILL})
    found = carryover.scan_final_candidates(run, [
        {"label": "selected", "path": selected, "attempt_id": "att-3", "candidate_sha256": "a" * 64},
        {"label": "generation_harness", "error": "no such reference"}], final_splits=["test"], journal=journal)
    assert found["report"] == "final_evaluation/practice_carryover.json"
    assert found["declared_by"] == "fixture package"
    summary = found["candidates"]["selected"]
    assert summary["status"] == "found" and summary["attempt_id"] == "att-3"
    assert summary["carried_count"] == 3 and summary["containers"][0]["name"] == "UNIONS"
    assert found["candidates"]["generation_harness"] == {
        "status": "error", "error": "no such reference", "label": "generation_harness"}
    written = json.loads((run / "final_evaluation/practice_carryover.json").read_text())
    assert written["schema_version"] == carryover.REPORT_SCHEMA and written["final_splits"] == ["test"]
    assert written["candidates"]["selected"]["locations"][0]["container"] == "UNIONS"
    rows = [row for row in journal.load() if row["event"] == "practice_carryover_scan"]
    assert [(row["label"], row["status"]) for row in rows] == [("selected", "found"), ("generation_harness", "error")]
    assert rows[0]["carried"] == 3 and rows[0]["path"] == "final_evaluation/practice_carryover.json"
    assert rows[0]["reason"].startswith("3 practised instances carried")
    assert "status=found" in (run / "monitor_trajectory.md").read_text()


def test_a_run_without_a_record_or_a_measured_result_says_not_scanned_and_why(tmp_path):
    """Before, no record meant no report at all: the scan was silent on exactly the runs it could not see."""
    found = carryover.scan_final_candidates(tmp_path / "run", [{"label": "selected", "path": tmp_path}])
    selected = found["candidates"]["selected"]
    assert found["report"] == "final_evaluation/practice_carryover.json" and found["declared_by"] == ""
    assert selected["status"] == "not_scanned"
    assert selected["declared"] == {"status": "not_scanned", "reason": carryover.NO_DECLARATION}
    assert selected["values"] == {"status": "not_scanned", "reason": carryover.NO_VALUES}
    assert "Nothing was scanned" in selected["statement"]
    assert (tmp_path / "run/final_evaluation/practice_carryover.json").is_file()


def test_the_platform_half_names_no_task():
    """What identifies an instance is the package's to declare; core never learns a task's words."""
    for path in sorted(SRC.rglob("*.py")):
        assert "cielab" not in path.read_text(encoding="utf-8").lower(), path
    text = (SRC / "practice_carryover.py").read_text(encoding="utf-8").lower()
    assert not [word for word in ("colour", "color", "pka") if word in text]
