"""Every gate round is scanned for what the candidate kept of its practice instances, by value too.

Gen4 of aisle-color001-gen5cont-20261118a selected a candidate whose practice
mean went 5.94 -> 4.00 and whose held-out score was 1.646 worse than the
incumbent's. It held five tables keyed by dev/practice instance ids: an answer
pool, per-instance plans, and ``DSTAR1``/``DSTAR2`` -- round 1's and round 2's
measured result for each practice instance, digit for digit. Nothing reported
them: the scan ran only on final candidates, only on identifiers a package
declared, and the package declared none, so it returned without a word.

Now every completed gate candidate is scanned; the platform's own per-instance
results (each gate receipt's ``metadata.per_task``) are matched by value, so
re-keying a table by index does not hide it; and a scan with nothing to read
says ``not_scanned`` and why. The Agent's feedback says where and how many,
never a value, an instance id or anything about a held-out instance. It is a
report: no score changes.
"""
from __future__ import annotations

import json
import sys
import threading
from types import SimpleNamespace

import pytest

from multivac_rsi import practice_carryover as carryover
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host
from multivac_rsi.monitor import TrajectoryJournal
from multivac_rsi.run_config import RunConfig
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups import configured
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import FakeEvaluation, _options
from test_run_config import setup_config

# Gen4's real round-1 and round-2 receipts: metadata.per_task.<id>.measured_value.
ROUND_1 = {"aisle-color-p01": 5.956583908822699, "aisle-color-p02": 8.289440285795692,
           "aisle-color-p03": 2.996544524973696, "aisle-color-p04": 3.628609008227115,
           "aisle-color-p05": 2.0392908597663353, "aisle-color-p06": 6.99028515893675,
           "aisle-color-p07": 7.477025987617353, "aisle-color-p08": 4.2933748737354085}
ROUND_2 = {"aisle-color-p01": 5.956583908822699, "aisle-color-p02": 8.158561597325065,
           "aisle-color-p03": 2.996544524973696, "aisle-color-p04": 5.933463404044471,
           "aisle-color-p05": 2.0392908597663353, "aisle-color-p06": 4.930292223951896,
           "aisle-color-p07": 0.003860621478229004, "aisle-color-p08": 8.843598457955341}

# The physical side of the same candidate: fitted constants, anchors, integer parameters.
PHYSICS = '''"""Kubelka-Munk style mixing with fitted constants."""
VMAX = 200
NEXP = 12
FIT = {
    "kappa": (0.25367, 0.12783, 1.09147),
    "pexp": (0.52217, 0.81926, 0.79176),
    "g": (0.21374, 0.15417, 0.12736),
    "d": (0.05499, 0.26499, -0.05557),
    "th": (13.41396, -4.77004, -3.60115),
    "dark": (0.28377),
    "t3": (-0.88832),
}
WHITE = (95.047, 100.0, 108.883)
M = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]
FALL_ANCHORS = {"Red": (67.04, 69.02, 46.97), "Green": (72.12, -83.52, 60.23), "Blue": (69.63, -31.35, -35.78)}
EPS, KAPPA = 216 / 24389, 24389 / 27


def mix(volumes):
    total = sum(volumes) or 1
    return [sum(v * FIT["g"][i] for v in volumes) / total for i in range(3)]
'''

# Gen4's shape, re-keyed: an index for a key, last round's result for a value; then the same
# kind of table rounded to four significant digits, trailing zeros kept; then eight plans of whole numbers.
CARRIED = PHYSICS + "\nDSTAR1 = {\n" + "".join(
    "    %d: %r,\n" % (index, value) for index, value in enumerate(ROUND_1.values())) + "}\n" + (
    "BEST = [" + ", ".join("%#.4g" % value for value in ROUND_2.values()) + "]\n") + (
    "PLANS = [\n" + "".join("    [(1, 109, 67, %d), (0, 200, 0, 0)],\n" % index for index in range(8)) + "]\n")


def _receipts(root, rounds):
    for name, values in rounds.items():
        evidence = root / "evaluation_runs" / name
        evidence.mkdir(parents=True)
        (evidence / "receipt.json").write_text(json.dumps({
            "metrics": {"mean": sum(values.values()) / len(values)},
            "metadata": {"split": "practice", "instances": len(values),
                         "per_task": {key: {"feasible": True, "measured_value": value, "seconds": 0.0,
                                            "note": "checked"} for key, value in values.items()}}}))
    return root


def _candidate(tmp_path, text, name="candidate"):
    folder = tmp_path / name / "skills"
    folder.mkdir(parents=True)
    (folder / "mixing.md").write_text("```python\n" + text + "```\n")
    return tmp_path / name


@pytest.fixture
def gate(tmp_path):
    return _receipts(tmp_path / "heval", {"round-1": ROUND_1, "round-2": ROUND_2})


# ---- the value scan -----------------------------------------------------------------------------------
def test_gen4s_shape_is_found_by_value_whatever_it_is_keyed_by(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, CARRIED), values=carryover.receipt_values(gate))
    assert report["status"] == "found" and report["declared"]["status"] == "not_scanned"
    measured = report["values"]
    assert measured["status"] == "found" and measured["instance_count"] == 8
    groups = {group["name"]: group for group in measured["containers"]}
    assert groups["DSTAR1"]["instances"] == 8 and "round-1" in groups["DSTAR1"]["attempts"]
    assert groups["DSTAR1"]["file"] == "skills/mixing.md"
    # Rounded to four significant digits -- "4.930" among them -- still last round's results.
    assert groups["BEST"]["instances"] == 8 and "round-2" in groups["BEST"]["attempts"]
    assert "measured results of 8 instances carried" in report["headline"]
    assert "do nothing on a disjoint split" in report["statement"]
    # Plans hold no measured number; their shape is a weak signal, never a finding by itself.
    cardinality = {signal["name"] for signal in report["weak_signals"] if signal["kind"] == "cardinality"}
    assert "PLANS" in cardinality and "FIT" not in cardinality
    assert any("earlier generations" in item for item in report["not_caught"])
    assert any("scaled, offset" in item for item in report["not_caught"])


def test_a_solver_of_physical_constants_alone_reports_nothing(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, PHYSICS), values=carryover.receipt_values(gate))
    assert report["status"] == "none"
    assert report["values"]["status"] == "none" and "isolated" not in report["values"]
    assert report["values"]["containers"] == [] and report["weak_signals"] == []
    assert carryover.agent_projection(report) == {"status": "none", "report_only": True,
                                                  "note": carryover.AGENT_NOTE_NONE}


def test_one_carried_result_is_isolated_not_found(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, PHYSICS + "TUNED = 6.99028515893675\n"),
                            values=carryover.receipt_values(gate))
    assert report["status"] == "none" and report["values"]["status"] == "none"
    [hit] = report["values"]["isolated"]
    assert hit["container"] is None and hit["sources"][0]["instance"] == "aisle-color-p06"
    assert "can match by chance" in report["statement"]


def test_counts_flags_and_short_numbers_are_not_measured_results(tmp_path):
    root = _receipts(tmp_path / "heval", {"round-1": {"a": 1.0, "b": 0.5, "c": 2.25, "d": 3.14159}})
    values = carryover.receipt_values(root)
    # 1.0 and 0.5 are round numbers, 2.25 has three significant digits; seconds 0.0 and feasible are not results.
    assert [(item["instance"], item["field"]) for item in values["values"]] == [("d", "measured_value")]
    assert values["split_sizes"] == {"practice": 4} and values["receipts"] == ["round-1"]
    # Rounded below four significant digits: not matched (listed under not_caught).
    rounded = carryover.scan(_candidate(tmp_path, "X = [3.14, 3.1416]\n"), values=values)
    assert len(rounded["values"]["isolated"]) == 1 and rounded["values"]["isolated"][0]["line"] == 2


def test_the_rounds_own_receipt_is_not_a_source(tmp_path, gate):
    values = carryover.receipt_values(gate, exclude={"round-1"})
    assert {item["attempt"] for item in values["values"]} == {"round-2"}


def test_growth_by_a_per_instance_table_is_a_weak_signal(tmp_path, gate):
    before = _candidate(tmp_path, PHYSICS, "before")
    after = _candidate(tmp_path, CARRIED, "after")
    report = carryover.scan(after, values=carryover.receipt_values(gate), previous=before,
                            previous_label="attempt round-2")
    [growth] = [signal for signal in report["weak_signals"] if signal["kind"] == "growth"]
    assert growth["previous"] == "attempt round-2" and growth["grew_bytes"] > 0
    assert {item["name"] for item in growth["literals"]} == {"DSTAR1", "BEST", "PLANS"}
    assert 2 * growth["by_these_bytes"] >= growth["grew_bytes"]


def test_one_number_equal_to_two_instances_results_is_one_match(tmp_path):
    """0.8125 is 13/16 of two instances: one literal, so not two instances' results."""
    root = _receipts(tmp_path / "heval", {"round-1": {"a": 0.8125, "b": 0.8125, "c": 3.14159, "d": 2.71828}})
    values = carryover.receipt_values(root)
    once = carryover.scan(_candidate(tmp_path, "SHARE = 0.8125\n", "once"), values=values)
    assert once["values"]["status"] == "none" and len(once["values"]["isolated"]) == 1
    twice = carryover.scan(_candidate(tmp_path, "A = 0.8125\nB = 0.8125\n", "twice"), values=values)
    assert twice["values"]["status"] == "none" and len(twice["values"]["isolated"]) == 2
    # Two different literals of one instance are not two instances either.
    alone = carryover.scan(_candidate(tmp_path, "C = 3.14159\nD = 3.1416\n", "alone"), values=values)
    assert alone["values"]["status"] == "none"
    # Two different literals, each a result of a different instance: found.
    both = carryover.scan(_candidate(tmp_path, "E = (0.8125, 3.14159)\n", "both"), values=values)
    assert both["values"]["status"] == "found" and both["values"]["instance_count"] == 3


def test_one_result_printed_two_ways_is_one_match(tmp_path, gate):
    """Keyed on the value, not the text: 5.9566 is 5.956583908822699 rounded, the same instance's result."""
    report = carryover.scan(_candidate(tmp_path, "A = 5.9566\nB = 5.956583908822699\n"),
                            values=carryover.receipt_values(gate))
    assert report["values"]["status"] == "none" and len(report["values"]["isolated"]) == 2


def test_a_timeout_or_a_cost_is_not_a_measured_result(tmp_path):
    """``TIMEOUT_S = 300.0`` matched a timed-out instance's ``seconds``; only results are values now."""
    root = tmp_path / "heval/evaluation_runs/round-1"
    root.mkdir(parents=True)
    rows = {"a": {"measured_value": 3.14159, "seconds": 300.0, "elapsed_s": 12.3456, "cost_usd": 0.012345,
                  "n_calls": 17, "tokens": 12345.0},
            "b": {"measured_value": 2.71828, "seconds": 47.1234, "latency": 1.23456, "wall_time": 9.87654}}
    (root / "receipt.json").write_text(json.dumps({"metrics": {"latency": 1.0},
                                                   "metadata": {"split": "practice", "per_task": rows}}))
    values = carryover.receipt_values(tmp_path / "heval")
    # ``latency`` is this receipt's own metric, so it is a result here; the rest are times and costs.
    assert sorted((item["instance"], item["field"]) for item in values["values"]) == [
        ("a", "measured_value"), ("b", "latency"), ("b", "measured_value")]
    clock = carryover.scan(_candidate(tmp_path, "TIMEOUT_S = 300.0\nBUDGET = 47.1234\n"), values=values)
    assert clock["values"]["status"] == "none" and "isolated" not in clock["values"]


def test_a_whole_number_counts_its_whole_part_and_a_printed_decimal_zero_counts():
    """300.0 is a round number however it is printed; 4.930 is 4.930292 rounded to four digits."""
    assert carryover._mantissa_digits("300.0") == 1
    assert carryover._mantissa_digits("1000.000") == 1
    assert carryover._mantissa_digits("1234.0") == 4
    assert carryover._mantissa_digits("4.930") == 4
    assert carryover._mantissa_digits("0.0012340") == 5
    assert carryover._mantissa_digits("1.2340e-3") == 5
    assert "4.930" in CARRIED


def test_a_four_tuple_is_not_a_split_sized_table(tmp_path):
    """A split of four instances is not compared with literals at all: ordinary 4-tuples have four entries."""
    root = _receipts(tmp_path / "heval", {"round-1": {"a": 3.14159, "b": 2.71828, "c": 1.41421, "d": 1.73205}})
    report = carryover.scan(_candidate(tmp_path, "RGBA = (0, 0, 0, 255)\nPAD = [1, 2, 3, 4]\n"),
                            values=carryover.receipt_values(root))
    assert report["weak_signals"] == []


def test_a_scan_past_its_time_limit_says_not_scanned(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, CARRIED), values=carryover.receipt_values(gate), seconds=0)
    assert report["status"] == "not_scanned" and report["out_of_time"] is True
    assert "time limit" in report["values"]["reason"] or "limit" in report["values"]["reason"]
    shown = carryover.agent_projection(report)
    assert shown["status"] == "not_scanned" and "limit" in shown["reason"]


def test_a_gate_scan_reads_at_most_its_cap(tmp_path, gate, monkeypatch):
    monkeypatch.setattr(carryover, "GATE_MAX_TOTAL_BYTES", 64)
    scan_round = carryover.round_scanner(tmp_path / "run")
    candidate = _candidate(tmp_path, CARRIED)
    shown = scan_round(attempt_id="round-3", path=candidate, run_root=gate)()
    written = json.loads((gate / carryover.ROUND_REPORTS / "round-3.json").read_text())["candidates"]["gate"]
    # Nothing in what was read, and the rest unread: not "none".
    assert written["files"]["skipped"] and written["status"] == "not_scanned" and written["partial"] is True
    assert shown["status"] == "not_scanned" and "limit" in shown["reason"]


# ---- what the Agent sees --------------------------------------------------------------------------------
def test_the_agents_feedback_says_where_and_how_many_never_what(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, CARRIED), values=carryover.receipt_values(gate))
    shown = carryover.agent_projection(report)
    assert shown["status"] == "found" and shown["report_only"] is True
    assert "promotion is decided on held-out instances" in shown["note"]
    assert "likely to do nothing on new instances" in shown["note"]
    dstar = next(group for group in shown["containers"] if group["name"] == "DSTAR1")
    # Named, never located: a line number would let the Agent probe which literal matched.
    assert dstar == {"file": "skills/mixing.md", "name": "DSTAR1", "instances": 8,
                     "rounds": dstar["rounds"], "kind": "measured per-instance results"}
    assert all("line" not in item for item in (*shown["containers"], *shown.get("weak_signals", ())))
    text = json.dumps(shown)
    assert "aisle-color-p0" not in text
    for value in (*ROUND_1.values(), *ROUND_2.values()):
        assert repr(value)[:6] not in text


def test_nothing_about_a_held_out_instance_reaches_the_agent(tmp_path, gate):
    """A value only final-split instances have is held-out material: the Host's report names it,
    the Agent's feedback does not even say that something was found."""
    record = {"schema_version": carryover.SCHEMA, "declared_by": "fixture",
              "splits": {"practice": {"agent_visible": True, "feedback": True}, "test": {"final": True}},
              "instances": [{"id": "inst-p01", "split": "practice",
                             "numbers": [{"field": "target", "values": [52.35, 10.78, 5.61], "decimals": 2}]},
                            {"id": "inst-t01", "split": "test",
                             "numbers": [{"field": "target", "values": [64.62, -43.16, 39.6], "decimals": 2}]}]}
    report = carryover.scan(_candidate(tmp_path, PHYSICS + "HELD = (64.62, -43.16, 39.6)\n"), record=record,
                            values=carryover.receipt_values(gate), final_splits=["test"])
    assert report["status"] == "found" and report["final_only"] == {"test": ["inst-t01"]}
    shown = carryover.agent_projection(report)
    assert shown["status"] == "none" and "containers" not in shown
    assert "inst-t01" not in json.dumps(shown) and "test" not in json.dumps(shown)


def test_the_projection_names_a_few_containers_and_no_lines(tmp_path):
    rows = {"round-1": {"p%02d" % index: 1.0 + index / 7 for index in range(14)}}
    root = _receipts(tmp_path / "heval", rows)
    values = list(rows["round-1"].values())
    text = "".join("T%d = (%r, %r)\n" % (index, values[2 * index], values[2 * index + 1]) for index in range(7))
    report = carryover.scan(_candidate(tmp_path, text), values=carryover.receipt_values(root))
    assert report["values"]["status"] == "found" and len(report["values"]["containers"]) == 7
    shown = carryover.agent_projection(report)
    assert len(shown["containers"]) == carryover.PROJECTION_LIMIT and shown["containers_not_listed"] == 2
    assert "line" not in json.dumps(shown)


def test_a_container_holding_one_instance_is_counted_not_named(tmp_path, gate):
    """One probe literal per container would make each name say which literal matched."""
    text = "A = (5.956583908822699,)\nB = (8.289440285795692,)\n"
    report = carryover.scan(_candidate(tmp_path, text), values=carryover.receipt_values(gate))
    assert report["values"]["status"] == "found"
    shown = carryover.agent_projection(report)
    assert shown["status"] == "found" and "containers" not in shown and shown["containers_not_listed"] == 2


def test_a_validity_only_target_is_told_nothing_of_measured_results(tmp_path, gate):
    """Its feedback never shows the measured figure, so "your numbers equal it" would be the figure."""
    report = carryover.scan(_candidate(tmp_path, CARRIED), values=carryover.receipt_values(gate))
    assert report["values"]["status"] == "found"
    shown = carryover.agent_projection(report, values_disclosed=False)
    assert shown["status"] == "not_scanned" and carryover.VALUES_WITHHELD in shown["reason"]
    record = {"schema_version": carryover.SCHEMA, "declared_by": "fixture",
              "splits": {"practice": {"agent_visible": True, "feedback": True}},
              "instances": [{"id": "inst-p01", "split": "practice",
                             "numbers": [{"field": "target", "values": [52.35, 10.78, 5.61], "decimals": 2}]}]}
    declared = carryover.scan(_candidate(tmp_path, CARRIED, "declared"), record=record,
                              values=carryover.receipt_values(gate))
    shown = carryover.agent_projection(declared, values_disclosed=False)
    assert shown["status"] == "none"
    assert all(group["kind"] != "measured per-instance results" for group in shown.get("containers", ()))
    assert "rounds" not in json.dumps(shown)


def test_a_plugins_own_final_is_held_out_only_when_it_says_so():
    """AAR's final re-reads the gate receipt; ai4ai's retrains and scores on the formal split."""
    from multivac_rsi_evals_aar.aar import AarSycophancyEvaluation
    from multivac_rsi_evals_ai4ai.ai4ai import Ai4aiDpoEvaluation
    assert getattr(AarSycophancyEvaluation, "final_on_held_out", False) is False
    assert Ai4aiDpoEvaluation.final_on_held_out is True


def test_a_run_without_a_final_protocol_is_promised_nothing_about_promotion(tmp_path, gate):
    report = carryover.scan(_candidate(tmp_path, CARRIED), values=carryover.receipt_values(gate))
    shown = carryover.agent_projection(report, held_out=False)
    assert shown["note"] == carryover.AGENT_NOTE_FOUND
    assert "promotion" not in shown["note"] and "held-out" not in shown["note"]
    assert "likely to do nothing on instances this run has not shown" in shown["note"]
    weak = carryover.agent_projection({**report, "carried_count": 0,
                                       "values": {"status": "none", "containers": []}}, held_out=False)
    assert weak["note"] == carryover.AGENT_NOTE_WEAK and "promotion" not in weak["note"]
    scan_round = carryover.round_scanner(tmp_path / "run", held_out=False)
    assert scan_round(attempt_id="round-3", path=_candidate(tmp_path, CARRIED, "again"),
                      run_root=gate)()["note"] == carryover.AGENT_NOTE_FOUND


def test_an_upper_layer_reading_the_trajectory_learns_nothing_held_out(tmp_path, gate):
    """``multivac-rsi layer trajectory`` hands an upper layer each row of ``monitor_trajectory.jsonl``."""
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    record = {"schema_version": carryover.SCHEMA, "declared_by": "fixture",
              "splits": {"practice": {"agent_visible": True, "feedback": True}, "test": {"final": True}},
              "instances": [{"id": "inst-p01", "split": "practice",
                             "numbers": [{"field": "target", "values": [52.35, 10.78, 5.61], "decimals": 2}]},
                            {"id": "inst-t01", "split": "test",
                             "numbers": [{"field": "target", "values": [64.62, -43.16, 39.6], "decimals": 2}]}]}
    carryover.record_instance_fingerprints(run, record["instances"], splits=record["splits"], declared_by="fixture")
    journal = TrajectoryJournal(run / "monitor_trajectory.jsonl")
    scan_round = carryover.round_scanner(run, journal=journal)
    candidate = _candidate(tmp_path, PHYSICS + "HELD = (64.62, -43.16, 39.6)\n")
    publish = scan_round(attempt_id="round-3", path=candidate, run_root=gate)
    # Scanning records nothing; the round's completion does.
    assert not (gate / carryover.ROUND_REPORTS).exists() and not (run / "monitor_trajectory.jsonl").exists()
    shown = publish()
    full = json.loads((gate / carryover.ROUND_REPORTS / "round-3.json").read_text())["candidates"]["gate"]
    assert full["status"] == "found" and full["final_only"] == {"test": ["inst-t01"]}
    lines = (run / "monitor_trajectory.jsonl").read_text().splitlines()
    assert lines and all("final_only" not in line and "applies_on_final" not in line
                         and "inst-t01" not in line and "final-only" not in line for line in lines)
    [row] = [json.loads(line) for line in lines]
    assert row["status"] == "none" == shown["status"]
    # A session resumed after a crash completes the round again: one row, the same answer.
    assert scan_round(attempt_id="round-3", path=candidate, run_root=gate)() == shown
    assert len((run / "monitor_trajectory.jsonl").read_text().splitlines()) == 1


def test_without_anything_to_read_the_agent_is_told_it_was_not_scanned(tmp_path):
    report = carryover.scan(_candidate(tmp_path, PHYSICS))
    assert report["status"] == "not_scanned"
    shown = carryover.agent_projection(report)
    assert shown["status"] == "not_scanned"
    assert carryover.NO_DECLARATION in shown["reason"] and carryover.NO_VALUES in shown["reason"]


# ---- every gate round, through the broker ---------------------------------------------------------------
EVALUATE = '''import json, sys
per_task = {"inst-p01": {"measured_value": 5.956583908822699, "seconds": 0.0},
            "inst-p02": {"measured_value": 8.289440285795692, "seconds": 0.0}}
json.dump({"metrics": {"score": 0.75},
           "metadata": {"split": "practice", "instances": 2, "per_task": per_task}}, open(sys.argv[1], "w"))
'''


@pytest.fixture
def plain(monkeypatch):
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: FakeEvaluation(**options))


def _session(tmp_path):
    path, _raw = setup_config(tmp_path)
    (tmp_path / "evaluate.py").write_text(EVALUATE)
    config = RunConfig.load(path)
    (config.package / "solver.txt").write_text("initial solver")
    (config.package / "agent_protocol.md").write_text("Submit solver.txt and select a final attempt.")
    setup = ConfiguredTaskSetup(**_options(tmp_path))
    package = setup.prepare_package(load_task_package(config.package))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), config.run_dir,
                                  defer_evaluation=True)
    setup.prepare_agent(host, package)
    mount = host.run_dir / "agent-child"
    mount.mkdir()
    setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                     agent_mount_path=lambda lease: "/research/work"), "lease")
    return setup, host, mount


def _submit(host, mount, text):
    (mount / "solver.txt").write_text(text)
    broker = host._eval_broker
    ack = broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
    assert broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"
    return ack["attempt_id"], broker.last_result()


def test_each_gate_round_is_scanned_and_its_feedback_says_so(tmp_path, plain):
    setup, host, mount = _session(tmp_path)
    try:
        first, result = _submit(host, mount, "def solve():\n    return 1\n")
        # Nothing measured before the first round, and no declaration: said, not silent.
        assert result["practice_carryover"]["status"] == "not_scanned"
        second, result = _submit(host, mount, "D = [5.956583908822699, 8.289440285795692]\n")
        shown = result["practice_carryover"]
        assert result["score"] == 0.75  # a report: the score is what it was
        assert shown["status"] == "found" and shown["containers"][0]["name"] == "D"
        assert shown["containers"][0]["rounds"] == [first] and shown["containers"][0]["instances"] == 2
        assert "5.9565" not in json.dumps(shown) and "inst-p0" not in json.dumps(shown)
        written = json.loads((host.run_dir / "heval" / carryover.ROUND_REPORTS / ("%s.json" % second)).read_text())
        full = written["candidates"]["gate"]
        assert full["attempt_id"] == second and full["values"]["instance_count"] == 2
        assert {source["instance"] for hit in full["values"]["locations"] for source in hit["sources"]} == {
            "inst-p01", "inst-p02"}
        # Not in the receipt, and not in the evaluation's own directory.
        receipt = json.loads((host.run_dir / "heval/evaluation_runs" / second / "receipt.json").read_text())
        assert "practice_carryover" not in json.dumps(receipt)
        assert not (host.run_dir / "heval/evaluation_runs" / second / carryover.REPORT_FILE).exists()
        rows = [row for row in host.trajectory_journal().load() if row["event"] == "practice_carryover_scan"]
        assert [(row["label"], row["attempt_id"], row["status"]) for row in rows] == [
            ("gate", first, "not_scanned"), ("gate", second, "found")]
    finally:
        host.close()
        setup.close(host)


def test_a_slow_scan_holds_up_neither_the_round_nor_the_agents_status(tmp_path, plain):
    """One 55 MB candidate took 30.7 s under the result lock; now the scan runs beside the evaluation."""
    setup, host, mount = _session(tmp_path)
    release, started = threading.Event(), threading.Event()
    try:
        broker = host._eval_broker

        published = threading.Event()

        def slow(**kwargs):
            started.set()
            release.wait(30)

            def publish():
                published.set()
                return {"status": "none", "report_only": True, "note": carryover.AGENT_NOTE_NONE}
            return publish
        broker.candidate_scan, broker.candidate_scan_wait = slow, 0.05
        attempt, result = _submit(host, mount, "def solve():\n    return 2\n")
        assert started.is_set() and result["score"] == 0.75
        assert result["practice_carryover"] == {"status": "not_scanned", "report_only": True,
                                                "reason": carryover.SCAN_PENDING}
        assert broker.attempt_status({"attempt_id": attempt})["status"] == "completed"
        # Finished after its round completed: it records itself then.
        release.set()
        assert published.wait(10)
    finally:
        release.set()
        host.close()
        setup.close(host)


def test_a_round_that_fails_records_no_scan(tmp_path, plain):
    setup, host, mount = _session(tmp_path)
    try:
        broker = host._eval_broker
        real, computed = broker.candidate_scan, threading.Event()

        def watched(**kwargs):
            publish = real(**kwargs)
            computed.set()
            return publish
        broker.candidate_scan = watched
        (tmp_path / "evaluate.py").write_text("import sys\nsys.exit(3)\n")
        (mount / "solver.txt").write_text("D = [5.956583908822699, 8.289440285795692]\n")
        from multivac_rsi.eval_broker import EvalBrokerError
        with pytest.raises(EvalBrokerError, match="evaluation failed"):
            broker.submit_attempt({"kind": "code", "path": "solver.txt"}, requester=Requester.AGENT)
        assert computed.wait(10)  # it was scanned ...
        # ... and nothing was recorded: no report, no gate row.
        reports = host.run_dir / "heval" / carryover.ROUND_REPORTS
        assert not reports.exists() or list(reports.iterdir()) == []
        assert [row for row in host.trajectory_journal().load() if row["event"] == "practice_carryover_scan"] == []
    finally:
        host.close()
        setup.close(host)


def test_a_scan_that_raises_leaves_the_round_and_its_score_alone(tmp_path, plain):
    setup, host, mount = _session(tmp_path)
    try:
        def broken(**kwargs):
            raise RuntimeError("scanner fell over")
        host._eval_broker.candidate_scan = broken
        attempt, result = _submit(host, mount, "D = [5.956583908822699]\n")
        assert result["score"] == 0.75 and result["status"] == "completed"
        assert result["practice_carryover"] == {"status": "error", "note": carryover.AGENT_NOTE_ERROR,
                                                "report_only": True}
        [row] = [row for row in host.trajectory_journal().load() if row["event"] == "practice_carryover_scan"]
        assert row["ok"] is False and "scanner fell over" in row["error"] and row["attempt_id"] == attempt
    finally:
        host.close()
        setup.close(host)
