"""The five CPU solver tasks: packages, run configs, task checkers and one configured lifecycle."""
import importlib.util
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig
from multivac_rsi_evals_solvers.solver_checker_backend import instance_score
from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation, finalize_source, reference_values
from multivac_rsi.task_package import load_task_package
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from site_examples import example, site_patch

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "examples/task_packages"
# One built image each; the Few Shots tasks are ten problems that share one image.
SOLVER_TASKS = ("roadef2020_rte_maintenance", "epfl_lut6_synthesis", "roadef2026_segment_routing",
                # The same benchmark, the same frozen source, checker and
                # baseline, scored by its worst instance instead of the mean
                # relative gap. It is a package of its own because the scored
                # metric is what the Agent is told it is measured by
                # (``initialization``: the inventory carries
                # ``evaluation_goals``, which comes from the package), and the
                # last assertion below is the check that the two agree.
                "roadef2026_segment_routing_worst",
                "miplib2017_primal", "iea37_wind_layout")
#: Packages that score the same benchmark and therefore share its built image
#: and its frozen source. One entry per such group.
SHARED_BENCHMARK_IMAGES = (("roadef2026_segment_routing", "roadef2026_segment_routing_worst"),)
#: The benchmarks behind ``SOLVER_TASKS``: one built image and one Dockerfile each.
BENCHMARKS = tuple(task for task in SOLVER_TASKS
                   if not any(task in group[1:] for group in SHARED_BENCHMARK_IMAGES))
FEWSHOTS_TASKS = ("fewshots_p001_kissing_number_11d",
                  "fewshots_p002_matrix_multiplication_5x5",
                  "fewshots_p003_ramsey_r46",
                  "fewshots_p004_shannon_capacity_c7",
                  "fewshots_p005_cap_set_8d",
                  "fewshots_p006_labs_100",
                  "fewshots_p007_thomson_problem",
                  "fewshots_p008_aes_sbox_circuit",
                  "fewshots_p009_job_shop_ta41",
                  "fewshots_p010_mona_lisa_tsp")
TASKS = SOLVER_TASKS + FEWSHOTS_TASKS
IMAGE = "registry.example/task@sha256:" + "0" * 64
posix = pytest.mark.skipif(os.name != "posix", reason="task entrypoints are POSIX shell scripts")


def load(task, rel):
    path = PACKAGES / task / rel
    spec = importlib.util.spec_from_file_location(task + "_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_json(argv, **kwargs):
    return json.loads(subprocess.run(argv, capture_output=True, text=True, check=True, **kwargs).stdout)


@pytest.mark.parametrize("task", TASKS)
def test_package_and_run_config_select_the_solver_checker_plugin(task):
    package = load_task_package(PACKAGES / task)
    evaluation = package.host.run_intent.evaluation
    assert evaluation["adapter"] == "solver_checker" and evaluation["candidate_kind"] == "solver_program"
    source = ROOT / "examples/run_configs" / (task + "_configured.json")
    config = RunConfig.load(source, overlay=site_patch(source))
    options = thaw_json(config.task_setup_options)
    setup = ConfiguredTaskSetup(**options)
    assert isinstance(setup.plugin, SolverCheckerEvaluation)
    # Splits and data digests come from the pinned source, read once it is verified.
    assert setup.plugin.splits is None and setup.plugin.paths["checksums"] == "SHA256SUMS"
    assert list(options["sources"]["data"]["files"]) == ["SHA256SUMS"]
    for ref in options["agent"]["brief"]:
        assert (config.package / ref.split(":", 1)[1]).is_file()
    for rel in ("baseline/run.sh", "checker/score.py", "prepare_source.py"):
        assert (config.package / rel).is_file()
    # One task image serves the Agent worker, its worker leases and the evaluator leases.
    image = options["evaluation"]["options"]["image"]
    assert options["overrides"]["lease_images"]["worker"] == image
    assert example(source)["agent"]["worker"]["image"] == image
    assert evaluation["metrics"][0]["id"] == options["evaluation"]["options"]["metric"]["id"]


# --- RTE 2020 ---------------------------------------------------------------

FAKE_RTE = '''import sys
lines = open(sys.argv[2]).read().split()
if "late" in lines:
    print("ERROR: Schedule constraint 4.1.3: Intervention I2 realization exceeds time limit.")
print("\\tTotal objective (alpha*mean_risk + (1-alpha)*expected_excess): ", 12.5)
'''
TINY_RTE = {
    "T": 4, "Scenarios_number": [2, 2, 2, 2], "Quantile": 0.5, "Alpha": 0.5,
    "Resources": {"c1": {"min": [0, 0, 0, 0], "max": [1, 1, 1, 1]}},
    "Seasons": {"winter": ["1", "2", "3", "4"], "summer": [], "is": []},
    "Interventions": {
        "I1": {"tmax": "3", "Delta": [2, 2, 2, 1],
               "workload": {"c1": {"1": {"1": 1}, "2": {"1": 1, "2": 1}, "3": {"2": 1, "3": 1}, "4": {"3": 1}}},
               "risk": {"1": {"1": [5, 5]}, "2": {"1": [5, 5], "2": [1, 1]}, "3": {"2": [1, 1], "3": [3, 3]},
                        "4": {"3": [3, 3]}}},
        # I2's cheapest start (t=2) would exceed c1 next to I1, so it must take t=1.
        "I2": {"tmax": "3", "Delta": [1, 1, 1, 1],
               "workload": {"c1": {"1": {"1": 1}, "2": {"2": 1}, "3": {"3": 1}}},
               "risk": {"1": {"1": [1, 1]}, "2": {"2": [0, 0]}, "3": {"3": [2, 2]}}}},
    "Exclusions": {}}


def test_rte_greedy_keeps_capacities_and_wrapper_reads_the_official_report(tmp_path):
    (tmp_path / "inst").mkdir()
    (tmp_path / "inst/instance.json").write_text(json.dumps(TINY_RTE))
    subprocess.run(["sh", str(PACKAGES / "roadef2020_rte_maintenance/baseline/run.sh"),
                    str(tmp_path / "inst/instance.json"), str(tmp_path / "sol.txt"), "5"], check=True)
    assert (tmp_path / "sol.txt").read_text().split("\n")[:2] == ["I1 2", "I2 1"]
    checker = tmp_path / "checker"
    checker.mkdir()
    shutil.copyfile(PACKAGES / "roadef2020_rte_maintenance/checker/score.py", checker / "score.py")
    (checker / "RTE_ChallengeROADEF2020_checker.py").write_text(FAKE_RTE)
    score = [sys.executable, str(checker / "score.py"), str(tmp_path / "inst")]
    assert run_json(score + [str(tmp_path / "sol.txt")])["objective"] == 12.5
    (tmp_path / "late.txt").write_text("I1 2\nI2 late\n")
    late = run_json(score + [str(tmp_path / "late.txt")])
    assert late["feasible"] is False and late["errors"] == 1 and "4.1.3" in late["first_error"]
    assert run_json(score + [str(tmp_path / "missing.txt")])["reason"] == "no_solution"


# --- EPFL -------------------------------------------------------------------

def test_epfl_checker_counts_luts_levels_and_rejects_wide_or_cyclic_networks(tmp_path, monkeypatch):
    score = load("epfl_lut6_synthesis", "checker/score.py")
    monkeypatch.setattr(score, "equivalent", lambda aig, blif: (True, ""))
    blif = ".model top\n.inputs a b c \\\n d\n.outputs y z\n.names a b n1\n11 1\n.names n1 c d y\n111 1\n" \
           ".names a z\n1 1\n.names k\n1\n.end\n"
    (tmp_path / "ok.blif").write_text(blif)
    # The buffer a -> z and an inverter a -> w are free.
    assert score.score(str(tmp_path), str(tmp_path / "ok.blif")) == {"feasible": True, "objective": 2, "levels": 2}
    inverted = blif.replace(".outputs y z", ".outputs y z w").replace(".end\n", ".names a w\n0 1\n.end\n")
    assert score.lut_count(score.parse_blif(inverted)[2]) == 2
    # A shared fanin reached twice is not a loop.
    _, outputs, nodes = score.parse_blif(".model m\n.inputs i\n.outputs p\n.names a b p\n11 1\n.names a b\n1 1\n"
                                         ".names i a\n1 1\n.end\n")
    assert score.levels(["i"], outputs, nodes) == 3
    wide = ".model m\n.inputs a b c d e f g\n.outputs y\n.names a b c d e f g y\n1111111 1\n.end\n"
    (tmp_path / "wide.blif").write_text(wide)
    assert score.score(str(tmp_path), str(tmp_path / "wide.blif"))["reason"] == "fanin_7"
    for text, reason in ((".model m\n.inputs a\n.outputs y\n.names x y\n1 1\n.names y x\n1 1\n.end\n", "loop"),
                         (".model m\n.inputs a\n.outputs y\n.names q y\n1 1\n.end\n", "undriven"),
                         (".model m\n.inputs a\n.outputs y\n.latch a y\n.end\n", "unsupported")):
        (tmp_path / "bad.blif").write_text(text)
        assert reason in score.score(str(tmp_path), str(tmp_path / "bad.blif"))["reason"]
    monkeypatch.setattr(score, "equivalent", lambda aig, blif: (False, "Networks are NOT EQUIVALENT"))
    assert score.score(str(tmp_path), str(tmp_path / "ok.blif"))["reason"] == "not_equivalent"


# --- ROADEF 2026: full configured lifecycle -----------------------------------

FAKE_TASR = '''#!/usr/bin/env python3
"""Stand-in for the official checker: valid unless a waypoint is negative; MLU falls per SR path."""
import json, sys
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
paths = json.load(open(args["--srpaths"]))["srpaths"]
if any(w < 0 for path in paths for w in path["w"]):
    print(json.dumps({"valid": False}))
    sys.exit(255)
mlu = max(0.3, 0.8 - 0.1 * len(paths))
print(json.dumps({"valid": True, "total_cost": len(paths), "total_srpaths": len(paths), "total_segments": 0,
                  "objectives": [{"t": 0, "mlu": mlu - 0.1, "inv_load_cost": 1.0, "jain_index": 0.5},
                                 {"t": 1, "mlu": mlu, "inv_load_cost": 1.0, "jain_index": 0.5}]}, indent=2))
'''
IMPROVED = '''#!/bin/sh
printf '{"srpaths": [{"d": 0, "t": 1, "w": [2]}, {"d": 1, "t": 1, "w": [3]}]}' > "$4"
'''


def tasr_official(tmp_path):
    official = tmp_path / "official"
    for split, count in (("setA", 2), ("setB", 2), ("setX", 2)):
        folder = official / "instances" / split
        folder.mkdir(parents=True)
        for index in range(1, count + 1):
            name = "%s-%02d" % (split, index)
            (folder / (name + "-net.json")).write_text(json.dumps(
                {"directed": True, "nodes": [{"id": 0}, {"id": 1}], "links": []}))
            (folder / (name + "-tm.json")).write_text(json.dumps({"num_time_slots": 2, "demands": []}))
            (folder / (name + "-scenario.json")).write_text(json.dumps(
                {"max_segments": 6, "budget": [], "interventions": []}))
    (tmp_path / "checker-bin").write_text(FAKE_TASR)
    return official


@posix
def test_segment_routing_run_config_runs_reference_attempt_and_final_test(tmp_path):
    task = "roadef2026_segment_routing"
    source = tmp_path / "source"
    subprocess.run([sys.executable, str(PACKAGES / task / "prepare_source.py"), "--official", str(tasr_official(tmp_path)),
                    "--checker-binary", str(tmp_path / "checker-bin"), "--out", str(source)], check=True)
    raw = example(ROOT / "examples/run_configs" / (task + "_configured.json"))
    options = raw["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    evaluation.update(evaluator_compute={"backend": "local", "options": {"root": str(tmp_path / "eval-units")}},
                      image=IMAGE, require_offline=False, shards=2)
    values, failed = reference_values(evaluation, source=source, solver=PACKAGES / task / "baseline",
                                      work=tmp_path / "refs", jobs=2)
    assert failed == {} and values == {name: pytest.approx(0.8) for name in values} and len(values) == 6
    options["sources"]["data"]["path"] = str(source)
    options["sources"]["data"]["files"] = finalize_source(source, values)
    options["overrides"]["stop"] = {"mode": "attempts", "min_attempts": 1, "max_attempts": 2}
    # The local backend offers only open networking; the packaged heval role is offline.
    options["overrides"]["roles"] = {"heval": {"network": "open"}}
    setup = ConfiguredTaskSetup(**options)
    package = setup.prepare_package(load_task_package(PACKAGES / task))
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"), tmp_path / "run",
                                  defer_evaluation=True)
    try:
        stage = setup.prepare_agent(host, package)
        inventory = json.loads((stage / ".rsi/inventory.json").read_text())
        assert inventory["split_sizes"] == {"dev": 2, "validation": 2, "test": 2}
        assert inventory["submission"].startswith("multivac-rsi eval submit-attempt --kind solver_program")
        assert sorted(p.name for p in (stage / "dev/instances").iterdir()) == ["setA-01", "setA-02"]
        assert (stage / "dev/checker/checker").is_file()
        mount = host.run_dir / "agent-child"
        mount.mkdir()
        setup.bind_worker(host, package, SimpleNamespace(host_mount_path=lambda lease: mount,
                                                         agent_mount_path=lambda lease: "/research/work"), "lease")
        assert (mount / "solver/run.sh").is_file() and (mount / "scratch").is_dir()
        broker = host._eval_broker
        ack = broker.submit_reference({"reference_id": "baseline-solver"}, requester=Requester.AGENT)
        reference = broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 60})
        assert reference["status"] == "completed", json.dumps(reference, default=str)
        (mount / "solver/run.sh").write_text(IMPROVED)
        ack = broker.submit_attempt({"kind": "solver_program", "path": "solver", "rationale": "route two demands",
                                     "changed_surface": "solver"}, requester=Requester.AGENT)
        done = broker.wait_attempt({"attempt_id": ack["attempt_id"], "timeout_s": 60})
        assert done["status"] == "completed", done
        broker.request_final({"attempt_id": ack["attempt_id"]})
        final = setup.finalize(host, package, {"ok": True})
        assert final["ok"] is True
        assert final["metrics"]["baseline-solver"] == {"mean_mlu_gap": 0.0, "feasible_rate": 1.0}
        assert final["metrics"]["selected"]["mean_mlu_gap"] == pytest.approx((0.6 - 0.8) / 0.8)
    finally:
        host.close()
        setup.close(host)


def test_segment_routing_wrapper_scores_rejections_as_infeasible(tmp_path):
    official = tasr_official(tmp_path)
    checker = tmp_path / "checker"
    checker.mkdir()
    shutil.copyfile(PACKAGES / "roadef2026_segment_routing/checker/score.py", checker / "score.py")
    shutil.copyfile(tmp_path / "checker-bin", checker / "checker")  # no execute bit: the wrapper copes
    instance = tmp_path / "inst"
    instance.mkdir()
    for kind in ("net", "tm", "scenario"):
        shutil.copyfile(official / "instances/setA" / ("setA-01-" + kind + ".json"), instance / (kind + ".json"))
    (tmp_path / "bad.json").write_text('{"srpaths": [{"d": 0, "t": 0, "w": [-1]}]}')
    result = run_json([sys.executable, str(checker / "score.py"), str(instance), str(tmp_path / "bad.json")])
    assert result["feasible"] is False and result["reason"] == "invalid"


# --- MIPLIB -------------------------------------------------------------------

def test_miplib_solution_reader_and_violation_rules(tmp_path):
    score = load("miplib2017_primal", "checker/score.py")
    (tmp_path / "s.sol").write_text("=obj= 3\nx 1\ny 2.5\n")
    assert list(score.read_solution(tmp_path / "s.sol", {"x": 0, "y": 1, "z": 2})) == [1.0, 2.5, 0.0]
    for text in ("x 1\nx 2\n", "w 1\n", "x nan\n"):
        (tmp_path / "s.sol").write_text(text)
        with pytest.raises(ValueError):
            score.read_solution(tmp_path / "s.sol", {"x": 0})
    np = pytest.importorskip("numpy")
    inf = float("inf")
    assert score.violation(np.array([0.0, 5.0]), np.array([0.0, -inf]), np.array([1.0, 4.0])) == pytest.approx(0.25)
    assert score.violation(np.array([1e-7]), np.array([0.0]), np.array([inf])) == 0.0


def test_miplib_model_is_unpacked_before_highs_reads_it(tmp_path):
    """The checker must not need a HiGHS built against zlib: the image's is not."""
    score = load("miplib2017_primal", "checker/score.py")
    mps = "NAME tiny\nROWS\n N obj\nCOLUMNS\n x obj 1\nRHS\nENDATA\n"
    (tmp_path / "inst").mkdir()
    (tmp_path / "inst/model.mps.gz").write_bytes(gzip.compress(mps.encode()))
    with score.unpacked_model(str(tmp_path / "inst")) as model:
        assert model.name.endswith(".mps")
        assert Path(model.name).read_text(encoding="utf-8") == mps


def test_miplib_checker_with_highs(tmp_path):
    pytest.importorskip("highspy")
    score = load("miplib2017_primal", "checker/score.py")
    mps = ("NAME tiny\nROWS\n N obj\n L c1\nCOLUMNS\n MARKER 'MARKER' 'INTORG'\n x obj -1 c1 1\n y obj -1 c1 1\n"
           " MARKER 'MARKER' 'INTEND'\nRHS\n rhs c1 1.5\nBOUNDS\n UP bnd x 1\n UP bnd y 1\nENDATA\n")
    import gzip
    (tmp_path / "inst").mkdir()
    (tmp_path / "inst/model.mps.gz").write_bytes(gzip.compress(mps.encode()))
    (tmp_path / "good.sol").write_text("x 1\n")
    (tmp_path / "bad.sol").write_text("x 1\ny 1\n")
    (tmp_path / "frac.sol").write_text("x 0.5\n")
    assert score.score(str(tmp_path / "inst"), str(tmp_path / "good.sol"))["objective"] == -1.0
    assert score.score(str(tmp_path / "inst"), str(tmp_path / "bad.sol"))["feasible"] is False
    assert score.score(str(tmp_path / "inst"), str(tmp_path / "frac.sol"))["feasible"] is False


# --- IEA37 --------------------------------------------------------------------

FAKE_AEP = '''import numpy as np
def getWindRoseYAML(path):
    return np.array([0.0]), np.array([1.0]), np.array([10.0]), np.array([[1.0]]), 1, 0.0, 25.0
def getTurbAtrbtYAML(path):
    return 4.0, 25.0, 11.0, 1e7, 198.0
def calcAEPcs3(coords, *rest):
    return np.array([float(np.ptp(coords[:, 0]) + np.ptp(coords[:, 1]))])
'''


@posix
def test_iea37_baseline_spreads_feasibly_and_checker_enforces_site_rules(tmp_path):
    pytest.importorskip("numpy")
    instance, checker = tmp_path / "inst", tmp_path / "checker"
    instance.mkdir()
    checker.mkdir()
    square = [[0, 0], [4000, 0], [4000, 4000], [0, 4000]]
    (instance / "spec.json").write_text(json.dumps({"n_turbines": 9, "boundaries": [square], "min_spacing_m": 396.0,
                                                    "boundary_tolerance_m": 1.0}))
    for name in ("windrose.yaml", "turbine.yaml"):
        (instance / name).write_text("{}")
    shutil.copyfile(PACKAGES / "iea37_wind_layout/checker/score.py", checker / "score.py")
    (checker / "iea37-aepcalc.py").write_text(FAKE_AEP)
    subprocess.run(["sh", str(PACKAGES / "iea37_wind_layout/baseline/run.sh"), str(instance),
                    str(tmp_path / "layout.json"), "10"], check=True)
    score = [sys.executable, str(checker / "score.py"), str(instance)]
    result = run_json(score + [str(tmp_path / "layout.json")])
    assert result["feasible"] is True and result["min_gap_m"] >= 396.0 and result["objective"] > 7000
    for layout, reason in (({"x": [0.0] * 9, "y": list(range(9))}, "spacing"),
                           ({"x": [5000.0] + [500.0 * i for i in range(8)], "y": [0.0] * 9}, "outside_boundary"),
                           ({"x": [0.0], "y": [0.0]}, "turbine_count_or_values")):
        (tmp_path / "bad.json").write_text(json.dumps(layout))
        assert run_json(score + [str(tmp_path / "bad.json")])["reason"] == reason


def test_iea37_wind_rose_rotation_moves_whole_bins():
    prepare = load("iea37_wind_layout", "prepare_source.py")
    rose = {"definitions": {"wind_inflow": {"properties": {
        "direction": {"bins": [0.0, 90.0, 180.0, 270.0], "frequency": [0.4, 0.3, 0.2, 0.1]},
        "speed": {"bins": [5.0], "frequency": [[1.0], [0.9], [0.8], [0.7]]}}}}}
    props = prepare.rotated(rose, 90)["definitions"]["wind_inflow"]["properties"]
    assert props["direction"]["frequency"] == [0.1, 0.4, 0.3, 0.2]
    assert props["speed"]["frequency"] == [[0.7], [1.0], [0.9], [0.8]]
    with pytest.raises(SystemExit):
        prepare.rotated(rose, 45)


def test_task_images_derive_from_the_pinned_runner():
    for dockerfile in sorted((ROOT / "docker/cpu_tasks").glob("*.Dockerfile")):
        text = dockerfile.read_text()
        assert "ARG BASE\nFROM ${BASE}" in text and "USER root" in text
    names = {path.stem for path in (ROOT / "docker/cpu_tasks").glob("*.Dockerfile")}
    configs = {task: example(ROOT / "examples/run_configs" / (task + "_configured.json")) for task in TASKS}
    # One Dockerfile per *benchmark*, plus the one the ten Few Shots tasks
    # share. Not one per task: two packages scoring the same benchmark by
    # different objectives share its image, because what an image carries is
    # the solver runtime and the checker's dependencies, and those are the
    # benchmark's. roadef2026_segment_routing_worst is the first such pair,
    # and it names the same digest as its sibling -- which the image set below
    # is what pins, instead of a count that read a shared image as a missing one.
    assert len(names) == len(BENCHMARKS) + 1
    images = {task: config["task_setup"]["options"]["evaluation"]["options"]["image"]
              for task, config in configs.items()}
    # One built image per benchmark; the Few Shots tasks all run the same one.
    assert len({images[task] for task in SOLVER_TASKS}) == len(BENCHMARKS)
    for group in SHARED_BENCHMARK_IMAGES:
        assert len({images[task] for task in group}) == 1, (
            "these packages score the same benchmark, so they run the same built image: "
            + ", ".join(group))
    assert len({images[task] for task in FEWSHOTS_TASKS}) == 1
    assert not {images[task] for task in FEWSHOTS_TASKS} & {images[task] for task in SOLVER_TASKS}
    # Every image is pinned by digest and shared by the Agent worker and its worker leases.
    assert all(re.fullmatch(r"[^@]+@sha256:[0-9a-f]{64}", image) for image in images.values())
    for task, config in configs.items():
        assert config["agent"]["worker"]["image"] == images[task]
        assert config["task_setup"]["options"]["overrides"]["lease_images"]["worker"] == images[task]


def test_unbuilt_image_placeholder_is_refused_before_any_lease(tmp_path):
    raw = example(ROOT / "examples/run_configs/iea37_wind_layout_configured.json")
    options = raw["task_setup"]["options"]["evaluation"]["options"]
    options["image"] = options["image"].split("@")[0] + "@sha256:REPLACE_WITH_IEA37_DIGEST"
    evaluation = SolverCheckerEvaluation(**{**options, "evaluator_compute": {"backend": "local", "options": {}}})
    with pytest.raises(ValueError, match="built image digest"):
        evaluation.prepare(SimpleNamespace(sources={"data": tmp_path}))


# Mimics the Few Shots verifier contract: read certificate.json from the given directory and
# print one JSON line with an exact rational score. The real verifiers are standard library only.
FAKE_FEWSHOTS_VERIFIER = '''
import json, sys
from pathlib import Path
try:
    data = json.loads((Path(sys.argv[1]) / "certificate.json").read_text())
    value = data["value"]
except Exception:
    print(json.dumps({"valid": False, "score": None, "canonical_hash": None, "message": "unreadable"}))
    sys.exit(0)
if not isinstance(value, int):
    print(json.dumps({"valid": False, "score": None, "canonical_hash": None, "message": "not an integer"}))
    sys.exit(0)
print(json.dumps({"valid": True, "score": str(value), "canonical_hash": "f" * 64, "message": "ok"}))
'''


def fewshots_instance(root, problem_id, direction, record, baseline):
    """One instance laid out as prepare_source.py writes it."""
    instance = root / problem_id
    (instance / "verify").mkdir(parents=True)
    (instance / "baseline").mkdir()
    (instance / "verify/verify.py").write_text(FAKE_FEWSHOTS_VERIFIER)
    (instance / "baseline/certificate.json").write_text(json.dumps({"value": baseline}))
    (instance / "record.json").write_text(json.dumps({
        "id": problem_id, "slug": "x", "title_en": "x", "direction": direction, "metric_en": "x",
        "record": str(record), "shipped_baseline": str(baseline), "epsilon": "1",
        "epsilon_mode": "absolute", "verifier_timeout_sec": 60, "max_certificate_bytes": 65536}))
    return instance


@posix
def test_fewshots_wrapper_reports_each_problems_own_value_and_direction(tmp_path):
    score = PACKAGES / (FEWSHOTS_TASKS[8] + "/checker/score.py")
    # One problem per task, so each task's metric states that problem's direction.
    low_metric = {"id": "record_gap", "objective": "minimize", "score": "relative_gap",
                  "infeasible_score": 1.0}
    high_metric = {**low_metric, "objective": "maximize"}
    # A minimised problem: the objective is the problem's own value and the record is the
    # reference as published, so beating it by one gives a negative gap.
    low = fewshots_instance(tmp_path / "min", "p009", "min", 2006, 2006)
    out = tmp_path / "out-min"
    out.mkdir()
    (out / "certificate.json").write_text(json.dumps({"value": 2005}))
    report = run_json([sys.executable, str(score), str(low), str(out / "certificate.json")])
    assert report["feasible"] is True and report["objective"] == 2005.0
    assert report["objective_direction"] == "minimize"
    assert report["score_exact"] == "2005" and report["beats_record"] is True
    assert instance_score(report, 2006.0, low_metric) == pytest.approx(-1 / 2006)

    # A maximised problem: nothing is negated anywhere; the checker says which way its
    # objective points and the Host subtracts the other way round.
    high = fewshots_instance(tmp_path / "max", "p003", "max", 35, 35)
    up = tmp_path / "out-max"
    up.mkdir()
    (up / "certificate.json").write_text(json.dumps({"value": 36}))
    report = run_json([sys.executable, str(score), str(high), str(up / "certificate.json")])
    assert report["objective"] == 36.0 and report["objective_direction"] == "maximize"
    assert report["beats_record"] is True
    assert instance_score(report, 35.0, high_metric) == pytest.approx(-1 / 35)

    # Matching the record is not an improvement, and a rejected certificate takes the penalty.
    (up / "certificate.json").write_text(json.dumps({"value": 35}))
    report = run_json([sys.executable, str(score), str(high), str(up / "certificate.json")])
    assert report["beats_record"] is False and instance_score(report, 35.0, high_metric) == 0.0
    (up / "certificate.json").write_text(json.dumps({"value": "nope"}))
    report = run_json([sys.executable, str(score), str(high), str(up / "certificate.json")])
    assert report["feasible"] is False and report["reason"] == "invalid"
    assert instance_score(report, 35.0, high_metric) == 1.0
    assert run_json([sys.executable, str(score), str(high), str(up / "missing.json")])["reason"] == "no_certificate"


@posix
def test_fewshots_baseline_replays_the_shipped_certificate_and_prefers_a_kept_one(tmp_path):
    instance = fewshots_instance(tmp_path / "src", "p009", "min", 2006, 2006)
    solver = tmp_path / "solver"
    shutil.copytree(PACKAGES / (FEWSHOTS_TASKS[8] + "/baseline"), solver)
    out = tmp_path / "out/certificate.json"
    subprocess.run(["sh", str(solver / "run.sh"), str(instance), str(out), "30"], check=True)
    assert json.loads(out.read_text())["value"] == 2006
    # A certificate kept beside the program is served instead: this is the main improvement path.
    (solver / "certificates").mkdir()
    (solver / "certificates/p009.json").write_text(json.dumps({"value": 2004}))
    subprocess.run(["sh", str(solver / "run.sh"), str(instance), str(out), "30"], check=True)
    assert json.loads(out.read_text())["value"] == 2004
    # A search module may refine it, and a search that raises still leaves the starting certificate.
    (solver / "search").mkdir()
    (solver / "search/p009.py").write_text(
        "def improve(problem_id, instance_dir, start, time_limit_s):\n"
        "    return {'value': start['value'] - 1}\n")
    subprocess.run(["sh", str(solver / "run.sh"), str(instance), str(out), "30"], check=True)
    assert json.loads(out.read_text())["value"] == 2003
    (solver / "search/p009.py").write_text(
        "def improve(problem_id, instance_dir, start, time_limit_s):\n"
        "    raise RuntimeError('boom')\n")
    subprocess.run(["sh", str(solver / "run.sh"), str(instance), str(out), "30"], check=True)
    assert json.loads(out.read_text())["value"] == 2004


@pytest.mark.skipif(sys.version_info < (3, 11), reason="prepare_source.py reads problem.toml with tomllib")
def test_fewshots_prepare_source_copies_one_problem_and_takes_the_scoreboard_record(tmp_path):
    # Each Few Shots package prepares its own problem; this one is ta41, whose record stands.
    package = PACKAGES / FEWSHOTS_TASKS[8]
    problem = re.search(r'^PROBLEM = "(.+)"$', (package / "prepare_source.py").read_text(), re.M).group(1)
    repo = tmp_path / "repo"
    directory = repo / "problems" / problem
    (directory / "verify").mkdir(parents=True)
    (directory / "baseline").mkdir()
    (directory / "verify/verify.py").write_text(FAKE_FEWSHOTS_VERIFIER)
    (directory / "baseline/certificate.json").write_text(json.dumps({"value": 2006}))
    (directory / "PROBLEM.md").write_text("# p009")
    (directory / "FEWSHOT.md").write_text("third-party notes that must not be copied")
    (directory / "shots").mkdir()
    (directory / "shots/someone.json").write_text("third-party shot")
    (directory / "problem.toml").write_text(
        'id = "p009"\nslug = "job-shop-ta41"\ntitle_zh = "x"\ntitle_en = "x"\nkind = "certificate"\n'
        'sandbox = false\nmetric_zh = "x"\nmetric_en = "makespan"\ndirection = "min"\n'
        'progress_unit = "x"\nbaseline_score = "2006"\nepsilon = "1"\n'
        'epsilon_mode = "absolute"\nprogress_transform = "linear"\n'
        'verifier_timeout_sec = 60\nmax_certificate_bytes = 65536\n')
    (repo / "data").mkdir()
    # A merged record better than the shipped baseline becomes the reference; a worse one does not.
    (repo / "data/board.json").write_text(json.dumps({"updated_at": "2026-10-27T00:00:00Z", "problems": [
        {"id": "p009", "current": {"score": "2004", "login": "x", "pr": 7}}]}))

    source = tmp_path / "source"
    subprocess.run([sys.executable, str(package / "prepare_source.py"),
                    "--repo", str(repo), "--out", str(source)], check=True, capture_output=True)
    splits = json.loads((source / "splits.json").read_text())
    assert splits == {"dev": ["p009"], "validation": ["p009-f"], "test": ["p009-t"]}
    # The three splits are the same problem under different ids, so no instance is in two splits.
    everything = [name for ids in splits.values() for name in ids]
    assert len(everything) == len(set(everything))
    references = json.loads((source / "references.input.json").read_text())
    # Each record as published, not negated, and taken from the scoreboard when it is better.
    assert references == {"p009": 2004.0, "p009-f": 2004.0, "p009-t": 2004.0}
    assert json.loads((source / "instances/p009-t/record.json").read_text())["record"] == "2004"
    assert json.loads((source / "instances/p009/record.json").read_text())["shipped_baseline"] == "2006"
    # Third-party participant content is deliberately not staged into any lease.
    for name in everything:
        assert (source / "instances" / name / "verify/verify.py").is_file()
        assert (source / "instances" / name / "record.json").is_file()
        assert not (source / "instances" / name / "FEWSHOT.md").exists()
        assert not (source / "instances" / name / "shots").exists()
    assert (source / "checker/score.py").is_file()

    # A scoreboard entry that is worse than the shipped baseline is ignored.
    (repo / "data/board.json").write_text(json.dumps({"updated_at": "2026-10-27T00:00:00Z", "problems": [
        {"id": "p009", "current": {"score": "2010", "login": "x", "pr": 8}}]}))
    again = tmp_path / "source2"
    subprocess.run([sys.executable, str(package / "prepare_source.py"),
                    "--repo", str(repo), "--out", str(again)], check=True, capture_output=True)
    assert json.loads((again / "references.input.json").read_text())["p009"] == 2006.0


@pytest.mark.parametrize("task", FEWSHOTS_TASKS)
def test_each_fewshots_task_is_one_problem_with_its_own_direction(task):
    package = PACKAGES / task
    problem = re.search(r'^PROBLEM = "(.+)"$', (package / "prepare_source.py").read_text(), re.M).group(1)
    assert task == "fewshots_" + problem.replace("-", "_")
    config = example(ROOT / "examples/run_configs" / (task + "_configured.json"))
    evaluation = config["task_setup"]["options"]["evaluation"]["options"]
    # One problem per task, so the task carries its own direction and needs only one shard.
    assert evaluation["metric"]["objective"] in {"minimize", "maximize"}
    # Scored on the problem's own number, named in the problem's own unit. A gap would
    # make our copy of somebody's record part of the result, and a gap of zero reads as
    # a ceiling; three of these tasks showed their Agent exactly that.
    assert evaluation["metric"]["score"] == "objective"
    assert evaluation["metric"]["id"] not in {"record_gap", "relative_gap"} and evaluation["shards"] == 1
    # Infeasible has to be the worse side of the problem's own scale, not 1.0.
    worst = evaluation["metric"]["infeasible_score"]
    assert (worst == 0.0 if evaluation["metric"]["objective"] == "maximize" else worst >= 1000.0)
    assert evaluation["solver"]["output"] == "certificate.json"
    # The user's rule: no lease over four CPUs.
    assert evaluation["solver"]["cpu"] <= 4 and config["agent"]["worker"]["resources"]["cpu"] <= 4
    assert config["task_setup"]["options"]["overrides"]["budget"]["max_cpu_per_lease"] == 4
    # The direction the package documents matches the one the config scores with.
    brief = (package / "agent_protocol.md").read_text()
    expected = "smaller is better" if evaluation["metric"]["objective"] == "minimize" else "larger is better"
    assert expected in brief and evaluation["metric"]["id"] in brief
    assert "gap = (" not in brief, "the probes are not scored on a gap any more"


@pytest.mark.parametrize("task", FEWSHOTS_TASKS)
def test_each_fewshots_agent_may_look_up_where_its_problem_stands(task):
    """An open problem's record moves, and ours moved under one of these runs: its
    Agent built the same 106-gate circuit twice because the task's own record file
    still said 106 when 104 had been published. The Agent reads the literature now,
    and the solver the Host runs is still offline."""
    config = example(ROOT / "examples/run_configs" / (task + "_configured.json"))
    env = config["agent"]["env"]
    assert env["HTTPS_PROXY"] == "REPLACE_WITH_EGRESS_PROXY" and env["https_proxy"] == env["HTTPS_PROXY"]
    assert "REPLACE_WITH_CONTROL_HOST" in env["NO_PROXY"]
    assert config["task_setup"]["options"]["evaluation"]["options"].get("require_offline") is not False
    protocol = (PACKAGES / task / "agent_protocol.md").read_text()
    assert "network access" in protocol and "no network access" not in protocol
