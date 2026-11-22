"""The static AISLE pKa package: checker, prior-only reference, source preparation and image channel."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from multivac_rsi.observations import index_observations, load_package_declaration, sealed_digests, ObservationError
from multivac_rsi.task_package import load_task_package
from test_image_observations import png

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/aisle_pka_estimation_static"
CONFIG = ROOT / "examples/run_configs/aisle_pka_estimation_static_configured.json"
BUFFERS = [("A2", 2.06), ("A3", 3.54), ("A4", 4.00), ("B1", 5.01), ("B5", 6.30), ("B2", 6.86), ("B3", 7.41),
           ("B4", 9.18), ("B6", 10.60)]


def _module(relative, name):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _module("checker/score.py", "pka_checker")


def _instance(tmp_path, reference=(5.0,), threshold=0.2, name="inst"):
    folder = tmp_path / name
    folder.mkdir()
    (folder / "instance.json").write_text(json.dumps({"pka_range": [0.0, 14.0],
                                                      "buffers": [{"buffer_id": b, "pH": p} for b, p in BUFFERS]}))
    if reference is not None:
        (folder / "reference.json").write_text(json.dumps({"pka": list(reference), "threshold": threshold}))
    return folder


def _answer(tmp_path, body):
    path = tmp_path / "answer.json"
    path.write_text(body if isinstance(body, str) else json.dumps(body))
    return path


# -- checker -----------------------------------------------------------------

def test_the_objective_is_the_largest_error_after_sorted_pairing(checker, tmp_path):
    folder = _instance(tmp_path, reference=(8.0, 3.0))
    result = checker.score(str(folder), str(_answer(tmp_path, {"pka": [8.3, 3.1]})))
    assert result["feasible"] is True and result["objective"] == pytest.approx(0.3)
    assert result["passed"] is False and result["pka_prediction"] == [3.1, 8.3]


def test_passing_uses_upstreams_four_decimal_rounding(checker, tmp_path):
    folder = _instance(tmp_path, reference=(5.0,))
    assert checker.score(str(folder), str(_answer(tmp_path, {"pka": [5.20004]})))["passed"] is True
    assert checker.score(str(folder), str(_answer(tmp_path, {"pka": [5.2001]})))["passed"] is False


@pytest.mark.parametrize("body,reason", [
    ({"pka": [5.0, 6.0]}, "count_mismatch"),
    ({"pka": []}, "invalid_answer"),
    ({"pka": [float("nan")]}, "invalid_answer"),
    ({"pka": [True]}, "invalid_answer"),
    ({"pka": [15.0]}, "pka_outside"),
    ({"value": 5}, "invalid_answer"),
    ("not json", "invalid_answer"),
])
def test_an_unpairable_or_malformed_answer_is_infeasible(checker, tmp_path, body, reason):
    result = checker.score(str(_instance(tmp_path)), str(_answer(tmp_path, body)))
    assert result["feasible"] is False and result["objective"] is None and result["reason"].startswith(reason)


def test_a_dev_instance_validates_format_but_has_nothing_to_score_against(checker, tmp_path):
    result = checker.score(str(_instance(tmp_path, reference=None)), str(_answer(tmp_path, {"pka": [5.0]})))
    assert result == {"feasible": False, "objective": None, "reason": "no_reference_in_this_instance",
                      "pka_prediction": [5.0]}


def test_a_missing_answer_file_is_infeasible_and_the_checker_prints_one_json_line(tmp_path):
    folder = _instance(tmp_path)
    out = subprocess.run([sys.executable, "-I", str(PACKAGE / "checker/score.py"), str(folder),
                          str(tmp_path / "absent.json")], capture_output=True, text=True, check=True)
    line, = out.stdout.splitlines()
    assert json.loads(line)["feasible"] is False


def test_the_checker_holds_no_answer():
    text = (PACKAGE / "checker/score.py").read_text()
    assert "5.1" not in text and "REFERENCE_PKA =" not in text


# -- references --------------------------------------------------------------

def test_the_prior_only_reference_answers_the_median_ph_and_is_feasible_but_far(checker, tmp_path):
    folder = _instance(tmp_path, reference=(5.0,))
    output = tmp_path / "out.json"
    subprocess.run(["sh", str(PACKAGE / "baseline/run.sh"), str(folder), str(output), "60"], check=True)
    assert json.loads(output.read_text())["pka"] == [6.3]
    result = checker.score(str(folder), str(output))
    assert result["feasible"] is True and result["objective"] == pytest.approx(1.3)


def test_a_no_op_solver_is_infeasible(checker, tmp_path):
    # A solver that writes nothing leaves no answer file.
    assert checker.score(str(_instance(tmp_path)), str(tmp_path / "never_written.json"))["feasible"] is False


# -- source preparation ------------------------------------------------------

def _clone(tmp_path, reference="5.25", duplicate=False):
    task = tmp_path / "clone/tasks/chemistry/pka-estimation"
    spectra = task / "environment/lab/spectra"
    spectra.mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/lab/config.json").write_text(json.dumps({
        "budget": 10, "total_volume_ul": 200, "indicator_volume_range_ul": [1, 5], "pka_range": [0.0, 14.0],
        "buffers": [{"buffer_id": b, "actual_pH": p} for b, p in BUFFERS]}))
    (task / "tests/test_outputs.py").write_text("REFERENCE_PKA = [%s]\nTHRESHOLD = 0.20\n"
                                                "raise SystemExit('must never run')\n" % reference)
    for index, (buffer, _ph) in enumerate(BUFFERS):
        for volume in range(1, 6):
            seed = 0 if duplicate else index * 10 + volume
            (spectra / ("%s_%duL.png" % (buffer, volume))).write_bytes(png(6, 4, seed=seed))
    return tmp_path / "clone"


def _prepare(clone, out):
    return subprocess.run([sys.executable, "-I", str(PACKAGE / "prepare_source.py"), "--repo", str(clone),
                           "--out", str(out)], capture_output=True, text=True)


def test_prepared_splits_are_disjoint_volumes_and_only_held_out_instances_carry_the_reference(tmp_path):
    out = tmp_path / "source"
    done = _prepare(_clone(tmp_path), out)
    assert done.returncode == 0, done.stderr
    splits = json.loads((out / "splits.json").read_text())
    assert splits == {"dev": ["aisle-pka-1ul", "aisle-pka-2ul"], "validation": ["aisle-pka-4ul", "aisle-pka-5ul"],
                      "test": ["aisle-pka-3ul"]}
    for name in splits["dev"]:
        assert not (out / "instances" / name / "reference.json").exists()
    for name in splits["validation"] + splits["test"]:
        assert json.loads((out / "instances" / name / "reference.json").read_text()) == {"pka": [5.25],
                                                                                          "threshold": 0.2}
    instance = json.loads((out / "instances/aisle-pka-3ul/instance.json").read_text())
    assert [row["buffer_id"] for row in instance["buffers"]] == [b for b, _ in BUFFERS]
    assert all((out / "instances/aisle-pka-3ul" / row["spectrum"]).is_file() for row in instance["buffers"])
    assert (out / "checker/score.py").read_bytes() == (PACKAGE / "checker/score.py").read_bytes()
    # The held-out folders, sealed as the run configuration seals them, share no bytes with the dev split.
    held_out = sealed_digests(out / "instances" / name for name in splits["validation"] + splits["test"])
    dev = sealed_digests(out / "instances" / name for name in splits["dev"])
    assert held_out and dev and not held_out & dev


def test_identical_spectra_under_two_names_stop_preparation(tmp_path):
    done = _prepare(_clone(tmp_path, duplicate=True), tmp_path / "source")
    assert done.returncode != 0 and "identical spectra" in done.stderr


def test_preparation_reads_the_reference_as_text_and_never_runs_the_verifier(tmp_path):
    out = tmp_path / "source"
    assert _prepare(_clone(tmp_path, reference="4.5, 9.75"), out).returncode == 0
    assert json.loads((out / "instances/aisle-pka-5ul/reference.json").read_text())["pka"] == [4.5, 9.75]


# -- the package and its image channel ---------------------------------------

def test_the_package_declares_the_dev_spectra_as_its_image_channel():
    package = load_task_package(PACKAGE)
    declaration = load_package_declaration(package.root, package.host.manifest)
    channel, session = declaration["channels"]
    assert channel["id"] == "dev_spectra" and channel["paths"] == ["dev/instances/*/spectra/*.png"]
    # The evaluated sessions' inline channel is optional, so a solver-program run leaves it out.
    assert session["id"] == "session_spectra" and session["required"] is False
    assert channel["history"]["keep_last"] == 0 and channel["required"] is True


def test_a_staged_dev_split_indexes_and_a_staged_held_out_spectrum_is_refused(tmp_path):
    out = tmp_path / "source"
    assert _prepare(_clone(tmp_path), out).returncode == 0
    declaration = load_package_declaration(PACKAGE, json.loads((PACKAGE / "manifest.json").read_text()))
    stage = tmp_path / "stage"
    for name in ("aisle-pka-1ul", "aisle-pka-2ul"):
        (stage / "dev/instances").mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copytree(out / "instances" / name, stage / "dev/instances" / name)
    sealed = sealed_digests(out / "instances" / name for name in ("aisle-pka-3ul", "aisle-pka-4ul", "aisle-pka-5ul"))
    index = index_observations(stage, declaration, sealed=sealed)
    assert len(index["images"]) == 18
    (stage / "dev/instances/aisle-pka-1ul/spectra/B2.png").write_bytes(
        (out / "instances/aisle-pka-3ul/spectra/B2.png").read_bytes())
    with pytest.raises(ObservationError, match="sealed material"):
        index_observations(stage, declaration, sealed=sealed)


def test_the_run_configuration_seals_every_held_out_instance_and_selects_the_dev_split():
    config = json.loads(CONFIG.read_text())
    options = config["task_setup"]["options"]
    evaluation = options["evaluation"]["options"]
    assert evaluation["agent_split"] == "dev" and evaluation["metric"]["objective"] == "minimize"
    # The reference sits inside each held-out instance; only the checker lease may receive it.
    assert evaluation["checker_only"] == ["reference.json"]
    assert options["agent"]["observations"]["sealed"] == [
        "source:data/instances/aisle-pka-3ul", "source:data/instances/aisle-pka-4ul",
        "source:data/instances/aisle-pka-5ul"]
    assert evaluation["reference_id"] in options["references"]


# -- the self-harness run: DSH must keep its image tool for the Agent and the sessions --

SELF_HARNESS = ROOT / "examples/run_configs/aisle_pka_estimation_self_harness.json"


def _self_harness(file_tools=None, declines=None):
    from site_examples import site_patch
    from multivac_rsi.run_config import RunConfig
    overlay = site_patch(SELF_HARNESS)
    if file_tools is not None:
        overlay.setdefault("agent", {}).setdefault("env", {})["RSI_DSH_FILE_TOOLS"] = file_tools
    if declines is not None:
        overlay.setdefault("observation", {}).setdefault("roles", {}).setdefault(
            "outer_agent", {})["declines"] = list(declines)
    return RunConfig.load(SELF_HARNESS, overlay=overlay)


def test_the_self_harness_run_keeps_the_images_for_its_sessions_and_takes_them_from_its_agent():
    """The 20261119a run's Agent read the spectra itself and submitted no candidate at all.

    Its product is a harness, so what it improves against is how the sessions
    do under it; the images are theirs. image_input stays true on both sides
    because one managed Driver serves both and checked-plan-harness refuses a
    run whose two declarations differ -- the per-role knob is the role's own
    environment, and the Agent declines the package's channel by name.
    """
    raw = json.loads(SELF_HARNESS.read_text())
    session = raw["task_setup"]["options"]["evaluation"]["options"]["session"]["environment"]
    assert raw["agent"]["env"]["RSI_DSH_FILE_TOOLS"] == "shell"
    assert session["RSI_DSH_FILE_TOOLS"] == "shell_with_read"
    assert raw["agent"]["driver"]["image_input"] is True
    assert raw["task_setup"]["options"]["evaluation"]["options"]["image_input"] is True
    assert raw["observation"]["roles"]["outer_agent"]["declines"] == ["dev_spectra"]
    config = _self_harness()
    plan, report = config.observation_preflight(load_task_package(config.package))
    assert plan.channels("outer_agent") == []
    assert report["outer_agent"]["accepts"] == ["text"]
    assert report["outer_agent"]["image_tool_removed_by"].startswith(
        "RSI_DSH_FILE_TOOLS=shell removes DSH's file tools")
    assert report["inner_model"]["accepts"] == ["text", "image"] and report["inner_model"]["engine"] == "dsh"


def test_the_self_harness_run_is_refused_if_it_keeps_the_channel_without_an_image_tool():
    """The declining is what makes the configuration consistent, not a loosened preflight."""
    from multivac_rsi.observation import CapabilityRefusal
    config = _self_harness(declines=[])
    with pytest.raises(CapabilityRefusal, match="RSI_DSH_FILE_TOOLS=shell removes DSH's file tools"):
        config.observation_preflight(load_task_package(config.package))


def test_the_solver_program_run_still_takes_the_dev_spectra_channel():
    """3ba00332 deleted the channel from the package and broke this path for one commit.

    The solver-program Agent writes the code that reads the plots and its
    protocol tells it to look at them, so it keeps both the channel and its
    image tool. The package still marks the channel required, which is what
    makes a text-only pair a refusal rather than a report.
    """
    from site_examples import site_patch
    from multivac_rsi.run_config import RunConfig
    declaration = load_package_declaration(PACKAGE, json.loads((PACKAGE / "manifest.json").read_text()))
    assert declaration["channels"][0]["required"] is True
    raw = json.loads(CONFIG.read_text())
    assert "outer_agent" not in raw["observation"]["roles"]
    assert raw["agent"]["driver"]["image_input"] is True
    assert "RSI_DSH_FILE_TOOLS" not in raw["agent"].get("env", {})
    config = RunConfig.load(CONFIG, overlay=site_patch(CONFIG))
    plan, report = config.observation_preflight(load_task_package(config.package))
    assert [c["id"] for c in plan.channels("outer_agent")] == ["dev_spectra"]
    assert report["outer_agent"]["accepts"] == ["text", "image"]
