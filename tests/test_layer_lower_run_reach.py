"""The layer's lower-run check reaches the shape every layered configuration uses.

The check exists because a layered run whose lower config could not open a
terminal failed at its first turn, ten minutes into the launch
(v02ocpi-layered-pi-20261114a). It accepted an inline lower run only, and the
test that covered it passed an inline one -- while every layered configuration
in this repository, that incident's included, names its lower run by path. So
the check was green and idle at the same time, which is the failure this file
is about: a check whose only test uses a shape production never produces.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "examples/run_configs"
# OpenCode and Pi drive their CLI through a terminal; dsh does not.
TERMINAL_HARNESS = "opencode"


def _lower(tmp_path, name="lower.json", harness="dsh", options=None) -> Path:
    """A lower run on rjob, written to disk the way a layered config names one."""
    path = tmp_path / name
    path.write_text(json.dumps({
        "agent": {"harness": harness, "transport": "compute_worker"},
        "compute": {"backend": "rjob", "options": dict(options or {"job_prefix": "x"})},
    }), encoding="utf-8")
    return path


def _options(base, patches=None) -> dict:
    return {"evaluation": {"plugin": "layer", "options": {
        "base_config": str(base), **({"base_patch": patches} if patches is not None else {})}}}


def test_a_lower_run_named_by_path_is_read(tmp_path):
    """The real shape: the lower run is a file, and its refusal must still happen."""
    from multivac_rsi.run_config import _check_layer_lower_runs

    path = _lower(tmp_path, harness=TERMINAL_HARNESS)
    with pytest.raises(ValueError, match="lower run.*pseudo_terminal_devices"):
        _check_layer_lower_runs(_options(path))
    # Granted, the same lower run passes: the check reads the file, not the name.
    granted = _lower(tmp_path, "granted.json", harness=TERMINAL_HARNESS,
                     options={"job_prefix": "x", "pseudo_terminal_devices": True})
    _check_layer_lower_runs(_options(granted))


def test_a_patch_that_is_itself_a_file_is_read(tmp_path):
    """``base_patch`` may name files (layered_gpqa does), and a patch decides this."""
    from multivac_rsi.run_config import _check_layer_lower_runs

    path = _lower(tmp_path)
    patch = tmp_path / "patch.json"
    patch.write_text(json.dumps({"agent": {"harness": TERMINAL_HARNESS}}), encoding="utf-8")
    with pytest.raises(ValueError, match="lower run.*pseudo_terminal_devices"):
        _check_layer_lower_runs(_options(path, [str(patch)]))
    grant = tmp_path / "grant.json"
    grant.write_text(json.dumps({"compute": {"options": {"pseudo_terminal_devices": True}}}), encoding="utf-8")
    _check_layer_lower_runs(_options(path, [str(patch), str(grant)]))


def test_a_lower_run_nobody_can_read_is_refused_before_the_launch(tmp_path):
    """Absent and relative are both launches that fail later; the plugin's wording says so."""
    from multivac_rsi.run_config import _check_layer_lower_runs

    with pytest.raises(ValueError, match="base_config must be an absolute path"):
        _check_layer_lower_runs(_options(tmp_path / "absent.json"))
    with pytest.raises(ValueError, match="base_config must be an absolute path"):
        _check_layer_lower_runs({"evaluation": {"plugin": "layer",
                                                "options": {"base_config": "relative.json"}}})


def test_an_inline_lower_run_is_still_read(tmp_path):
    """The shape the old check accepted keeps working -- this is a widening."""
    from multivac_rsi.run_config import _check_layer_lower_runs

    base = {"agent": {"harness": "dsh", "transport": "compute_worker"},
            "compute": {"backend": "rjob", "options": {"job_prefix": "x"}}}
    options = {"evaluation": {"plugin": "layer", "options": {
        "base_config": base, "base_patch": [{"agent": {"harness": TERMINAL_HARNESS}}]}}}
    with pytest.raises(ValueError, match="lower run.*pseudo_terminal_devices"):
        _check_layer_lower_runs(options)


def _layered_examples() -> list[Path]:
    found = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        setup = ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
        if setup.get("plugin") == "layer":
            found.append(path)
    return found


def test_every_layered_example_has_a_lower_run_this_check_can_read():
    """The measurement that found the gap, kept as a test: 0 of 23 became 23 of 23.

    Loading each example the way a launch does is what makes this real -- the
    path is a ``{config_dir}`` placeholder in the file and an absolute path only
    after the loader expands it. A new layered configuration whose lower run
    this check cannot read reddens here instead of passing a silent check.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from site_examples import site_patch

    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig, _check_layer_lower_runs
    from multivac_rsi.task_evaluations.layer import lower_run_preview

    examples = _layered_examples()
    assert len(examples) >= 20, "the guard would be vacuous without the layered examples"
    for path in examples:
        config = RunConfig.load(path, overlay=site_patch(path))
        # Exactly what ``check()`` passes it, frozen options thawed and all.
        options = thaw_json(config.task_setup_options or {})
        _check_layer_lower_runs(options)
        settings = ((options.get("evaluation") or {}).get("options") or {})
        lower = lower_run_preview(settings.get("base_config"), settings.get("base_patch"))
        assert isinstance(lower, dict) and lower.get("agent"), path.name


def test_the_preview_reads_a_lower_run_out_of_a_loaded_configs_frozen_options(tmp_path):
    """A loaded config's options are a tuple of mappingproxy, not a list of dict.

    ``check()`` thaws them, so production never meets the frozen shape here --
    but a caller reading a live run's config does, and testing for ``list``
    alone wrapped the whole tuple as a single patch and refused it.
    """
    from multivac_rsi.config_snapshot import freeze_json
    from multivac_rsi.task_evaluations.layer import lower_run_preview

    path = _lower(tmp_path)
    frozen = freeze_json({"base_config": str(path),
                          "base_patch": [{"agent": {"harness": TERMINAL_HARNESS}}]})
    lower = lower_run_preview(frozen["base_config"], frozen["base_patch"])
    assert lower["agent"]["harness"] == TERMINAL_HARNESS
