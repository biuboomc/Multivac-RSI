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

from test_run_config import setup_config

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


def _upper(tmp_path, lower: Path, patches=None, layers=1):
    """A loadable run config whose evaluation is a layer over ``lower``.

    ``setup_config`` writes a complete run configuration and the package it
    names, which is what the lower-run check now needs on both sides: it loads
    the lower run as a configuration rather than reading two keys off it.
    """
    from multivac_rsi.run_config import RunConfig

    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "configured", "options": {
        "evaluation": {"plugin": "layer", "options": {
            "base_config": str(lower), "layers": [{}] * layers,
            **({"base_patch": patches} if patches is not None else {})}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return RunConfig.load(path)


def _upper_with_inline(tmp_path, lower: dict, patches=None, layers=1, room="upper"):
    """Like ``_upper``, with the lower run inline: the shape a launch produces.

    ``room`` keeps two upper runs in one test apart -- ``setup_config`` writes a
    package directory and will not write it twice.
    """
    from multivac_rsi.run_config import RunConfig

    seat = tmp_path / room
    seat.mkdir(exist_ok=True)
    path, raw = setup_config(seat)
    raw["task_setup"] = {"plugin": "configured", "options": {
        "evaluation": {"plugin": "layer", "options": {
            "base_config": lower, "layers": [{}] * layers,
            **({"base_patch": patches} if patches is not None else {})}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return RunConfig.load(path)


def _complete_lower(tmp_path, name="lower-run", **agent):
    """A lower run that is a whole configuration, not two keys of one."""
    room = tmp_path / name
    room.mkdir()
    path, raw = setup_config(room)
    raw["agent"] = {**raw["agent"], **agent}
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_lower_run_that_cannot_pass_its_own_check_fails_the_layers_check(tmp_path):
    """Everything but two harness settings was first read when the layer launched it.

    The check resolves the lower run already, and refuses a terminal it cannot
    open or a native checkpoint it cannot export. Its task package, its
    evaluation plugin and options, its environment, whether anything in it
    produces the candidate kind its evaluation scores -- all of that waited
    until the layer started the run below, ten minutes into a launch. An engine
    name with a typo in a `base_patch` is the cheapest example there is: the
    patch is read, the name is not.
    """
    lower = _complete_lower(tmp_path)
    config = _upper(tmp_path, lower, patches=[{"agent": {"harness": "no-such-engine"}}])
    with pytest.raises(ValueError, match="the layer's lower run:"):
        config._check_lower_run({})


def test_a_lower_run_that_passes_is_recorded_layer_by_layer(tmp_path):
    """The receipt said which harness the top layer selected and nothing below it.

    An operator who had just configured two layers could not tell from the
    launch summary which engine or which model the lower one would run -- the
    same half the pre-flight could not see either.
    """
    lower = _complete_lower(tmp_path)
    config = _upper(tmp_path, lower)
    findings: dict = {}
    config._check_lower_run(findings)
    layers = findings["layers"]
    assert layers["above_base"] == 1
    assert layers["agent"]["harness"] == "dsh" and layers["lower"]["harness"] == "dsh"
    assert layers["agent"]["model"] == "controller" and layers["lower"]["model"] == "controller"
    assert layers["lower"]["checked"] == "check_plugins"
    # The Agents are compared, not the receipt entries: `checked` is about the
    # check, not about the Agent, and both layers here run the same one.
    assert layers["lower_is_same_agent"] is True
    # A deployment's registry is never printed; the digest answers the question.
    assert layers["agent"]["image"] == "none" and layers["lower"]["image"] == "none"


def test_two_images_and_one_agent_is_one_agent():
    """The layers of every TASR26 run share an Agent and differ in image on purpose.

    The runner image above, the task image derived from it below. Comparing the
    images as part of the Agent reported `lower_is_same_agent: false` for
    `val_tasr26_double_dsh`, where both layers run dsh on one model -- the
    opposite of what the configuration says. Both digests stay in the receipt,
    so a reader who wants that comparison can still make it.

    The receipt is read here directly: a configuration on `local_process` is
    refused worker settings, and giving both sides a `compute_worker` would put
    a transport's whole shape between this test and the two lines it is about.
    """
    from types import SimpleNamespace

    from multivac_rsi.run_config import _layer_receipt

    agent = {"harness": "dsh", "driver": {"model": "one-model", "api_protocol": "chat_completions"}}
    # The receipt also names which layer holds the model service, so the
    # namespace carries the three fields that answer it: this configuration
    # holds no service and shares nothing.
    config = SimpleNamespace(agent=dict(agent),
                             worker={"image": "registry.invalid/runner@sha256:" + "a" * 64},
                             driver_service={}, task_setup_options={},
                             shares_driver_service=False)
    lower = {"agent": {**agent, "worker": {"image": "registry.invalid/task@sha256:" + "b" * 64}}}

    layers = _layer_receipt(config, {"layers": [{}]}, lower)
    assert layers["agent"]["image"] == "sha256:" + "a" * 12
    assert layers["lower"]["image"] == "sha256:" + "b" * 12
    assert layers["lower_is_same_agent"] is True, layers
    # And no registry reaches the receipt: a worker image names a deployment's
    # own, and no output of this platform prints one.
    assert "registry.invalid" not in json.dumps(layers)


def test_a_lower_run_is_checked_as_the_child_a_layer_starts_it_as(tmp_path, monkeypatch):
    """Its budget is carved by the layer, so the package ceiling is not its bound.

    `check` already exempts a configuration that carries `child_control`, which
    the platform writes when the parent starts the child -- after a check. A
    configuration checked *as* a lower run does not have it yet, so without
    this the new check would refuse a lower run for a ceiling that will never
    apply to it, and that refusal would be a wrong answer arriving earlier.
    """
    from multivac_rsi import run_config as module

    asked: list = []
    monkeypatch.setattr("multivac_rsi.task_setups.configured._tighten_only_budget",
                        lambda *args, **kwargs: asked.append(args))
    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "configured", "options": {"overrides": {"budget": {"wall_s": 60}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = module.RunConfig.load(path)

    config.check()
    assert len(asked) == 1, "a run checked on its own is held to the package's ceiling"
    config.check(as_lower_run=True)
    assert len(asked) == 1, "a run checked as a layer's lower run is not"


def test_a_base_config_that_leads_back_to_itself_stops_at_the_cap(tmp_path):
    """A layer whose lower run is itself, which is a loop a check must not follow."""
    from multivac_rsi.run_config import RunConfig

    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "configured", "options": {"evaluation": {"plugin": "layer", "options": {
        "base_config": str(path), "layers": [{}]}}}}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="configurations deep"):
        RunConfig.load(path)._check_lower_run({})


def _bound(path: Path) -> dict:
    """A lower run the way a launch hands it over: inline, with absolute paths.

    ``launch_example.derive_launch`` binds a layered run's lower configuration
    into the configuration it gives the controller, so a controller never sees
    the path the file names.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    for key in ("package", "run_dir"):
        raw[key] = str((path.parent / raw[key]).resolve())
    return raw


def test_an_inline_lower_run_is_checked_too_because_that_is_what_a_launch_gives(tmp_path):
    """The path shape is what the files have; inline is what a controller gets.

    A check written for the path alone was idle on every real launch while
    reading as though it covered them: measured on val_tasr26_double_dsh, whose
    own file names a path, where a lower harness of `no-such-engine` still
    passed `--check-only`.
    """
    lower = _complete_lower(tmp_path)
    config = _upper_with_inline(tmp_path, _bound(lower),
                                patches=[{"agent": {"harness": "no-such-engine"}}])
    with pytest.raises(ValueError, match="the layer's lower run:"):
        config._check_lower_run({})

    # And the same inline run, unbroken, is checked rather than waved through.
    findings: dict = {}
    _upper_with_inline(tmp_path, _bound(lower), room="upper-unbroken")._check_lower_run(findings)
    assert findings["layers"]["lower"]["checked"] == "check_plugins"


def test_an_inline_lower_run_that_needs_its_own_directory_is_not_read_elsewhere(tmp_path):
    """A relative path resolved against the wrong directory refuses for nothing.

    `setup_config` writes `package` and `run_dir` relative, which is what a
    configuration in a repository looks like; only the binding makes them
    absolute. Loading such a run from a temporary directory would look for its
    package where there is none, and that refusal would name a path the
    operator never wrote.
    """
    lower = _complete_lower(tmp_path)
    relative = json.loads(lower.read_text(encoding="utf-8"))
    assert relative["package"] == "package", "the premise: it is relative"
    findings: dict = {}
    _upper_with_inline(tmp_path, relative)._check_lower_run(findings)
    assert findings["layers"]["lower"]["checked"] == "resolved only: package, run_dir is relative"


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
