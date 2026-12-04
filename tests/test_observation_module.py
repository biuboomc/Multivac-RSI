"""The observation module (O1): roles, the run's observation section, the capability preflight, records.

The golden index at tests/fixtures/observation/pka_dev_index.json was written
by the single-module ``multivac_rsi/observations.py`` at 59fabb00, from the stage
:func:`pka_dev_stage` builds; the module package must write the same bytes.
"""
import importlib.util
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.observation import (INDEX_PATH, INNER_MODEL, OUTER_AGENT, CapabilityRefusal, EngineCapability,
                                 ModelCapability, ObservationError, RoleBinding, check_binding, index_observations,
                                 load_declaration, load_package_declaration, parse_driver_models,
                                 parse_run_section, preflight, refuse_sealed_stage, resolve_plan, sealed_digests)
from multivac_rsi.observation.channels import apply_run_overrides
from multivac_rsi.run_config import RunConfig, main as run_config_main
from multivac_rsi.task_package import load_task_package
from test_run_config import setup_config

ROOT = Path(__file__).resolve().parents[1]
PKA = ROOT / "examples/task_packages/aisle_pka_estimation_static"
OSWORLD = ROOT / "examples/task_packages/osworld_harness"
GOLDEN = ROOT / "tests/fixtures/observation/pka_dev_index.json"
BUFFERS = ["A2", "A3", "A4", "B1", "B5", "B2", "B3", "B4", "B6"]


def png(width=4, height=3, seed=0):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def pka_dev_stage(root):
    """Two dev instances of nine spectra each: the pKa package's channel at its max_images."""
    stage = root / "pka_stage"
    for n, inst in enumerate(("aisle-pka-1ul", "aisle-pka-2ul")):
        folder = stage / "dev/instances" / inst
        (folder / "spectra").mkdir(parents=True)
        (folder / "instance.json").write_text(json.dumps({"instance": inst}))
        for k, buf in enumerate(BUFFERS):
            (folder / "spectra" / (buf + ".png")).write_bytes(png(40 + k, 30 + n, seed=9 * n + k))
    held = root / "pka_held"
    held.mkdir()
    (held / "A2.png").write_bytes(png(41, 31, seed=200))
    return stage, held


#: The solver-program pKa run leaves the optional evaluated-session channel out.
PKA_SOLVER_OBSERVATION = {"roles": {"inner_model": {"channels": [], "visible": []}}}


def pka_declaration():
    package = load_task_package(PKA)
    return load_package_declaration(PKA, package.host.manifest)


def osworld_declaration():
    package = load_task_package(OSWORLD)
    return load_package_declaration(OSWORLD, package.host.manifest)


# -- no behaviour change -------------------------------------------------------

def test_the_pka_dev_stage_index_is_byte_for_byte_the_one_the_old_module_wrote(tmp_path):
    stage, held = pka_dev_stage(tmp_path)
    plan = resolve_plan(pka_declaration())
    index_observations(stage, plan.role_declaration(OUTER_AGENT), sealed=sealed_digests([held]),
                       hidden=plan.hidden_workspace_sources(OUTER_AGENT))
    assert (stage / INDEX_PATH).read_text(encoding="utf-8") == GOLDEN.read_text(encoding="utf-8")


def test_the_compatibility_name_still_indexes_the_same_stage(tmp_path):
    from multivac_rsi import observations as legacy
    stage, held = pka_dev_stage(tmp_path)
    declared = legacy.apply_run_overrides(legacy.load_package_declaration(PKA, load_task_package(PKA).host.manifest),
                                          {})
    legacy.index_observations(stage, declared, sealed=legacy.sealed_digests([held]))
    assert (stage / INDEX_PATH).read_text(encoding="utf-8") == GOLDEN.read_text(encoding="utf-8")


def test_a_v1_declaration_means_one_outer_agent_channel_with_its_implied_source():
    declared = pka_declaration()
    # The package also declares an inner_model session channel over a declared source; the
    # v1-style workspace channel is the one whose source is implied.
    channel, = [item for item in declared["channels"] if item["delivery"] == "workspace_file"]
    assert channel["role"] == OUTER_AGENT and channel["transform"] == {"plugin": "identity", "options": {}}
    source, = [item for item in declared["sources"] if item["origin"] == "workspace_files"]
    assert source == {"id": "dev_spectra", "modality": "image", "origin": "workspace_files",
                      "visible_to": [OUTER_AGENT], "paths": channel["paths"], "description": channel["description"]}


# -- the OSWorld inner-model declaration -----------------------------------------

def test_osworld_declares_what_its_model_under_test_sees_and_the_agent_gets_no_index(tmp_path):
    plan = resolve_plan(osworld_declaration())
    assert ([c["id"] for c in plan.channels(OUTER_AGENT)] == ["practice_videos"]
            and [c["id"] for c in plan.channels(INNER_MODEL)] == ["screen"])
    assert plan.visible(INNER_MODEL) == ["screenshot", "a11y_tree"] and plan.visible(OUTER_AGENT) == ["practice_videos"]
    assert plan.feeds_evaluation() and plan.receipt_stamp()["digest"] == plan.digest


def test_the_osworld_adapter_still_sends_one_png_per_step_as_its_declaration_says(monkeypatch):
    spec = importlib.util.spec_from_file_location("osworld_unit_loop", OSWORLD / "adapters/unit_loop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sent = {}

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"action":"wait"}'}}]}).encode()

    class Opener:
        def open(self, request, timeout):
            sent["body"] = json.loads(request.data)
            return Reply()

    monkeypatch.setattr(module, "build_opener", lambda *handlers: Opener())
    module.request_action({"model": "m", "base_url": "http://127.0.0.1:1/v1", "api_key": "k"}, harness="h",
                          instruction="do", screenshot=png(), recent_actions=[], max_tokens=16, width=4, height=3,
                          timeout_s=1)
    images = [part for message in sent["body"]["messages"] if isinstance(message["content"], list)
              for part in message["content"] if part["type"] == "image_url"]
    screen, = [c for c in osworld_declaration()["channels"] if c["id"] == "screen"]
    assert len(images) == screen["max_images"] == 1
    assert images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert screen["media_types"] == ["image/png"]


# -- declaration shapes ------------------------------------------------------------

def _inner(**override):
    raw = {"schema_version": "multivac_rsi.observations.v1",
           "sources": [{"id": "shot", "modality": "image", "origin": "environment_step",
                        "visible_to": ["inner_model"]}],
           "channels": [{"id": "screen", "role": "inner_model", "modality": "image", "delivery": "step_request",
                         "sources": ["shot"], "media_types": ["image/png"], "max_images": 1,
                         "max_bytes_per_image": 1024}]}
    raw["channels"][0].update(override)
    return raw


@pytest.mark.parametrize("override,message", [
    ({"delivery": "workspace_file"}, "delivers to outer_agent, not to inner_model"),
    ({"role": "outer_agent"}, "delivers to inner_model, not to outer_agent"),
    ({"sources": ["nowhere"]}, "undeclared source"),
    ({"paths": ["x/*.png"]}, "names declared sources, not paths"),
    ({"transform": {"agent_script": "digitize.py"}}, "is not declared in a package.*define_channel"),
    ({"transform": {"plugin": "keyframes"}}, "not run by this version"),
    ({"role": "critic"}, "role must be one of"),
])
def test_a_channel_must_suit_its_role_delivery_and_sources(override, message):
    with pytest.raises(ObservationError, match=message):
        load_declaration(_inner(**override))


@pytest.mark.parametrize("source,message", [
    ({"origin": "rollout_recording"}, "reserved"),
    ({"modality": "smell"}, "modality must be one of"),
    ({"visible_to": []}, "non-empty list of roles"),
    ({"visible_to": ["outer_agent"]}, "not visible to inner_model"),
])
def test_a_source_declares_a_known_origin_modality_and_visibility(source, message):
    raw = _inner()
    raw["sources"][0].update(source)
    with pytest.raises(ObservationError, match=message):
        load_declaration(raw)


def test_a_text_source_may_be_declared_but_no_channel_delivers_it_yet():
    raw = _inner()
    raw["sources"].append({"id": "tree", "modality": "text", "origin": "environment_step",
                           "visible_to": ["inner_model"]})
    assert len(load_declaration(raw)["sources"]) == 2
    raw["channels"][0]["sources"] = ["tree"]
    with pytest.raises(ObservationError, match="has modality text, expected image"):
        load_declaration(raw)


# -- the run's observation section --------------------------------------------------

def _two_outer():
    return load_declaration({"schema_version": "multivac_rsi.observations.v1", "channels": [
        {"id": "spectra", "modality": "image", "delivery": "workspace_file", "media_types": ["image/png"],
         "paths": ["dev/*.png"], "max_images": 4, "max_bytes_per_image": 4096},
        {"id": "screen", "modality": "image", "delivery": "workspace_file", "media_types": ["image/png"],
         "paths": ["observations/screen/*.png"], "max_images": 3, "max_bytes_per_image": 4096,
         "history": {"keep_last": 1, "max_keep_last": 3}, "required": False}]})


def test_the_package_gives_the_defaults_and_a_run_narrows_inside_them():
    declared = _two_outer()
    default = resolve_plan(declared)
    assert [c["id"] for c in default.channels(OUTER_AGENT)] == ["spectra", "screen"]
    assert default.visible(OUTER_AGENT) == ["spectra", "screen"]
    chosen = resolve_plan(declared, parse_run_section(
        {"roles": {"outer_agent": {"channels": {"spectra": {}}, "visible": ["spectra"]}}}))
    assert [c["id"] for c in chosen.channels(OUTER_AGENT)] == ["spectra"]
    assert chosen.hidden_workspace_sources(OUTER_AGENT) == [("screen", ["observations/screen/*.png"])]
    assert chosen.digest != default.digest


def test_the_run_section_and_the_task_setup_spelling_choose_history_the_same_way():
    declared = _two_outer()
    new = resolve_plan(declared, parse_run_section({"roles": {"outer_agent": {"channels": {
        "spectra": {}, "screen": {"keep_last": 3}}}}}))
    old = resolve_plan(declared, legacy={"history": {"screen": 3}})
    assert new.digest == old.digest
    assert new.role_declaration()["channels"] == apply_run_overrides(declared, {"history": {"screen": 3}})["channels"]
    with pytest.raises(ObservationError, match="history set twice"):
        resolve_plan(declared, parse_run_section({"roles": {"outer_agent": {"channels": {
            "spectra": {}, "screen": {"keep_last": 2}}}}}), legacy={"history": {"screen": 3}})


@pytest.mark.parametrize("section,message", [
    ({"roles": {"outer_agent": {"channels": ["screen"]}}}, "leaves out spectra, which the task package marks required"),
    ({"roles": {"outer_agent": {"channels": ["spectra", "other"]}}}, "does not declare"),
    ({"roles": {"inner_model": {"channels": ["spectra"]}}}, "a channel of outer_agent"),
    ({"roles": {"outer_agent": {"visible": ["screen"]}}}, "reads source spectra, which is outside"),
    ({"roles": {"outer_agent": {"channels": {"spectra": {}, "screen": {"keep_last": 4}}}}}, "1..3"),
])
def test_a_run_cannot_reach_past_the_package(section, message):
    with pytest.raises(ObservationError, match=message):
        resolve_plan(_two_outer(), parse_run_section(section))


def test_a_run_cannot_widen_a_role_past_the_package_ceiling():
    with pytest.raises(ObservationError, match="does not let outer_agent read"):
        resolve_plan(osworld_declaration(), parse_run_section({"roles": {"outer_agent": {"visible": ["screenshot"]}}}))


@pytest.mark.parametrize("section,message", [
    ({"roles": {"critic": {}}}, "the roles are outer_agent, inner_model"),
    ({"channels": []}, "unknown fields: channels"),
    ({"roles": {"outer_agent": {"channels": {"spectra": {"max_images": 2}}}}}, "is {keep_last"),
    ({"roles": {"outer_agent": {"visible": "spectra"}}}, "lists distinct"),
    ({"driver_models": {"claude-*": {"rejects": ["chat_completions.system"]}}}, "<protocol>.<feature>"),
])
def test_a_malformed_run_section_is_refused_with_its_path(section, message):
    with pytest.raises(ObservationError, match=message):
        parse_run_section(section)


def test_choosing_channels_for_a_package_that_declares_none_is_refused():
    with pytest.raises(ObservationError, match="declares no observations"):
        resolve_plan(None, parse_run_section({"roles": {"outer_agent": {"channels": ["x"]}}}))
    assert not resolve_plan(None, parse_run_section({"driver_models": {}})).declared


def test_a_staged_file_of_a_source_outside_the_visible_set_is_refused(tmp_path):
    stage = tmp_path / "stage"
    (stage / "dev").mkdir(parents=True)
    (stage / "dev/a.png").write_bytes(png())
    (stage / "observations/screen").mkdir(parents=True)
    (stage / "observations/screen/00000001.png").write_bytes(png(seed=3))
    plan = resolve_plan(_two_outer(), parse_run_section(
        {"roles": {"outer_agent": {"channels": ["spectra"], "visible": ["spectra"]}}}))
    with pytest.raises(ObservationError, match="belongs to source screen outside the outer_agent visible set"):
        index_observations(stage, plan.role_declaration(), hidden=plan.hidden_workspace_sources())


def test_a_role_may_decline_a_declared_channel_and_the_plan_records_it():
    """Leaving a required channel out of ``channels`` stays refused; declining it by name does not.

    One task package serves two runs here: the solver-program run needs the dev
    spectra and the harness self-improvement run must not have them, and the
    package cannot mark the channel required for one and optional for the
    other.
    """
    declared = pka_declaration()
    plain = resolve_plan(declared)
    assert [c["id"] for c in plain.channels(OUTER_AGENT)] == ["dev_spectra"]
    assert "declines" not in plain.resolved["roles"][OUTER_AGENT]

    section = parse_run_section({"roles": {"outer_agent": {"declines": ["dev_spectra"]}}})
    plan = resolve_plan(declared, section)
    assert plan.channels(OUTER_AGENT) == []
    assert plan.resolved["roles"][OUTER_AGENT]["declines"] == ["dev_spectra"]
    assert plan.digest != plain.digest
    # The package still marks it required, so a run that only omits it is refused.
    with pytest.raises(ObservationError, match="leaves out dev_spectra, which the task package marks required"):
        resolve_plan(declared, parse_run_section({"roles": {"outer_agent": {"channels": []}}}))


@pytest.mark.parametrize("section, message", [
    ({"roles": {"outer_agent": {"declines": ["nothing_like_it"]}}},
     "observation.roles.outer_agent.declines names nothing_like_it, which the task package does not declare"),
    ({"roles": {"outer_agent": {"declines": ["session_spectra"]}}},
     "observation.roles.outer_agent.declines names session_spectra, a channel of inner_model"),
    ({"roles": {"outer_agent": {"channels": ["dev_spectra"], "declines": ["dev_spectra"]}}},
     "observation.roles.outer_agent names dev_spectra in both channels and declines"),
])
def test_declining_is_checked_against_the_package_like_a_pick(section, message):
    with pytest.raises(ObservationError) as refused:
        resolve_plan(pka_declaration(), parse_run_section(section))
    assert refused.value.args[0] == message


def test_declines_must_be_a_list_of_ids():
    with pytest.raises(ObservationError, match=r"observation\.roles\.outer_agent\.declines lists distinct"):
        parse_run_section({"roles": {"outer_agent": {"declines": "dev_spectra"}}})


def test_sealed_bytes_are_refused_in_a_stage_no_channel_indexes(tmp_path):
    """A role with no channel never reaches index_observations, and the sealed check is not the index's.

    Both pKa configurations declare the held-out instance directories sealed,
    and the harness self-improvement run declines its only channel, so without
    this the declaration would quietly do nothing for that run.
    """
    held = tmp_path / "held"
    (held / "spectra").mkdir(parents=True)
    (held / "spectra/B2.png").write_bytes(png(seed=99))
    sealed = sealed_digests([held])
    stage = tmp_path / "stage"
    (stage / "practice/instances/p1").mkdir(parents=True)
    (stage / "practice/instances/p1/instance.json").write_text("{}", encoding="utf-8")
    assert refuse_sealed_stage(stage, sealed) == len(sealed)
    (stage / "practice/instances/p1/leaked.png").write_bytes(png(seed=99))
    with pytest.raises(ObservationError, match="holds sealed material: practice/instances/p1/leaked.png"):
        refuse_sealed_stage(stage, sealed)


def _no_channel_setup(sealed_dir, plan=None):
    """A ConfiguredTaskSetup stub whose Agent has no channel and whose run sealed one directory."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    if plan is None:
        plan = resolve_plan(pka_declaration(),
                            parse_run_section({"roles": {"outer_agent": {"declines": ["dev_spectra"]}}}))
    assert not plan.channels(OUTER_AGENT)
    setup = SimpleNamespace(observation_plan=plan,
                            agent_config={"observations": {"sealed": ["source:held"]}},
                            _resolve=lambda ref: sealed_dir)
    return ConfiguredTaskSetup._index_observations, setup


def test_the_sealed_sweep_runs_on_a_stage_the_agent_has_no_channel_in(tmp_path):
    """The wiring, not the sweep: _index_observations must sweep, and say that it did.

    This is the pKa harness run's own shape -- its Agent declines the only
    channel it was offered -- so the early return is the path that run takes.
    """
    held = tmp_path / "held/instances/h1"
    (held / "spectra").mkdir(parents=True)
    (held / "spectra/B2.png").write_bytes(png(seed=99))
    index, setup = _no_channel_setup(tmp_path / "held")
    package = load_task_package(PKA)
    stage = tmp_path / "stage"
    (stage / "practice/instances/p1").mkdir(parents=True)
    (stage / "practice/instances/p1/instance.json").write_text("{}", encoding="utf-8")
    # The fact the channel branch records, recorded by this branch too: the
    # count is how an audit tells a swept stage from an unswept one.
    assert index(setup, package, stage) == ({"sealed_files_checked": 1}, False)
    (stage / "practice/instances/p1/B2.png").write_bytes(png(seed=99))
    with pytest.raises(ObservationError, match="holds sealed material: practice/instances/p1/B2.png"):
        index(setup, package, stage)


def test_an_agent_with_no_channel_is_not_told_it_may_derive_observations(tmp_path, monkeypatch):
    """The sealed-sweep fact is not permission to describe channels the Agent has none of.

    b0299d25 made the no-channel branch return a fact instead of None, and
    prepare_agent decided the derived-observation brief line on "a fact came
    back". That put the line in front of the one Agent shape the branch exists
    for: the pKa harness run, which declines its only channel.
    """
    from multivac_rsi.observation.derived import brief_line
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    index, setup = _no_channel_setup(tmp_path / "held")
    (tmp_path / "held/instances/h1/spectra").mkdir(parents=True)
    (tmp_path / "held/instances/h1/spectra/B2.png").write_bytes(png(seed=99))
    stage = tmp_path / "stage"
    stage.mkdir()
    fact, observes = index(setup, load_task_package(PKA), stage)
    assert fact == {"sealed_files_checked": 1} and observes is False
    # What prepare_agent appends on, and what it would have appended.
    assert brief_line().strip()



def test_nothing_sealed_means_nothing_to_sweep(tmp_path):
    (tmp_path / "stage").mkdir()
    assert refuse_sealed_stage(tmp_path / "stage", frozenset()) == 0


def test_the_digest_follows_what_is_perceived_not_who_receives_it():
    declared = _two_outer()
    a = resolve_plan(declared, parse_run_section({"driver_models": {"m*": {"rejects": ["messages.tool_role"]}}}))
    assert a.digest == resolve_plan(declared).digest
    assert resolve_plan(declared, sealed=["source:data/held"]).digest != a.digest


# -- capability matrix and preflight -------------------------------------------------

def _binding(engine="dsh", modalities=("text", "image"), model="text-model", protocol="chat_completions",
             image_input=False, driver_models=None):
    driver = SimpleNamespace(model=model, api_protocol=protocol, image_input=image_input)
    return RoleBinding(OUTER_AGENT, EngineCapability(engine, modalities, ("system_message", "tool_role")),
                       ModelCapability.of(driver, driver_models or {}))


def test_a_required_image_channel_and_a_text_only_model_are_refused_naming_all_three():
    plan = resolve_plan(pka_declaration())
    with pytest.raises(CapabilityRefusal) as refused:
        check_binding(_binding(model="deepseek-v4.1-flash"), plan.channels(OUTER_AGENT))
    message = refused.value.public_message
    assert message.startswith("observation preflight: role outer_agent cannot receive required channel "
                              "dev_spectra (image): engine dsh accepts text, image; model deepseek-v4.1-flash "
                              "over chat_completions accepts text (its driver does not declare image_input")
    assert refused.value.engine == "dsh" and refused.value.channel == "dev_spectra"


def test_an_engine_without_an_image_tool_is_named_as_the_missing_half():
    plan = resolve_plan(pka_declaration())
    with pytest.raises(CapabilityRefusal, match=r"engine textonly accepts text \(it has no tool that shows"):
        check_binding(_binding(engine="textonly", modalities=("text",), image_input=True), plan.channels(OUTER_AGENT))


def test_a_vision_pair_receives_it_and_an_optional_channel_is_only_reported():
    plan = resolve_plan(pka_declaration())
    report = check_binding(_binding(engine="claude-code", model="vision", protocol="messages", image_input=True),
                           plan.channels(OUTER_AGENT))
    assert report["accepts"] == ["text", "image"] and report["unreceivable_optional"] == []
    optional = resolve_plan(_two_outer(), parse_run_section({"roles": {"outer_agent": {"channels": ["spectra"]}}}))
    optional_channels = [dict(c, required=False) for c in optional.channels(OUTER_AGENT)]
    assert check_binding(_binding(), optional_channels)["unreceivable_optional"] == ["spectra"]


GATEWAY = {"claude-*-official": {"rejects": ["chat_completions.system_message"]},
           "claude-*-awsb": {"rejects": ["chat_completions.system_message"]}}


@pytest.mark.parametrize("engine,protocol,refused", [("pi", "chat_completions", True), ("opencode", "chat_completions", True),
                                                     ("dsh", "chat_completions", True), ("claude-code", "messages", False)])
def test_a_gateway_that_refuses_system_messages_on_chat_completions_refuses_those_engines_only(engine, protocol, refused):
    binding = _binding(engine=engine, model="claude-opus-5-5-official", protocol=protocol, image_input=True,
                       driver_models=parse_driver_models(GATEWAY))
    if refused:
        with pytest.raises(CapabilityRefusal, match="engine %s sends system message over chat_completions, and model "
                                                    "claude-opus-5-5-official rejects chat_completions.system_message"
                                                    % engine):
            check_binding(binding, [])
    else:
        assert check_binding(binding, [])["checked"] is True


def test_the_inner_role_is_recorded_unchecked_until_its_plugin_binds_a_model():
    report = preflight(resolve_plan(osworld_declaration()), {OUTER_AGENT: _binding()})
    assert report[INNER_MODEL]["checked"] is False and report[OUTER_AGENT]["checked"] is True


def test_engines_declare_their_modalities_from_their_image_tool():
    from multivac_rsi.harness_engine import harness_engines
    engines = harness_engines()
    for name in ("claude-code", "codex", "dsh", "opencode", "pi"):
        assert engines[name].observation_modalities == ("text", "image"), name
        assert engines[name].requirements()["observation"]["request_features"] == ["system_message", "tool_role"]


# -- through the run configuration ------------------------------------------------------

def _declared_run(tmp_path, *, observation=None, image_input=False, declaration=None):
    path, raw = setup_config(tmp_path)
    package = tmp_path / "package"
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["observations"] = "observations.json"
    (package / "manifest.json").write_text(json.dumps(manifest))
    (package / "observations.json").write_text(json.dumps(declaration or {
        "schema_version": "multivac_rsi.observations.v1", "channels": [
            {"id": "spectra", "modality": "image", "delivery": "workspace_file", "media_types": ["image/png"],
             "paths": ["dev/*.png"], "max_images": 4, "max_bytes_per_image": 4096}]}))
    if image_input:
        raw["agent"]["driver"]["image_input"] = True
    if observation is not None:
        raw["observation"] = observation
    path.write_text(json.dumps(raw))
    return path


def test_the_static_check_refuses_a_run_whose_agent_cannot_see_its_required_channel(tmp_path, capsys):
    path = _declared_run(tmp_path)
    with pytest.raises(CapabilityRefusal, match="required channel spectra"):
        RunConfig.load(path).check()
    assert run_config_main([str(path), "--check"]) == 2
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["ok"] is False and printed["refusal"].startswith(
        "observation preflight: role outer_agent cannot receive required channel spectra (image): ")
    assert "model controller over chat_completions accepts text (its driver does not declare" in printed["refusal"]


def test_a_run_that_declares_image_input_passes_and_reports_its_digest(tmp_path, capsys):
    path = _declared_run(tmp_path, image_input=True, observation={"roles": {"outer_agent": {"channels": ["spectra"]}}})
    config = RunConfig.load(path)
    assert config.to_dict()["observation"] == {"roles": {"outer_agent": {"channels": {"spectra": {}}}}}
    plan, report = config.observation_preflight(config.check())
    assert report[OUTER_AGENT]["accepts"] == ["text", "image"]
    assert run_config_main([str(path), "--check"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["observation_digest"] == plan.digest


def test_a_run_section_naming_an_undeclared_channel_does_not_load_its_check(tmp_path):
    path = _declared_run(tmp_path, image_input=True, observation={"roles": {"outer_agent": {"channels": ["other"]}}})
    with pytest.raises(ObservationError, match="does not declare"):
        RunConfig.load(path).check()


def test_driver_model_declarations_in_the_run_refuse_the_engine_they_name(tmp_path):
    path = _declared_run(tmp_path, image_input=True, observation={"driver_models": {
        "control*": {"rejects": ["chat_completions.tool_role"], "note": "this gateway has no tool role"}}})
    with pytest.raises(CapabilityRefusal, match="engine dsh sends tool role over chat_completions"):
        RunConfig.load(path).check()


def test_a_config_without_any_declaration_checks_exactly_as_before(tmp_path, capsys):
    path, _raw = setup_config(tmp_path)
    assert run_config_main([str(path), "--check"]) == 0
    assert "observation_digest" not in json.loads(capsys.readouterr().out.strip().splitlines()[-1])


# -- the site profile and the launcher --------------------------------------------------

def _launcher():
    spec = importlib.util.spec_from_file_location("launch_example_obs", ROOT / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_site_profile_carries_gateway_facts_and_the_launch_copies_them(tmp_path):
    from test_launch_example import site
    module = _launcher()
    profile = {**site(tmp_path), "driver_models": GATEWAY}
    written = tmp_path / "site.json"
    written.write_text(json.dumps(profile))
    assert module.load_site(written)["driver_models"] == GATEWAY
    config = module.derive_launch(profile, ROOT, "aisle_pka_estimation_static_configured", "run-o")
    assert config["observation"] == {**PKA_SOLVER_OBSERVATION, "driver_models": parse_driver_models(GATEWAY)}
    written.write_text(json.dumps({**profile, "driver_models": {"m": {"rejects": ["nope"]}}}))
    with pytest.raises(ObservationError, match="site driver_models"):
        module.load_site(written)


def test_without_site_facts_a_launch_binds_the_example_as_before(tmp_path):
    from test_launch_example import site
    config = _launcher().derive_launch(site(tmp_path), ROOT, "aisle_pka_estimation_static_configured", "run-o")
    assert config["observation"] == PKA_SOLVER_OBSERVATION


@pytest.mark.parametrize("example", ["aisle_pka_estimation_static_configured", "self_osworld_harness_smoke",
                                     "self_outer_osworld_harness_smoke"])
def test_the_examples_whose_packages_declare_observations_pass_the_preflight(tmp_path, example):
    from test_launch_example import site
    config = _launcher().derive_launch(site(tmp_path), ROOT, example, "run-o")
    spec = AgentDriverSpec(**{key: value for key, value in config["agent"]["driver"].items()})
    package = load_task_package(Path(config["package"]))
    declared = load_package_declaration(Path(config["package"]), package.host.manifest)
    legacy = config["task_setup"]["options"]["agent"].get("observations") or {}
    section = {key: value for key, value in (config.get("observation") or {}).items() if key == "roles"}
    plan = resolve_plan(declared, parse_run_section(section) if section else None, legacy=legacy,
                        sealed=legacy.get("sealed", ()))
    from multivac_rsi.observation import outer_agent_binding
    report = preflight(plan, {OUTER_AGENT: outer_agent_binding(SimpleNamespace(harness=config["agent"]["harness"],
                                                                                driver=spec), {})})
    assert report[OUTER_AGENT]["checked"] is True
    if plan.channels(INNER_MODEL):
        assert report[INNER_MODEL] == {"checked": False, "reason": "delivered by the benchmark adapter plugin, "
                                                                   "which declares no model binding"}


# -- records -------------------------------------------------------------------------------

def test_a_broker_stamps_the_digest_beside_a_receipt_only_when_a_channel_feeds_the_scored_thing(tmp_path):
    from multivac_rsi.eval_broker import EvalBroker
    plan = resolve_plan(osworld_declaration())
    run_dir = tmp_path / "evaluation_runs/a1"
    run_dir.mkdir(parents=True)
    quiet = SimpleNamespace(observation={})
    assert EvalBroker._stamp_observation(quiet, "a1", run_dir) == {} and not (run_dir / "observation.json").exists()
    stamped = SimpleNamespace(observation=plan.receipt_stamp())
    assert EvalBroker._stamp_observation(stamped, "a1", run_dir) == {"observation_digest": plan.digest}
    written = json.loads((run_dir / "observation.json").read_text())
    assert written["digest"] == plan.digest and written["attempt_id"] == "a1"
    assert written["channels"] == {"outer_agent": ["practice_videos"], "inner_model": ["screen"]}


def test_the_configured_setup_stamps_only_an_evaluation_a_channel_feeds():
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
    outer_only = parse_run_section(PKA_SOLVER_OBSERVATION)
    setup = SimpleNamespace(observation_plan=resolve_plan(pka_declaration(), outer_only))
    broker = SimpleNamespace(observation={})
    ConfiguredTaskSetup._stamp_observation(setup, broker)
    assert broker.observation == {}
    # The pKa session images feed the evaluated sessions, so a harness run stamps its receipts.
    setup.observation_plan = resolve_plan(pka_declaration())
    ConfiguredTaskSetup._stamp_observation(setup, broker)
    assert broker.observation["digest"] == setup.observation_plan.digest
    broker = SimpleNamespace(observation={})
    setup.observation_plan = resolve_plan(osworld_declaration())
    ConfiguredTaskSetup._stamp_observation(setup, broker)
    assert broker.observation["digest"] == setup.observation_plan.digest


def test_the_run_result_reports_the_digest_when_the_run_recorded_one(tmp_path):
    from multivac_rsi.observation import RECORD_PATH, run_record
    from multivac_rsi.run_result import _Paths, _receipt, derive_result
    run = tmp_path / "run-x"
    (run / "control").mkdir(parents=True)
    plain = derive_result(run)
    assert "observation" not in plain
    plan = resolve_plan(osworld_declaration())
    (run / RECORD_PATH).write_text(json.dumps(run_record(plan, {})))
    result = derive_result(run)
    assert result["observation"] == {"digest": plan.digest,
                                     "channels": {"outer_agent": ["practice_videos"], "inner_model": ["screen"]}}
    receipt = run / "heval/evaluation_runs/a1/receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"metrics": {"score": 1.0}}))
    assert "observation_digest" not in _receipt(receipt, _Paths(run))
    (receipt.parent / "observation.json").write_text(json.dumps({**plan.receipt_stamp(), "attempt_id": "a1"}))
    assert _receipt(receipt, _Paths(run))["observation_digest"] == plan.digest


def test_a_run_records_its_resolved_observation_beside_its_configuration(tmp_path, monkeypatch):
    from multivac_rsi.run_config import ControllerStop, run_from_config
    path = _declared_run(tmp_path, image_input=True)
    config = RunConfig.load(path)

    def stopped(host, spec):
        raise ControllerStop("SIGTERM")

    monkeypatch.setattr("multivac_rsi.run_config.run_agent_process", stopped)
    monkeypatch.setattr("multivac_rsi.controller_stop._STOP", __import__("threading").Event())
    with pytest.raises(ControllerStop):
        run_from_config(config)
    record = json.loads((config.run_dir / "control/observation.json").read_text())
    plan, _report = config.observation_preflight(load_task_package(config.package))
    assert record["digest"] == plan.digest and record["capabilities"][OUTER_AGENT]["accepts"] == ["text", "image"]
    journalled = [json.loads(line) for item in config.run_dir.rglob("*.jsonl")
                  for line in item.read_text().splitlines() if "observation_resolved" in line]
    assert journalled and journalled[0].get("digest", (journalled[0].get("fields") or {}).get("digest")) == plan.digest
