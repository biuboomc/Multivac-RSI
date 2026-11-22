"""Images for an evaluated session: the ``session_inline`` delivery of ``instance_files`` sources.

A harness evaluation runs one session per task instance with the model under
test (role ``inner_model``). An instance's own image files reach that session
with its opening turn; the launch preflight checks the session's engine and
model, which the evaluation plugin declares.
"""
import json
import struct
import zlib

import pytest

from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.observation import (INNER_MODEL, OUTER_AGENT, CapabilityRefusal, ObservationError,
                                 evaluated_session_binding, load_declaration, preflight, resolve_plan, session_files)
from multivac_rsi.observation.capabilities import EngineCapability, ModelCapability, RoleBinding


def png(width=4, height=3, seed=0):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def declaration(required=True, **channel):
    return {"schema_version": "multivac_rsi.observations.v1",
            "sources": [{"id": "instance_spectra", "modality": "image", "origin": "instance_files",
                         "paths": ["spectra/*.png"], "visible_to": ["inner_model"]}],
            "channels": [{"id": "session_spectra", "role": "inner_model", "modality": "image",
                          "delivery": "session_inline", "sources": ["instance_spectra"],
                          "media_types": ["image/png"], "max_images": 9, "max_bytes_per_image": 65536,
                          "required": required, **channel}]}


def driver(image_input):
    return AgentDriverSpec(kind="local_serve", base_url="http://managed.invalid/v1", model="self-27b",
                           api_protocol="chat_completions", output_limit_parameter="max_tokens",
                           image_input=image_input)


def instance(root, count=3):
    folder = root / "aisle-pka-9ul"
    (folder / "spectra").mkdir(parents=True)
    (folder / "instance.json").write_text("{}")
    (folder / "reference.json").write_text(json.dumps({"pka": [7.0]}))
    for k in range(count):
        (folder / "spectra" / ("B%d.png" % k)).write_bytes(png(10 + k, 8, seed=k))
    return folder


def test_a_session_channel_reads_instance_files_that_only_the_model_under_test_may_see():
    loaded = load_declaration(declaration())
    (channel,) = loaded["channels"]
    assert channel["role"] == INNER_MODEL and channel["delivery"] == "session_inline"
    source = {s["id"]: s for s in loaded["sources"]}["instance_spectra"]
    assert source["origin"] == "instance_files" and source["paths"] == ["spectra/*.png"]
    plan = resolve_plan(loaded)
    assert plan.feeds_evaluation() and plan.channels(OUTER_AGENT) == []
    # Instance files never reach a workspace, so they are no hidden workspace source either.
    assert plan.hidden_workspace_sources(OUTER_AGENT) == []


def test_instance_files_are_refused_to_the_outer_agent_and_to_the_other_deliveries():
    raw = declaration()
    raw["sources"][0]["visible_to"] = ["outer_agent", "inner_model"]
    with pytest.raises(ObservationError, match="visible to inner_model only"):
        load_declaration(raw)
    raw = declaration(delivery="step_request")
    with pytest.raises(ObservationError, match="a step_request channel reads environment_step sources"):
        load_declaration(raw)
    raw = declaration()
    raw["sources"][0]["origin"] = "environment_step"
    del raw["sources"][0]["paths"]
    with pytest.raises(ObservationError, match="a session_inline channel reads instance_files sources"):
        load_declaration(raw)
    with pytest.raises(ObservationError, match="static"):
        load_declaration(declaration(history={"keep_last": 1}))


def test_one_instances_files_are_checked_against_the_channel_budget_and_nothing_else_is_taken(tmp_path):
    folder = instance(tmp_path)
    loaded = load_declaration(declaration())
    sources = {s["id"]: s for s in loaded["sources"]}
    entries = session_files(folder, loaded["channels"], sources)
    assert [e["path"] for e in entries] == ["spectra/B0.png", "spectra/B1.png", "spectra/B2.png"]
    assert all(e["media_type"] == "image/png" and len(e["sha256"]) == 64 for e in entries)
    # reference.json and instance.json are not image sources: they are never named.
    assert not any("reference" in e["path"] for e in entries)
    tight = load_declaration(declaration(max_images=2))
    with pytest.raises(ObservationError, match="more than its max_images 2"):
        session_files(folder, tight["channels"], sources)
    (folder / "spectra" / "B1.png").write_bytes(b"not an image")
    with pytest.raises(ObservationError, match="not a PNG"):
        session_files(folder, loaded["channels"], sources)


def test_a_required_channel_with_no_files_in_the_instance_is_refused(tmp_path):
    folder = instance(tmp_path, count=0)
    loaded = load_declaration(declaration())
    with pytest.raises(ObservationError, match="required and no instance file matches"):
        session_files(folder, loaded["channels"], {s["id"]: s for s in loaded["sources"]})


def test_preflight_refuses_a_required_session_channel_that_no_plugin_declares_a_session_for():
    plan = resolve_plan(load_declaration(declaration()))
    with pytest.raises(CapabilityRefusal, match="receives channel session_spectra by session_inline"):
        preflight(plan, {})
    optional = resolve_plan(load_declaration(declaration(required=False)))
    assert preflight(optional, {})[INNER_MODEL]["checked"] is False


def test_preflight_refuses_a_session_model_without_image_input_even_for_an_optional_channel():
    for required in (True, False):
        plan = resolve_plan(load_declaration(declaration(required=required)))
        with pytest.raises(CapabilityRefusal, match="the evaluated session's driver does not declare image_input"):
            preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(False), {})})


def test_preflight_accepts_dsh_and_a_vision_driver_and_records_the_pair():
    plan = resolve_plan(load_declaration(declaration()))
    report = preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {})})
    assert report[INNER_MODEL]["checked"] is True
    assert report[INNER_MODEL]["engine"] == "dsh" and report[INNER_MODEL]["accepts"] == ["text", "image"]


def test_an_engine_without_an_image_tool_cannot_take_a_session_image():
    plan = resolve_plan(load_declaration(declaration()))
    binding = RoleBinding(INNER_MODEL, EngineCapability("textonly", ("text",), ()),
                          ModelCapability.of(driver(True), {}))
    with pytest.raises(CapabilityRefusal, match="engine textonly accepts text"):
        preflight(plan, {INNER_MODEL: binding})


def test_a_gateway_that_rejects_images_is_honoured_for_the_session_model_too():
    plan = resolve_plan(load_declaration(declaration()))
    models = {"self-*": {"rejects": ["chat_completions.image_input"]}}
    with pytest.raises(CapabilityRefusal, match="rejects chat_completions.image_input"):
        preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), models)})


def test_an_unknown_session_engine_is_refused():
    with pytest.raises(ObservationError, match="unknown evaluated-session engine"):
        evaluated_session_binding("nonesuch", driver(True), {})


# -- the request bound is the third party the preflight consults --------------------

REVIEWED = {"kind": "budgeted_proxy", "bounds_plugin": "vllm-reviewed-context", "options": {},
            "listen_host": "0.0.0.0", "advertise_host": "10.0.0.1", "port": 0}


def test_preflight_accepts_a_vision_driver_whose_reviewed_bound_admits_images():
    plan = resolve_plan(load_declaration(declaration()))
    report = preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {}, REVIEWED)})
    assert report[INNER_MODEL]["accepts"] == ["text", "image"]


def test_preflight_refuses_an_image_channel_the_sessions_request_bound_does_not_admit():
    plan = resolve_plan(load_declaration(declaration()))
    # The declared bound admits images only with a declared per-image cost.
    textonly = {**REVIEWED, "bounds_plugin": "declared-api-limits", "options": {"max_output_tokens": 1024}}
    with pytest.raises(CapabilityRefusal, match="request bound declared-api-limits admits only text"):
        preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {}, textonly)})
    priced = {**textonly, "options": {"max_output_tokens": 1024, "image_tokens_per_image": 1500}}
    report = preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {}, priced)})
    assert report[INNER_MODEL]["accepts"] == ["text", "image"]


def test_a_bound_that_declares_no_modalities_admits_text_only(monkeypatch):
    from types import SimpleNamespace
    import multivac_rsi.driver_transport as driver_transport
    monkeypatch.setattr(driver_transport, "selected_bound_entry",
                        lambda name: SimpleNamespace(load=lambda: (lambda **kw: None)))
    plan = resolve_plan(load_declaration(declaration()))
    with pytest.raises(CapabilityRefusal, match="request bound legacy admits only text"):
        preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {},
                                                                {**REVIEWED, "bounds_plugin": "legacy"})})


def test_the_plan_harness_declares_the_transport_its_sessions_use():
    from types import SimpleNamespace
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    agent = SimpleNamespace(driver=driver(True), driver_transport=REVIEWED)
    engine, model, transport, environment = PlanHarnessEvaluation.evaluated_session({"image_input": True}, agent)
    assert (engine, model.image_input, transport) == ("dsh", True, REVIEWED)


# -- the engine as configured: an option that removes the image tool -----------------

@pytest.mark.parametrize("required", [True, False])
def test_dsh_whose_file_tools_are_shell_is_refused_an_image_channel_naming_the_option(required):
    plan = resolve_plan(load_declaration(declaration(required=required)))
    binding = evaluated_session_binding("dsh", driver(True), {}, None, {"RSI_DSH_FILE_TOOLS": "shell"})
    assert binding.engine.modalities == ("text",)
    with pytest.raises(CapabilityRefusal, match="engine dsh as configured has no image tool: RSI_DSH_FILE_TOOLS=shell"):
        preflight(plan, {INNER_MODEL: binding})


def test_dsh_with_shell_with_read_keeps_the_image_tool():
    plan = resolve_plan(load_declaration(declaration()))
    for environment in ({"RSI_DSH_FILE_TOOLS": "shell_with_read"}, {"RSI_DSH_FILE_TOOLS": "native"}, {}, None):
        report = preflight(plan, {INNER_MODEL: evaluated_session_binding("dsh", driver(True), {}, None, environment)})
        assert report[INNER_MODEL]["accepts"] == ["text", "image"]
        assert "image_tool_removed_by" not in report[INNER_MODEL]


def test_the_outer_agent_binding_reads_agent_env():
    from types import SimpleNamespace
    from multivac_rsi.observation import outer_agent_binding
    plan = resolve_plan(load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "channels": [{"id": "agent_frames", "role": "outer_agent", "modality": "image",
                      "delivery": "workspace_file", "paths": ["frames/*.png"], "media_types": ["image/png"],
                      "max_images": 4, "max_bytes_per_image": 65536, "required": False}]}))
    def spec(env):
        return SimpleNamespace(harness="dsh", driver=driver(True), driver_transport=None, env=env)
    with pytest.raises(CapabilityRefusal, match="role outer_agent cannot receive channel agent_frames .*RSI_DSH_FILE_TOOLS=shell"):
        preflight(plan, {OUTER_AGENT: outer_agent_binding(spec({"RSI_DSH_FILE_TOOLS": "shell"}), {})})
    report = preflight(plan, {OUTER_AGENT: outer_agent_binding(spec({"RSI_DSH_FILE_TOOLS": "shell_with_read"}), {})})
    assert report[OUTER_AGENT]["accepts"] == ["text", "image"]


def test_the_plan_harness_declares_its_session_environment():
    from types import SimpleNamespace
    from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
    agent = SimpleNamespace(driver=driver(True), driver_transport=REVIEWED)
    options = {"image_input": True, "session": {"environment": {"RSI_DSH_FILE_TOOLS": "shell"}}}
    *_, environment = PlanHarnessEvaluation.evaluated_session(options, agent)
    assert environment == {"RSI_DSH_FILE_TOOLS": "shell"}
    assert PlanHarnessEvaluation.evaluated_session({"image_input": True}, agent)[3] == {}
