"""Step O2: observation channels the Agent defines for itself (``multivac_rsi.observation.derived``).

An Agent -- or the layer above it -- submits a channel definition: an id, a
modality, input source ids, a script and a budget. It travels as the one op of
a loop patch (``define_channel``) written against the receiving run's
observation-plan digest. Its inputs must be in the receiver's visible set, its
script is reviewed like every script op, and it becomes a new plan version.
The script runs in an offline ``env`` lease given only the input sources'
files; model calls, when declared, go through the run's own metered driver and
are charged to the run. The output is indexed against the run's sealed digests
and delivered to the receiving Agent's workspace with its provenance.
"""
from __future__ import annotations

import base64
import io
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.compute.backend import NetworkMode
from multivac_rsi.compute.lease import Role
from multivac_rsi.loop_patch import LoopPatchError, apply_patch, is_channel_patch, read_patch
from multivac_rsi.observation import OUTER_AGENT, load_declaration, parse_run_section, resolve_plan, sealed_digests
from multivac_rsi.observation.derived import (DELIVERED_INDEX, DerivedChannelError, DerivedChannels, ObservationAction,
                                         brief_line, read_channel_definition)
from multivac_rsi.script_lease import ScriptLeases
from multivac_rsi.spec import strict_role_table
from tests.test_script_ops import FakeCompute, Journal


def png(width=4, height=3, seed=0):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = b"".join(b"\x00" + bytes((seed + x + y) % 256 for x in range(width * 3)) for y in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


TABLE_PY = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser(); ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
rows = ["path,bytes"]
for item in inputs["inputs"]:
    rel = item["path"].split("/job/part/", 1)[1]
    rows.append("%s,%d" % (rel, (pathlib.Path(a.part) / rel).stat().st_size))
pathlib.Path(a.out).write_text(json.dumps({"items": [{"name": "sizes.csv", "text": "\n".join(rows) + "\n"}]}))
'''

ASK_PY = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser(); ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
ap.add_argument("--asks", type=int, default=1)
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
if inputs["responses"] is None:
    ask = {"messages": [{"role": "user", "content": "describe %d spectra" % len(inputs["inputs"])}], "max_tokens": 64}
    out = {"model_requests": [ask] * a.asks}
else:
    out = {"items": [{"name": "summary.txt", "text": inputs["responses"][0]["text"]}]}
pathlib.Path(a.out).write_text(json.dumps(out))
'''

EMIT_PY = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser(); ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
ap.add_argument("--emit")
a = ap.parse_args()
pathlib.Path(a.out).write_text(json.dumps({"items": [{"name": "picked.png", "base64": a.emit}]}))
'''


def declaration():
    return load_declaration({
        "schema_version": "multivac_rsi.observations.v1",
        "sources": [{"id": "aux_notes", "modality": "text", "origin": "workspace_files", "paths": ["aux/*.txt"],
                     "visible_to": ["outer_agent"]}],
        "channels": [{"id": "spectra", "modality": "image", "delivery": "workspace_file",
                      "media_types": ["image/png"], "paths": ["dev/*/spectra/*.png"], "max_images": 8,
                      "max_bytes_per_image": 65536}]})


def world(tmp_path, *, policy=None, model_session=None, layer_index=None):
    stage = tmp_path / "stage"
    for n, inst in enumerate(("a", "b")):
        (stage / "dev" / inst / "spectra").mkdir(parents=True)
        (stage / "dev" / inst / "spectra" / "1.png").write_bytes(png(6, 4, seed=n))
    (stage / "aux").mkdir()
    (stage / "aux/n.txt").write_text("not visible to the Agent in this run\n")
    held = tmp_path / "held"
    held.mkdir()
    (held / "A2.png").write_bytes(png(5, 5, seed=200))
    (tmp_path / "workspace").mkdir()
    plan = resolve_plan(declaration(), parse_run_section({"roles": {"outer_agent": {"visible": ["spectra"]}}}),
                        sealed=["source:held"])
    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    compute = FakeCompute(tmp_path, artifacts)
    journal = Journal()
    scripts = ScriptLeases(compute, artifacts, image="registry.example/agent-runner:1", run_dir=tmp_path / "run",
                           journal=journal, policy=policy or strict_role_table()[Role.ENV])
    derived = DerivedChannels(run_dir=tmp_path / "run", plan=plan, stage=stage, workspace=tmp_path / "workspace",
                              sealed=sealed_digests([held]), scripts=scripts, model_session=model_session,
                              journal=journal, layer_index=layer_index, asynchronous=False)
    return SimpleNamespace(derived=derived, compute=compute, journal=journal, plan=plan, held=held,
                           workspace=tmp_path / "workspace", run=tmp_path / "run")


def channel(**override):
    out = {"id": "sizes", "modality": "text", "description": "bytes per spectrum", "inputs": ["spectra"],
           "transform": {"files": {"main.py": TABLE_PY}, "entry": "main.py", "cpu": 1, "mem_gb": 1,
                         "timeout_s": 60},
           "note": "which spectra are larger"}
    out.update(override)
    return out


def patch(derived, *channels, base=None):
    return {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": base or derived.current()["digest"],
            "ops": [{"op": "define_channel", "channel": item} for item in channels]}


def events(journal, name):
    return [row for row in journal.rows if row["event"] == name]


# ------------------------------------------------------------ the main path

def test_a_defined_channel_runs_offline_and_reaches_the_agent_with_its_provenance(tmp_path):
    w = world(tmp_path)
    launch = w.derived.current()
    assert launch["version"] == "v0000" and launch["digest"] == w.plan.digest
    result = w.derived.install(patch(w.derived, channel()), author="agent", round_=2, note="look at sizes")
    assert result["version"] == "v0001" and result["channels"] == ["sizes"]
    # A new plan version with a new digest, recorded where the run's plan is.
    assert result["digest"] != launch["digest"] == result["base_version"]
    record = json.loads((w.run / "control/observation.json").read_text())
    assert record["digest"] == result["digest"] and record["version"] == "v0001" and record["derived"] == ["sizes"]
    assert record["launch_digest"] == launch["digest"]
    (derived,) = w.derived.plan().derived_channels(OUTER_AGENT)
    assert derived["transform"]["plugin"] == "agent_script" and derived["transform"]["inputs"] == ["spectra"]
    assert [c["id"] for c in w.derived.plan().channels(OUTER_AGENT)] == ["spectra", "sizes"]
    # The lease: env, no GPU, the declared CPU, and nothing put but code, the inputs' files and its inputs.
    (spec,) = w.compute.specs
    assert spec.role is Role.ENV and spec.gpu == 0 and spec.cpu == 1
    assert sorted({dst for dst, _sha in w.compute.puts}) == ["/job/code", "/job/inputs-1.json", "/job/part"]
    part = sorted(str(p.relative_to(tmp_path / "unit/job/part")) for p in (tmp_path / "unit/job/part").rglob("*")
                  if p.is_file())
    assert part == ["spectra/dev/a/spectra/1.png", "spectra/dev/b/spectra/1.png"]  # no aux/, nothing else
    (lease,) = [json.loads(line) for line in (w.run / "loop/script_leases.jsonl").read_text().splitlines()]
    assert lease["network"] == "none" and lease["ok"] is True and lease["definition"].startswith("observe.sizes@")
    # Delivered into the Agent's workspace, indexed, with provenance.
    table = (w.workspace / "observations/sizes/sizes.csv").read_text().splitlines()
    assert table[0] == "path,bytes" and len(table) == 3
    index = json.loads((w.workspace / DELIVERED_INDEX).read_text())
    (summary,) = index["channels"]
    assert summary["id"] == "sizes" and summary["modality"] == "text" and summary["count"] == 1
    provenance = summary["provenance"]
    assert provenance["transform"] == "agent_script" and provenance["version"] == "v0001"
    assert provenance["definition_sha256"] == w.derived.channels()["sizes"]["ref"].split("@", 1)[1]
    assert provenance["input_sha256"].startswith("sha256:")
    assert index["texts"][0]["path"] == "observations/sizes/sizes.csv"
    stored = json.loads((w.run / "control/observation/derived/v0001/sizes/provenance.json").read_text())
    assert [row["source"] for row in stored["inputs"]] == ["spectra", "spectra"]
    assert stored["budget_charge"] == {"model_calls": 0, "tokens": 0}
    assert w.derived.status()["channels"][0]["state"] == "delivered"
    names = [row["event"] for row in w.journal.rows]
    for name in ("loop_op_reviewed", "observation_channel_defined", "observation_plan_versioned",
                 "script_lease_finished", "observation_channel_delivered"):
        assert name in names, name
    (review,) = events(w.journal, "loop_op_reviewed")
    assert review["kind"] == "observation_transform" and review["flags"] == [] and review["rule"] == "opdef-path-scan"


def test_the_same_definition_is_no_new_version_and_a_changed_one_is(tmp_path):
    w = world(tmp_path)
    first = w.derived.install(patch(w.derived, channel()), author="agent")
    again = w.derived.install(patch(w.derived, channel()), author="agent")
    assert again["unchanged"] is True and again["version"] == first["version"] == "v0001"
    changed = w.derived.install(patch(w.derived, channel(description="bytes, again")), author="agent")
    assert changed["version"] == "v0002" and changed["digest"] not in {first["digest"], again["digest"]}
    assert [row["version"] for row in w.derived.records()] == ["v0000", "v0001", "v0002"]
    assert w.derived.records()[-1]["parent"] == "v0001"
    # A stale base is a conflict and changes nothing.
    with pytest.raises(DerivedChannelError, match="written against") as refused:
        w.derived.install(patch(w.derived, channel(id="other"), base=first["digest"]), author="agent")
    assert refused.value.code == "conflict" and w.derived.current()["version"] == "v0002"


# ------------------------------------------------------------ the refusals

@pytest.mark.parametrize("inputs, named", [(["aux_notes"], "aux_notes"), (["nope"], "nope"),
                                           (["spectra", "aux_notes"], "aux_notes")])
def test_inputs_outside_the_visible_set_are_refused_with_the_reason(tmp_path, inputs, named):
    w = world(tmp_path)
    with pytest.raises(DerivedChannelError, match="outside the outer_agent visible set") as refused:
        w.derived.install(patch(w.derived, channel(inputs=inputs)), author="agent", round_=1)
    assert refused.value.code == "not_visible" and named in str(refused.value)
    (row,) = events(w.journal, "observation_channel_refused")
    assert row["code"] == "not_visible" and named in row["reason"] and row["channel"] == "sizes"
    assert w.derived.current()["version"] == "v0000" and w.compute.specs == []


def test_an_output_holding_sealed_material_is_refused_by_its_digest(tmp_path):
    w = world(tmp_path)
    leaked = base64.b64encode((w.held / "A2.png").read_bytes()).decode()
    emit = {"files": {"main.py": EMIT_PY}, "entry": "main.py", "argv": ["--emit", leaked], "cpu": 1,
            "mem_gb": 1, "timeout_s": 60}
    w.derived.install(patch(w.derived, channel(id="picked", modality="image", transform=emit)), author="agent")
    state = w.derived.status()["channels"][0]
    assert state["state"] == "refused" and state["code"] == "sealed" and "sealed material" in state["reason"]
    (row,) = events(w.journal, "observation_output_refused")
    assert row["channel"] == "picked" and row["code"] == "sealed"
    assert not (w.workspace / "observations").exists()
    # The same transform emitting an image that is not sealed is delivered.
    clean = dict(emit, argv=["--emit", base64.b64encode(png(5, 5, seed=7)).decode()])
    w.derived.install(patch(w.derived, channel(id="picked", modality="image", transform=clean)), author="agent")
    assert w.derived.status()["channels"][0]["state"] == "delivered"
    assert (w.workspace / "observations/picked/picked.png").is_file()


def test_the_transform_gets_no_network(tmp_path):
    w = world(tmp_path)
    # A definition cannot ask for a network, an image, a mount or a GPU: there is no field for it.
    for extra in ({"network": "open"}, {"image": "other:1"}, {"mounts": ["/data"]}, {"gpu": 1}):
        bad = channel(transform={**channel()["transform"], **extra})
        with pytest.raises(DerivedChannelError, match="no network"):
            w.derived.install(patch(w.derived, bad), author="agent")
    # A run whose env role is not offline runs no transform at all.
    whitelisted = SimpleNamespace(network=NetworkMode.WHITELIST, ro_mounts=(), rw_mounts=())
    open_world = world(tmp_path / "open", policy=whitelisted)
    open_world.derived.install(patch(open_world.derived, channel()), author="agent")
    state = open_world.derived.status()["channels"][0]
    assert state["state"] == "refused" and state["code"] == "network" and "whitelist" in state["reason"]
    assert open_world.compute.specs == []
    # The offline lease is recorded as such.
    w.derived.install(patch(w.derived, channel()), author="agent")
    (finished,) = events(w.journal, "script_lease_finished")
    assert finished["network"] == "none" and finished["gpu"] == 0


def test_the_script_is_reviewed_and_an_inner_model_channel_is_not_defined_here(tmp_path):
    w = world(tmp_path)
    scan = channel(transform={**channel()["transform"],
                              "files": {"main.py": TABLE_PY + "\n# open('/heval/answers.json')\n"}})
    with pytest.raises(DerivedChannelError, match="opdef-path-scan") as refused:
        w.derived.install(patch(w.derived, scan), author="agent")
    assert refused.value.code == "review"
    with pytest.raises(DerivedChannelError) as refused:
        w.derived.install(patch(w.derived, channel(role="inner_model")), author="agent")
    assert refused.value.code == "unsupported"
    with pytest.raises(DerivedChannelError, match="task package declares"):
        read_channel_definition(channel(id="spectra"), taken={"spectra"})
    with pytest.raises(DerivedChannelError, match="max_files"):
        read_channel_definition(channel(budget={"max_files": 0}))


# ------------------------------------------------------------ model calls

def test_model_calls_go_through_the_metered_driver_and_are_charged_to_the_run(gpu_host, monkeypatch, tmp_path):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import configured_model_client
    from tests.test_configured_model_client import selected
    selected(monkeypatch)
    sent = []

    def opener(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "two flat spectra"}}],
                                      "usage": {"prompt_tokens": 20, "completion_tokens": 5,
                                                "total_tokens": 25}}).encode())
    driver = AgentDriverSpec(base_url="http://local.invalid/v1", model="observer")
    w = world(tmp_path / "w", model_session=lambda: configured_model_client(
        gpu_host, driver, {"kind": "budgeted_proxy", "bounds_plugin": "fixture"}, opener=opener))
    ask = {"files": {"main.py": ASK_PY}, "entry": "main.py", "cpu": 1, "mem_gb": 1, "timeout_s": 60}
    before = gpu_host.budget.remaining().llm_tokens
    w.derived.install(patch(w.derived, channel(id="summary", transform=ask, budget={"model_calls": 1,
                                                                                  "max_output_tokens": 64})),
                      author="agent")
    state = w.derived.status()["channels"][0]
    assert state["state"] == "delivered" and state["budget_charge"] == {"model_calls": 1, "tokens": 25}
    assert gpu_host.budget.remaining().llm_tokens == before - 25
    assert (w.workspace / "observations/summary/summary.txt").read_text() == "two flat spectra"
    (request,) = sent
    assert request["model"] == "observer" and request["max_tokens"] == 64
    assert request["messages"] == [{"role": "user", "content": "describe 2 spectra"}]
    (delivered,) = events(w.journal, "observation_channel_delivered")
    assert delivered["model_calls"] == 1 and delivered["tokens"] == 25
    # More calls than declared: refused before the driver is called again.
    greedy = dict(ask, argv=["--asks", "2"])
    w.derived.install(patch(w.derived, channel(id="summary", transform=greedy, budget={"model_calls": 1})),
                      author="agent")
    assert w.derived.status()["channels"][0]["code"] == "budget" and len(sent) == 1
    # None declared: a request is refused and nothing is charged.
    w.derived.install(patch(w.derived, channel(id="summary", transform=ask)), author="agent")
    assert w.derived.status()["channels"][0]["code"] == "budget" and len(sent) == 1
    assert gpu_host.budget.remaining().llm_tokens == before - 25


# ------------------------------------------------------------ layers

def held_link(tmp_path, derived, journal):
    from multivac_rsi.layer_link import LayerLink
    host = SimpleNamespace(trajectory_journal=lambda: journal, run_dir=tmp_path / "run")
    link = LayerLink(host, SimpleNamespace(version="v000"), index=0)
    link.attach_observation(derived)
    return link


def test_a_layer_defines_a_channel_for_a_strictly_lower_layer_only(tmp_path):
    from multivac_rsi.layer_link import LayerError, base_notice
    w = world(tmp_path, layer_index=0)
    link = held_link(tmp_path, w.derived, w.journal)
    with pytest.raises(LayerError, match="holds at a boundary"):
        link.apply_patch(patch(w.derived, channel()), "early", "L1")
    link.open_boundary(1)
    assert link.status()["observation"]["digest"] == w.derived.current()["digest"]
    applied = link.apply_patch(patch(w.derived, channel()), "a table for L0", "L1")
    assert applied["kind"] == "observation" and applied["version"] == "v0001"
    assert w.derived.records()[-1]["author"] == "L1"
    for author, layer in (("L1", 1), ("L1", 2), ("L0", None), ("L2", 2)):
        item = channel(id="other") if layer is None else channel(id="other", layer=layer)
        with pytest.raises(LayerError, match="strictly lower layer") as refused:
            link.apply_patch(patch(w.derived, item), "same or higher", author)
        assert refused.value.code == "not_allowed"
    assert w.derived.current()["version"] == "v0001"
    link.release(1, None)
    notice = base_notice(link.boundary)
    assert "sizes" in notice and "observations/index.json" in notice
    # The run's own Agent defines for itself only.
    with pytest.raises(DerivedChannelError, match="for itself only"):
        w.derived.install(patch(w.derived, channel(id="mine", layer=1)), author="agent")


# ------------------------------------------------------------ the one path

def test_define_channel_is_a_patch_op_the_loop_structure_never_takes():
    from multivac_rsi.loop_structure import LoopStructure
    one = read_patch({"schema_version": "multivac_rsi.loop_patch.v1", "base_version": "sha256:" + "0" * 64,
                      "ops": [{"op": "define_channel", "channel": channel()}]})
    assert is_channel_patch(one)
    mixed = dict(one, ops=one["ops"] + [{"op": "set_options", "at": "change:x", "merge": {"a": 1}}])
    with pytest.raises(LoopPatchError, match="not both"):
        is_channel_patch(read_patch(mixed))
    with pytest.raises(LoopPatchError, match="observation plan") as refused:
        apply_patch(LoopStructure(), one)
    assert refused.value.code == "unsupported"


def test_the_gate_carries_status_and_patch_and_says_when_there_is_no_plan(tmp_path):
    from multivac_rsi.agent_gate import AgentGateHandler
    w = world(tmp_path)
    handler = AgentGateHandler(SimpleNamespace())
    missing = handler.handle({"op": "observation.status"})
    assert missing["ok"] is False and missing["error"]["code"] == "not_configured"
    handler.set_observation_action(ObservationAction(w.derived, round_source=lambda: 3))
    status = handler.handle({"op": "observation.status"})["result"]
    assert status["digest"] == w.derived.current()["digest"] and status["visible"][0]["id"] == "spectra"
    assert status["template"]["schema_version"] == "multivac_rsi.observation_channel.v1" and "model_requests" in status["protocol"]
    done = handler.handle({"op": "observation.patch", "patch": patch(w.derived, channel()), "message": "sizes"})
    assert done["ok"] is True and done["result"]["version"] == "v0001"
    assert w.derived.records()[-1]["round"] == 3 and w.derived.records()[-1]["author"] == "agent"
    stale = handler.handle({"op": "observation.patch", "patch": patch(w.derived, channel(id="x"), base=status["digest"])})
    assert stale["ok"] is False and stale["error"]["code"] == "conflict"


def test_the_cli_wraps_one_channel_in_a_patch_against_the_current_digest(tmp_path, monkeypatch):
    from multivac_rsi import agent_cli
    calls = []

    def fake_call(op, payload=None, *, timeout_s=120.0):
        calls.append((op, payload))
        if op == "observation.status":
            return {"ok": True, "result": {"digest": "sha256:" + "a" * 64}}
        return {"ok": True, "result": {"version": "v0001"}}
    monkeypatch.setattr(agent_cli, "_call", fake_call)
    path = tmp_path / "channel.json"
    path.write_text(json.dumps(channel()))
    args = agent_cli.build_parser().parse_args(["observation", "define", "--channel", str(path), "-m", "why"])
    assert args.func(args) == 0
    (op, payload) = calls[-1]
    assert op == "observation.patch" and payload["message"] == "why"
    assert payload["patch"]["base_version"] == "sha256:" + "a" * 64
    assert payload["patch"]["ops"] == [{"op": "define_channel", "channel": channel()}]


def test_the_brief_names_the_capability_and_no_channel():
    line = brief_line()
    assert "multivac-rsi observation define" in line and "multivac-rsi observation status" in line
    assert "spectra" not in line and "pka" not in line.lower()


# ------------------------------------------------------------ the configured setup

def test_the_configured_setup_briefs_the_agent_and_binds_the_gate_operations(tmp_path, monkeypatch):
    from multivac_rsi.observation import load_package_declaration
    from multivac_rsi.task_setups import configured
    from tests.test_image_observations import ImageStagingEvaluation, _lifecycle, _options
    monkeypatch.setattr(configured, "load_task_evaluation", lambda name, options: ImageStagingEvaluation(**options))
    setup, host, package = _lifecycle(tmp_path, _options(tmp_path))
    try:
        setup.bind_observation(resolve_plan(load_package_declaration(package.root, package.host.manifest)))
        stage = setup.prepare_agent(host, package)
        assert brief_line() in (stage / ".rsi/opening_brief.md").read_text()
        setup.workspace = tmp_path / "mount"
        derived = setup.bind_derived_observation(host, None)
        assert host.observation_action.derived is derived and derived.model_session is None
        status = host.observation_action.call("status", {})
        assert status["version"] == "v0000" and [row["id"] for row in status["visible"]] == ["spectra"]
        assert status["digest"] == setup.observation_plan.digest
    finally:
        host.close()
