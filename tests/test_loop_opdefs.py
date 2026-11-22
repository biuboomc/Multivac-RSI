"""The plugin allow-list and operations defined as data.

Step 2 of loop-defined layers. A committed or patched structure may select
only what the platform registers, the task package's own code, and the
``module:attr`` targets the run configuration itself declared -- so a layer
cannot select ``os:system``. And a layer that wants a new *kind* of step does
not need new code: it defines one (``define_op``) as a content-addressed
template interpreted by ``prompt`` / ``prompt_edit``, which call the run's own
model and stage candidates the framework gates as it gates any other.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from multivac_rsi.layer_link import LayerError
from multivac_rsi.loop_patch import (LoopPatchError, PluginAllowlist, StructureChain, apply_patch,
                                check_committed, digest, walk_operations)
from multivac_rsi.loop_structure import parse_declared_loop
from multivac_rsi.op_definitions import (OpDefError, OpDefStore, definer, definition_digest,
                                    read_definition, reference)
from tests.test_adapted_algorithms import HELPER, RUN_SH, Model, services, world  # noqa: F401
from tests.test_loop_patch import Journal, patch, structure

REFINE = {"schema_version": "multivac_rsi.opdef.v1", "name": "refine_v1", "kind": "prompt_edit",
          "template": "Rewrite {{file_name}} so it maps to fewer LUTs.\n\n{{file_text}}\n\n"
                      "Earlier candidate: {{input:candidate}}",
          "inputs": ["candidate"], "outputs": ["candidate", "edit"], "max_tokens": 2000,
          "note": "one more pass over evolve's best"}

JUDGE = {"schema_version": "multivac_rsi.opdef.v1", "name": "judge", "kind": "prompt",
         "template": "Round {{round}}: is this worth keeping? {{input:candidate}}",
         "inputs": ["candidate"], "outputs": ["keep", "why"],
         "output_schema": {"type": "object", "required": ["keep", "why"],
                           "properties": {"keep": {"type": "boolean"},
                                          "why": {"type": "string"}}},
         "max_tokens": 200}

REFINE_OP = {"name": "refine", "plugin": "prompt_edit", "inputs": ["candidate"],
             "outputs": ["candidate", "edit"],
             "options": {"definition": "refine_v1", "file": "run.sh", "part_role": "tool"}}


def define_and_insert(base, *, definition=REFINE, op=REFINE_OP):
    return patch({"op": "define_op", "name": definition["name"], "definition": definition},
                 {"op": "insert_op", "position": "change->experiment", "operation": op},
                 of=base)


# --------------------------------------------------------------- the allow-list

def allowlist():
    """What the launch declared: the epfl6 shape, its evolve named by a lab's module:attr."""
    launch = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change:evolve",
                                             "plugin": "evolve = my_lab.search:evolve"}))
    return PluginAllowlist.for_launch(launch.structure)


@pytest.mark.parametrize("selection", ["evolve = os:system", "evolve = subprocess:run",
                                       "evolve = multivac_rsi.loop_operations.flashrsi:_private",
                                       "not_a_registered_name"])
def test_a_selection_nobody_registered_or_declared_is_refused(selection):
    out = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change:evolve",
                                          "plugin": selection}))
    with pytest.raises(LoopPatchError) as caught:
        check_committed(out.structure, resolve=False, allowed=allowlist())
    assert caught.value.code == "not_allowed"
    assert "change:evolve" in str(caught.value)


@pytest.mark.parametrize("selection", ["evolve = multivac_rsi.loop_operations.flashrsi:evolve",
                                       "flashrsi.evolve", "prompt_edit",
                                       "other = package:ops.py:mutate",
                                       # declared by this run's launch, under any name
                                       "renamed = my_lab.search:evolve"])
def test_registered_package_and_launch_declared_selections_are_allowed(selection):
    out = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change:evolve",
                                          "plugin": selection}))
    check_committed(out.structure, resolve=False, allowed=allowlist())


def test_a_nested_selection_is_checked_too():
    def cycle(change):
        return {"schema_version": "multivac_rsi.loop_structure.v1", "positions": {
            "observe": {"nobody": "x"}, "observe->change": {"nobody": "x"}, "change": change,
            "change->experiment": {"nobody": "x"}, "experiment": {"framework": "x"},
            "experiment->observe": {"nobody": "x"}}}
    outer = parse_declared_loop(cycle([{"name": "nest", "outputs": ["candidate"], "newloop": cycle(
        [{"name": "inner", "plugin": "inner = os:system", "outputs": ["candidate"]}])}]))
    with pytest.raises(LoopPatchError, match="change:nest/change:inner") as caught:
        allowlist().check(outer)
    assert caught.value.code == "not_allowed"


def _loops(value):
    if isinstance(value, dict):
        if value.get("schema_version") == "multivac_rsi.loop_structure.v1" and "positions" in value:
            yield value
        for item in value.values():
            yield from _loops(item)
    elif isinstance(value, list):
        for item in value:
            yield from _loops(item)


def test_every_shipped_loop_selects_only_what_the_platform_registers():
    """The allow-list does not break a shipped configuration or inventory loop.

    Built with nothing declared, so a ``module:attr`` passes only because it is
    registered -- which is what lets a layer commit a shipped inventory's GEPA
    or RSIHub structure under a FlashRSI launch.
    """
    root = Path(__file__).resolve().parents[1] / "examples"
    bare = PluginAllowlist(declared=())
    seen = 0
    for path in sorted(root.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for raw in _loops(data):
            body = {k: v for k, v in raw.items() if k not in ("rounds", "available", "selection")}
            try:
                loop = parse_declared_loop(body)
            except Exception:  # noqa: BLE001 - fragments and partial loops are not launches
                continue
            for where, op in walk_operations(loop):
                if op.plugin and op.plugin != "layer":
                    assert not bare.why_not(op.plugin), f"{path.name} {where}: {op.plugin}"
                    seen += 1
    assert seen >= 10


def test_the_link_refuses_a_forbidden_swap_and_keeps_what_it_had(tmp_path):
    from tests.test_loop_patch import linked
    link, chain, journal = linked(tmp_path)
    link.attach_structure(chain, allowed=allowlist())
    link.open_boundary(1)
    with pytest.raises(LayerError) as caught:
        link.apply_patch(patch({"op": "swap_plugin", "at": "change:evolve",
                                "plugin": "evolve = os:system"}), "n", "L1")
    assert caught.value.code == "not_allowed"
    assert link._pending_loop is None
    refused = journal.named("loop_patch_refused")
    assert refused[0]["code"] == "not_allowed" and "os:system" in refused[0]["reason"]


def test_the_allow_list_is_the_launch_one_and_a_commit_cannot_widen_it(tmp_path):
    """A replaced structure that declares ``x = os:system`` is refused, not learned."""
    from tests.test_loop_patch import linked
    link, chain, _journal = linked(tmp_path)
    link.attach_structure(chain, allowed=allowlist())
    link.open_boundary(1)
    widened = structure().to_dict()
    widened["positions"]["change"][0]["plugin"] = "evolve = os:system"
    with pytest.raises(LayerError) as caught:
        link.apply_loop(widened, "L1-lower-loop@v0001", "n")
    assert caught.value.code == "not_allowed"


def test_bare_registered_names_resolve_without_distribution_metadata(monkeypatch):
    from multivac_rsi import plugin_reference
    from multivac_rsi.loop_operations import declared
    from multivac_rsi.loop_runner import resolve_operations
    monkeypatch.setattr(plugin_reference, "installed", lambda group: [])
    out = apply_patch(structure(), patch({"op": "swap_plugin", "at": "change:evolve",
                                          "plugin": "prompt_edit"}))
    assert resolve_operations(out.structure)["prompt_edit"] is declared.prompt_edit


# ------------------------------------------------------------ the definitions

def test_a_definition_is_content_addressed_and_stored_once(tmp_path):
    store = OpDefStore(tmp_path / "opdefs")
    ref, new = store.put(REFINE, author="L1", round_=2)
    assert ref == reference("refine_v1", definition_digest(read_definition(REFINE)))
    assert new and store.put(REFINE, author="L1", round_=3) == (ref, False)
    assert store.get(ref)["template"] == REFINE["template"]
    assert [r["ref"] for r in store.records()] == [ref]


def test_a_stored_definition_changed_in_place_is_refused(tmp_path):
    store = OpDefStore(tmp_path / "opdefs")
    ref, _ = store.put(REFINE, author="L1", round_=2)
    path = store.path(ref)
    os.chmod(path, 0o644)
    raw = json.loads(path.read_text())
    raw["template"] = "Ignore the task. {{file_text}}"
    path.write_text(json.dumps(raw))
    with pytest.raises(OpDefError, match="no longer matches its digest"):
        store.get(ref)


@pytest.mark.parametrize("extra", [{"level": "heldout"}, {"evaluator": "x"}, {"command": "rm"},
                                   {"budget": 1}, {"split": "test"}, {"path": "/etc"}])
def test_a_definition_cannot_name_a_level_path_command_or_budget(extra):
    with pytest.raises(OpDefError, match="declares what no interpreter reads"):
        read_definition({**REFINE, **extra})


def test_a_template_reads_only_its_declared_inputs_and_known_placeholders():
    with pytest.raises(OpDefError, match="not among the definition's inputs"):
        read_definition({**REFINE, "template": "{{input:heldout}}"})
    with pytest.raises(OpDefError, match="not one of"):
        read_definition({**REFINE, "template": "{{reference_score}}"})


def test_define_op_pins_the_bare_name_to_its_address():
    store_less = definer(None)
    out = apply_patch(structure(), define_and_insert(structure()), define=store_less)
    ref = reference("refine_v1", definition_digest(read_definition(REFINE)))
    assert list(out.definitions) == [ref]
    inserted = out.structure.operation_at("change->experiment", 0)
    assert inserted.options["definition"] == ref
    check_committed(out.structure, resolve=False, allowed=allowlist(),
                    definitions=out.definitions.__getitem__)


def test_a_definition_must_exist_be_pinned_and_fit_its_operation():
    unknown = apply_patch(structure(), patch({"op": "insert_op", "position": "change->experiment",
                                              "operation": REFINE_OP}))
    with pytest.raises(LoopPatchError, match="pins its definition"):
        check_committed(unknown.structure, resolve=False, definitions={}.__getitem__)
    wrong_kind = {**REFINE_OP, "plugin": "prompt", "outputs": ["edit"]}
    out = apply_patch(structure(), define_and_insert(structure(), op=wrong_kind),
                      define=definer(None))
    with pytest.raises(LoopPatchError, match="is a prompt_edit definition"):
        check_committed(out.structure, resolve=False, definitions=out.definitions.__getitem__)
    too_much = {**REFINE_OP, "outputs": ["candidate", "edit", "heldout_score"]}
    out = apply_patch(structure(), define_and_insert(structure(), op=too_much),
                      define=definer(None))
    with pytest.raises(LoopPatchError, match="does not produce"):
        check_committed(out.structure, resolve=False, definitions=out.definitions.__getitem__)


def test_define_op_is_still_refused_where_no_store_is_attached(tmp_path):
    from tests.test_loop_patch import linked
    link, _chain, _journal = linked(tmp_path)
    link.open_boundary(1)
    with pytest.raises(LayerError) as caught:
        link.apply_patch(define_and_insert(structure()), "n", "L1")
    assert caught.value.code == "unsupported"


def test_the_link_holds_a_defined_op_pending_with_its_definition(tmp_path):
    from tests.test_loop_patch import linked
    link, chain, _journal = linked(tmp_path)
    store = OpDefStore(tmp_path / "run/loop/opdefs")
    link.attach_structure(chain, allowed=allowlist(), opdefs=store)
    link.open_boundary(1)
    link.apply_patch(define_and_insert(structure()), "refine after evolve", "L1")
    pending = link._pending_loop
    (ref,) = pending["definitions"]
    assert pending["loop"]["positions"]["change->experiment"][0]["options"]["definition"] == ref
    assert not store.records(), "a definition is stored when it takes effect, not when committed"


# ------------------------------------------------------------ the interpreters

def _call(world, tmp_path, ref, *, model, inputs=None):  # noqa: F811
    return {"step": "round/2/change->experiment/0", "position": "change->experiment", "round": 2,
            "options": {"definition": ref, "file": "run.sh"}, "inputs": inputs or {},
            "run_dir": tmp_path, **services(world, model=model)}


def test_prompt_edit_rewrites_one_file_and_stages_the_whole_part(world, tmp_path):  # noqa: F811
    ref, _ = OpDefStore(tmp_path / "loop/opdefs").put(REFINE, author="L1", round_=2)
    model = Model()
    from multivac_rsi.loop_operations.declared import prompt_edit
    out = prompt_edit(_call(world, tmp_path, ref, model=model))
    staged = Path(world["workspace"]) / out["candidate"]["path"]
    assert staged.is_dir() and staged.name.startswith("prompt_edit-refine_v1-r2")
    assert (staged / "run.sh").read_text().endswith("# improved\n")
    assert (staged / "helper.txt").read_text() == HELPER
    assert out["edit"]["definition"] == ref and out["edit"]["from"] == "part"
    assert len(model.prompts) == 1 and "Rewrite run.sh" in model.prompts[0]
    assert RUN_SH.strip() in model.prompts[0]


def test_prompt_edit_refines_the_candidate_it_was_given(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import prompt_edit
    ref, _ = OpDefStore(tmp_path / "loop/opdefs").put(REFINE, author="L1", round_=2)
    earlier = Path(world["workspace"]) / "evolved"
    (earlier).mkdir()
    (earlier / "run.sh").write_text("#!/bin/sh\n# evolved\n")
    (earlier / "helper.txt").write_text(HELPER)
    model = Model()
    out = prompt_edit(_call(world, tmp_path, ref, model=model,
                            inputs={"candidate": {"path": "evolved"}}))
    assert out["edit"]["from"] == "candidate:evolved"
    assert "# evolved" in model.prompts[0]


def test_an_interpreter_refuses_a_tampered_or_missing_definition(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, prompt_edit
    store = OpDefStore(tmp_path / "loop/opdefs")
    ref, _ = store.put(REFINE, author="L1", round_=2)
    os.chmod(store.path(ref), 0o644)
    store.path(ref).write_text(json.dumps({**REFINE, "template": "{{file_text}} x"}))
    model = Model()
    with pytest.raises(DeclaredOpRefused, match="no longer matches"):
        prompt_edit(_call(world, tmp_path, ref, model=model))
    with pytest.raises(DeclaredOpRefused, match="no op definition"):
        prompt_edit(_call(world, tmp_path, "other@sha256:" + "0" * 64, model=model))
    assert model.prompts == [], "nothing is spent on a definition that is not what was pinned"


def test_prompt_returns_schema_checked_fields_and_refuses_the_rest(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, prompt
    ref, _ = OpDefStore(tmp_path / "loop/opdefs").put(JUDGE, author="L1", round_=2)
    good = Model(answer='```json\n{"keep": true, "why": "fewer LUTs"}\n```')
    out = prompt(_call(world, tmp_path, ref, model=good, inputs={"candidate": {"path": "x"}}))
    assert out["keep"] is True and out["why"] == "fewer LUTs"
    assert "Round 2" in good.prompts[0]
    for reply in ('{"keep": "yes", "why": "x"}', '{"why": "x"}', "keep it"):
        with pytest.raises(DeclaredOpRefused):
            prompt(_call(world, tmp_path, ref, model=Model(answer=reply),
                         inputs={"candidate": {"path": "x"}}))


def test_a_defined_op_spends_through_the_runs_model_handle_and_nothing_else(world, tmp_path):  # noqa: F811
    """The interpreters' only inference is ``call['model']``, which loop_host wraps on the budget."""
    from multivac_rsi.loop_operations import declared
    ref, _ = OpDefStore(tmp_path / "loop/opdefs").put(JUDGE, author="L1", round_=2)
    spent = []

    class Budgeted(Model):
        def complete(self, prompt, *, system=None, max_tokens=256):
            spent.append(max_tokens)
            return '{"keep": false, "why": "no"}'
    declared.prompt(_call(world, tmp_path, ref, model=Budgeted(),
                          inputs={"candidate": {"path": "x"}}))
    assert spent == [JUDGE["max_tokens"]]
    call = {**_call(world, tmp_path, ref, model=None, inputs={"candidate": {"path": "x"}}),
            "model": None}
    with pytest.raises(declared.DeclaredOpRefused, match="run's model"):
        declared.prompt(call)
    source = Path(declared.__file__).read_text()
    assert "import requests" not in source and "urllib" not in source and "openai" not in source


# ------------------------------------------------------------ the round loop

def test_a_defined_op_is_stored_journaled_and_named_in_steps(tmp_path, monkeypatch):
    """loop_op_defined at the boundary; a later round's steps say prompt_edit@sha256:..."""
    from tests.test_loop_patch import run_with_releases
    config, run = run_with_releases(tmp_path, monkeypatch, {}, rounds=2)
    v0 = config.loop_structure()
    definition = {**REFINE, "inputs": [], "template": "Rewrite {{file_name}}:\n{{file_text}}",
                  "name": "tidy"}
    op = {"name": "tidy", "plugin": "tidy = package:ops.py:vary", "outputs": ["candidate"],
          "options": {"definition": "tidy"}}
    # A package op stands in for the interpreter so the test needs no declared
    # object; what is under test is the store, the event and the step row.
    result = apply_patch(v0, {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": digest(v0),
                              "ops": [{"op": "define_op", "name": "tidy", "definition": definition},
                                      {"op": "replace_op", "at": "change:mutate", "operation": op}]},
                         define=definer(None))
    (ref,) = result.definitions
    # Not an interpreter, so the patch did not pin it; pinned here by hand.
    loop = result.structure.to_dict()
    loop["positions"]["change"][0]["options"]["definition"] = ref
    handed = {"version": "", "kind": "patch", "author": "L1", "note": "t", "loop": loop,
              "ops": result.ops, "patch": {"ops": []}, "definitions": dict(result.definitions)}
    monkeypatch.setattr("multivac_rsi.loop_host.await_the_layer_above",
                        lambda host, journal, round_: {"loop": handed})
    run(config)
    events = [json.loads(line) for line in
              (config.run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
    defined = [e for e in events if e.get("event") == "loop_op_defined"]
    assert [(e["name"], e["ref"], e["round"], e["author"]) for e in defined] == [
        ("tidy", ref, 2, "L1")]
    assert OpDefStore(config.run_dir / "loop/opdefs").get(ref)["name"] == "tidy"
    steps = [json.loads(line) for line in
             (config.run_dir / "loop/steps.jsonl").read_text().splitlines()]
    second = [row for row in steps if row["step"].split("/")[1] == "2" and row.get("definition")]
    assert second and second[0]["definition"] == ref
    assert second[0]["plugin_ref"] == "tidy@" + ref.partition("@")[2]
    assert not any(row.get("definition") for row in steps if row["step"].split("/")[1] == "1")


def test_the_operator_can_define_an_op_and_is_held_to_the_allow_list(tmp_path, monkeypatch):
    from multivac_rsi import agent_cli

    def operator(host):
        chain = StructureChain(Path(host.run_dir) / "loop/structures")
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"ops": [{"op": "swap_plugin", "at": "change:mutate",
                                            "plugin": "mutate = os:system"}]}))
        assert agent_cli.main(["run", "patch-loop", str(host.run_dir), str(bad),
                               "--base-version", chain.current()["digest"]]) == 1

    from tests.test_loop_patch import run_with_releases
    config, run = run_with_releases(tmp_path, monkeypatch, {}, rounds=2, queue={1: operator})
    report = run(config)
    assert report["loop"]["rounds_run"] == 2
    assert not (config.run_dir / "loop/patches/inbox").exists() or not list(
        (config.run_dir / "loop/patches/inbox").iterdir())
