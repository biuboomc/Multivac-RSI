"""Step 5a: ``insert_layer`` / ``remove_layer`` as typed edits of the stack tree.

What is checked before anything is spawned or stopped: the op shape, the
height cap, the authority (a layer edits only strictly below itself, L0 not
at all, the operator anywhere), that the layer template is the only source of
a new layer's agent configuration, that root-is-top mode inserts below the top
only, and the level/origin recompute after an edit.
"""
from __future__ import annotations

import pytest

from multivac_rsi.loop_operations.stack import StackTree
from multivac_rsi.loop_patch import PATCH_OPS, LoopPatchError, apply_patch, read_patch
from multivac_rsi.loop_structure import LoopStructure

S1 = {"activation": {"plugin": "schedule", "options": {"first_round": 1}}}
S2 = {"activation": {"plugin": "schedule", "options": {"first_round": 2}}}


def host_tree(**kw) -> StackTree:
    # stack.host: platform, one high: L1 over the base run.
    return StackTree([("l1", S1, True), ("base", {}, False)], mode="platform", **kw)


def legacy_tree(**kw) -> StackTree:
    # root-is-top: the root is L2, below it L1 (owned) and the base run.
    return StackTree([("l1", S1, True), ("base", {}, False)], mode="legacy", root_settings=S2, **kw)


def insert(above="L1", settings=S2, **extra):
    return {"op": "insert_layer", "above": above, "layer": "template", "settings": settings, **extra}


def test_stack_ops_are_patch_ops_and_read_like_them():
    assert "insert_layer" in PATCH_OPS and "remove_layer" in PATCH_OPS
    patch = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": "sha256:" + "0" * 64,
             "ops": [insert(), {"op": "remove_layer", "at": "L2"}]}
    assert [op["op"] for op in read_patch(patch)["ops"]] == ["insert_layer", "remove_layer"]
    with pytest.raises(LoopPatchError) as error:
        read_patch({**patch, "ops": [{"op": "remove_layer", "at": "L1", "harness": "x"}]})
    assert error.value.code == "invalid"


def test_a_stack_op_is_not_applied_to_a_loop_structure():
    patch = {"schema_version": "multivac_rsi.loop_patch.v1", "base_version": "sha256:" + "0" * 64,
             "ops": [insert()]}
    with pytest.raises(LoopPatchError) as error:
        apply_patch(LoopStructure.all_free(), patch)
    assert error.value.code == "unsupported"


def test_paths_and_levels_of_a_host_stack():
    tree = host_tree()
    assert tree.paths() == ["L1", "L1/L0"]
    assert tree.height == 1
    assert tree.levels() == {"origin": 0, "root": None,
                             "layers": [{"key": "l1", "index": 1, "level": 1},
                                        {"key": "base", "index": 0, "level": 0}]}


def test_insert_above_the_top_of_a_host_stack_and_recompute():
    tree = host_tree(max_height=3)
    edit = tree.check(insert(), author="operator")
    assert edit == {"op": "insert_layer", "position": 0, "settings": S2}
    grown = tree.inserted(0, "l2", S2)
    assert grown.paths() == ["L2", "L2/L1", "L2/L1/L0"]
    assert [row["key"] for row in grown.levels()["layers"]] == ["l2", "l1", "base"]
    assert grown.height == 2
    shrunk = grown.removed(0)
    assert shrunk.paths() == ["L1", "L1/L0"] and shrunk.height == 1


def test_accepted_top_recomputes_origin_so_top_is_l0():
    grown = host_tree(accepted="top", max_height=3).inserted(0, "l2", S2)
    levels = grown.levels()
    assert levels["origin"] == 2
    assert [(row["key"], row["level"]) for row in levels["layers"]] == [("l2", 0), ("l1", -1), ("base", -2)]
    assert grown.paths()[0] == "L0"


def test_height_cap():
    tree = host_tree(max_height=1)
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(), author="operator")
    assert error.value.code == "not_allowed" and "max_height" in str(error.value)


@pytest.mark.parametrize("extra", [{"agent": {"harness": "codex"}}, {"driver": {"model": "x"}},
                                   {"harness_profile": "/tmp/h"}, {"budget": {"wall_s": 1}},
                                   {"image": "busybox"}])
def test_the_template_is_the_only_source_of_agent_config(extra):
    tree = host_tree(max_height=3)
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(settings={**S2, **extra}), author="operator")
    assert error.value.code == "not_allowed" and "layer_template" in str(error.value)
    with pytest.raises(LoopPatchError) as error:
        tree.check({**insert(), "layer": {"config": "/x.json"}}, author="operator")
    assert error.value.code == "not_allowed" and "layer_template" in str(error.value)


def test_bad_settings_are_invalid():
    with pytest.raises(LoopPatchError) as error:
        host_tree(max_height=3).check(insert(settings={"max_turns_per_activation": 0}), author="operator")
    assert error.value.code == "invalid"


def test_authority_a_layer_edits_only_strictly_below_itself():
    tree = legacy_tree(max_height=4)
    # L1 cannot insert above itself (between the root L2 and L1) ...
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(above="L1"), author="L1")
    assert error.value.code == "not_allowed" and "below itself" in str(error.value)
    # ... nor remove itself.
    with pytest.raises(LoopPatchError) as error:
        tree.check({"op": "remove_layer", "at": "L1"}, author="L1")
    assert error.value.code == "not_allowed"
    # L0 has no edit rights at all.
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(above="L1/L0"), author="L0")
    assert error.value.code == "not_allowed" and "L0" in str(error.value)
    # The root's own Agent edits below itself.
    assert tree.check(insert(above="L1"), author="L2")["position"] == 0
    # An author that is not in the stack is refused.
    with pytest.raises(LoopPatchError):
        tree.check(insert(), author="L7")


def test_legacy_mode_inserts_below_the_top_only():
    tree = legacy_tree(max_height=4)
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(above="L2"), author="operator")
    assert error.value.code == "not_allowed" and "stack.host" in str(error.value)
    assert tree.check(insert(above="L1"), author="operator")["position"] == 0
    grown = tree.inserted(0, "new", S2)
    # The root is renumbered with the tree: it is L3 now, the inserted layer L2.
    assert grown.levels()["root"] == {"index": 3, "level": 3}
    assert grown.paths() == ["L2", "L2/L1", "L2/L1/L0"]


def test_only_the_roots_own_lower_is_edited_in_this_step():
    tree = host_tree(max_height=4).inserted(0, "l2", S2)
    with pytest.raises(LoopPatchError) as error:
        tree.check(insert(above="L2/L1"), author="operator")
    assert error.value.code == "unsupported"


def test_remove_needs_a_layer_whose_lower_the_root_owns():
    # Host mode: L2 inserted over L1, which the host owns -> removable.
    tree = host_tree(max_height=4).inserted(0, "l2", S2)
    assert tree.check({"op": "remove_layer", "at": "L2"}, author="operator") == {
        "op": "remove_layer", "position": 0}
    # The base run is never removed.
    with pytest.raises(LoopPatchError) as error:
        host_tree().check({"op": "remove_layer", "at": "L1/L0"}, author="operator")
    assert error.value.code in {"not_allowed", "unsupported"}
    # L1 started the base run itself, so the host cannot adopt it: not removable here.
    with pytest.raises(LoopPatchError) as error:
        host_tree().check({"op": "remove_layer", "at": "L1"}, author="operator")
    assert error.value.code == "unsupported" and "owned" in str(error.value)


def test_unknown_path_is_invalid():
    with pytest.raises(LoopPatchError) as error:
        host_tree(max_height=3).check(insert(above="L9"), author="operator")
    assert error.value.code == "invalid"
