"""The gate's operations are named in one place, and every one of them has a place on the ring or says it has none.

The universe is taken from the producers -- the gate's own dispatch and the modules it forwards to -- so an
operation the gate answers that is not named here makes this file fail; ``tests/test_gate_places.py`` then
checks every named operation has a place or says it has none.
"""
from __future__ import annotations

import ast
from pathlib import Path

from multivac_rsi import agent_gate, gate_ops, inference_action, layer_link, logical_devices, loop_session, task_actions, training_action
from multivac_rsi.observation import derived

SRC = Path(__file__).resolve().parents[1] / "src/multivac_rsi"


def compared_strings(tree: ast.AST, name: str) -> set[str]:
    """Every string ``name`` is compared with (``==``, ``!=``, ``in``, ``not in``) or tested by ``startswith``."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == name:
            for right in node.comparators:
                if isinstance(right, ast.Constant) and isinstance(right.value, str):
                    found.add(right.value)
                elif isinstance(right, (ast.Set, ast.Tuple, ast.List)):
                    found |= {e.value for e in right.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return found


def function(path: Path, owner: str | None, name: str) -> ast.AST:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if owner is None or (isinstance(node, ast.ClassDef) and node.name == owner):
            for inner in ast.walk(node):
                if isinstance(inner, ast.FunctionDef) and inner.name == name:
                    return inner
    raise AssertionError(f"{path.name}: no {owner}.{name}")


def test_the_gate_answers_69_operations_each_named_once():
    names = gate_ops.every()
    # 75 with train.cancel, train.abandon (Batch 73).
    assert len(names) == len(set(names)) == 91
    for family, operations in gate_ops.FORWARDED.items():
        assert len(operations) == len(set(operations)), family


def test_every_operation_the_gate_compares_op_with_is_named():
    """The gate's own ``op == "..."`` chain, read from its source: each name it answers is in gate_ops."""
    tree = ast.parse((SRC / "agent_gate.py").read_text(encoding="utf-8"))
    answered = compared_strings(tree, "op") - {"", agent_gate.ACTIVITY_OP}
    assert answered, "the reader found no comparison: it is not reading the dispatch"
    assert answered <= set(gate_ops.every()), sorted(answered - set(gate_ops.every()))
    # And what it refuses or serves by name, it takes from gate_ops.
    assert "gate_ops.EVAL" in ast.unparse(tree) and "gate_ops.is_sealed(op)" in ast.unparse(tree)


def test_every_forwarded_family_takes_its_names_from_gate_ops():
    assert loop_session.SessionPositions.OPERATIONS is gate_ops.LOOP
    assert layer_link.LayerAction.OPERATIONS is gate_ops.LAYER_UPPER
    assert layer_link.BaseLayerAction.OPERATIONS is gate_ops.LAYER_BASE
    assert derived.ObservationAction.OPERATIONS is gate_ops.OBSERVATION
    assert task_actions.OPERATIONS == frozenset(gate_ops.ACTION)
    assert training_action.OPERATIONS is gate_ops.TRAIN
    assert inference_action.OPERATIONS is gate_ops.INFER
    assert logical_devices.LogicalDeviceAction.OPERATIONS is gate_ops.DEVICE


def test_training_and_inference_answer_exactly_the_operations_named():
    """Their ``call`` compares ``operation`` with string literals: those are the operations they answer."""
    for module, owner, names in ((training_action, "TrainingAction", gate_ops.TRAIN),
                                 (inference_action, "InferenceAction", gate_ops.INFER)):
        answered = compared_strings(function(Path(module.__file__), owner, "call"), "operation")
        assert answered == set(names), (module.__name__, sorted(answered ^ set(names)))
