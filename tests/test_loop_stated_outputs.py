"""A lap record carries what each operation said, not only which names it said.

A step row used to record ``outputs`` as a sorted list of names. When the
question was whether ``mutate``'s retry had fired -- an operation's own
statement about its own work -- the record could not answer it, and the answer
had to be inferred from the monitor's refusal and from a digest being absent
from a receipt. An operation's statements are the evidence a research record is
for, so the row now carries them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.loop_runner import STATED_CHARS, LoopRunner, stated_outputs
from multivac_rsi.loop_structure import LoopStructure, Position


def test_declared_values_are_carried_as_values():
    out = stated_outputs({"verdict": {"keep": True, "version_id": "v1"},
                          "count": 3, "name": "mutate"})
    assert out == {"verdict": {"keep": True, "version_id": "v1"},
                   "count": 3, "name": "mutate"}


def test_a_large_value_is_truncated_and_says_so():
    """Announced when it bites, unlike a silent cut.

    The trajectory journal keeps at most eight items of a list field with no
    marker, and that made a nine-operation lap read as an eight-operation one
    -- which I read as a resolution failure before checking. A cap that does
    not announce itself produces a confident wrong reading.
    """
    out = stated_outputs({"candidate": "x" * (STATED_CHARS * 2)})
    row = out["candidate"]
    assert row["truncated_chars"] > STATED_CHARS
    assert len(row["head"]) == STATED_CHARS


def test_an_object_handle_is_rendered_rather_than_dropped():
    """``default=str`` means most objects arrive as their repr, which is enough
    to tell "this was a handle" from "it said nothing"."""
    class Handle:
        def __repr__(self):
            return "<a compute lease>"

    out = stated_outputs({"lease": Handle()})
    assert out["lease"] == "<a compute lease>"


def test_a_value_json_cannot_render_is_named_by_its_type():
    """A non-string mapping key is what actually defeats ``json.dumps``."""
    out = stated_outputs({"m": {(1, 2): "tuple key"}})
    assert out["m"] == {"unserialisable": "dict"}


def test_nothing_stated_is_an_empty_mapping_not_a_missing_key():
    assert stated_outputs({}) == {}


OPS = '''
def declares(call):
    return {"verdict": {"keep": True, "tried_twice": True},
            "undeclared": "this is not part of what the loop promised"}
'''


def test_a_step_row_answers_what_the_operation_said(tmp_path):
    structure = LoopStructure.from_dict({"positions": {"change": [{
        "name": "declares",
        "plugin": "declares = multivac_rsi_algo_rsihub.operations:select",
        "outputs": ["verdict"]}]}})
    # Run the operator directly through the runner with a stub, so the row is
    # the real one the host writes.
    runner = LoopRunner(structure, run_dir=tmp_path, services={},
                        operations={"declares": lambda call: {
                            "verdict": {"keep": True, "tried_twice": True},
                            "undeclared": "not promised"}})
    lap = runner.lap(1)
    row = lap.steps[0].to_dict()
    assert row["outputs"] == ["verdict"]
    assert row["stated"] == {"verdict": {"keep": True, "tried_twice": True}}
    # Only the declared half: the undeclared one is not part of what the loop
    # promised anybody, and the pool already excludes it.
    assert "undeclared" not in row["stated"]
