"""FlashRSI's ending when no probe measured anything names every output it declares.

acc11o-1126a's ``evolve`` declares ``population, candidate, probes, selection``.
Its "every variant repeats" ending returned ``selection: None``; its "no probe
returned the metric" ending did not return ``selection`` at all, and the loop
runner refuses a step that leaves a declared output unset
(``LoopRunError``) -- which ends the lap as ``operation_failed``, the ending
#11 is being fixed away from. Once an evaluation whose leases failed is an
unmeasured probe row rather than the run broken, this is the ending a probe
call whose baseline's lease failed reaches: the call is short-circuited, so
every row is unmeasured.
"""
from __future__ import annotations

import pytest

from test_adapted_algorithms import world  # noqa: F401 - the fixture

LEASE = "lease-3f6ead4b12b5"



def test_flashrsi_measures_nothing_when_the_baselines_lease_failed(world, tmp_path):
    """The short-circuit's shape, as the algorithm reads it: every row unmeasured."""
    from multivac_rsi.eval_broker import _unmeasured_probe_row
    from multivac_rsi.loop_runner import LoopRunner
    from test_adapted_algorithms import OPTIONS, RUN_SH, Model, _flashrsi_structure, services

    infrastructure = {"kind": "infrastructure", "lease_id": LEASE,
                      "evaluation_handle": "eval-3f6ead4b12b5"}
    offered = []

    def evaluate(*, candidates, level, changed_surface=None, rationale=None):
        offered.append(list(candidates))
        return {"billed": False, "accepted": True, "candidates": [
            _unmeasured_probe_row(path, "0" * 64, infrastructure, attempted=index == 0)
            for index, path in enumerate(candidates)]}

    here = world
    runner = LoopRunner(_flashrsi_structure(OPTIONS), run_dir=tmp_path / "loop",
                        services=services(here, model=Model(lambda n: RUN_SH + "# variant %d\n" % n),
                                          evaluate=evaluate))
    lap = runner.lap(1)
    out = lap.carried
    assert out["probes"]["measured"] == 0
    assert out["candidate"] is None and out["selection"] is None
    assert out["population"]["baseline_score"] is None
    # The baseline is the first candidate of the one call.
    assert offered and offered[0][0].endswith("baseline")
