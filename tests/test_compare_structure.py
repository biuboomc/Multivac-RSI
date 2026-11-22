"""Step 7: a comparison says which runs changed their loop or stack on the way.

Two curves on one axis are still comparable when one run's stack grew and
shrank, but it is part of "what differs between them", so each series carries
what changed and the comparison names the runs that changed.
"""
from __future__ import annotations

from multivac_rsi.run_compare import compare, series
from tests.test_run_compare import Facts, charts, curve, point  # noqa: F401
from tests.test_run_structure import _host


def test_each_series_says_what_changed_and_the_comparison_names_it(charts, tmp_path):  # noqa: F811
    edited = _host(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()
    for name in (edited.name, plain.name):
        charts[name] = curve(points=[point(0, "reference", .3, .3, 0), point(1, "candidate", .4, .4, 10, True)])
    line = series(edited, Facts(edited.name))
    assert line["changed"] == {"structure_versions": 1, "stack_edits": 2, "refused_patches": 1,
                               "definitions": 1, "script_leases": 1}
    assert series(plain, Facts(plain.name))["changed"] == {
        "structure_versions": 0, "stack_edits": 0, "refused_patches": 0, "definitions": 0, "script_leases": 0}
    both = compare([edited, plain], {edited.name: Facts(edited.name), plain.name: Facts(plain.name)})
    assert both["comparable"] is True
    assert both["changed"] == [edited.name]
