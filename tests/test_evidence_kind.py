"""Three kinds of evidence, recorded on the result, never pooled together."""
from __future__ import annotations

import pytest

from multivac_rsi.evidence_kind import (
    DETAIL_KEY,
    EvidenceKind,
    EvidenceKindError,
    comparable,
    is_marked,
    kind_of,
    mark,
    one_kind,
    pooled_mean,
)
from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
    VersionResult,
)


def result(value, kind=None, metric="score", **kwargs):
    detail = mark(kind) if kind is not None else {}
    return VersionResult(version_id="o@v0000", metric=metric, value=value,
                         detail=detail, **kwargs)


# ------------------------------------------------------------ the three kinds
def test_three_kinds_and_only_sealed_is_measured_by_the_platform():
    assert [k.value for k in EvidenceKind] == ["sealed", "agent_set", "real_deployment"]
    assert EvidenceKind.SEALED.measured_by_platform
    assert not EvidenceKind.AGENT_SET.measured_by_platform
    assert not EvidenceKind.REAL_DEPLOYMENT.measured_by_platform


def test_only_a_real_deployment_fails_to_return_on_the_platform_clock():
    assert not EvidenceKind.REAL_DEPLOYMENT.returns_on_platform_clock
    assert EvidenceKind.SEALED.returns_on_platform_clock
    assert EvidenceKind.AGENT_SET.returns_on_platform_clock


def test_a_fourth_kind_is_refused_by_name():
    with pytest.raises(EvidenceKindError) as error:
        kind_of({DETAIL_KEY: "vibes"})
    assert "sealed" in str(error.value) and "real_deployment" in str(error.value)


# ------------------------------------------------------------------ recording
def test_the_kind_is_recorded_on_the_result_detail():
    detail = mark(EvidenceKind.AGENT_SET, {"measure": "the agent's own rubric"})
    assert detail[DETAIL_KEY] == "agent_set"
    assert detail["measure"] == "the agent's own rubric"
    assert kind_of(detail) is EvidenceKind.AGENT_SET


def test_remarking_the_same_kind_is_fine_and_a_different_kind_is_refused():
    once = mark("sealed")
    assert mark("sealed", once) == once
    with pytest.raises(EvidenceKindError, match="already marked"):
        mark("agent_set", once)


def test_an_unmarked_result_is_refused_rather_than_assumed_sealed():
    bare = result(1.0)
    assert not is_marked(bare)
    with pytest.raises(EvidenceKindError) as error:
        kind_of(bare)
    assert "unmarked result is not a sealed one" in str(error.value)


def test_the_kind_is_read_off_a_result_a_serialised_result_or_a_bare_detail():
    row = result(1.0, EvidenceKind.REAL_DEPLOYMENT)
    assert kind_of(row) is EvidenceKind.REAL_DEPLOYMENT
    assert kind_of(row.to_dict()) is EvidenceKind.REAL_DEPLOYMENT
    assert kind_of(dict(row.detail)) is EvidenceKind.REAL_DEPLOYMENT


# -------------------------------------------------------------- the guard
def test_three_kinds_must_not_land_in_one_comparison():
    rows = [result(1.0, EvidenceKind.SEALED),
            result(2.0, EvidenceKind.AGENT_SET),
            result(3.0, EvidenceKind.REAL_DEPLOYMENT)]
    with pytest.raises(EvidenceKindError) as error:
        one_kind(rows)
    assert "3 different kinds of claim" in str(error.value)
    assert not comparable(rows[0], rows[1])
    assert comparable(rows[0], result(9.0, EvidenceKind.SEALED))


def test_pooling_refuses_a_mixed_collection_instead_of_returning_a_number():
    with pytest.raises(EvidenceKindError):
        pooled_mean([result(1.0, EvidenceKind.SEALED),
                     result(3.0, EvidenceKind.REAL_DEPLOYMENT)])


def test_pooling_refuses_two_metrics_because_a_mean_of_them_has_no_unit():
    with pytest.raises(EvidenceKindError, match="no common mean"):
        pooled_mean([result(1.0, EvidenceKind.SEALED, metric="mean_lut_ratio"),
                     result(3.0, EvidenceKind.SEALED, metric="accuracy")])


def test_pooling_one_kind_of_one_metric_reports_the_kind_with_the_mean():
    pooled = pooled_mean([result(1.0, EvidenceKind.AGENT_SET),
                          result(2.0, EvidenceKind.AGENT_SET)])
    assert pooled.kind is EvidenceKind.AGENT_SET
    assert pooled.count == 2 and pooled.mean == pytest.approx(1.5)
    assert pooled.to_dict()["evidence_kind"] == "agent_set"


def test_pooling_nothing_is_refused_rather_than_called_zero():
    with pytest.raises(EvidenceKindError, match="no results"):
        pooled_mean([])


# ------------------------------------------- it survives the existing ledger
def test_the_kind_survives_the_ledger_without_changing_the_result_record(tmp_path):
    """Nothing in improvement_object.py had to change: the mark rides in detail."""
    (tmp_path / "skill.md").write_text("one skill", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="front-door-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="skill", role=PartRole.SKILL, location="skill.md",
                          mutable=True),))
    ledger = VersionLedger(tmp_path / "ledger")
    version = ledger.commit_boundary(declaration, tmp_path,
                                     produced_by="round/1/experiment->observe/0")
    ledger.record_result(version.version_id, metric="mean_lut_ratio", value=0.91,
                         detail=mark(EvidenceKind.REAL_DEPLOYMENT, {"reported_by": "operator"}),
                         billed=False)
    stored = ledger.results(version.version_id)
    assert len(stored) == 1
    assert kind_of(stored[0]) is EvidenceKind.REAL_DEPLOYMENT
    assert stored[0].detail["reported_by"] == "operator"
    assert stored[0].billed is False, "a real-world cost is not GPU-seconds"
