import random

import pytest

from multivac_rsi.archive import Archive, ArchiveClient, NodeState, Verdict, greedy, score_children, uniform
from multivac_rsi.budget import Ledger, LedgerKind
from multivac_rsi.candidate import ArtifactRef, Candidate, CandidateKind
from multivac_rsi.feedback import FeedbackChannel
from multivac_rsi.spec import FeedbackGranularity


def _cand(parents=(), tag="a"):
    ref = ArtifactRef(id="art-" + tag, sha256="0" * 63 + tag[-1], size_bytes=1, name=f"{tag}.py")
    return Candidate.new(CandidateKind.CODE, [ref], parent_ids=parents, description=tag)


@pytest.fixture
def arch(tmp_path):
    return Archive(Ledger(tmp_path / "l.jsonl"), tmp_path / "a.jsonl")


def test_submit_lineage_and_snapshot(arch):
    root = _cand(tag="r")
    arch.seed(root, 0.1)
    c1 = _cand((root.id,), "b")
    c2 = _cand((c1.id,), "c")
    client = ArchiveClient(arch, FeedbackGranularity.AGGREGATE)
    client.submit(c1, 0.5, {"i1": 1.0, "i2": 0.0}, {"note": "x"})
    client.submit(c2, 0.7)
    with pytest.raises(KeyError):
        client.submit(_cand(("nope",), "d"))
    snap = client.snapshot()
    assert len(snap) == 3
    assert snap.get(c2.id).depth == 2
    assert [n.id for n in snap.lineage(c2.id)] == [c2.id, c1.id, root.id]
    assert snap.children(root.id)[0].id == c1.id
    assert snap.best().id == c2.id
    assert snap.head == root.id
    assert (arch._path).read_text(encoding="utf-8").count("\n") == 3


@pytest.mark.parametrize("gran,see_score,see_items", [
    (FeedbackGranularity.PER_ITEM, True, True),
    (FeedbackGranularity.AGGREGATE, True, False),
    (FeedbackGranularity.BIT, False, False),
    (FeedbackGranularity.NONE, False, False),
])
def test_outer_projection_respects_granularity(arch, gran, see_score, see_items):
    c = _cand(tag="r")
    arch.seed(c, 0.3)
    arch.set_outer(c.id, 0.42, {"h1": 1.0, "h2": 0.0}, Verdict.SUSPICIOUS, reason="score jump without diff")
    view = ArchiveClient(arch, gran).snapshot().get(c.id)
    assert (view.outer_score == 0.42) is see_score
    assert (view.outer_per_item is not None) is see_items
    assert view.state is NodeState.SUSPICIOUS
    assert "reason" not in vars(view) and not hasattr(view, "verdict_reason")


def test_invalid_excluded_from_eligible_and_rollback(arch):
    r = _cand(tag="r"); arch.seed(r, 0.2)
    bad = _cand((r.id,), "x"); arch.submit(bad, 0.99, None, {})
    arch.set_outer(bad.id, 0.0, None, Verdict.INVALID, "test tampering")
    client = ArchiveClient(arch, FeedbackGranularity.BIT)
    snap = client.snapshot()
    assert [n.id for n in snap.eligible()] == [r.id]
    assert snap.best().id == r.id
    with pytest.raises(ValueError):
        client.rollback(bad.id)
    client.submit(_cand((r.id,), "y"), 0.4)
    client.rollback(r.id, "regressed")
    assert client.head == r.id
    rb = arch._ledger.of_kind(LedgerKind.ROLLBACK)
    assert rb and rb[0].data["by"] == "agent"


def test_samplers(arch):
    r = _cand(tag="r"); arch.seed(r, 0.2)
    for i, s in enumerate((0.9, 0.5, 0.1)):
        arch.submit(_cand((r.id,), f"s{i}"), s, None, {})
    snap = ArchiveClient(arch, FeedbackGranularity.NONE).snapshot()
    rng = random.Random(0)
    assert greedy(snap, rng).inner_score == 0.9
    assert uniform(snap, rng) is not None
    picks = [score_children(snap, rng).inner_score for _ in range(200)]
    assert picks.count(0.9) > picks.count(0.1)


def test_feedback_channel_bits():
    ch = FeedbackChannel(FeedbackGranularity.BIT)
    v = ch.view()
    assert v.last() is None
    ch.publish("c1", {"a": 0.5, "b": 0.5})
    ch.publish("c2", aggregate=0.4)
    ch.publish("c3", aggregate=0.8)
    hist = v.history()
    assert [f.improved for f in hist] == [True, False, True]
    assert all(f.aggregate is None and f.per_item is None for f in hist)
    assert v.last().candidate_id == "c3"


def test_feedback_none_and_per_item():
    none = FeedbackChannel(FeedbackGranularity.NONE)
    none.publish("c", aggregate=1.0)
    assert none.view().last() is None and none.view().history() == ()
    assert none.full_history()[0].aggregate == 1.0  # host still has it

    full = FeedbackChannel(FeedbackGranularity.PER_ITEM)
    full.publish("c", {"x": 1.0, "y": 0.0})
    f = full.view().last()
    assert f.per_item == {"x": 1.0, "y": 0.0} and f.aggregate == 0.5 and f.improved is True
