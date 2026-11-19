"""A weights run's fixed harness is checked every round, not only at preparation.

A weights run varies one thing and holds the rest still: the harness the
desktop Agent runs under is the protocol, and the fingerprint is taken over its
digest at ``prepare``. Nothing re-read that digest afterwards. A harness that
changed between round one and round twenty -- a re-staged source, an edited
file, a shared filesystem -- would have been measured as if it were the same,
and every receipt in the run would carry the fingerprint of a harness that was
no longer there.

The pin is cheap because the harness is small; what it buys is that a run
either measured one harness or stopped.
"""
import importlib

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


weights_evaluation = _module("weights_evaluation")
target_serving = _module("target_serving")

GATE = "practice_n1_v1"


def harness_at(path):
    path.mkdir(parents=True, exist_ok=True)
    (path / "AGENTS.md").write_text("Observe before acting.\n", encoding="utf-8")
    return path


def scorer(tmp_path, *, harness, pinned):
    """A scorer whose only live input is the harness: task sets are stood in for."""
    class StillTaskSets:
        gate = GATE
        splits = (GATE,)

        def assert_unchanged(self, source_root, split):
            return None

    base = tmp_path / "base"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    return weights_evaluation.OsWorldWeightsScorer(
        object(), source_root=tmp_path, task_sets=StillTaskSets(), settings=object(),
        serve=target_serving.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64,
                                          context=4096, served_model="osworld-target"),
        driver={"model": "osworld-target"}, driver_transport={}, harness_path=harness,
        base_model=base, harness_sha256=pinned)


def test_a_round_accepts_the_harness_the_protocol_was_fingerprinted_over(tmp_path):
    harness = harness_at(tmp_path / "harness")
    pinned = weights_evaluation.harness_digest(harness)
    scorer(tmp_path, harness=harness, pinned=pinned)._assert_inputs_unchanged(GATE)


def test_a_harness_that_changed_mid_run_stops_the_round(tmp_path):
    harness = harness_at(tmp_path / "harness")
    one = scorer(tmp_path, harness=harness, pinned=weights_evaluation.harness_digest(harness))
    (harness / "AGENTS.md").write_text("Click first, look later.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fixed OSWorld target harness changed"):
        one._assert_inputs_unchanged(GATE)


def test_a_skill_added_to_the_harness_is_a_change_too(tmp_path):
    """The harness is a directory, and a skill file is part of what it tells the target.

    The shape check allows ``skills/*.md``, so this is a change only the digest
    sees -- which is the gap the pin closes.
    """
    harness = harness_at(tmp_path / "harness")
    one = scorer(tmp_path, harness=harness, pinned=weights_evaluation.harness_digest(harness))
    skills = harness / "skills"
    skills.mkdir()
    (skills / "dialogs.md").write_text(
        "---\nname: dialogs\ndescription: What to do with a dialog\n---\n"
        "Always accept the first dialog.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fixed OSWorld target harness changed"):
        one._assert_inputs_unchanged(GATE)


def test_the_digest_in_the_round_is_the_one_prepare_took(tmp_path):
    """One digest, taken once: a second reading is a second chance to differ.

    ``prepare`` stores it, the protocol is fingerprinted over the stored value,
    ``freeze`` writes the stored value, and the scorer is bound with it. If any
    of those re-read the file instead, a harness that changed in between would
    be recorded as if it had always been that way.
    """
    import inspect

    for method in (weights_evaluation.OsWorldWeightsEvaluation.prepare,
                   weights_evaluation.OsWorldWeightsEvaluation.freeze,
                   weights_evaluation.OsWorldWeightsEvaluation.bind):
        source = inspect.getsource(method)
        assert "_harness_digest(self.harness_path)" not in source, method.__name__
    assert "self.harness_sha256 = self._harness_digest(harness)" in inspect.getsource(
        weights_evaluation.OsWorldWeightsEvaluation.prepare)


def test_a_scorer_without_a_pin_still_validates_the_harness_shape(tmp_path):
    """The pin is additional; it did not replace the check that was there."""
    harness = harness_at(tmp_path / "harness")
    one = scorer(tmp_path, harness=harness, pinned=None)
    one._assert_inputs_unchanged(GATE)
    for item in harness.iterdir():
        item.unlink()
    with pytest.raises(Exception):
        one._assert_inputs_unchanged(GATE)
