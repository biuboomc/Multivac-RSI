"""The OSWorld profile registry names files that exist and say they are that profile.

``runner.py``'s ``_PROFILE_FILES`` maps a split name to a file under the task
package's ``eval/``. ``load_task_profile`` refuses an unknown name, reads the
mapped file, and does refuse a file whose ``profile_id`` is not the name it was
asked for (``runner.py:390``) -- so neither mutation can mis-score a run. What
nothing did was *call* it: the registry was reached only from a launch, so a
registry that cannot load was discoverable by starting a run and not before.
Measured by the reviewing session: both arms of the obvious mutation -- a value
pointing at a filename that is not there, and two values swapped -- left the
suite green. Measured here: both arms turn this file red (the arms and their
failing lines are in the report beside this commit).

That is the same shape as the four other defects on this line: accepted by
every check, fatal a minute into a run. This file moves the refusal to where it
costs nothing.

Both directions are pinned, because one of them is a universe: a profile file
added to ``eval/`` and registered nowhere is a split the configurations cannot
name, and a registry entry with no file is a refusal that waits for a run.
"""
import importlib
import json
from pathlib import Path

import pytest

runner = importlib.import_module("multivac_rsi_evals_osworld.runner")

PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/osworld_harness"
EVAL = PACKAGE / "eval"
REGISTRY = dict(runner._PROFILE_FILES)
ON_DISK = sorted(path.name for path in EVAL.glob("profile_*.json"))


def test_the_registry_is_not_empty():
    """Otherwise every check below passes by reading nothing."""
    assert len(REGISTRY) >= 2, REGISTRY


@pytest.mark.parametrize("name", sorted(REGISTRY), ids=sorted(REGISTRY))
def test_each_registered_profile_is_a_file_that_names_itself(name):
    path = EVAL / REGISTRY[name]
    assert path.is_file(), "%s maps to %s, which is not in %s" % (name, REGISTRY[name], EVAL)
    profile = json.loads(path.read_text(encoding="utf-8"))
    assert profile.get("profile_id") == name, (
        "%s maps to %s, whose profile_id is %r: a run would load one split's tasks and "
        "record the other split's name" % (name, REGISTRY[name], profile.get("profile_id"))
    )


def test_every_profile_file_is_registered():
    """The universe side: a file no entry names is a split nothing can select."""
    assert sorted(REGISTRY.values()) == ON_DISK, (
        "registered %s but eval/ holds %s" % (sorted(REGISTRY.values()), ON_DISK))


@pytest.mark.parametrize("name", sorted(REGISTRY), ids=sorted(REGISTRY))
def test_the_loader_accepts_every_registered_name(name):
    """The mapping is reached through the loader, so ask it rather than the dict."""
    profile = runner.load_task_profile(name, package_root=PACKAGE)
    assert profile["id"] == name, profile.get("id")
