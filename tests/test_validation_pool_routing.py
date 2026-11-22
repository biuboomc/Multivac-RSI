"""Every validation lease names the pool its work belongs to.

A compute block that names no charged group takes the site profile's default,
and a default is the wrong thing to rely on here: the cluster's CPU work and
its GPU work live in two different groups, so one default cannot be right for
both, and the one a profile happens to carry may be right for neither.  A
configuration that leans on it submits, sits unschedulable until its readiness
deadline, and then fails with a lease error that mentions no group and no node
selector -- which is how the same misrouting went unexplained from 11-01 to
11-05.

The addresses themselves are site values and stay in the git-ignored profile;
what the configurations carry, and what this asserts, are the placeholders.

A configuration may name the pool once in its run-level ``placement`` section
instead of in every compute block; what is checked is the effective placement
each lease ends up with, the same one ``RunConfig.load`` sees.
"""

import json
from pathlib import Path

import pytest

from multivac_rsi.placement import apply_placement

ROOT = Path(__file__).parents[1]
CPU_POOL = "{site:cpu_charged_group}"
GPU_POOL = "{site:gpu_pool_charged_group}"


def effective(path):
    return apply_placement(json.loads(path.read_text(encoding="utf-8")))


def validation_configs():
    return sorted((ROOT / "examples/run_configs").glob("val_*.json"))


def compute_blocks(document):
    """Every ``(path, options)`` in the document that leases workers."""
    found = []

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                here = path + "/" + key
                if key.endswith("compute") and isinstance(value, dict) and "options" in value:
                    found.append((here, value["options"]))
                walk(value, here)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, "%s[%d]" % (path, index))

    walk(document, "")
    return found


def test_the_validation_set_exists():
    """Without this, every check below would pass by iterating nothing.

    A floor, not a count: this guards against a glob that matches nothing, and
    an exact number turns every config added to the validation set into a
    failure here. It was written at 5 and was already failing at 11.
    """
    assert len(validation_configs()) >= 5


@pytest.mark.parametrize("path", validation_configs(), ids=lambda p: p.stem)
def test_every_validation_lease_names_a_pool(path):
    document = effective(path)
    blocks = compute_blocks(document)
    assert blocks, path.stem
    for where, options in blocks:
        group = options.get("charged_group")
        assert group in (CPU_POOL, GPU_POOL), (path.stem, where, group)


@pytest.mark.parametrize("path", validation_configs(), ids=lambda p: p.stem)
def test_the_agent_worker_of_every_validation_run_is_cpu_work(path):
    """All five run the agent itself on CPU, so all five name the CPU pool.

    The GPU pool appears in this set only for AI4AI's replay leases, which the
    task's own evaluation requests with ``gpu=1``.
    """
    document = effective(path)
    assert document["agent"]["worker"]["resources"].get("gpu", 0) == 0, path.stem
    assert document["compute"]["options"]["charged_group"] == CPU_POOL, path.stem
