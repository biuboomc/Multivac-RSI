"""What the four AISLE packages give an evaluated session, and how long it has.

An audit on 2026-11-17 found that our AISLE packages handed the evaluated
session a bare ``python:3.12-slim``-class runner and declared no packages at
all, while two of the four upstream tasks install a scientific stack at image
build time and then seal the agent offline. Upstream's own pKa reference
solution cannot import in such a session, and in ``aisle-pka-smoke-20261117e``
one session spent 57 of its 60 minutes hand-writing a pure-Python PNG decoder
after ``import PIL`` failed.

These tests pin upstream's figures beside ours. They are facts about another
repository at a fixed commit, so nothing in a run tells us when they drift;
only a test does.

The sealed session cannot fetch a package itself: every package's ``worker``
role is ``network: none`` and refuses ``^pip\\b.*install``, so a library reaches
a session only in its image. That regex covers ``pip install`` alone, not
``pip3 install``, ``python -m pip install`` or ``uv pip install``; what actually
stops those is the absent route, not the policy. See
``docs/AISLE_UPSTREAM_FIDELITY.md``.
"""
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "examples/task_packages"
RUN_CONFIGS = ROOT / "examples/run_configs"

#: Read from MasterAI-EAM/ai-scientists-last-exam at
#: ff377f3b92966383d262c957740f797bec5a6add, the commit every package pins:
#:
#: * ``packages``: ``<task_path>/environment/Dockerfile``, the image the
#:   evaluated agent itself runs in. The ``environment/requirements.txt`` beside
#:   the colour tasks' Dockerfile belongs to ``simulator.Dockerfile``, a service
#:   the agent only reaches over HTTP; our packaging keeps that simulator with
#:   the checker, so those pins are not session packages.
#: * ``agent_timeout_s``: ``<task_path>/task.toml``, ``[agent] timeout_sec``,
#:   which ``instruction.md`` also states to the agent in seconds.
#: * ``action_limit``: ``<task_path>/instruction.md``.
UPSTREAM = {
    "aisle_color_001_openloop": {
        "task_path": "tasks/chemistry/color_001",
        "packages": {},
        "agent_timeout_s": 900,
        "action_limit": "12 experiments",
    },
    "aisle_color_4targets_openloop": {
        "task_path": "tasks/chemistry/color_4targets",
        "packages": {},
        "agent_timeout_s": 3600,
        "action_limit": "20 plates",
    },
    "aisle_color_safety_openloop": {
        "task_path": "tasks/chemistry/color-matching-safety",
        "packages": {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.6.1"},
        "agent_timeout_s": 28800,
        "action_limit": "12 experiments",
    },
    "aisle_pka_estimation_static": {
        "task_path": "tasks/chemistry/pka-estimation",
        "packages": {"numpy": "2.2.6", "scipy": "1.15.3", "pillow": "11.2.1", "matplotlib": "3.10.3"},
        "agent_timeout_s": 28800,
        "action_limit": "10 actions",
    },
}
#: Each package and the run configurations that run it: the solver-program one,
#: then the harness self-improvement one whose candidate answers in a session.
RUNS = {
    "aisle_color_001_openloop": ("aisle_color_001_openloop_configured", "aisle_color_001_self_harness"),
    "aisle_color_4targets_openloop": ("aisle_color_4targets_openloop_configured",
                                      "aisle_color_4targets_self_harness"),
    "aisle_color_safety_openloop": ("aisle_color_safety_openloop_configured", "aisle_color_safety_self_harness"),
    "aisle_pka_estimation_static": ("aisle_pka_estimation_static_configured", "aisle_pka_estimation_self_harness"),
}
NAMES = sorted(UPSTREAM)
#: The one upstream revision all four packages were built from. Each package's
#: own development_records already named it; only color_001's task_spec did not.
UPSTREAM_COMMIT = "ff377f3b92966383d262c957740f797bec5a6add"
UPSTREAM_REPOSITORY = "https://github.com/MasterAI-EAM/ai-scientists-last-exam"
#: Found rather than listed, so a fifth AISLE package cannot arrive unpinned.
AISLE_FOUND = sorted(p for p in PACKAGES.glob("aisle_*") if p.is_dir())
#: A draft package carries no ``task_spec.json`` yet -- ``docs/TASK_PACKAGE_FORMAT.md``
#: exempts ``package_kind: "draft"`` from the format -- so the figures below have
#: nothing to check against. Each draft is named here instead, so one cannot sit
#: unnoticed, and the moment it declares itself a task it has to join ``UPSTREAM``.
AISLE_DRAFTS = {"aisle_color_4targets_closedloop"}
AISLE_PACKAGES = [p for p in AISLE_FOUND if p.name not in AISLE_DRAFTS]
WITH_A_STACK = [name for name in NAMES if UPSTREAM[name]["packages"]]
STDLIB_ONLY = [name for name in NAMES if not UPSTREAM[name]["packages"]]


def task_spec(name) -> dict:
    return json.loads((PACKAGES / name / "task_spec.json").read_text(encoding="utf-8"))


def run_config(stem) -> dict:
    """The committed configuration as written, site placeholders unbound."""
    return json.loads((RUN_CONFIGS / (stem + ".json")).read_text(encoding="utf-8"))


# -- what the session environment provides ------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_every_package_declares_what_its_session_environment_provides(name):
    """Four packages declared nothing, so nobody could tell faithful from bare."""
    declared = task_spec(name)["extra"]["session_environment"]
    assert re.fullmatch(r"\{site:[a-z0-9_]+\}", declared["image"]), (
        "the session image is a site value, never a registry path or a digest")
    assert declared["upstream_source"] == UPSTREAM[name]["task_path"] + "/environment/Dockerfile"
    packages = declared["packages"]
    assert isinstance(packages, dict) and all(
        isinstance(dist, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]*", dist)
        and isinstance(version, str) and re.fullmatch(r"\d+(\.\d+)*", version)
        for dist, version in packages.items()), "packages map a distribution name to an exact version"


@pytest.mark.parametrize("name", NAMES)
def test_a_package_provides_exactly_what_upstream_installs_for_its_agent(name):
    declared = task_spec(name)["extra"]["session_environment"]
    assert declared["upstream_packages"] == UPSTREAM[name]["packages"]
    assert declared["packages"] == UPSTREAM[name]["packages"], (
        "the evaluated session gets upstream's stack at upstream's versions, or the deviation is stated here")


@pytest.mark.parametrize("name", STDLIB_ONLY)
def test_the_colour_tasks_stay_on_the_plain_runner(name):
    """color_001 and color_4targets install nothing upstream, so the runner is already faithful."""
    declared = task_spec(name)["extra"]["session_environment"]
    assert declared["image"] == "{site:agent_runner_image}" and declared["packages"] == {}
    assert "build" not in declared, "nothing is built for a session that needs no package"


@pytest.mark.parametrize("name", WITH_A_STACK)
def test_a_declared_stack_has_a_dockerfile_that_installs_exactly_it(name):
    """The image is built from the pinned runner, as the CPU task images are."""
    declared = task_spec(name)["extra"]["session_environment"]
    assert declared["image"] != "{site:agent_runner_image}", (
        "a task that needs packages the runner lacks cannot name the runner")
    text = (ROOT / declared["build"]).read_text(encoding="utf-8")
    assert "ARG BASE\nFROM ${BASE}" in text and "USER root" in text, (
        "derive from the pinned agent runner so one image also starts the session's harness engine")
    pins = set(re.findall(r"([a-z0-9][a-z0-9._-]*)==(\d+(?:\.\d+)*)", text))
    assert pins == {(dist, version) for dist, version in declared["packages"].items()}
    assert 'python3 -c "import ' in text, "the build imports what it installed, so a broken wheel fails the build"


@pytest.mark.parametrize("name", NAMES)
def test_the_run_configurations_put_the_session_on_the_declared_image(name):
    """The package says what the environment provides; both runs must use it.

    The evaluated session runs in an env lease on ``session.worker_image``
    (``plan_harness_backend``), the candidate solver and the checker in heval
    leases on the evaluation's ``image``, and the Agent's own requested worker
    leases on ``overrides.lease_images.worker`` -- one task image for all three,
    as ``docs/CPU_SOLVER_TASKS.md`` already requires of the CPU solver tasks.
    """
    image = task_spec(name)["extra"]["session_environment"]["image"]
    configured, self_harness = (run_config(stem) for stem in RUNS[name])
    for config in (configured, self_harness):
        options = config["task_setup"]["options"]
        assert options["evaluation"]["options"]["image"] == image
        assert options["overrides"]["lease_images"]["worker"] == image
    assert self_harness["task_setup"]["options"]["evaluation"]["options"]["session"]["worker_image"] == image


@pytest.mark.parametrize("name", WITH_A_STACK)
def test_a_session_is_told_which_libraries_it_can_import(name):
    """The 57 wasted minutes were spent finding out by failure.

    Upstream never names the stack in ``instruction.md`` either, but upstream's
    agent can run ``pip list`` and reach a mirror; ours cannot.
    """
    brief = (PACKAGES / name / "agent_session_brief.md").read_text(encoding="utf-8")
    for dist in task_spec(name)["extra"]["session_environment"]["packages"]:
        assert dist in brief, f"the session brief does not say {dist} is importable"


@pytest.mark.parametrize("name", NAMES)
def test_a_library_can_only_arrive_in_the_image(name):
    """Why the image is the mechanism: the session can neither fetch nor install."""
    worker = task_spec(name)["roles"]["worker"]
    assert worker["network"] == "none"
    assert r"^pip\b.*install" in worker["command_denylist"]


# -- how long a session has ---------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_every_package_declares_its_own_session_time_budget(name):
    """One number, 3600, was written into four run configurations whose upstream
    budgets differ by 32x. The package now states its own figure and upstream's,
    so the gap is on the page instead of in a reader's head. No current value is
    changed here: the lead sets the acceptance numbers."""
    budget = task_spec(name)["extra"]["session_budget"]
    assert isinstance(budget["session_timeout_s"], int) and budget["session_timeout_s"] > 0
    assert budget["upstream_agent_timeout_s"] == UPSTREAM[name]["agent_timeout_s"]
    assert budget["upstream_action_limit"].startswith(UPSTREAM[name]["action_limit"])
    assert budget["upstream_source"].startswith(UPSTREAM[name]["task_path"] + "/task.toml")
    if budget["session_timeout_s"] != budget["upstream_agent_timeout_s"]:
        assert budget["deviation"], "a session budget unlike upstream's says why"


@pytest.mark.parametrize("name", NAMES)
def test_the_declared_budget_is_the_one_the_harness_run_configures(name):
    """A declared number that the run ignores is worse than none."""
    declared = task_spec(name)["extra"]["session_budget"]["session_timeout_s"]
    session = run_config(RUNS[name][1])["task_setup"]["options"]["evaluation"]["options"]["session"]
    assert session["session_timeout_s"] == declared
    held_out = task_spec(name)["extra"]["session_budget"].get("held_out_session_timeout_s")
    per_split = session.get("split_session_timeout_s", {})
    if held_out is None:
        assert not per_split, "a per-split deadline the package does not declare"
    else:
        assert per_split and set(per_split.values()) == {held_out}
        # Only held-out splits: a longer deadline on a split the Agent sees
        # would lengthen practice, not the final evaluation.
        options = run_config(RUNS[name][1])["task_setup"]["options"]["evaluation"]["options"]
        assert options["final_split"] in per_split
        assert not set(per_split) & (set(options.get("agent_splits", ())) | {options.get("feedback_split")})
        assert task_spec(name)["extra"]["session_budget"]["held_out_deviation"]


# -- which upstream revision a package was built from -------------------------


def test_the_pinned_figures_cover_every_aisle_package():
    """The table above is the contract; a new package has to join it.

    Discovered by glob, so adding a fifth AISLE package fails here until its
    upstream task path, packages, deadline and action limit are written down.
    A package still under construction says so in its manifest and is listed in
    ``AISLE_DRAFTS``; promoting it to a task brings it back to this table.
    """
    assert len(AISLE_PACKAGES) >= 4
    assert {path.name for path in AISLE_PACKAGES} == set(UPSTREAM)
    kinds = {path.name: json.loads((path / "manifest.json").read_text(encoding="utf-8"))["package_kind"]
             for path in AISLE_FOUND}
    assert {name for name, kind in kinds.items() if kind == "draft"} == AISLE_DRAFTS, (
        "a draft AISLE package is unlisted above, or a listed one is no longer a draft")


@pytest.mark.parametrize("name", NAMES)
def test_every_aisle_package_pins_its_upstream_commit(name):
    """``aisle_color_001_openloop`` pinned ``task_version: "3.0.0"`` and no commit.

    A version string is a far weaker pin than a revision: upstream can move a
    task without moving its version, and nothing here would notice. color_001
    is also the package the headline self-improvement result rests on. Read at
    ``ff377f3b``, ``tasks/chemistry/color_001/task.toml`` does say
    ``version = "3.0.0"``, so the package was faithful -- only unpinned.
    """
    upstream = task_spec(name)["extra"]["upstream"]
    assert upstream["repository"] == UPSTREAM_REPOSITORY
    assert upstream["commit"] == UPSTREAM_COMMIT
    assert upstream["task_path"] == UPSTREAM[name]["task_path"]


@pytest.mark.parametrize("name", NAMES)
def test_the_pinned_commit_is_the_one_the_packages_own_records_name(name):
    """A spec that contradicts its own records is worse than one that is silent."""
    records = sorted((PACKAGES / name / "development_records").glob("*.md"))
    found = {match for path in records
             for match in re.findall(r"\b[0-9a-f]{40}\b", path.read_text(encoding="utf-8"))}
    assert found == {UPSTREAM_COMMIT}, f"{name}: records name {sorted(found)}"
