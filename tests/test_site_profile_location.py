"""The site profile is one file per machine, outside every checkout.

It used to live at ``examples/sites/<deployment>.json`` *inside* the checkout,
and two things followed from that, both measured on this deployment's control
host before the move:

* It was not one file. Every worktree carried its own copy and they drifted --
  five distinct contents across the ten checkouts that had one, holding 0, 7, 8,
  10 and 11 of the eleven ``{site:NAME}`` values, and disagreeing outright about
  ``control_host`` and ``egress_proxy``. Sixteen of the twenty-seven worktrees
  had no copy at all and could not launch a run until one was copied in.
* The leak check's baseline lived inside the thing it guards. Delete
  ``examples/sites`` (or run ``git clean -xdf``) and ``scripts/site_leak_check.py``
  had no values left to look for, so it reported every tracked file clean and
  exited 0 -- a verdict reached by reading nothing.

So: one profile per machine, at ``$XDG_CONFIG_HOME/multivac-rsi/site.json``, beside
the credential files it names, where nothing a checkout does can reach it. The
tests below are about *resolution*, not about the file's contents: what matters
is that two checkouts answer the same, and that "I could not find it" is never
reported as "there is nothing wrong".
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from multivac_rsi.site_profile import (DECLARED_NONE, FOUND, NO_PROFILE_FILE, PROFILE_ENV,
                                  PROFILE_FILE, UNKNOWN, bind_values, config_home,
                                  find_profiles, load_site, machine_profile)

ROOT = Path(__file__).resolve().parents[1]
#: A profile's worth of values, complete enough to load.
PROFILE = {
    "schema_version": "multivac_rsi.site.v1",
    "control_host": "control.deployment-seventeen.invalid",
    "snapshots_root": "/srv/deployment-seventeen/snapshots",
    "runs_root": "/srv/deployment-seventeen/runs",
    "records_root": "/srv/deployment-seventeen/records",
    "python": "/usr/bin/python3",
    "tmp_root": "/tmp",
    "values": {"rsi_root": "/srv/deployment-seventeen/rsi",
               "llm_gateway": "http://gateway.deployment-seventeen.invalid:3888"},
}
#: What a run configuration asks the profile for.
SAMPLE = json.dumps({"root": "{site:rsi_root}", "gateway": "{site:llm_gateway}"})


def _check_module():
    """``scripts/site_leak_check.py``, loaded the way its own test loads it."""
    path = ROOT / "scripts/site_leak_check.py"
    spec = importlib.util.spec_from_file_location("multivac_rsi_site_leak_check_location", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _check_module()


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A machine whose per-machine directory is under ``tmp_path``.

    Returns a builder: ``machine(profile=...)`` writes one, ``machine()`` leaves
    the directory absent, ``machine(empty=True)`` creates it and puts nothing in
    it. Those three are the three states, and the directory is the only thing
    that separates the last two.
    """
    home = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    monkeypatch.delenv(PROFILE_ENV, raising=False)

    def build(profile: dict | None = None, *, empty: bool = False, marker: bool = False) -> Path:
        directory = home / "multivac-rsi"
        if profile is not None or empty or marker:
            directory.mkdir(parents=True, exist_ok=True)
        if profile is not None:
            (directory / PROFILE_FILE).write_text(json.dumps(profile), encoding="utf-8")
        if marker:
            (directory / NO_PROFILE_FILE).touch()
        return directory
    return build


def _checkout(path: Path, *, profile: dict | None = None, tracked: dict | None = None) -> Path:
    """A checkout, optionally with a leftover in-checkout profile of its own."""
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    for name, body in (tracked or {"keep.md": "x\n"}).items():
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    if profile is not None:
        (path / "examples/sites").mkdir(parents=True, exist_ok=True)
        (path / "examples/sites/local.json").write_text(json.dumps(profile), encoding="utf-8")
        (path / ".gitignore").write_text("/examples/sites/local.json\n", encoding="utf-8")
    for name, value in (("user.email", "test@example.invalid"), ("user.name", "test")):
        subprocess.run(["git", "-C", str(path), "config", name, value], check=True)
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "fixture"], check=True)
    return path


# -------------------------------------------------------------- where it lives

def test_the_profile_belongs_outside_every_checkout(machine):
    """The location is not relative to a checkout, which is the whole point."""
    machine(PROFILE)
    where = machine_profile()
    assert where.name == PROFILE_FILE
    assert where.parent == config_home()
    assert not where.is_relative_to(ROOT), (
        "%s is inside the checkout, so a fresh worktree would not have it and "
        "git clean would take it away" % where)


def test_the_location_follows_xdg_config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "elsewhere"))
    assert machine_profile() == tmp_path / "elsewhere/multivac-rsi" / PROFILE_FILE
    monkeypatch.delenv("XDG_CONFIG_HOME")
    assert machine_profile() == Path("~/.config").expanduser() / "multivac-rsi" / PROFILE_FILE


# ------------------------------------------------- one profile, every checkout

def test_two_checkouts_resolve_the_same_values(machine, tmp_path):
    """The regression the move is for, stated as resolution rather than layout.

    Two checkouts, each carrying a leftover profile of its own that disagrees
    with the other -- which is the state ten checkouts on this host were in.
    Both must now resolve what the machine says, not what they happen to hold.
    """
    machine(PROFILE)
    drifted = dict(PROFILE, control_host="somewhere.else.invalid",
                   values={"rsi_root": "/srv/some-other-deployment/rsi",
                           "llm_gateway": "http://other.invalid:1"})
    one = _checkout(tmp_path / "one", profile=drifted)
    two = _checkout(tmp_path / "two", profile=dict(PROFILE, values={"rsi_root": "/srv/third/rsi"}))

    resolved = []
    for checkout in (one, two):
        profiles, state, _searched = find_profiles(checkout)
        assert state == FOUND
        assert profiles[0] == machine_profile(), (
            "%s resolved its own copy first, so it would launch different values" % checkout)
        site = load_site(profiles[0])
        resolved.append((bind_values(SAMPLE, site), site["control_host"]))
    assert resolved[0] == resolved[1], "the two checkouts still resolve differently"
    # And it is the machine's answer, not either checkout's.
    assert resolved[0] == (bind_values(SAMPLE, load_site(machine_profile())), PROFILE["control_host"])


def test_a_checkouts_leftover_copy_is_still_read_after_the_machines(machine, tmp_path):
    """Existing checkouts keep working, and their values stay guarded.

    A leftover copy is not ignored: it is read after the machine's own, so a
    checkout that has one can still be launched from, and the leak check still
    searches for whatever that copy names. It simply no longer decides.
    """
    machine(PROFILE)
    checkout = _checkout(tmp_path / "legacy", profile=dict(PROFILE, values={"rsi_root": "/srv/old/rsi"}))
    profiles, state, _searched = find_profiles(checkout)
    assert state == FOUND
    assert [path.name for path in profiles] == [PROFILE_FILE, "local.json"]


def test_the_committed_template_is_never_resolved(machine, tmp_path):
    """It carries placeholder values on purpose; resolving it would launch them."""
    machine(empty=True)
    checkout = _checkout(tmp_path / "clone")
    (checkout / "examples/sites").mkdir(parents=True)
    (checkout / "examples/sites/example.json").write_text(json.dumps(PROFILE), encoding="utf-8")
    profiles, state, _searched = find_profiles(checkout)
    assert profiles == []
    assert state == UNKNOWN


def test_an_explicitly_named_profile_wins(machine, tmp_path):
    """A run against another deployment's profile, and what the tests use."""
    machine(PROFILE)
    named = tmp_path / "other.json"
    named.write_text(json.dumps(dict(PROFILE, control_host="named.invalid")), encoding="utf-8")
    os.environ[PROFILE_ENV] = str(named)
    try:
        profiles, state, _searched = find_profiles(tmp_path)
        assert (profiles, state) == ([named], FOUND)
    finally:
        del os.environ[PROFILE_ENV]


# --------------------------------------------------------------- fail closed

def test_a_deployment_that_lost_its_profile_is_unknown_not_none(machine, tmp_path):
    """The distinction the exit status turns on.

    The directory exists, so this machine was set up and holds site values; the
    profile is not in it. That is not the same as having none, and treating it as
    though it were is how the check used to approve everything.
    """
    machine(empty=True)
    _profiles, state, searched = find_profiles(_checkout(tmp_path / "checkout"))
    assert state == UNKNOWN
    assert machine_profile() in searched, "it must say where it looked"


def test_a_machine_never_set_up_as_a_deployment_declares_none(machine, tmp_path):
    """An outside user's clone. Nothing of anyone's can leak from it."""
    machine()  # the directory is not created
    assert not config_home().exists(), "the premise"
    _profiles, state, _searched = find_profiles(_checkout(tmp_path / "checkout"))
    assert state == DECLARED_NONE


def test_a_deployment_can_record_that_it_has_no_site_values(machine, tmp_path):
    """The way out of UNKNOWN that is a statement rather than a deletion."""
    machine(marker=True)
    _profiles, state, _searched = find_profiles(_checkout(tmp_path / "checkout"))
    assert state == DECLARED_NONE


def test_a_named_profile_that_is_not_there_is_unknown(machine, tmp_path):
    """Asking for a profile by name and missing it is a mistake, not an absence."""
    machine()
    os.environ[PROFILE_ENV] = str(tmp_path / "typo.json")
    try:
        profiles, state, _searched = find_profiles(tmp_path)
        assert (profiles, state) == ([], UNKNOWN)
    finally:
        del os.environ[PROFILE_ENV]


def test_an_empty_setting_says_no_profile_deliberately(machine, tmp_path):
    """What a clone in CI sets, so a checkout with no profile is not a refusal."""
    machine(empty=True)
    os.environ[PROFILE_ENV] = ""
    try:
        _profiles, state, _searched = find_profiles(tmp_path)
        assert state == DECLARED_NONE
    finally:
        del os.environ[PROFILE_ENV]


# ------------------------------------------------------- the check, end to end

def _run_check(checkout: Path, *extra: str, home: Path):
    """The script as a push hook runs it: a subprocess, with nothing importable.

    The ``machine`` fixture has already taken ``PROFILE_ENV`` out of the
    environment this inherits, so the directory is what decides.
    """
    return subprocess.run([sys.executable, str(ROOT / "scripts/site_leak_check.py"),
                           str(checkout), *extra], capture_output=True, text=True,
                          env=dict(os.environ, XDG_CONFIG_HOME=str(home)))


def test_the_check_refuses_a_deployment_whose_profile_it_cannot_find(machine, tmp_path):
    """Fail closed, in the script a push hook actually runs.

    Before the move this exact situation -- values on the machine, none where the
    check looked -- printed "no tracked file carries a site value" and exited 0.
    """
    machine(empty=True)
    checkout = _checkout(tmp_path / "checkout",
                         tracked={"docs/notes.md": "/srv/deployment-seventeen/rsi\n"})
    done = _run_check(checkout, home=tmp_path / "xdg")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "refused" in done.stdout
    assert "no site profile found" in done.stdout
    assert "carries a site value" not in done.stdout, "it must not pretend to a verdict"
    assert str(machine_profile()) in done.stdout, "it must say where to put one"


def test_the_check_finds_a_leak_after_the_checkouts_own_copy_is_gone(machine, tmp_path):
    """The failure the move repairs, end to end.

    ``examples/sites`` never exists here, which is the state a fresh worktree and
    a ``git clean -xdf`` both leave behind. The values are on the machine, so the
    check still has a baseline and still finds the leak.
    """
    machine(PROFILE)
    checkout = _checkout(tmp_path / "checkout",
                         tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    assert not (checkout / "examples/sites").exists(), "the premise"
    done = _run_check(checkout, home=tmp_path / "xdg")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "docs/notes.md" in done.stdout
    assert "deployment-seventeen" in done.stdout


def test_the_check_passes_a_clean_tree_with_the_profile_present(machine, tmp_path):
    """A pass still has to be a pass: same machine, the value named properly."""
    machine(PROFILE)
    checkout = _checkout(tmp_path / "checkout",
                         tracked={"docs/notes.md": "the runs live under {site:rsi_root}\n"})
    done = _run_check(checkout, home=tmp_path / "xdg")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "no tracked file" in done.stdout


def test_the_check_passes_a_machine_that_records_no_site_values(machine, tmp_path):
    """The outside user's clone: the test suite and the check both have to run."""
    machine()
    checkout = _checkout(tmp_path / "checkout",
                         tracked={"docs/notes.md": "/srv/deployment-seventeen/rsi\n"})
    done = _run_check(checkout, home=tmp_path / "xdg")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "records no site values" in done.stdout


# --------------------------------------------- the two implementations agree

@pytest.mark.parametrize("case", ["profile", "empty", "absent", "marker", "legacy"])
def test_the_script_and_the_module_look_in_the_same_places(machine, tmp_path, case):
    """``site_leak_check.py`` carries its own copy of the search, and must.

    ``install_git_hooks.sh --vendor`` puts it inside the git dir, outside every
    branch, where there is no ``src`` to import from and the checked-out branch
    may predate the module -- which is exactly the arrangement that let a stale
    copy pass a leaking push once. The copy is the price; this pins the two to
    the same answers so they cannot drift apart unnoticed.
    """
    machine(PROFILE if case == "profile" else None,
            empty=(case in ("empty", "legacy")), marker=(case == "marker"))
    checkout = _checkout(tmp_path / "checkout",
                         profile=PROFILE if case == "legacy" else None)
    mine = find_profiles(checkout)
    theirs = check.find_profiles(checkout)
    assert mine[1] == theirs[1], "%s: states disagree" % case
    assert [str(p) for p in mine[0]] == [str(p) for p in theirs[0]], "%s: profiles disagree" % case
    for name in ("PROFILE_FILE", "NO_PROFILE_FILE", "PROFILE_ENV", "FOUND", "DECLARED_NONE",
                 "UNKNOWN"):
        assert getattr(check, name) == globals()[name], "%s has drifted" % name
    assert check.config_home() == config_home()


# ------------------------------------------------------- the console agrees

def test_the_runs_console_reads_the_per_machine_profile(machine, tmp_path):
    """``multivac_rsi.runs`` and ``multivac_rsi.run_control`` resolve the same one.

    Both globbed the checkout independently, which is two more ways for one
    console to act on a different deployment's values than the launcher does.
    """
    from multivac_rsi import run_control, runs
    machine(PROFILE)
    # runs.site_profiles() searches this checkout last and takes no root, so only
    # the first entry is asserted: a leftover copy here would be yielded after
    # the machine's own and cannot change this verdict. run_control is given a
    # root it owns, so nothing about this checkout reaches it at all.
    first = next(iter(runs.site_profiles()))
    assert first["control_host"] == PROFILE["control_host"]
    path, site = run_control.site_profile(repo=tmp_path / "no-such-checkout")
    assert path == machine_profile()
    assert site["control_host"] == PROFILE["control_host"]


# ------------------------------------------------------ launching without one

def launcher():
    """``scripts/launch_example.py``, in this process.

    In-process on purpose. These tests used to drive it as a subprocess, and a
    subprocess takes its legacy search root from the script's own location --
    nothing in the environment can redirect it. So the verdict turned on whether
    this checkout happened to carry a leftover ``examples/sites`` copy, and the
    two tests below passed in one worktree and failed in another worktree of the
    same commit. Worse: where a leftover profile *was* found, the launcher went
    on past resolution and snapshotted, writing a read-only
    ``platform-snapshot-<commit>`` into the real deployment's snapshots root. A
    test may not do either, so it no longer runs the launcher at all -- only the
    resolution step, with a root it owns.
    """
    spec = importlib.util.spec_from_file_location(
        "launch_example_for_site_tests", ROOT / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_launch_needs_no_site_argument_once_the_machine_has_a_profile(machine, tmp_path):
    """What "one profile per machine" has to mean at the command line.

    ``--site`` was required, and together with a profile that lived in the
    checkout that is what stopped a fresh worktree: nothing to name until
    somebody pasted a copy in. The root here carries a leftover copy that
    disagrees, so this pins which one wins rather than merely observing that
    something was found.
    """
    machine(PROFILE)
    checkout = _checkout(tmp_path / "checkout",
                         profile=dict(PROFILE, control_host="leftover.invalid"))
    assert launcher().resolve_site(None, repo=checkout) == machine_profile()


def test_a_launch_with_no_profile_anywhere_says_where_to_put_one(machine, tmp_path):
    machine(empty=True)
    with pytest.raises(ValueError) as refused:
        launcher().resolve_site(None, repo=tmp_path / "no-such-checkout")
    assert "no site profile for this machine" in str(refused.value)
    assert str(machine_profile()) in str(refused.value)


def test_a_named_site_is_used_exactly_as_given(machine, tmp_path):
    """--site still wins, which is what a run against another profile needs."""
    machine(PROFILE)
    named = tmp_path / "named.json"
    assert launcher().resolve_site(named, repo=tmp_path / "checkout") == named


def test_the_console_says_where_to_put_a_profile_when_there_is_none(machine, tmp_path):
    from multivac_rsi.run_control import ControlError, site_profile
    machine(empty=True)
    with pytest.raises(ControlError) as refused:
        site_profile(repo=tmp_path / "no-such-checkout")
    assert str(machine_profile()) in str(refused.value)


def test_the_resolvers_take_their_legacy_root_as_an_argument():
    """The seam the two tests above need, and why it has to stay.

    ``find_profiles`` reads the checkout's leftover ``examples/sites`` last, on
    purpose, for the transition. A resolver that fixes that root to its own
    file's location therefore cannot be asked "and if there were no profile
    anywhere?" -- the question quietly becomes "does this checkout still carry a
    leftover copy?", which is untracked local state and answered differently in
    two worktrees of one commit. Whoever removes these parameters re-creates
    exactly that, so this fails first.
    """
    import inspect

    from multivac_rsi import run_control
    assert "repo" in inspect.signature(run_control.site_profile).parameters
    assert "repo" in inspect.signature(launcher().resolve_site).parameters
