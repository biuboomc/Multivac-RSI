"""No tracked file carries a value from this deployment's site profile.

Site values belong in configuration and never in the repository, so the check
cannot name them: it reads whatever site profiles are on this machine -- they are
git-ignored and live outside the checkout, one per machine -- and looks for their
own values in the files git tracks. On a machine that records no site values
there is nothing to leak and nothing to check; on a machine that has them and
cannot find them, the check refuses rather than reporting every file clean.

A match is not always a mistake: a value may be a word (an account named "admin",
a port, a one-character root). The check therefore ignores values that are too
short or too plain to be identifying, and reports the file and the value it found
rather than a count, because fixing one means naming it through {site:NAME} or
replacing it with an example value.

The check itself lives in scripts/site_leak_check.py, because a push is the
moment it matters and the checkouts that can push are not all on a branch that
has this test. The hook that runs it at push time is tested here too.

Keeping site values out of the repository has a second half: a tracked
configuration has to stay launchable somewhere else. Every {site:NAME} the
examples write must be a name the committed template profile documents, or a
deployment that copies the template is refused at load over a field nobody told
it to fill. That half is checked at the end of this file.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from multivac_rsi.site_profile import PROFILE_VALUE_FIELDS, VALUE_PLACEHOLDER
from site_examples import example

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "examples/sites"
HOOK = ROOT / "scripts/hooks/pre-push"


def _check_module():
    path = ROOT / "scripts/site_leak_check.py"
    spec = importlib.util.spec_from_file_location("multivac_rsi_site_leak_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _check_module()


def site_profiles() -> list[Path]:
    return check.site_profiles(ROOT)


@pytest.mark.parametrize("profile", site_profiles() or [None],
                         ids=lambda p: p.name if p is not None else "no-site-profile")
def test_no_tracked_file_carries_a_site_value(profile):
    if profile is None:
        pytest.skip("no local site profile on this machine, so nothing to leak")
    values = check.identifying(json.loads(profile.read_text(encoding="utf-8")))
    assert values, profile.name + " declares no identifying value"
    leaks = []
    for path in check.tracked_text_files(ROOT):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for value in values:
            if value in text:
                leaks.append("%s carries %r" % (path.relative_to(ROOT), value))
    assert not leaks, "\n".join(sorted(leaks)[:40])


def test_the_script_and_this_test_agree_about_this_checkout():
    """One implementation, so a hook on a branch without this test still checks
    the same thing. Disagreement here means the two have drifted apart.

    Asserted on the script's **decision**, not on ``leaks()``. ``leaks()`` returns
    an empty list as soon as no profile yields a value, so on a machine with no
    profile -- CI, somebody else's checkout -- this test was vacuously true while
    the other test above skipped: the suite said nothing at all about site values
    and read as if it had checked them. The script itself fails closed, so its
    exit code is the thing worth agreeing with.
    """
    decision = check.main([str(ROOT), "--quiet"])
    if site_profiles():
        assert decision == 0, check.leaks(ROOT)[:10]
        assert check.leaks(ROOT) == [], check.leaks(ROOT)[:10]
    else:
        # No profile: either this machine was never set up as a deployment (the
        # script says so and exits 0) or it was and the profile is missing, which
        # it refuses. Both are decisions; neither is an empty list.
        assert decision in (0, 1)


# ------------------------------------------------------------------ the hook

def _repo(path: Path, *, profile: dict | None, tracked: dict[str, str]) -> Path:
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    for name, body in tracked.items():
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


def _push(repo: Path, remote: Path, *extra: str, config_home: Path | None = None):
    """Push, with the per-machine profile directory pinned under the fixture.

    Pinned because the check reads it: left inherited, every one of these
    assertions would depend on whether the machine running the suite happens to
    be a deployment. ``<tmp_path>/xdg/multivac-rsi`` does not exist unless a test
    makes it, which is the "this machine has no site values" state.
    """
    home = repo.parent / "xdg" if config_home is None else config_home
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0", XDG_CONFIG_HOME=str(home))
    # ... and for the same reason the variable that names profiles outright is not
    # inherited: set on the machine running the suite, it wins over the directory
    # pinned above and every assertion here is about somebody's real profile.
    environment.pop(check.PROFILE_ENV, None)
    return subprocess.run(["git", "-C", str(repo), "push", *extra, str(remote), "main"],
                          capture_output=True, text=True, env=environment)


@pytest.fixture
def guarded(tmp_path):
    """A repository with the shipped hook installed, and a bare remote for it."""
    def build(*, profile, tracked):
        repo = _repo(tmp_path / "work", profile=profile, tracked=tracked)
        hooks = repo / "scripts/hooks"
        hooks.mkdir(parents=True)
        (hooks / "pre-push").write_bytes(HOOK.read_bytes())
        (hooks / "pre-push").chmod(0o755)
        (repo / "scripts/site_leak_check.py").write_bytes(
            (ROOT / "scripts/site_leak_check.py").read_bytes())
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "hooks"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath", "scripts/hooks"],
                       check=True)
        remote = tmp_path / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
        return repo, remote
    return build


def test_the_hook_refuses_a_push_that_would_publish_a_site_value(guarded):
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    refused = _push(repo, remote)
    assert refused.returncode != 0
    assert "deployment-seventeen" in refused.stderr + refused.stdout
    assert "push refused" in refused.stderr + refused.stdout
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"
    # The override is git's own, and it is the only way past.
    allowed = _push(repo, remote, "--no-verify")
    assert allowed.returncode == 0, allowed.stderr


def test_the_hook_lets_a_clean_push_through(guarded):
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under {site:rsi_root}\n"})
    done = _push(repo, remote)
    assert done.returncode == 0, done.stderr


def test_the_hook_lets_through_a_machine_that_records_no_site_values(guarded):
    """Somebody who cloned the repository can still push from it.

    No per-machine directory means this machine was never set up as a deployment,
    so there is genuinely nothing of anyone's to leak and a pass is the right
    answer. Named a profile explicitly, the same checkout is refused.
    """
    repo, remote = guarded(profile=None,
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    assert not (repo.parent / "xdg/multivac-rsi").exists(), "the fixture's premise"
    done = _push(repo, remote)
    assert done.returncode == 0, done.stderr + done.stdout
    assert "records no site values" in done.stderr + done.stdout
    # Named explicitly, the same checkout is refused.
    profile = repo.parent / "elsewhere.json"
    profile.write_text(json.dumps({"schema_version": "multivac_rsi.site.v1",
                                   "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}}),
                       encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "config", check.PROFILE_CONFIG, str(profile)], check=True)
    assert _push(repo, remote).returncode != 0



def test_the_hook_refuses_when_the_check_installed_beside_it_is_not_the_checkouts(tmp_path):
    """The installed check is the one that runs, so a stale one passes everything.

    This hook prefers the check installed beside it over the checkout's, because the
    branch that happens to be checked out can be older than both -- and its only
    freshness clause is that the installed copy mentions ``--history``. Measured on this
    deployment on 2026-11-22: the copy installed on 2026-11-03 has ``--history`` and knows
    none of the names the rename introduced, so with the old git-config key unset it
    printed "no site profile ... nothing to compare against" and exited 0 over a tracked
    file carrying a site value, while the checkout's copy refused the same tree.

    Both arms are here, because a clause that refuses everything proves nothing: the two
    trees below differ only in the copy installed beside the hook, and the verdict flips.
    """
    def install(repo: Path, checker: bytes) -> None:
        """Put the hook and a check inside the git dir, as ``--vendor`` does."""
        vendored = repo / ".git/site-hooks"
        (vendored / "hooks").mkdir(parents=True, exist_ok=True)
        (vendored / "hooks/pre-push").write_bytes(HOOK.read_bytes())
        (vendored / "hooks/pre-push").chmod(0o755)
        (vendored / "site_leak_check.py").write_bytes(checker)
        subprocess.run(["git", "-C", str(repo), "config", "core.hooksPath",
                        str(vendored / "hooks")], check=True)

    mine = (ROOT / "scripts/site_leak_check.py").read_bytes()
    profile = {"schema_version": "multivac_rsi.site.v1",
               "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}}
    clean = {"docs/notes.md": "the runs live under {site:rsi_root}\n",
             "scripts/site_leak_check.py": mine.decode("utf-8")}

    # The installed copy is the checkout's: a clean tree goes through, which is what
    # makes the second arm's refusal about the copy and not about the tree.
    same = _repo(tmp_path / "same", profile=profile, tracked=clean)
    remote = tmp_path / "same-remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    install(same, mine)
    allowed = _push(same, remote)
    assert allowed.returncode == 0, allowed.stderr + allowed.stdout

    # One byte apart -- and still carrying --history, so the older clause passes it.
    stale = mine + b"\n# installed from an older checkout\n"
    assert b"--history" in stale, "the arm's premise: the older clause cannot see this"
    other = _repo(tmp_path / "other", profile=profile, tracked=clean)
    other_remote = tmp_path / "other-remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(other_remote)], check=True)
    install(other, stale)
    refused = _push(other, other_remote)
    said = refused.stderr + refused.stdout
    assert refused.returncode != 0, said
    assert "install_git_hooks.sh" in said and "not the one this" in said, said
    assert subprocess.run(["git", "-C", str(other_remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"
    # git's own override is still the way past, as it is for every other refusal here.
    assert _push(other, other_remote, "--no-verify").returncode == 0

def test_the_hook_refuses_when_a_deployments_profile_cannot_be_found(guarded):
    """Fail closed: a deployment whose profile went missing is not a clean tree.

    This is the hole the per-machine location closes. The baseline used to live
    in ``examples/sites`` -- inside the checkout the check guards -- so
    ``git clean -xdf`` or deleting that directory left the check with no values
    to look for, and it reported every tracked file clean and exited 0. The
    values had not gone anywhere; only the check's ability to see them had.

    The per-machine directory is what tells the two apart: it exists here, so
    this machine holds site values, and the profile is not in it.
    """
    repo, remote = guarded(profile=None,
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    (repo.parent / "xdg/multivac-rsi").mkdir(parents=True)
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "refused" in output, output
    assert "no site profile found" in output, output
    assert "carries a site value" not in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"
    # Saying so is the way out, and it is the same directory that was the signal.
    (repo.parent / "xdg/multivac-rsi" / check.NO_PROFILE_FILE).touch()
    assert _push(repo, remote).returncode == 0


def test_a_profile_outside_the_checkout_survives_cleaning_the_checkout(guarded):
    """The same leak, found after the checkout's own copy is gone.

    Exactly the sequence that used to disarm the check: put the values where the
    machine keeps them, take ``examples/sites`` away, and push.
    """
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    home = repo.parent / "xdg/multivac-rsi"
    home.mkdir(parents=True)
    (home / check.PROFILE_FILE).write_text(
        (repo / "examples/sites/local.json").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(repo / "examples/sites")
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "deployment-seventeen" in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"


def test_the_installer_only_sets_one_thing(tmp_path):
    repo = _repo(tmp_path / "work", profile=None, tracked={"keep.md": "x\n"})
    (repo / "scripts/hooks").mkdir(parents=True)
    (repo / "scripts/hooks/pre-push").write_bytes(HOOK.read_bytes())
    done = subprocess.run(["sh", str(ROOT / "scripts/install_git_hooks.sh")],
                          cwd=str(repo), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert subprocess.run(["git", "-C", str(repo), "config", "--get", "core.hooksPath"],
                          capture_output=True, text=True).stdout.strip() == "scripts/hooks"
    subprocess.run(["git", "-C", str(repo), "config", "--unset", "core.hooksPath"], check=True)
    assert subprocess.run(["git", "-C", str(repo), "config", "--get", "core.hooksPath"],
                          capture_output=True).returncode != 0


def test_the_hook_refuses_rather_than_passing_a_profile_it_cannot_read(guarded):
    """An unreadable profile used to produce the same verdict as a clean tree.

    `leaks` skipped a profile it could not parse, so a single broken one left it
    with no values to look for and the script printed "no tracked file carries a
    site value" -- a positive answer reached by reading nothing.
    """
    repo, remote = guarded(profile=None,
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    sites = repo / "examples/sites"
    sites.mkdir(parents=True, exist_ok=True)
    (sites / "local.json").write_text("{not json", encoding="utf-8")
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "could not be read" in output, output
    assert "local.json" in output, output
    assert "carries a site value" not in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"


def test_the_hook_refuses_a_push_whose_history_carries_a_value_under_a_clean_tip(guarded):
    """The tip is what the working tree shows; the push publishes the commits.

    A value added and then taken out again leaves a clean checkout and a commit
    that still names the site, and that commit is what travels.
    """
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "placeholder\n"})
    notes = repo / "docs/notes.md"
    notes.write_text("the runs live under /srv/deployment-seventeen/rsi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-am", "leak"], check=True)
    notes.write_text("the runs live under {site:rsi_root}\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-am", "take it out again"], check=True)
    assert check.leaks(repo) == [], "the tip itself is clean, which is the point"
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "deployment-seventeen" in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"
    assert _push(repo, remote, "--no-verify").returncode == 0


def test_history_scan_ignores_what_the_remote_already_has(guarded):
    """Only this push's own commits are its responsibility."""
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    assert _push(repo, remote, "--no-verify").returncode == 0
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(repo), "fetch", "-q", "origin"], check=True)
    (repo / "docs/notes.md").write_text("the runs live under {site:rsi_root}\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-am", "name it properly"], check=True)
    done = _push(repo, remote)
    assert done.returncode == 0, done.stderr + done.stdout


def test_vendoring_the_hook_survives_a_branch_that_does_not_carry_it(tmp_path):
    """core.hooksPath is shared by every worktree and a relative value resolves
    inside each one, so a worktree on a branch from before the hook has no hook.
    --vendor puts the copy outside every branch and names it absolutely."""
    repo = _repo(tmp_path / "work", profile=None, tracked={"keep.md": "x\n"})
    (repo / "scripts/hooks").mkdir(parents=True)
    (repo / "scripts/hooks/pre-push").write_bytes(HOOK.read_bytes())
    (repo / "scripts/site_leak_check.py").write_bytes(
        (ROOT / "scripts/site_leak_check.py").read_bytes())
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "hooks"], check=True)
    done = subprocess.run(["sh", str(ROOT / "scripts/install_git_hooks.sh"), "--vendor"],
                          cwd=str(repo), capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    vendored = repo / ".git/site-hooks"
    assert (vendored / "hooks/pre-push").is_file()
    assert (vendored / "site_leak_check.py").is_file(), "the hook looks for the check beside itself"
    assert subprocess.run(["git", "-C", str(repo), "config", "--get", "core.hooksPath"],
                          capture_output=True, text=True).stdout.strip() == str(vendored / "hooks")
    # A worktree on a branch that has neither file still gets the hook.
    subprocess.run(["git", "-C", str(repo), "branch", "-q", "bare-branch", "HEAD~1"], check=True)
    other = tmp_path / "elsewhere"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", str(other), "bare-branch"],
                   check=True)
    assert not (other / "scripts/hooks/pre-push").exists()
    hook = subprocess.run(["git", "-C", str(other), "rev-parse", "--git-path", "hooks/pre-push"],
                          capture_output=True, text=True).stdout.strip()
    assert Path(hook).is_file(), hook
    profile = tmp_path / "elsewhere.json"
    profile.write_text(json.dumps({"schema_version": "multivac_rsi.site.v1",
                                   "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}}),
                       encoding="utf-8")
    subprocess.run(["git", "-C", str(other), "config", check.PROFILE_CONFIG, str(profile)], check=True)
    (other / "notes.md").write_text("under /srv/deployment-seventeen/rsi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(other), "add", "notes.md"], check=True)
    subprocess.run(["git", "-C", str(other), "commit", "-q", "-m", "leak"], check=True)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    # The profile this push is refused over is the one named in git config just
    # above, so neither the machine's own directory nor a variable naming profiles
    # may answer instead.
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0", XDG_CONFIG_HOME=str(tmp_path / "xdg"))
    environment.pop(check.PROFILE_ENV, None)
    refused = subprocess.run(["git", "-C", str(other), "push", str(remote), "bare-branch"],
                             capture_output=True, text=True, env=environment)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "push refused" in output, output
    # And refused for the leak, not for the comparison. This branch carries neither
    # file, which is exactly the case --vendor exists for, so "this checkout ships no
    # check" must never be what stops it: that would block the supported case.
    assert "{site:NAME}" in output, (
        "the refusal must name the leak, not a missing checkout copy:\n" + output)


def test_the_hook_refuses_when_it_can_find_no_check_at_all(guarded):
    """Not reading is not a clean verdict, and the hook used to exit 0 on it.

    Two copies are looked for -- the one installed beside the hook, then the
    checkout's -- and when neither existed the hook passed the push through
    without reading a byte. A plain install puts the hook in the checkout, so
    removing that one file leaves nothing for either to find, and the tree below
    carries a value that every other test here is refused over.
    """
    leak = "the runs live under /srv/deployment-seventeen/rsi\n"
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": leak})
    checker = repo / "scripts/site_leak_check.py"
    kept = checker.read_bytes()
    checker.unlink()
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "no site leak check" in output, output
    # It refused without having read: the value in the tree is never mentioned.
    assert "deployment-seventeen" not in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"
    # The control: with the check back, the same push is refused over the value
    # itself -- so what the arm above measured is the absence, not the leak.
    checker.write_bytes(kept)
    again = _push(repo, remote)
    output = again.stderr + again.stdout
    assert again.returncode != 0, output
    assert "deployment-seventeen" in output, output


def test_the_hook_refuses_rather_than_run_a_check_that_cannot_see_history(guarded):
    """The hook uses the check installed beside it, and says so when that check
    is too old to look at the commits.

    Found by pushing: a vendored hook preferred the checked-out branch's own
    copy, which predated --history, read the flag as a repository path, checked
    the working tree instead and reported it clean -- so a leaking commit under
    a clean tip was let through.
    """
    repo, remote = guarded(profile={"schema_version": "multivac_rsi.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under {site:rsi_root}\n"})
    (repo / "scripts/site_leak_check.py").write_text(
        "import sys\nsys.exit(0)  # a copy from before the commits were checked\n",
        encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-am", "older check"], check=True)
    refused = _push(repo, remote)
    output = refused.stderr + refused.stdout
    assert refused.returncode != 0, output
    assert "install_git_hooks.sh" in output, output
    assert subprocess.run(["git", "-C", str(remote), "rev-parse", "main"],
                          capture_output=True).returncode != 0, "the push went through anyway"


# -------------------------------------------------------- the committed template

#: The one profile that is committed: what an outside deployment copies and fills in.
TEMPLATE = SITES / "example.json"


def tracked_examples() -> list[Path]:
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "examples"],
                             capture_output=True, text=True, check=True)
    return [ROOT / name for name in listing.stdout.split("\0") if name]


def written_placeholders() -> dict[str, list[str]]:
    """Every ``{site:NAME}`` the tracked examples write -> the files writing it."""
    written: dict[str, list[str]] = {}
    for path in tracked_examples():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name in sorted(set(VALUE_PLACEHOLDER.findall(text))):
            written.setdefault(name, []).append(str(path.relative_to(ROOT)))
    return written


def test_the_template_documents_every_site_value_the_examples_write():
    """A placeholder the template does not list is a field nobody is told to fill.

    This is not a documentation gap on its own: bind_values refuses an unlisted
    name, so a deployment that copies the template and launches that
    configuration fails at load, and nothing it has says the field was ever
    meant to be there. gpu_base, cpu_namespace, cpu_charged_group and
    gpu_pool_charged_group were each in exactly that state -- written by tracked
    configurations, absent from the template -- which is why the names are
    collected here rather than listed by hand.
    """
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    # bind_values reads a name from values, or from the profile's own required
    # fields -- control_host is a site fact the template already carries, and
    # repeating it under values would be one fact in two places to edit.
    documented = set(template.get("values") or {}) | {name for name in PROFILE_VALUE_FIELDS if template.get(name)}
    missing = {name: files for name, files in written_placeholders().items()
               if name not in documented}
    assert not missing, "\n".join(
        "examples/sites/example.json documents no values.%s, written by %d tracked file(s): %s"
        % (name, len(files), ", ".join(files[:3])) for name, files in sorted(missing.items()))


def test_the_template_binds_every_tracked_example_configuration():
    """And documented is enough: the template reads every committed configuration.

    site_examples.example() is what a launch does to a config's text, and it now
    reaches the config fragments too -- the four missing values were all a
    fragment needed to be unbindable, so nothing could check them this way.
    """
    for path in tracked_examples():
        if path.suffix != ".json" or path == TEMPLATE:
            continue
        try:
            bound = json.dumps(example(path))
        except ValueError as reason:
            raise AssertionError("%s: %s" % (path.relative_to(ROOT), reason)) from None
        assert "{site:" not in bound, "%s keeps a placeholder bind_values does not match" % (
            path.relative_to(ROOT),)


def _git(*argv) -> int:
    return subprocess.run(("git", "-C", str(ROOT)) + argv,
                          capture_output=True).returncode


def test_every_local_site_profile_is_ignored_whatever_it_is_called():
    """A site profile is ignored by where it lives, not by what it is named.

    The pattern was ``/examples/sites/*.json``, and a profile backed up as
    ``<profile>.json.pre-<fix>-<date>`` was then untracked **and unignored**:
    a file of site values sitting in the checkout, where ``git add -A`` would
    take it and where the leak check -- which reads tracked files -- would
    never look. It is now ``/examples/sites/*`` with the template negated.

    The rule is checked directly rather than by walking the directory, because
    on a machine that happens to hold no stray profile a walk passes by
    absence, and a guard that passes by absence is not guarding anything.
    """
    ignored = ("examples/sites/pjlab_h_cluster.json",
               "examples/sites/pjlab_h_cluster.json.pre-gateway-fix-20261109",
               "examples/sites/pjlab_h_cluster.json.bak",
               "examples/sites/anything_at_all",
               "examples/sites/profile.yaml",
               "examples/sites/notes.txt")
    for path in ignored:
        assert _git("check-ignore", "-q", path) == 0, f"{path} is not ignored"
    # And the one profile that is meant to be in the repository still is.
    assert _git("check-ignore", "-q", "examples/sites/example.json") != 0
    assert _git("ls-files", "--error-unmatch", "examples/sites/example.json") == 0
    # Whatever this machine holds, every file there is either the template or
    # ignored -- the directory listing is the second half, not the first.
    for entry in sorted((ROOT / "examples/sites").iterdir()):
        if not entry.is_file():
            continue
        relative = f"examples/sites/{entry.name}"
        if entry.name == "example.json":
            continue
        assert _git("check-ignore", "-q", relative) == 0, relative

# ------------------------------------------------------- the check by shape
#
# The half above can only find what a site profile holds, and two classes of
# leak are structurally invisible to it: an address that is not a profile value
# (the ranges a proxy bypasses, rather than the proxy itself) and an
# organization's host name written somewhere the profile does not name. These
# are the tests for the half that looks at shape instead, and for the two
# measured cases that the shape half was built from -- both of which it missed
# on its first attempt, for different reasons.
#
# This file is exempt from the shape scan (``SHAPE_EXEMPT_FILES``), which is
# why it can hold the shapes it asserts on.

def _shapes(line: str) -> list[str]:
    return sorted(check.shapes_in(line))


def test_an_endpoint_is_an_endpoint_in_any_language():
    """The measured case: an address with a port, in Chinese prose.

    The first version of this scan asked whether the *line* talked about the
    network, using English words, and so read a tracked design document's
    ``<addr>:8060`` as nothing at all. A port, a prefix or a scheme now settles
    it without consulting a single word.
    """
    assert _shapes("\u5bf9\u7167\uff1a\u8bb0\u5230 1 \u4e2a\u975e Driver \u7aef\u70b9\uff08`10.102.3.4:8060`\uff0cTIME_WAIT\uff09") == ["ipv4"]
    assert _shapes("1 endpoint at 10.102.3.4:8060, TIME_WAIT") == ["ipv4"]
    # And with the address masked, which is what the document says now.
    assert _shapes("\u8bb0\u5230 1 \u4e2a\u7aef\u70b9\uff08`<\u8be5\u5355\u5143\u5bbf\u4e3b\u7684\u96c6\u7fa4\u5185\u5730\u5740>:8060`\uff09") == []


def test_a_suffix_is_seen_when_it_is_written_with_a_leading_dot():
    """The other measured case: the exclusions a proxy is told to bypass.

    ``no_proxy`` writes a suffix as ``.example.com``, and the pattern's
    lookbehind refused a preceding dot -- so the deployment's own domain suffix,
    sitting in a tracked evidence file, was read as no host at all while the
    address ranges beside it were caught.
    """
    assert "hostname" in _shapes('"no_proxy": ["10.0.0.0/8", ".corp-internal.cn"]')
    assert _shapes('"no_proxy": ["10.0.0.0/8", ".example.com", ".svc", ".cluster.local"]') == []


def test_a_four_part_version_number_is_not_an_address():
    """What makes this scan usable: this repository's prose is full of them."""
    assert _shapes("| `tensorrt_llm` | linked TensorRT 10.14.3.9 against a visible H200") == []
    assert _shapes("lm_eval==0.4.9.1") == []
    assert _shapes("opencv-python-headless~=4.12.0.88") == []
    assert _shapes('"version": "0.4.9.1", "dependencies": {"transformers": "4.57.6"}') == []
    assert _shapes("CUDA used to build PyTorch: 13.1.0.2, cuDNN 9.15.1.17 (socket)") == []
    # The same number with a port is an endpoint, and that is the distinction:
    # ``dial tcp <addr>:443`` inside a quoted error is a real address.
    assert _shapes(" ... dial tcp 10.14.3.9:443: i/o timeout, and it sat there") == ["ipv4"]


def test_the_documentation_forms_are_never_a_leak():
    for line in ('advertise_host="10.0.0.5"', 'proxy = "http://192.0.2.10:3128"',
                 'arrival = "198.51.100.7"', 'peer = "203.0.113.9" # host',
                 'gate = "tcp://127.0.0.1:9400"', 'listen_host = "0.0.0.0"',
                 '"no_proxy": ["169.254.0.0/16", "10.0.0.0/8", "172.16.0.0/12",'
                 ' "192.168.0.0/16", "100.64.0.0/10"]',
                 'url = "https://files.pythonhosted.org/x"', 'host = "runner.test"',
                 'driver = "managed-driver.invalid"', 'svc = "a.b.svc.cluster.local"'):
        assert _shapes(line) == [], line


def test_a_deployment_address_outside_the_example_blocks_is_reported():
    assert _shapes('advertise_host = "10.102.3.4" # host') == ["ipv4"]
    assert _shapes('arrival = "100.96.1.2" # address') == ["ipv4"]
    assert _shapes('"no_proxy": ["100.96.0.0/11"]') == ["ipv4-cidr"]
    assert _shapes('registry = "registry.corp-internal.cn"') == ["hostname"]


def test_the_scan_names_the_shape_and_never_the_value():
    """Its output is read in logs and pasted into reports, so it carries no value."""
    found = check.shape_leaks(ROOT)
    assert found == [], found
    for report in check.shapes_in('advertise_host = "10.102.3.4" # host'):
        assert report in {"ipv4", "ipv4-cidr", "hostname"}


def test_the_shape_scan_reports_with_no_site_profile_at_all(tmp_path):
    """Its whole point: it needs no baseline, so it works on any clone.

    The value half returns 0 on a machine that records no site values, because
    there is nothing of anybody's to compare against. The shape half still has
    to answer, and its answer still has to set the exit status.
    """
    repo = _repo(tmp_path / "repo", profile=None,
                 tracked={"docs/note.md": "the worker answers on 10.102.3.4:8060\n"})
    environment = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path / "xdg"),
                       MULTIVAC_RSI_SITE_PROFILE="")
    done = subprocess.run([sys.executable, str(ROOT / "scripts/site_leak_check.py"), str(repo)],
                          capture_output=True, text=True, env=environment)
    assert done.returncode == 1, done.stdout
    assert "docs/note.md:1 carries ipv4" in done.stdout
    assert "10.102.3.4" not in done.stdout
    assert "records no site values" in done.stdout


def test_every_known_unresolved_name_is_still_in_the_tree():
    """The debt list cannot go stale without somebody noticing.

    ``KNOWN_UNRESOLVED`` is not policy: each entry is a name that is still here
    and that somebody has to decide about. An entry whose name has since been
    replaced would quietly widen what the scan allows, so each one has to still
    be findable.
    """
    assert check.KNOWN_UNRESOLVED, "an empty debt list should be deleted, not kept"
    for name in sorted(check.KNOWN_UNRESOLVED):
        carriers = [path for path in check.tracked_text_files(ROOT)
                    if name in path.read_text(encoding="utf-8", errors="ignore")]
        assert carriers, "%s is allowed but no longer appears: delete the entry" % name
