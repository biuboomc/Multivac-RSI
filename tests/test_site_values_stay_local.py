"""No tracked file carries a value from this deployment's site profile.

Site values belong in configuration and never in the repository, so the check
cannot name them: it reads whatever site profiles are on this machine -- they are
git-ignored -- and looks for their own values in the files git tracks. On a
machine with no site profile there is nothing to leak and nothing to check.

A match is not always a mistake: a value may be a word (an account named "admin",
a port, a one-character root). The check therefore ignores values that are too
short or too plain to be identifying, and reports the file and the value it found
rather than a count, because fixing one means naming it through {site:NAME} or
replacing it with an example value.

The check itself lives in scripts/site_leak_check.py, because a push is the
moment it matters and the checkouts that can push are not all on a branch that
has this test. The hook that runs it at push time is tested here too.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "examples/sites"
HOOK = ROOT / "scripts/hooks/pre-push"


def _check_module():
    path = ROOT / "scripts/site_leak_check.py"
    spec = importlib.util.spec_from_file_location("rsiplat_site_leak_check", path)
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
    the same thing. Disagreement here means the two have drifted apart."""
    assert check.leaks(ROOT) == [], check.leaks(ROOT)[:10]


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


def _push(repo: Path, remote: Path, *extra: str):
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0")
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
    repo, remote = guarded(profile={"schema_version": "rsiplat.site.v1",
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
    repo, remote = guarded(profile={"schema_version": "rsiplat.site.v1",
                                    "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}},
                           tracked={"docs/notes.md": "the runs live under {site:rsi_root}\n"})
    done = _push(repo, remote)
    assert done.returncode == 0, done.stderr


def test_the_hook_says_what_it_cannot_check(guarded):
    """A checkout with no profile of its own is the gap, and it is named rather
    than passed over in silence: one of the pushable checkouts on this machine
    is in exactly that state."""
    repo, remote = guarded(profile=None,
                           tracked={"docs/notes.md": "the runs live under /srv/deployment-seventeen/rsi\n"})
    done = _push(repo, remote)
    assert done.returncode == 0
    assert check.PROFILE_CONFIG in done.stderr + done.stdout
    # Named explicitly, the same checkout is refused.
    profile = repo.parent / "elsewhere.json"
    profile.write_text(json.dumps({"schema_version": "rsiplat.site.v1",
                                   "values": {"rsi_root": "/srv/deployment-seventeen/rsi"}}),
                       encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "config", check.PROFILE_CONFIG, str(profile)], check=True)
    assert _push(repo, remote).returncode != 0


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
