"""Report tracked files that carry a value from a local site profile.

The repository's own test asserts this for the checkout it lives in. A push is
the moment it matters, and the checkouts that can push are not all on a branch
that has the test: six of them on this machine carry the deployment's root path
in more than a hundred files each, because they predate the history scrub. So
the check is a script a git hook can run from any checkout, on any branch,
whether or not that branch has the test.

Usage:
    python3 scripts/site_leak_check.py [REPO] [--quiet]
    python3 scripts/site_leak_check.py [REPO] --history REV [REV ...]

With --history it reads the commits those revisions reach instead of the
working tree, which is what a push actually publishes.

Exit status is 1 when a tracked file carries a site value, 0 otherwise -- and 1
when no profile could be found on a machine that looks like a deployment,
because a check that approves everything it was unable to look at is worse than
no check. See ``find_profiles`` for how that is told apart from a machine which
genuinely has no site values, where 0 is the right answer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

#: An example site profile is committed on purpose: it documents the fields.
COMMITTED = {"example.json"}
BINARY_SUFFIXES = {".whl", ".png", ".jpg", ".jpeg", ".gz", ".tgz", ".zip", ".pyc",
                   ".pdf", ".bin", ".ico"}
#: Values this short, or without a separator, are words rather than identifiers.
MIN_LENGTH = 8
#: Fields whose values are standard system locations or the operator's own
#: layout rather than anything that names a deployment.
GENERIC_FIELDS = {"schema_version", "description", "tmp_root", "controller_profile",
                  "credential_files", "storage"}


#: A checkout with no profile of its own names one here:
#: ``git config rsiplat.siteprofile /path/to/site.json``. Several are allowed,
#: one per --add. It names a path inside another checkout on this host, which is
#: how the per-checkout copies came about; the per-machine profile below is what
#: replaces it.
PROFILE_CONFIG = "rsiplat.siteprofile"

# ------------------------------------------------------- where the profile is
#
# Deliberately a copy of the names and the search in ``rsiplat.site_profile``,
# because this script has to run with nothing importable: ``install_git_hooks.sh
# --vendor`` copies it beside the hook, inside the git dir and outside every
# branch, where there is no ``src`` on the path and the checked-out branch may
# predate the module. ``tests/test_site_values_stay_local.py`` pins the two
# implementations to the same answers so they cannot drift apart unnoticed.

#: The per-machine directory: the profile, beside the credential files it names.
CONFIG_DIR_NAME = "rsiplat"
PROFILE_FILE = "site.json"
#: Written by an operator who has decided this machine holds no site values.
NO_PROFILE_FILE = "no-site-profile"
#: Names profiles explicitly, os.pathsep-separated; set and empty means "none".
PROFILE_ENV = "RSIPLAT_SITE_PROFILE"
LEGACY_DIR = "examples/sites"
FOUND = "found"
DECLARED_NONE = "declared-none"
UNKNOWN = "unknown"


def config_home(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / CONFIG_DIR_NAME


def machine_profile(environ=None) -> Path:
    return config_home(environ) / PROFILE_FILE


def configured_profiles(root: Path) -> list[Path]:
    done = subprocess.run(["git", "-C", str(root), "config", "--get-all", PROFILE_CONFIG],
                          capture_output=True, text=True)
    if done.returncode:
        return []
    return [Path(line).expanduser() for line in done.stdout.split("\n") if line.strip()]


def legacy_profiles(root: Path) -> list[Path]:
    sites = Path(root) / LEGACY_DIR
    if not sites.is_dir():
        return []
    return [path for path in sorted(sites.glob("*.json")) if path.name not in COMMITTED]


def find_profiles(root: Path, *, environ=None) -> tuple[list[Path], str, list[Path]]:
    """``(profiles, state, searched)`` -- the profiles to compare against.

    ``state`` separates the two reasons there may be none, which the exit status
    turns on:

    * ``DECLARED_NONE`` -- this machine says it has no site values, either
      because the per-machine directory does not exist at all (a clone on a
      machine never set up as a deployment: an outside user running this check,
      and there is genuinely nothing of anyone's to leak) or because it exists
      and holds ``NO_PROFILE_FILE``, which somebody wrote on purpose.
    * ``UNKNOWN`` -- the directory exists, so this machine *was* set up, and the
      profile is not in it and nothing says it should not be. The baseline went
      missing and this check cannot do its job; it refuses.

    The per-machine directory is the discriminator because nothing a checkout
    does can create or remove it. That is the whole move: the baseline used to
    live inside ``examples/sites`` -- inside the thing it guards -- so
    ``git clean -xdf`` took the baseline with it and this check went on
    reporting every tracked file clean, having read nothing.
    """
    environ = os.environ if environ is None else environ
    searched: list[Path] = []
    named = environ.get(PROFILE_ENV)
    if named is not None:
        if not named.strip():
            return [], DECLARED_NONE, searched
        paths = [Path(part).expanduser() for part in named.split(os.pathsep) if part]
        searched += paths
        present = [path for path in paths if path.is_file()]
        # Named and not there is a mistake, not an absence.
        return present, (FOUND if present else UNKNOWN), searched
    home = config_home(environ)
    one = machine_profile(environ)
    searched.append(one)
    found = [one] if one.is_file() else []
    for path in configured_profiles(root):
        searched.append(path)
        if path.is_file():
            found.append(path)
    for path in legacy_profiles(root):
        searched.append(path)
        found.append(path)
    if found:
        return found, FOUND, searched
    if (home / NO_PROFILE_FILE).exists() or not home.exists():
        return [], DECLARED_NONE, searched
    return [], UNKNOWN, searched


def site_profiles(root: Path) -> list[Path]:
    """The profiles to compare against, without the reason there may be none."""
    return find_profiles(root)[0]


def where_to_put_one(environ=None) -> str:
    return ("put this deployment's profile at %s (cp examples/sites/example.json there and "
            "fill it in), name one with %s=/path/to/site.json, or -- on a machine that has "
            "no site values -- record that: touch %s"
            % (machine_profile(environ), PROFILE_ENV, config_home(environ) / NO_PROFILE_FILE))


def identifying(site: dict) -> set[str]:
    """The strings in a site profile that name this deployment."""
    found: set[str] = set()

    def walk(value):
        if isinstance(value, str):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    for name, value in site.items():
        if name in GENERIC_FIELDS:
            continue
        walk(value)
    # A path under the home directory is the operator's own layout, not a site name.
    return {value for value in found
            if len(value) >= MIN_LENGTH and not value.startswith("~")
            and any(separator in value for separator in "/.:-_")}


def tracked_text_files(root: Path) -> list[Path]:
    listing = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                             capture_output=True, text=True, check=True)
    files = []
    for name in listing.stdout.split("\0"):
        if not name:
            continue
        path = root / name
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        files.append(path)
    return files


def unreadable_profiles(root: Path) -> list[tuple[Path, str]]:
    """The profiles that exist but cannot be parsed, with why.

    Without this a single unparseable profile left ``values`` empty and the
    check reported no leak -- the same answer a real pass gives.
    """
    broken = []
    for profile in site_profiles(root):
        try:
            json.loads(profile.read_text(encoding="utf-8"))
        except (OSError, ValueError) as reason:
            broken.append((profile, str(reason)))
    return broken


def leaks(root: Path) -> list[str]:
    """``"<path> carries '<value>'"`` for every tracked file that names the site."""
    values: set[str] = set()
    for profile in site_profiles(root):
        try:
            values |= identifying(json.loads(profile.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            # Skipped here and refused in main() via unreadable_profiles, so
            # this never becomes a silent clean verdict.
            continue
    if not values:
        return []
    found = []
    for path in tracked_text_files(root):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for value in values:
            if value in text:
                found.append("%s carries %r" % (path.relative_to(root), value))
    return sorted(found)


def reachable_blobs(root: Path, revisions: list[str]) -> dict[str, set[str]]:
    """blob sha -> the paths it is stored at, for everything ``revisions`` reach.

    A push publishes commits, not a working tree, so this is what a push has to
    be checked against: a tip whose own files are clean still carries whatever
    its history carries.
    """
    listing = subprocess.run(["git", "-C", str(root), "rev-list", "--objects", *revisions],
                             capture_output=True, text=True)
    if listing.returncode:
        return {}
    found: dict[str, set[str]] = {}
    for line in listing.stdout.splitlines():
        sha, _, name = line.partition(" ")
        name = name.strip()
        if not name or Path(name).suffix.lower() in BINARY_SUFFIXES:
            continue
        found.setdefault(sha, set()).add(name)
    return found


#: How many blobs to read from one `git cat-file --batch`. Their contents are
#: held in memory for the length of the batch, and a control host has little.
BATCH = 256


def blobs_carrying(root: Path, shas: list[str], values: set[str]) -> dict[str, list[str]]:
    """blob sha -> the site values its content carries."""
    wanted = [value.encode("utf-8") for value in sorted(values)]
    carried: dict[str, list[str]] = {}
    if not shas or not wanted:
        return carried
    for start in range(0, len(shas), BATCH):
        batch = shas[start:start + BATCH]
        done = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"],
                              input=("\n".join(batch) + "\n").encode(),
                              stdout=subprocess.PIPE)
        stream = done.stdout
        at = 0
        while at < len(stream):
            end = stream.find(b"\n", at)
            if end < 0:
                break
            header = stream[at:end].split()
            at = end + 1
            if len(header) < 3:
                continue
            size = int(header[2])
            body = stream[at:at + size]
            at += size + 1
            if header[1] != b"blob":
                continue
            hits = [value.decode("utf-8") for value in wanted if value in body]
            if hits:
                carried[header[0].decode()] = hits
    return carried


def history_leaks(root: Path, revisions: list[str]) -> list[str]:
    """``"<path> (blob <sha>) carries '<value>'"`` for the commits ``revisions`` reach."""
    values: set[str] = set()
    for profile in site_profiles(root):
        try:
            values |= identifying(json.loads(profile.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    if not values:
        return []
    table = reachable_blobs(root, revisions)
    found = []
    for sha, carried in blobs_carrying(root, list(table), values).items():
        for path in sorted(table[sha]):
            for value in carried:
                found.append("%s (blob %s) carries %r" % (path, sha[:10], value))
    return sorted(found)


def main(argv: list[str]) -> int:
    quiet = "--quiet" in argv
    rest = [item for item in argv if item != "--quiet"]
    history = []
    if "--history" in rest:
        at = rest.index("--history")
        history = rest[at + 1:]
        rest = rest[:at]
    root = Path(rest[0]).resolve() if rest else Path(
        subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                       text=True, check=True).stdout.strip())
    _profiles, state, searched = find_profiles(root)
    if state == UNKNOWN:
        # Fail closed. This machine has an rsiplat directory, so it was set up as
        # a deployment, and its profile is not there -- so there are values and
        # this check cannot see them. Reporting the tree clean would be an answer
        # reached by reading nothing, which is what it used to do.
        print("refused: no site profile found, so nothing was compared. This machine has %s,"
              % config_home())
        print("so it holds site values; a check that approves what it could not look at is")
        print("worse than no check. Looked for a profile at:")
        for path in searched:
            print("  " + str(path))
        print(where_to_put_one())
        print("A checkout may also name one: git config %s /path/to/site.json" % PROFILE_CONFIG)
        return 1
    if state == DECLARED_NONE:
        if not quiet:
            print("this machine records no site values (%s), so nothing can leak from it"
                  % config_home())
        return 0
    broken = unreadable_profiles(root)
    if broken:
        print("%d site profile(s) could not be read, so nothing was compared:" % len(broken))
        for profile, reason in broken:
            print("  %s: %s" % (profile, reason))
        print("fix or remove the profile; a checkout that should name another can use"
              " git config %s /path/to/site.json" % PROFILE_CONFIG)
        return 1
    if history:
        found = history_leaks(root, history)
        if found:
            print("%d file(s) in the commits being pushed carry a value from this"
                  " deployment's site profile:" % len(found))
            for line in found[:40]:
                print("  " + line)
            if len(found) > 40:
                print("  ... and %d more" % (len(found) - 40))
            print("the commit a blob came from: git log --find-object=<sha>")
            return 1
        if not quiet:
            print("no commit in %s carries a site value" % " ".join(history))
        return 0
    found = leaks(root)
    if not found:
        if not quiet:
            print("no tracked file in %s carries a site value" % root)
        return 0
    print("%d tracked file(s) carry a value from this deployment's site profile:" % len(found))
    for line in found[:40]:
        print("  " + line)
    if len(found) > 40:
        print("  ... and %d more" % (len(found) - 40))
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
