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

Exit status is 1 when a tracked file carries a site value, 0 otherwise -- and 0
when the machine has no site profile, because then there is nothing to leak.
"""
from __future__ import annotations

import json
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
#: one per --add.
PROFILE_CONFIG = "rsiplat.siteprofile"


def configured_profiles(root: Path) -> list[Path]:
    done = subprocess.run(["git", "-C", str(root), "config", "--get-all", PROFILE_CONFIG],
                          capture_output=True, text=True)
    if done.returncode:
        return []
    return [Path(line).expanduser() for line in done.stdout.split("\n") if line.strip()]


def site_profiles(root: Path) -> list[Path]:
    sites = root / "examples/sites"
    found = [path for path in sorted(sites.glob("*.json"))
             if path.name not in COMMITTED] if sites.is_dir() else []
    found += [path for path in configured_profiles(root) if path.is_file()]
    return found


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
    if not site_profiles(root):
        if not quiet:
            print("no site profile for %s -- nothing to compare against. A checkout that has"
                  " none of its own can name one: git config %s /path/to/site.json"
                  % (root, PROFILE_CONFIG))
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
