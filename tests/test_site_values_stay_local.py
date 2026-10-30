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
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
SITES = ROOT / "examples/sites"
#: An example site profile is committed on purpose: it documents the fields.
COMMITTED = {"example.json"}
BINARY_SUFFIXES = {".whl", ".png", ".jpg", ".jpeg", ".gz", ".tgz", ".zip", ".pyc", ".pdf", ".bin", ".ico"}
#: Values this short, or without a separator, are words rather than identifiers.
MIN_LENGTH = 8
#: Fields whose values are standard system locations or the operator's own
#: layout rather than anything that names a deployment: /var/tmp and
#: /etc/profile.d/ssh-init.sh are the same on every host, credential files live
#: under a home directory, and storage holds numbers.
GENERIC_FIELDS = {"schema_version", "description", "tmp_root", "controller_profile",
                  "credential_files", "storage"}


def site_profiles() -> list[Path]:
    if not SITES.is_dir():
        return []
    return [p for p in sorted(SITES.glob("*.json")) if p.name not in COMMITTED]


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
            and any(sep in value for sep in "/.:-_")}


def tracked_text_files() -> list[Path]:
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"],
                             capture_output=True, text=True, check=True)
    out = []
    for name in listing.stdout.split("\0"):
        path = ROOT / name
        if not name or path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        out.append(path)
    return out


@pytest.mark.parametrize("profile", site_profiles() or [None],
                         ids=lambda p: p.name if p is not None else "no-site-profile")
def test_no_tracked_file_carries_a_site_value(profile):
    if profile is None:
        pytest.skip("no local site profile on this machine, so nothing to leak")
    values = identifying(json.loads(profile.read_text(encoding="utf-8")))
    assert values, profile.name + " declares no identifying value"
    leaks = []
    for path in tracked_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for value in values:
            if value in text:
                leaks.append("%s carries %r" % (path.relative_to(ROOT), value))
    assert not leaks, "\n".join(sorted(leaks)[:40])
