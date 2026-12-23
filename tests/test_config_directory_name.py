"""The directory this platform keeps on a machine has one name, and every page spells that one.

The name lives in two pieces of code -- ``site_profile.CONFIG_DIR_NAME`` for the configuration
directory and ``runs.cache_home()`` for the console's cache -- and it is hyphenated, like every
other name a machine sees. A page, a script or a test that spells it with an underscore sends a
reader (or an automated probe) to a directory nothing creates, and nothing else would notice: the
code would still work, and the instructions beside it would not.

This is pinned from both ends, because one pin alone is blind to the case it exists for:

* every occurrence under a config or cache home is compared with the name the code builds, and
* the set of names that appear is enumerated, so a directory this file has never heard of fails
  here instead of being passed over.

The counts are floors measured when this was written, so the test cannot pass by reading nothing.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from multivac_rsi import runs, site_profile

ROOT = Path(__file__).resolve().parents[1]
CONFIG_HOME = re.compile(r"(?:\$XDG_CONFIG_HOME|\$\{XDG_CONFIG_HOME[^}]*\}|~/\.config|/\.config)/([A-Za-z0-9_.\-]+)")
CACHE_HOME = re.compile(r"(?:\$XDG_CACHE_HOME|\$\{XDG_CACHE_HOME[^}]*\}|~/\.cache|/\.cache)/([A-Za-z0-9_.\-]+)")
#: Records of what was true when they were written, and the page whose job is to show both names.
HISTORY = ("docs/evidence/", "docs/progress/", "docs/development_records/", "docs/superpowers/", "artifacts/")
ALLOWED_OLD = ("docs/MIGRATION_MULTIVAC_RSI.md", "docs/RELEASE_NOTES.md",
               "docs/zh/MIGRATION_MULTIVAC_RSI.md", "docs/zh/RELEASE_NOTES.md")
#: Directories that belong to another program, named here so that they are an answer and not a gap.
OTHER_PROGRAMS = {
    "matplotlib",       # its font cache, which a Dockerfile pre-warms
    "pip",              # pip.conf, written by an adapter and quoted by an image test
    "opencode",         # the opencode harness reads its own configuration directory
    "pkg",              # where the DSH runtime unpacks its native modules
    "ms-playwright",    # Playwright's own browser cache: where it looks for a build,
                        # so the WildClaw image stages the browsers it needs there
    # Not here: huggingface, which only the evidence pages spell -- and those are skipped,
    # so listing it would be an entry this test can never meet.
}
#: Measured when this was written. Floors to raise on purpose, never to lower quietly.
CONFIG_OCCURRENCES, CACHE_OCCURRENCES = 50, 2


def spelled_names():
    """Every (file, line, kind, name) a tracked text file spells under a config or cache home."""
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listing.returncode:
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    for relative in sorted(filter(None, listing.stdout.split("\0"))):
        if relative.startswith(HISTORY) or relative in ALLOWED_OLD:
            continue
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.split("\n"), 1):
            for kind, pattern in (("config", CONFIG_HOME), ("cache", CACHE_HOME)):
                for name in pattern.findall(line):
                    yield relative, number, kind, name


def test_every_config_or_cache_directory_is_the_one_the_code_creates():
    expected = {"config": site_profile.CONFIG_DIR_NAME, "cache": runs.cache_home().name}
    assert expected["config"] == expected["cache"], (
        "the two homes disagree on the directory's name: %s" % expected)
    assert "_" not in expected["config"], (
        "a directory a machine sees is hyphenated, like the distribution: %r" % expected["config"])
    wrong, counted, names = [], {"config": 0, "cache": 0}, set()
    for relative, number, kind, name in spelled_names():
        names.add(name)
        if name in OTHER_PROGRAMS:
            continue
        counted[kind] += 1
        if name != expected[kind]:
            wrong.append("%s:%d spells %r under a %s home; the code builds %r"
                         % (relative, number, name, kind, expected[kind]))
    assert not wrong, "\n".join(wrong[:20])
    assert names == OTHER_PROGRAMS | set(expected.values()), (
        "a directory name this test has never heard of: %s. Add it to OTHER_PROGRAMS with the "
        "program it belongs to, or spell it the way the code does."
        % sorted(names - OTHER_PROGRAMS - set(expected.values())))
    assert counted["config"] >= CONFIG_OCCURRENCES, (
        "config-home spellings compared: %d of %d. Lower this on purpose if a page really dropped "
        "one." % (counted["config"], CONFIG_OCCURRENCES))
    assert counted["cache"] >= CACHE_OCCURRENCES, (
        "cache-home spellings compared: %d of %d." % (counted["cache"], CACHE_OCCURRENCES))
