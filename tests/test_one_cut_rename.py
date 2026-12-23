"""The rename is one cut: nothing forwards ``rsiplat``, and it survives in five places.

The package was renamed to ``multivac_rsi`` with no compatibility layer. That
is a property somebody can undo without noticing -- by adding a helpful alias,
or by letting the old name back into a config -- so it is pinned here:

* an environment that has this package installed cannot ``import rsiplat``;
* a plugin registered under an old ``rsiplat.*`` entry-point group is not found;
* the old console scripts are gone, from the project and from the wheel;
* outside history, the old name is spelled only where it is allowed to be.
"""
from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "docker/agent-runner/wheels"
COMMANDS = {"multivac-rsi", "multivac-rsi-run", "multivac-rsi-runs", "multivac-rsi-images", "multivac-rsi-monitor",
            "multivac-rsi-reclaim-leases", "rsiconnect"}
#: The entry-point groups the platform reads.
GROUPS = ("backends", "adapters", "evaluation_adapters", "task_evaluations", "task_setups", "loop_operations",
          "monitor_reviews", "driver_bounds", "driver_services", "harness_engines", "layer_activations",
          "observation_transforms")


def the_wheel() -> Path:
    (wheel,) = sorted(WHEELS.glob("*.whl"))
    return wheel


def test_an_environment_with_the_package_installed_cannot_import_the_old_name(tmp_path):
    """Unpack the committed wheel the way an install lays it out, and import from only there."""
    site = tmp_path / "site-packages"
    with zipfile.ZipFile(the_wheel()) as wheel:
        wheel.extractall(site)
    def run(statement):
        # -I -S: no user site, no site-packages of this machine, no PYTHONPATH -- an old copy
        # somebody once pip-installed must not answer for this package.
        return subprocess.run([sys.executable, "-I", "-S", "-c",
                               "import sys; sys.path.insert(0, %r); %s" % (str(site), statement)],
                              capture_output=True, text=True, cwd=tmp_path, timeout=120)
    new = run("import multivac_rsi; print(multivac_rsi.__name__)")
    assert new.returncode == 0 and new.stdout.strip() == "multivac_rsi", new.stderr
    old = run("import rsiplat")
    assert old.returncode != 0
    assert "ModuleNotFoundError: No module named 'rsiplat'" in old.stderr


def test_a_plugin_registered_under_an_old_group_is_not_discovered(tmp_path, monkeypatch):
    from multivac_rsi.plugin_reference import installed
    info = tmp_path / "acme_evals-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: acme-evals\nVersion: 1.0\n", encoding="utf-8")
    (info / "entry_points.txt").write_text(
        "".join("[rsiplat.%s]\nleft-behind = acme_evals:Old\n\n[multivac_rsi.%s]\nported = acme_evals:New\n\n"
                % (group, group) for group in GROUPS), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for group in GROUPS:
        names = {entry.name for entry in installed("multivac_rsi." + group)}
        # The control: the same distribution's entry under the new group IS found.
        assert "ported" in names, group
        assert "left-behind" not in names, group


def test_the_old_commands_are_gone_from_the_project_and_from_the_wheel():
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    scripts = project.split("[project.scripts]")[1].split("\n[")[0]
    declared = {line.split("=")[0].strip() for line in scripts.splitlines() if "=" in line}
    assert declared == COMMANDS
    with zipfile.ZipFile(the_wheel()) as wheel:
        names = wheel.namelist()
        (entry_points,) = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        text = wheel.read(entry_points).decode("utf-8")
    console = text.split("[console_scripts]")[1].split("\n[")[0]
    assert {line.split("=")[0].strip() for line in console.splitlines() if "=" in line} == COMMANDS
    assert {name.split("/")[0] for name in names} == {"multivac_rsi", "multivac_rsi-0.1.0.dist-info"}
    assert the_wheel().name == "multivac_rsi-0.1.0-py3-none-any.whl"


HISTORY = ("docs/evidence/", "docs/progress/", "docs/development_records/", "docs/superpowers/", "artifacts/",
           "docs/REPOSITORY_AUDIT_20261011.md")
#: Files whose job is to spell the old name.
ALLOWED = {
    "docs/RELEASE_NOTES.md",                       # the AC002 and AC001 sections, as released
    "docs/zh/RELEASE_NOTES.md",                    # Chinese edition of the same release notes
    "src/multivac_rsi/legacy_identifiers.py",      # the table
    "tests/test_legacy_identifiers.py",
    "tests/test_one_cut_rename.py",
    "docs/MIGRATION_MULTIVAC_RSI.md",
    "docs/zh/MIGRATION_MULTIVAC_RSI.md",
}
MARKED = "scripts/site_leak_check.py"              # three marked lines: the table's standalone copy
#: The inference layer's three measured sources. The runtime compares each file's byte sha256
#: with the value registered in multivac_rsi/activity/inferred.py and stops inferring for every
#: engine when one differs, so the rename moved these files and left their content exactly as it
#: was measured. Every old name in them is in a docstring or in PLATFORM_CLI, the literal that
#: names the command the runs on record actually typed. The occurrences are counted rather than
#: waved through: a new one means somebody edited a frozen file, which has to be re-measured.
MEASURED_SOURCES = {
    "src/multivac_rsi/activity/block_rules.py": 1,
    "src/multivac_rsi/activity/block_inputs.py": 3,
    "src/multivac_rsi/activity/block_canary.py": 5,
}
#: Lines that describe something real that had the old name, quoted as it was. Each fragment marks
#: one line and must still be found once while its file is tracked, so an edit to the line cannot
#: drop the exception silently.
QUOTED = {
    # A copy installed into this control machine's site-packages on 2026-09-18 and described in the
    # past tense ("As this was written ... held"). Its directory was called rsiplat, and only
    # `import rsiplat` reached it; the rest of that paragraph is general advice and takes the new name.
    "CONTRIBUTING.md": ("site-packages/rsiplat/", "hits that September copy"),
    # The comment above ``TRACE_FORMAT``, which says that a trace archive written before
    # the rename has the old name in front of the format and a later one has the new name.
    # The code compares only the part after it (``native_trace.v1``), so the old spelling
    # here describes those archives instead of naming anything this package looks for.
    "src/multivac_rsi/activity/__init__.py": ("before the product was renamed",),
    # CANARY_REFERENCE, the one line of the inference layer's pinning test that quotes
    # block_inputs.py's own bytes back at it. The quoted reference keeps the spelling that
    # frozen file really has; the names in the same file that name live modules moved with
    # the package. Pinned by content, so it survives moving into or out of a constant.
    "tests/test_activity_inferred.py": (":mod:`rsiplat.activity.block_canary`",),
}
#: An image that already exists in a registry keeps its name until it is rebuilt, in both shapes a
#: reference is written in: with the deployment's registry in front of it, or bare. A digest
#: resolves only inside the repository that holds it, so rewriting the name beside one would name
#: an image that does not exist, and nothing in a run would say so until a lease failed to pull.
#: ``tests/test_portable_agent_runner_image.py`` holds each of these to the repository its digest
#: was pushed to; they change in the batch that rebuilds the images under the new name.
EXISTING_IMAGE = re.compile(r"\{site:[A-Za-z0-9_]+\}[/:][A-Za-z0-9_.\-/]*rsiplat-"
                            r"|rsiplat-[A-Za-z0-9_.\-]*@sha256:")


def test_outside_history_the_old_name_is_spelled_only_where_it_is_allowed():
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listing.returncode:
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    strays, images, quoted, measured = [], 0, {}, {}
    with_registry = bare = 0
    tracked = set(filter(None, listing.stdout.split("\0")))
    for path in sorted(tracked):
        if path.startswith(HISTORY) or "/development_records/" in path:
            continue
        if "rsiplat" in path.lower():
            strays.append(path + " (its name)")
        if path in ALLOWED:
            continue
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.split("\n"), 1):
            if "rsiplat" not in line.lower():
                continue
            if path == MARKED and line.rstrip().endswith("# legacy-name"):
                continue
            if path in MEASURED_SOURCES:
                measured[path] = measured.get(path, 0) + len(re.findall("rsiplat", line, re.I))
                continue
            fragment = next((f for f in QUOTED.get(path, ()) if f in line), None)
            if fragment is not None:
                quoted[(path, fragment)] = quoted.get((path, fragment), 0) + 1
                continue
            rest = EXISTING_IMAGE.sub("", line)
            if "rsiplat" in rest.lower():
                strays.append("%s:%d" % (path, number))
            else:
                for kept in EXISTING_IMAGE.finditer(line):
                    images += 1
                    if kept.group(0).startswith("{site:"):
                        with_registry += 1
                    else:
                        bare += 1
    assert not strays, (
        "the old package name is spelled outside the six places it is allowed (history, the legacy "
        "table, the migration page, names of images that already exist, the quoted lines in QUOTED, "
        "the sha-bound sources in MEASURED_SOURCES): %s"
        % strays[:20])
    expected = {(path, f): 1 for path, fragments in QUOTED.items() if path in tracked for f in fragments}
    assert quoted == expected, "a quoted line moved or changed; update QUOTED: %s" % quoted
    assert measured == MEASURED_SOURCES, (
        "a sha-bound source gained or lost an old name. The runtime binds these files' bytes, so "
        "read the change and re-measure the inference layer before moving this count: %s" % measured)
    # Counted, so this cannot pass by reading nothing; it goes down as those images are rebuilt.
    # The split is asserted rather than described. It was written in this comment as 29 and 77 and
    # stayed there while the total moved to 101 -- arithmetic alone showed the contradiction, and
    # nothing failed, because a comment is not a measurement. Note that the two alternatives of
    # EXISTING_IMAGE overlap on one reference (a placeholder in front of a bare name matches both),
    # so a match is classified once by what it begins with rather than counted by each alternative.
    # Every bare one is byte-identical with the trunk: renaming a reference does not rename an image.
    # 103/28/75 since 2026-11-25: the worst-instance task package writes the old
    # name in front of the solver image twice, the same two places the package it
    # was built from writes it, so the total and the bare count each rose by two
    # and the placeholder count did not move. Measured by this clause, not added
    # up -- the comment above records what happened the last time a split here was
    # described rather than asserted.
    # 108/31/77 since adding the bilingual docs/zh/ mirrors (+3 placeholder, +2 bare).
    assert (images, with_registry, bare) == (108, 31, 77), (
        "old-name image references kept: %d, of which %d are written with a site placeholder in "
        "front and %d bare. These go down as the images are rebuilt under the new name; move all "
        "three on purpose." % (images, with_registry, bare))
