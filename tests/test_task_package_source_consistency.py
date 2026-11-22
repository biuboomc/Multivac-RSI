"""A packaged checker must be the one the prepared source pins.

The repo copy is what people edit; a run executes the copy ``prepare_source.py`` placed in the
site source tree, pinned there by ``SHA256SUMS`` and by the protocol's ``checker_sha256``. Both
of those guard the source tree against itself, and nothing compared it to the repo — so a MIPLIB
checker fix once lived only in the repo while every run kept using the stale copy, and the real
cause stayed hidden for seven hours.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import pytest

from multivac_rsi_evals_solvers.solver_checker import is_bytecode

ROOT = Path(__file__).parents[1]
PACKAGES = ROOT / "examples" / "task_packages"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sources_root():
    """Where prepare_source.py writes, resolved the way a launch resolves it."""
    explicit = os.environ.get("RSI_TASK_SOURCES")
    if explicit:
        return Path(explicit)
    rsi_root = os.environ.get("RSI_ROOT")
    if rsi_root:
        return Path(rsi_root) / "source" / "sources"
    for profile in sorted((ROOT / "examples" / "sites").glob("*.json")):
        if profile.name == "example.json":
            continue  # the committed template carries fake values on purpose
        values = json.loads(profile.read_text(encoding="utf-8")).get("values") or {}
        if values.get("rsi_root"):
            return Path(values["rsi_root"]) / "source" / "sources"
    return None


def _packaged_checkers():
    return sorted(p for p in PACKAGES.iterdir() if (p / "checker").is_dir())


def _pinned(prepared):
    """The digests SHA256SUMS lists, in the sha256sum format finalize_source writes."""
    sums = prepared / "SHA256SUMS"
    if not sums.exists():
        return None
    listed = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        digest, _, rel = line.strip().partition("  ")
        if rel:
            listed[rel.lstrip("*")] = digest
    return listed


#: How a run config spells a prepared source: ``{site:rsi_root}/source/sources/<folder>``.
MARKER = "/source/sources/"


def _declared_source_dirs():
    """Which prepared source each run config names, keyed by the package it runs.

    Pairing a package with a prepared directory of the *same name* is a guess, and on
    2026-11-20 the guess was wrong in both directions at once. All three
    ``aisle_color_001_openloop`` configs name
    ``sources/aisle_color_openloop_multitarget[_practice]``, a name no package has, so
    the tree that actually runs was never compared. Meanwhile a leftover directory of
    the matching name, which no config names and which still held the pre-fix checker
    (the one that read the model out of the instance directory), failed this guard for
    days and sent every reader after the wrong tree. So: follow the configs.
    """
    declared = {}
    for config in sorted((ROOT / "examples" / "run_configs").glob("*.json")):
        document = json.loads(config.read_text(encoding="utf-8"))
        package = document.get("package")
        sources = ((document.get("task_setup") or {}).get("options") or {}).get("sources")
        if not isinstance(package, str) or not isinstance(sources, dict):
            continue
        for source in sources.values():
            path = source.get("path") if isinstance(source, dict) else None
            if not isinstance(path, str) or MARKER not in path:
                continue
            folder = path.split(MARKER, 1)[1].split("/")[0]
            if folder:
                declared.setdefault(PurePosixPath(package).name, {}).setdefault(folder, set()).add(config.name)
    return declared


def test_every_packaged_checker_matches_its_prepared_source():
    root = _sources_root()
    if root is None or not root.is_dir():
        pytest.skip("the prepared sources exist only on the cluster")
    declared = _declared_source_dirs()
    drift, compared = [], 0
    for package in _packaged_checkers():
        named = declared.get(package.name) or {}
        pairs = [(root / folder, ", ".join(sorted(configs))) for folder, configs in sorted(named.items())]
        if not named:
            # Nothing names a source for this package, so a directory of the same
            # name is the only candidate left.
            pairs = [(root / package.name, "no run config names a source")]
        for prepared, where in pairs:
            if not (prepared / "checker").is_dir():
                continue  # this task was never prepared on this host
            label = "%s -> %s (%s)" % (package.name, prepared.name, where)
            listed = _pinned(prepared)
            for item in sorted((package / "checker").rglob("*")):
                rel = item.relative_to(package / "checker").as_posix()
                if not item.is_file() or is_bytecode(rel):
                    continue
                copy = prepared / "checker" / rel
                compared += 1
                if not copy.is_file():
                    drift.append("%s: checker/%s never reached the prepared source" % (label, rel))
                elif _sha256(item) != _sha256(copy):
                    drift.append("%s: checker/%s differs from the prepared source; re-run prepare_source.py"
                                 " and finalize, then re-pin" % (label, rel))
                elif listed is None:
                    drift.append("%s: the prepared source has no SHA256SUMS to pin checker/%s" % (label, rel))
                elif listed.get("checker/" + rel) != _sha256(copy):
                    drift.append("%s: checker/%s is not what SHA256SUMS pins; finalize was not re-run"
                                 % (label, rel))
            for item in sorted((prepared / "checker").rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(prepared).as_posix()
                if is_bytecode(rel):
                    # Reading a checker leaves bytecode beside it and the platform now
                    # ignores it everywhere (tests/test_prepared_source_bytecode.py), so
                    # it is not drift. A *pinned* .pyc still is: nothing reproduces it.
                    if (listed or {}).get(rel) is not None:
                        drift.append("%s: SHA256SUMS pins compiled Python (%s); re-run finalize so the pin"
                                     " covers content only" % (label, rel))
                elif listed is not None and rel not in listed:
                    # ``_verify_checksums`` walks this directory at setup and refuses any
                    # file no line pins, so this is a launch failure waiting to happen.
                    drift.append("%s: the prepared checker carries %s, which no SHA256SUMS line pins, so a"
                                 " launch that verifies this source refuses it" % (label, rel))
    assert compared, "no prepared checker was compared, so this guard proved nothing"
    assert not drift, drift


def test_the_guard_pairs_a_package_with_the_source_its_configs_name():
    """The pairing itself, checked on the repo alone so it holds off the cluster too."""
    declared = _declared_source_dirs()
    assert declared, "no run config declares a prepared source, so the pairing proved nothing"
    for package, folders in declared.items():
        assert (PACKAGES / package).is_dir(), "a config names a package that is not here: " + package
        for folder, configs in folders.items():
            assert configs and MARKER not in folder and "/" not in folder, (package, folder)
    mismatched = {package: sorted(folders) for package, folders in declared.items()
                  if package not in folders}
    # Not an error -- it is the normal case for the colour tasks -- but if this ever
    # became empty, name-based pairing would look sufficient again.
    assert mismatched, "every package names a same-named source; the earlier guess would have passed"


def test_no_compiled_artifact_is_tracked_under_a_task_package():
    """A committed __pycache__ would ride into every prepared source and move the pin.

    The check is on what git tracks, not on the working tree: running the suite can
    import a checker and leave a local __pycache__, which would make a working-tree
    assertion depend on what ran before it.
    """
    import subprocess

    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "examples/task_packages"],
        capture_output=True, text=True, check=True).stdout.split()
    assert tracked, "no task package files are tracked, so this guard proved nothing"
    stray = [name for name in tracked if "__pycache__" in name or name.endswith(".pyc")]
    assert not stray, stray


def test_a_whole_directory_copy_cannot_carry_bytecode_into_the_prepared_source():
    """Ten packages copytree the checker wholesale; each must exclude compiled artifacts."""
    import ast
    unguarded = []
    for package in sorted(PACKAGES.iterdir()):
        script = package / "prepare_source.py"
        if not script.is_file():
            continue
        for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "copytree"):
                continue
            ignore = next((word.value for word in node.keywords if word.arg == "ignore"), None)
            excluded = {arg.value for arg in getattr(ignore, "args", ())
                        if isinstance(arg, ast.Constant)}
            if not {"__pycache__", "*.pyc"} <= excluded:
                unguarded.append(f"{package.name}:{node.lineno}")
    assert not unguarded, unguarded
