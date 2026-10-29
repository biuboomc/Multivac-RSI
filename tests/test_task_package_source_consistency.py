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
from pathlib import Path

import pytest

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


def test_every_packaged_checker_matches_its_prepared_source():
    root = _sources_root()
    if root is None or not root.is_dir():
        pytest.skip("the prepared sources exist only on the cluster")
    drift, compared = [], 0
    for package in _packaged_checkers():
        prepared = root / package.name
        if not (prepared / "checker").is_dir():
            continue  # this task was never prepared on this host
        listed = _pinned(prepared)
        for item in sorted((package / "checker").rglob("*")):
            if not item.is_file() or item.suffix == ".pyc":
                continue
            rel = item.relative_to(package / "checker").as_posix()
            copy = prepared / "checker" / rel
            compared += 1
            if not copy.is_file():
                drift.append("%s: checker/%s never reached the prepared source" % (package.name, rel))
            elif _sha256(item) != _sha256(copy):
                drift.append("%s: checker/%s differs from the prepared source; re-run prepare_source.py"
                             " and finalize, then re-pin" % (package.name, rel))
            elif listed is None:
                drift.append("%s: the prepared source has no SHA256SUMS to pin checker/%s" % (package.name, rel))
            elif listed.get("checker/" + rel) != _sha256(copy):
                drift.append("%s: checker/%s is not what SHA256SUMS pins; finalize was not re-run"
                             % (package.name, rel))
        # Ten packages copy the checker directory wholesale and the protocol pins
        # that directory's digest, so a compiled artifact that rode along moves it.
        for item in sorted((prepared / "checker").rglob("*")):
            if item.name == "__pycache__" or item.suffix == ".pyc":
                drift.append("%s: the prepared checker carries %s, which moves the pinned"
                             " directory digest" % (package.name, item.relative_to(prepared)))
    assert compared, "no prepared checker was compared, so this guard proved nothing"
    assert not drift, drift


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
