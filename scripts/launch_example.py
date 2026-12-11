"""Launch an example run config on a site described by a site profile.

Usage:
    python scripts/launch_example.py --site examples/sites/SITE.json \
        EXAMPLE_NAME RUN_ID [--check-only] [--parent-run PARENT_RUN_ID] [--patch FRAGMENT ...] \
        [--from-node SOURCE_RUN_ID[:NODE]]
    python scripts/launch_example.py --site SITE.json --config FILE|- RUN_ID [same options]

``--config`` takes a run config that is not one of the repository's examples --
a file, or ``-`` for JSON on stdin -- and binds and checks it exactly as an
example: it is read as if it sat in ``examples/run_configs`` of the snapshot, so
its relative ``package``, ``{config_dir}`` and ``base_config`` resolve there,
and it goes through the same site binding, ``--check-plugins`` and launch. The
text it was given is kept beside launch.json as ``caller_config.json``.

Task behaviour comes only from ``examples/run_configs/EXAMPLE_NAME.json`` and
the merge patches ``examples/config_fragments/FRAGMENT.json`` applied in order
(for example an access preset); the bound result is recorded in launch.json. The
site profile supplies what differs per deployment: the control host workers
dial back to, run and record directories, the rjob deployment values (charged
group, image, SSH gateway/namespace/user, GPFS mapping), credential files, the
controller's network and temporary-directory environment, the egress proxy
a fragment may give workers, and named ``values`` such as the storage root, model
gateway and image registries. Examples and fragments name site values only
through the placeholders below and ``{site:NAME}``; a placeholder whose site
field or value is absent is an error. Site profiles stay local (git-ignored);
``examples/sites/example.json`` shows the fields.

A ``child_config`` (a multi-layer run's lower layer) names another example and is
bound the same way, inline, so each child starts from the snapshot.

A self-iteration run advances its generations itself (``self_iteration.generations``).
``--parent-run`` only continues from a finished run, or one of its generations
(``RUN_ID/generations/gen<k>``), under the site's runs root; that run's promotion
decision selects the model or harness this run begins from.

``--from-node`` starts the new run from a recorded node of an earlier run under
the site's runs root (``startup`` by default; see ``multivac_rsi.run_nodes``). The
example, fragments and snapshot must be the ones that run used; only the run
id differs. The site's ``storage`` limits are added to the run config, and a
launch is refused while the runs volume has less free space than its floor.

The committed HEAD is archived into an immutable snapshot, so a running
controller never sees later edits. Credentials are read from their files into
the controller's environment only; they never enter argv, the launch config,
logs or this script's output.

A launch also pre-flights the run's own driver credential (``--probe-driver`` /
``--no-probe-driver``): one minimal billed completion, after the static check
has passed and before the record directory is claimed, so a key that cannot
bill stops the launch instead of killing the run on its first turn. Nothing
about the key reaches stdout except which variable was supposed to carry it.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from multivac_rsi.agent_driver import COULD_NOT_BILL  # noqa: E402
from multivac_rsi.json_patch import (apply_json_patch, apply_set_overrides,  # noqa: E402
                                     expand_strings, parse_set_override)
from multivac_rsi.launch_readiness import item_statuses  # noqa: E402
from multivac_rsi.compute.deployment_hooks import deployment_hook_for  # noqa: E402
from multivac_rsi.site_profile import backend_site_options, bind_values, load_site  # noqa: E402
from multivac_rsi.snapshot_metadata import differences as metadata_differences  # noqa: E402
from multivac_rsi.snapshot_metadata import generated_files as metadata_files  # noqa: E402
from multivac_rsi.snapshot_metadata import write as write_metadata  # noqa: E402

# Placeholder -> site field it is bound to (None: the run id).
PLACEHOLDERS = {"REPLACE_WITH_CONTROL_HOST": "control_host", "REPLACE_WITH_EGRESS_PROXY": "egress_proxy",
                "NEW_RUN_ID": None}

#: Whether a launch pre-flights the driver credential unless told not to.
#: THIS LINE IS THE DECISION. Flip it to False and ``--probe-driver`` becomes
#: opt-in; nothing else changes, and both flags keep working either way.
#:
#: It ships True on the same argument ``check()`` already makes about operation
#: resolution -- "an operation whose code nobody can find must fail before a
#: run spends anything" (``run_config.check``). A credential that cannot bill a
#: call is the same class of defect: the run cannot possibly work, and it is
#: knowable now, before the GPU lease. Runs have died on their first turn for
#: this at roughly ten GPU-hours each.
#:
#: The cost of True is one token per launch and one round trip. It is bounded
#: because the pre-flight decides for itself whether it can run at all: with no
#: ``agent.driver``, no value for the driver's ``api_key_env``, or no route to
#: the endpoint, or a Driver the run deploys itself (``driver_service``), it
#: reports NOT_PROBED and the launch proceeds. ``--check-only``
#: never probes, and ``run_config.check`` stays entirely offline.
PROBE_DRIVER_BY_DEFAULT = True

#: The name a ``--config`` file is bound under, inside the snapshot's examples.
#: No example may have it, so a caller's config never shadows a real one.
CALLER_CONFIG_STEM = ".caller-config"
#: Where the text a ``--config`` launch was given is kept, beside launch.json.
CALLER_CONFIG_FILE = "caller_config.json"


def read_caller_config(source: str) -> str:
    """The text of a ``--config`` argument: a file, or ``-`` for stdin."""
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    try:
        if not isinstance(json.loads(text), dict):
            raise ValueError
    except ValueError:
        raise ValueError("--config must be a JSON object (a run config)") from None
    return text


def _read_json_patch(source: str) -> tuple[list[dict], dict]:
    """Read and validate a ``--json-patch`` file (or ``-`` for stdin) once."""
    raw_bytes = sys.stdin.read().encode("utf-8") if source == "-" else Path(source).read_bytes()
    try:
        ops = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as reason:
        raise ValueError(f"--json-patch {source} is not valid UTF-8 JSON: {reason}") from None
    if not isinstance(ops, list) or not all(isinstance(op, dict) for op in ops):
        raise ValueError(f"--json-patch {source} must be a JSON array of patch operation objects")
    return ops, {"source": source, "sha256": hashlib.sha256(raw_bytes).hexdigest(), "op_count": len(ops)}


#: How many extracted paths between progress lines while a snapshot is archived.
#: The tree is some 3400 files and the shared volume takes minutes over it, and
#: until this existed the whole step was silent: an operator watching a launch
#: could not tell an archive in progress from a hung one, and the measured
#: answer on that volume was "no output for more than ten minutes".
ARCHIVE_PROGRESS_EVERY = 500

#: Prefix of the directory a snapshot is built in before it is renamed into
#: place. A launch only ever removes a directory with this prefix that it
#: created itself; one left by an interrupted launch is named, never deleted,
#: because the volume is shared and nothing here knows whose it is.
ARCHIVING_PREFIX = ".archiving-"


def _read_head_short(repo: Path) -> str | None:
    """Resolve the short HEAD commit from git metadata without spawning a subprocess."""
    dot_git = repo / ".git"
    if dot_git.is_file():
        line = dot_git.read_text(encoding="utf-8").strip()
        if not line.startswith("gitdir:"):
            return None
        gitdir = Path(line.split(":", 1)[1].strip())
        if not gitdir.is_absolute():
            gitdir = (repo / gitdir).resolve()
    elif dot_git.is_dir():
        gitdir = dot_git
    else:
        return None
    head_file = gitdir / "HEAD"
    if not head_file.is_file():
        return None
    head = head_file.read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head[:8] if len(head) >= 7 else None
    ref = head[5:].strip()
    commondir = gitdir
    common_file = gitdir / "commondir"
    if common_file.is_file():
        rel = common_file.read_text(encoding="utf-8").strip()
        commondir = (gitdir / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
    for base in (gitdir, commondir):
        ref_file = base / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()[:8]
    packed = commondir / "packed-refs"
    if packed.is_file():
        for row in packed.read_text(encoding="utf-8").splitlines():
            if not row or row.startswith("#") or row.startswith("^"):
                continue
            sha, _, name = row.partition(" ")
            if name.strip() == ref:
                return sha.strip()[:8]
    return None


def head_commit() -> str:
    """The short commit a launch archives: resolved once, used everywhere after."""
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                          check=True, capture_output=True, text=True).stdout.strip()


def uncommitted_paths() -> list[str]:
    """Paths in the checkout that differ from the commit a launch archives.

    A snapshot is ``git archive HEAD``, so an edit that was never committed is
    not in the tree the controller runs, and nothing said so: the launch
    reported the commit it archived and ran happily, and the operator who had
    just changed a plugin, an example or a fragment got a run of the code
    without their change in it. Untracked files are included, because a new
    plugin or example that was written and not added is exactly that case and
    does the same thing to a run.

    Ignored files are not: build output such as ``src/<name>.egg-info`` is
    expected to be there and is generated into the snapshot anyway.

    ``--untracked-files=all`` rather than the default: the default collapses an
    untracked directory to its name, and ``examples/`` does not tell an
    operator which example is missing from the run. The refusal shows the first
    twenty and counts the rest, so a large directory is still readable.
    """
    listing = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "-z",
                              "--untracked-files=all"],
                             check=True, capture_output=True, text=True).stdout
    paths: list[str] = []
    second_half_of_a_rename = False
    for record in (item for item in listing.split("\0") if item):
        if second_half_of_a_rename:  # "R  <new>\0<old>": one entry, two records
            second_half_of_a_rename = False
            continue
        status, path = record[:2], record[3:]
        if path:
            paths.append(path)
        second_half_of_a_rename = status[0] in "RC"
    return sorted(paths)


def refuse_uncommitted(paths: list[str], *, shown: int = 20) -> None:
    """Refuse a launch whose checkout is not the commit it would archive."""
    listed = "\n".join(f"  {path}" for path in paths[:shown])
    more = f"\n  ... and {len(paths) - shown} more" if len(paths) > shown else ""
    raise SystemExit(
        f"{len(paths)} path(s) in this checkout differ from HEAD, and a snapshot is an archive of "
        f"HEAD, so a run started now would not contain them:\n{listed}{more}\n"
        "Commit what the run needs, or pass --allow-uncommitted to launch the committed tree "
        "deliberately (the list is then recorded beside the launch).")


def _remove_our_archiving_directory(staging: Path) -> None:
    """Remove a directory this launch built, read-only bits and all."""
    if not staging.name.startswith(ARCHIVING_PREFIX):  # never anything else
        raise RuntimeError(f"not this launch's archiving directory: {staging}")
    subprocess.run(["chmod", "-R", "u+w", str(staging)], check=False)
    subprocess.run(["rm", "-rf", str(staging)], check=False)


def _extract_archive(commit: str, target: Path, report=None) -> int:
    """``git archive | tar -x`` into ``target``, reporting progress; path count.

    ``tar -v`` names each entry it extracts on its stdout (GNU tar 1.34,
    measured), and that stream is the only thing here that knows how far the
    extraction has got. Progress goes to stderr because this script's stdout is
    one JSON summary that callers parse. Directories are entries too, so the
    count is paths extracted, not files in the tree.
    """
    stream = sys.stderr if report is None else report
    archive = subprocess.Popen(["git", "-C", str(REPO), "archive", commit], stdout=subprocess.PIPE)
    extract = subprocess.Popen(["tar", "-x", "-v", "-C", str(target)], stdin=archive.stdout,
                               stdout=subprocess.PIPE, text=True, errors="replace")
    archive.stdout.close()  # tar holds the only read end, so a dead tar ends git archive
    files = 0
    print(f"archiving {commit} into {target.name}", file=stream, flush=True)
    for _name in extract.stdout:
        files += 1
        if files % ARCHIVE_PROGRESS_EVERY == 0:
            print(f"archiving {commit}: {files} paths", file=stream, flush=True)
    extract.stdout.close()
    if extract.wait() != 0:
        raise RuntimeError(f"tar failed while extracting the archive of {commit}")
    if archive.wait() != 0:
        raise RuntimeError("git archive failed")
    print(f"archived {commit}: {files} paths", file=stream, flush=True)
    return files


def snapshot(site: dict, commit: str | None = None) -> tuple[Path, str]:
    """Archive a commit once, make it read-only, and prove a reuse.

    The tree is built in a ``.archiving-`` directory beside the snapshot and
    renamed into place when it is complete, so the snapshot's own name never
    names a half-written tree. It used to be built at that name directly:
    losing the shell during the archive -- a dropped ssh session sends SIGHUP
    to the whole process group, python and the ``tar`` it pipes into -- left a
    partial tree there, measured at 2159 of 3402 files, and from then on every
    launch at that commit was refused by ``verify_snapshot``, permanently,
    because the only way out was to move the directory aside by hand. The
    rename is atomic within the one filesystem, and the staging directory is a
    sibling so that it is that filesystem.

    A launch removes only a directory it created itself. One left behind by an
    interrupted launch is reported and kept: the volume is shared, a run may
    point at it, and the hard rule on this deployment is that nobody deletes
    another operator's tree.

    The archive alone is not a runnable tree. ``src/multivac_rsi.egg-info`` is build
    output and is git-ignored, so ``git archive`` never writes one, so
    ``importlib.metadata`` finds no ``multivac_rsi`` distribution in the tree the
    controller is mounted on and every entry-point group a configuration
    selects from resolves to nothing -- the launch stops at its first check
    with ``plugin selection requires exactly one multivac_rsi.task_setups:configured;
    found 0``, before there is a run directory to look in. Of the snapshots
    under this site's snapshots root, exactly one carried that metadata, put
    there by hand, and every run that succeeded recently ran off that one tree;
    ``verify_snapshot`` was then taught to refuse it, correctly, and nothing
    replaced it, so a freshly archived snapshot could launch nothing at all.

    So the metadata is generated here instead, from the snapshot's own
    committed ``pyproject.toml`` (:mod:`multivac_rsi.snapshot_metadata`), while the
    tree is still writable. Generated is not the same thing as hand-written:
    these bytes are a function of the commit, so ``verify_snapshot`` recomputes
    and compares them, which the workaround could never allow.
    """
    commit = head_commit() if commit is None else commit
    root = Path(site["snapshots_root"])
    target = root / f"platform-snapshot-{commit}"
    if target.exists():
        verify_snapshot(target, commit)
        complete_metadata(target)
        return target, commit
    root.mkdir(parents=True, exist_ok=True)
    left_behind = sorted(path.name for path in root.glob(f"{ARCHIVING_PREFIX}{commit}-*"))
    if left_behind:
        # Named, not removed, and not reused: this launch cannot tell a tree an
        # interrupted launch of its own left from one another operator is
        # extracting into right now.
        print(f"{len(left_behind)} unfinished archive directory of {commit} is already here "
              f"({', '.join(left_behind[:3])}); this launch archives its own and leaves those alone",
              file=sys.stderr, flush=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{ARCHIVING_PREFIX}{commit}-", dir=root))
    # mkdtemp makes it private to this user; a snapshot is read by workers that
    # mount it, which on this deployment are not always this uid. The tree a
    # directory ``mkdir`` produced was world-readable, and the rename must not
    # quietly narrow that: ``chmod -R a-w`` below then leaves 0555 as before.
    staging.chmod(0o755)
    try:
        _extract_archive(commit, staging)
        write_metadata(staging)
        subprocess.run(["chmod", "-R", "a-w", str(staging)], check=True)
        try:
            staging.replace(target)
        except OSError:
            # Another launch archived this commit while we were extracting; its
            # tree is the one of record. Ours is removed, and only ours.
            _remove_our_archiving_directory(staging)
            staging = None
            verify_snapshot(target, commit)
            complete_metadata(target)
        else:
            staging = None
    finally:
        if staging is not None:
            # Anything from a failed extraction to a SystemExit: the snapshot's
            # own name was never created, so the next launch at this commit
            # archives afresh instead of being refused for ever.
            _remove_our_archiving_directory(staging)
    return target, commit


def complete_metadata(target: Path) -> list[str]:
    """Add the generated distribution metadata a snapshot made earlier still lacks.

    Every snapshot archived before this existed has none, and refusing to
    launch at those commits would make this fix a different kind of blocker:
    the five validation runs start from a snapshot that was already archived.
    What is written is only what the snapshot's own ``pyproject.toml``
    generates, and ``verify_snapshot`` has already run, so the rest of the tree
    is proven byte-for-byte to be the commit it names before anything is added
    to it. A generated file that is present but *differs* is never rewritten --
    ``verify_snapshot`` refuses that snapshot instead, because silently
    replacing it is how a hand-written file would get blessed.

    The whole tree goes writable and read-only again rather than the three
    paths involved: that is the state a fresh snapshot ends in anyway, and it
    is the same pair of commands ``verify_snapshot``'s own refusal tells an
    operator to run by hand.
    """
    if not metadata_differences(target):
        return []
    try:
        subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
        try:
            written = write_metadata(target)
        finally:
            subprocess.run(["chmod", "-R", "a-w", str(target)], check=True)
    except (subprocess.CalledProcessError, OSError) as reason:
        raise SystemExit(
            f"snapshot {target} carries no distribution metadata and it could not be generated there "
            f"({type(reason).__name__}), so the controller would find no plugin entry points and this "
            "launch would stop at its first check with nothing to act on. Generate it from a place "
            "that can write the snapshot:\n"
            f"  python3 -m multivac_rsi.snapshot_metadata {target}") from None
    return written


def _archived_blobs(commit: str) -> dict[str, tuple[str, str]]:
    """path -> (mode, blob id) for every file ``git archive`` writes for a commit."""
    listing = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "-z", commit],
                             check=True, capture_output=True, text=True).stdout
    archived: dict[str, tuple[str, str]] = {}
    for record in listing.split("\0"):
        if not record:
            continue
        meta, path = record.split("\t", 1)
        mode, kind, oid = meta.split()
        if kind != "blob":
            raise RuntimeError(f"a snapshot of this commit cannot be verified: {kind} entry {path}")
        archived[path] = (mode, oid)
    return archived


def _blob_id(path: Path, mode: str) -> str:
    """Git's own object id for a file, so it compares directly with ls-tree."""
    data = os.readlink(path).encode("utf-8") if mode == "120000" else path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def verify_snapshot(target: Path, commit: str) -> None:
    """Refuse a snapshot that is no longer a ``git archive`` of the commit it names.

    A snapshot is the source of record for every run launched at its commit, and
    it was reused on nothing but its name: existence was the whole check. One of
    them had an ``src/multivac_rsi.egg-info`` written into it by hand as a workaround,
    which no launch would have mentioned -- the controller would simply have run
    a tree that is not the commit it reports. Added files matter as much as
    edited ones, so the comparison is both ways.

    One directory is generated rather than archived, and is allowed here only
    on the terms that make it checkable. ``src/<name>.egg-info`` is what
    ``importlib.metadata`` needs to see a distribution in the tree at all, and
    ``git archive`` cannot carry it. Its bytes are recomputed from the
    snapshot's own ``pyproject.toml`` by :mod:`multivac_rsi.snapshot_metadata` and
    compared, so a file under that directory which is not what the commit
    generates -- the hand-written workaround, or metadata that has drifted from
    the source beside it -- is reported like any other addition. A generated
    file that is merely *absent* is not: a snapshot archived before this
    existed is completed in place by ``complete_metadata`` rather than refused.

    The expectation is computed by this launcher's generator, not by the copy
    inside the snapshot, so one implementation answers for every commit
    including those that predate the module. The cost is that changing the
    generator's output changes what every existing snapshot is expected to
    carry; such a snapshot is refused with its metadata named as no longer
    generated, which is the loud failure rather than the silent one.
    """
    archived = _archived_blobs(commit)
    generated = metadata_files(target)
    missing, changed = [], []
    for path, (mode, oid) in archived.items():
        here = target / path
        if not (here.is_symlink() or here.is_file()):
            missing.append(path)
        elif _blob_id(here, mode) != oid:
            changed.append(path)
    present: set[str] = set()
    folders = [target]
    while folders:
        for entry in os.scandir(folders.pop()):
            if entry.is_dir(follow_symlinks=False):
                folders.append(Path(entry.path))
            else:
                present.add(str(Path(entry.path).relative_to(target)))
    added = sorted(present - set(archived) - set(generated))
    stale = sorted(path for path in sorted(set(generated) & present)
                   if (target / path).read_bytes() != generated[path])
    if not (added or changed or missing or stale):
        return

    def report(label: str, paths: list[str]) -> str:
        if not paths:
            return ""
        shown = ", ".join(sorted(paths)[:5]) + (", ..." if len(paths) > 5 else "")
        return f"{len(paths)} {label} ({shown})"

    if missing and not (added or changed):
        # An interrupted archive, not an edited tree, and the two want
        # different words: the operator who met this one had been told their
        # snapshot was edited and that they should check what touched it, when
        # in fact their own ssh session had dropped mid-extraction. This
        # launcher cannot leave one of these any more -- it archives into a
        # sibling directory and renames -- so one that is here was left by an
        # older launcher or by another operator, and it is not removed
        # automatically for exactly that reason.
        #
        # ``stale`` does not disqualify this reading, which is why it is not in
        # the condition: the generated metadata is computed from the packages
        # actually present, so absent sources make it differ by themselves. An
        # edit is ``added`` or ``changed``; those two decide.
        consequence = (f", and {len(stale)} generated metadata file(s) no longer match, which follows "
                       "from the absent sources rather than from an edit" if stale else "")
        raise SystemExit(
            f"snapshot {target} is an incomplete archive of {commit}: {report('missing', missing)} "
            f"of the commit's {len(archived)} paths are absent, which is what an interrupted archive "
            f"leaves behind{consequence}. A run started on it would not be running this commit, so "
            "this launch is refused. It is not deleted here: the volume is shared and a run may point "
            "at it. Check which runs do, then move it aside so this commit is archived afresh:\n"
            f"  chmod -R u+w {target} && mv {target} {target}.incomplete")
    differences = "; ".join(part for part in (report("added", added), report("edited", changed),
                                              report("missing", missing),
                                              report("no longer what pyproject.toml generates", stale)) if part)
    raise SystemExit(
        f"snapshot {target} is not a git archive of {commit}: {differences}. It is the source of "
        "record for the runs launched from it, so this launch is refused rather than started "
        "against an edited tree. Check which runs point at it before touching it; to launch this "
        "commit again, move the directory aside so it is archived afresh:\n"
        f"  chmod -R u+w {target} && mv {target} {target}.edited")


def _bind_site_section(section: dict, site: dict) -> None:
    backend = section.get("backend")
    if not isinstance(backend, str) or not backend:
        return
    hook = deployment_hook_for(backend)
    if hook is None:
        return
    bind = getattr(hook, "bind_site_section", None)
    if callable(bind):
        bind(section, site)
        return
    options = section.setdefault("options", {})
    site_options = backend_site_options(backend, site)
    for name, value in site_options.items():
        options.setdefault(name, value)


#: Each deployment-hooked compute section's placeholder cap as the last ``derive_launch``
#: bound it, and where it came from: ``run config`` (the section stated it), ``site``
#: (the profile filled it in), or ``none`` (the lease's lifetime alone bounds the sleep);
#: plus every ``base_patch`` item that sets one over its lower run's compute.
#: The launch summary prints it as ``unit_caps`` (E.3).
LAST_UNIT_CAPS: list[dict] = []


def _hooked_sections(value, path=""):
    """``(path, options)`` of every deployment-hooked compute section under ``value``."""
    if isinstance(value, dict):
        backend = value.get("backend")
        if isinstance(backend, str) and deployment_hook_for(backend) is not None:
            options = value.get("options")
            yield path or "/", options if isinstance(options, dict) else {}
        for key, item in value.items():
            yield from _hooked_sections(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _hooked_sections(item, f"{path}[{index}]")


def _patched_caps(value, path=""):
    """Rows for each ``base_patch`` item that sets a cap over its lower run's compute."""
    rows = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "base_patch":
                for index, patch in enumerate(item if isinstance(item, list) else [item]):
                    if isinstance(patch, dict) and patch.get("runtime") is not None and patch.get("compute") is not None:
                        raise ValueError(
                            f"{path}/base_patch[{index}] cannot specify both 'runtime' and 'compute'"
                        )
                    if isinstance(patch, dict):
                        section_key = "runtime" if patch.get("runtime") is not None else "compute"
                        options = (patch.get(section_key) or {}).get("options")
                    else:
                        section_key = "compute"
                        options = None
                    if isinstance(options, dict) and options.get("placeholder_max_s") is not None:
                        rows.append({"section": f"{path}/base_patch[{index}]/{section_key}",
                                     "placeholder_max_s": options["placeholder_max_s"], "source": "run config",
                                     "applies_to": f"{path}/base_config/{section_key}"})
            rows += _patched_caps(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            rows += _patched_caps(item, f"{path}[{index}]")
    return rows


def _walk_compute(value, site):
    """Bind every deployment-hooked section: the run compute, any task-setup evaluator or
    container compute, and an inline lower run's. Each only fills what it left unsaid, so
    this runs after the run's placement has been applied (``multivac_rsi.placement``)."""
    if isinstance(value, dict):
        backend = value.get("backend")
        if isinstance(backend, str) and deployment_hook_for(backend) is not None:
            _bind_site_section(value, site)
        for item in value.values():
            _walk_compute(item, site)
    elif isinstance(value, list):
        for item in value:
            _walk_compute(item, site)


def _bind_text(text: str, site: dict, run_id: str) -> str:
    for placeholder, field in PLACEHOLDERS.items():
        if placeholder not in text:
            continue
        value = run_id if field is None else site.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{placeholder} needs the site profile's {field}")
        text = text.replace(placeholder, value)
    return bind_values(text, site)


def _bind_string_leaf(text: str, site: dict, run_id: str, config_dir: Path) -> str:
    """Expand ``{config_dir}``, launch placeholders and ``{site:NAME}`` in a Python string leaf."""
    text = text.replace("{config_dir}", str(config_dir))
    for placeholder, field in PLACEHOLDERS.items():
        if placeholder not in text:
            continue
        value = run_id if field is None else site.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{placeholder} needs the site profile's {field}")
        text = text.replace(placeholder, value)
    if "{site:" not in text:
        return text
    return json.loads(bind_values(json.dumps(text), site))


def _bind_config(
    site: dict,
    snap: Path,
    example: Path,
    run_id: str,
    text: str | None = None,
    *,
    allow_external_base_config: bool = False,
    pre_patch_overlays: list | None = None,
) -> dict:
    """An example config with its site values, placeholders and paths bound.

    ``text`` is a caller's config standing in for the file at ``example``: it is
    bound as though it were that file, so nothing about it is judged differently.
    """
    if text is None:
        text = example.read_text(encoding="utf-8")
    text = text.replace("{config_dir}", str(example.parent))
    if pre_patch_overlays and "REPLACE_WITH_EGRESS_PROXY" in text and not site.get("egress_proxy"):
        from multivac_rsi.child_runs import merge_overlay
        parsed_raw = json.loads(text)
        preview = parsed_raw
        for ov in pre_patch_overlays:
            if isinstance(ov, dict):
                preview = merge_overlay(preview, ov)
        if "REPLACE_WITH_EGRESS_PROXY" not in json.dumps(preview):
            text = json.dumps(preview)
    config = json.loads(_bind_text(text, site, run_id))
    config["package"] = str((example.parent / config["package"]).resolve())
    initial = (config.get("self_iteration") or {}).get("initial", {})
    if isinstance(initial.get("harness"), str):
        # launch.json lives in the records directory; keep paths relative to the example.
        initial["harness"] = str((example.parent / initial["harness"]).resolve())
    elif isinstance(initial.get("harness"), dict) and isinstance(initial["harness"].get("path"), str):
        # Structured descriptors include target-Agent runtimes. Their artifact
        # paths are still relative to the example, not the records directory.
        initial["harness"]["path"] = str((example.parent / initial["harness"]["path"]).resolve())
    agent = config["agent"]
    if isinstance(agent.get("harness_profile"), str):
        agent["harness_profile"] = str((example.parent / agent["harness_profile"]).resolve())
    # Site rjob values are bound last, in derive_launch, after the --patch
    # fragments and the run's placement: unit > run placement > site default.
    if "storage" in site:
        # Every run the launch starts, a layer stack's base run included, gets the site's disk limits.
        config.setdefault("storage", dict(site["storage"]))
    if site.get("driver_models"):
        # What this site's gateway refuses of which models, for the observation
        # capability preflight. A glob the run declares itself wins.
        from multivac_rsi.observation import merge_driver_models
        section = config.setdefault("observation", {})
        section["driver_models"] = merge_driver_models(section.get("driver_models"), site["driver_models"])
    agent["session_id"] = run_id
    if "worker" in agent:
        # An agent that runs as a local process has no worker to give a source to.
        agent["worker"]["runtime_source_root"] = str(snap)
    _bind_children(config, site, snap, run_id, example.parent, allow_external_base_config=allow_external_base_config)
    leftover = [p for p in PLACEHOLDERS if p in json.dumps(config)]
    if leftover:
        raise ValueError(f"unbound placeholders: {leftover}")
    if "{site:" in json.dumps(config):
        # A literal {site: is valid in no field of a bound configuration, and a
        # run that carries one fails far from its cause: the backend reports an
        # unparseable value and the controller only sees a lease reach FAILED.
        raise ValueError("configuration still carries an unbound {site:...} placeholder")
    return config


def _bind_children(value, site: dict, snap: Path, run_id: str, config_dir: Path, *, allow_external_base_config: bool = False) -> None:
    """Bind a layer stack's lower layer: its ``base_config`` and its ``base_patch``.

    Replace each ``base_config`` path (a layer stack's base task) with that config
    bound for this site. The lowest layer run starts from that object with its
    parent's overlay (its run directory and harness); the base config file is
    never re-read.

    A ``base_patch`` file is bound here for the same reason, and it has to be:
    the layer plugin reads such a path while the controller runs from the
    snapshot, and the site profile is git-ignored by design, so it is not in that
    archive and there is nothing there to bind against. A ``{site:NAME}`` left in
    a patch reaches the compute backend literally, which arrives as an
    unparseable image rather than as a configuration error. Binding it here also
    makes the patch the stack records -- ``prepare()`` hashes it into the layer
    fingerprint -- the patch it ran with, which a path never was.
    """
    if isinstance(value, dict):
        # Bind base_patch first when paired with base_config so patches that clear
        # optional site placeholders (e.g. REPLACE_WITH_EGRESS_PROXY) take effect before refusal.
        bound_patch_overlays = None
        if "base_patch" in value:
            value["base_patch"] = _bind_patch(value["base_patch"], site, snap, run_id, config_dir)
            bp = value["base_patch"]
            bound_patch_overlays = bp if isinstance(bp, list) else [bp]
        for key, item in value.items():
            if key == "base_patch":
                continue
            if key == "base_config" and isinstance(item, str):
                path = Path(item).resolve()
                in_examples = path.is_relative_to(snap / "examples/run_configs")
                if path.suffix != ".json" or (not in_examples and not (allow_external_base_config and path.is_file())):
                    raise ValueError(f"base_config must name an example run config: {item}")
                child = _bind_config(
                    site,
                    snap,
                    path,
                    run_id + "-base",
                    allow_external_base_config=allow_external_base_config,
                    pre_patch_overlays=bound_patch_overlays,
                )
                # The layer above sets the run directory of the run it starts.
                child["run_dir"] = str(Path(site["runs_root"]) / run_id / "children" / "unbound")
                value[key] = child
            else:
                _bind_children(item, site, snap, run_id, config_dir, allow_external_base_config=allow_external_base_config)
    elif isinstance(value, list):
        for item in value:
            _bind_children(item, site, snap, run_id, config_dir, allow_external_base_config=allow_external_base_config)


def _bind_patch(patch, site: dict, snap: Path, run_id: str, config_dir: Path):
    """Each ``base_patch`` item: a file read and bound, or an object left alone.

    ``{config_dir}`` in such a file is the example's folder, as it is in a
    ``--patch`` fragment and in the example itself.
    """
    items = patch if isinstance(patch, list) else [patch]
    bound = []
    for item in items:
        if not isinstance(item, str):
            bound.append(item)
            continue
        path = Path(item).resolve()
        if not path.is_relative_to(snap / "examples") or path.suffix != ".json":
            raise ValueError(f"a base_patch file must name an example JSON patch: {item}")
        text = path.read_text(encoding="utf-8").replace("{config_dir}", str(config_dir))
        bound.append(json.loads(_bind_text(text, site, run_id)))
    return bound if isinstance(patch, list) else bound[0]


def _pin_local_docker_images(config: dict) -> None:
    """When a run uses compute.backend=='docker', pin any local Docker tags in-place to their immutable Image ID/RepoDigest."""
    if not isinstance(config, dict):
        return
    compute = config.get("runtime") or config.get("compute") or {}
    if isinstance(compute, dict) and str(compute.get("backend") or "").strip().lower() == "docker":
        from multivac_rsi.agent_cpu import resolve_local_docker_image_digest
        opts = compute.get("options") if isinstance(compute.get("options"), dict) else {}
        docker_bin = opts.get("docker_bin")
        if isinstance(docker_bin, str):
            docker_bin_seq = (docker_bin,)
        elif isinstance(docker_bin, (list, tuple)) and docker_bin:
            docker_bin_seq = tuple(str(x) for x in docker_bin)
        else:
            docker_bin_seq = ("docker",)

        def _pin(val: str) -> str:
            return resolve_local_docker_image_digest(val, docker_bin=docker_bin_seq)

        worker = (config.get("agent") or {}).get("worker")
        if isinstance(worker, dict) and isinstance(worker.get("image"), str) and worker["image"].strip():
            worker["image"] = _pin(worker["image"])
        ds_opts = (config.get("driver_service") or {}).get("options")
        if isinstance(ds_opts, dict) and isinstance(ds_opts.get("image"), str) and ds_opts["image"].strip():
            ds_opts["image"] = _pin(ds_opts["image"])
        ts_opts_local = (config.get("task_setup") or {}).get("options")
        if isinstance(ts_opts_local, dict):
            ev_local = ts_opts_local.get("evaluation")
            if isinstance(ev_local, dict):
                ev_o = ev_local.get("options")
                if isinstance(ev_o, dict) and isinstance(ev_o.get("image"), str) and ev_o["image"].strip():
                    ev_o["image"] = _pin(ev_o["image"])
            overrides = ts_opts_local.get("overrides")
            if isinstance(overrides, dict):
                lease_imgs = overrides.get("lease_images")
                if isinstance(lease_imgs, dict):
                    for role_k, img_v in list(lease_imgs.items()):
                        if isinstance(img_v, str) and img_v.strip():
                            lease_imgs[role_k] = _pin(img_v)
    ts_opts = ((config.get("task_setup") or {}).get("options") or {})
    ev = ts_opts.get("evaluation") if isinstance(ts_opts, dict) else None
    if isinstance(ev, dict) and ev.get("plugin") == "layer":
        ev_opts = ev.get("options") if isinstance(ev.get("options"), dict) else {}
        if isinstance(ev_opts.get("base_config"), dict):
            _pin_local_docker_images(ev_opts["base_config"])
        bp = ev_opts.get("base_patch")
        for patch_item in (bp if isinstance(bp, list) else ([bp] if isinstance(bp, dict) else [])):
            if isinstance(patch_item, dict):
                _pin_local_docker_images(patch_item)


def derive_launch(site: dict, snap: Path, example_name: str, run_id: str, parent_run: str | None = None,
                  patches=(), from_node: str | None = None, config_text: str | None = None,
                  json_patches=(), set_overrides=()) -> dict:
    from multivac_rsi.child_runs import merge_overlay
    if config_text is not None:
        # A caller's config: placed, for binding only, among the examples it
        # was written against. The name never reaches the filesystem.
        if not isinstance(json.loads(config_text), dict):
            raise ValueError("a run config is a JSON object")
        example_name = CALLER_CONFIG_STEM
    example = snap / "examples/run_configs" / f"{example_name}.json"
    config = _bind_config(site, snap, example, run_id, config_text, allow_external_base_config=(config_text is not None))
    for name in patches:
        fragment = snap / "examples/config_fragments" / f"{name}.json"
        if not fragment.is_file():
            raise ValueError(f"unknown config fragment: {name}")
        # {config_dir} is the example's folder, as in the example itself.
        text = fragment.read_text(encoding="utf-8").replace("{config_dir}", str(example.parent))
        config = merge_overlay(config, json.loads(_bind_text(text, site, run_id)))
    if json_patches or set_overrides:
        bind_leaf = lambda s: _bind_string_leaf(s, site, run_id, example.parent)
        if json_patches:
            patch_groups = [json_patches] if isinstance(json_patches[0], dict) else json_patches
            for ops in patch_groups:
                expanded_ops = [
                    ({**op, "value": expand_strings(op["value"], bind_leaf)} if "value" in op else dict(op))
                    if isinstance(op, dict) else op
                    for op in ops
                ]
                config = apply_json_patch(config, expanded_ops)
                if not isinstance(config, dict):
                    raise ValueError("patched run config must be a JSON object")
        if set_overrides:
            expanded_sets = [(path, expand_strings(val, bind_leaf)) for path, val in set_overrides]
            config = apply_set_overrides(config, expanded_sets)
    # Precedence for every rjob unit: what the unit says, then the run's
    # placement (inherited by a lower run too), then the site profile.
    from multivac_rsi.placement import apply_placement
    config = apply_placement(config)
    _pin_local_docker_images(config)
    stated = {path for path, options in _hooked_sections(config) if options.get("placeholder_max_s") is not None}
    _walk_compute(config, site)
    LAST_UNIT_CAPS[:] = [
        {"section": path, "placeholder_max_s": options.get("placeholder_max_s"),
         "source": ("run config" if path in stated else "site" if options.get("placeholder_max_s") is not None
                    else "none")}
        for path, options in _hooked_sections(config)] + _patched_caps(config)
    run_dir = Path(site["runs_root"]) / run_id
    if run_dir.exists():
        raise FileExistsError(f"run directory exists: {run_dir}")
    config["run_dir"] = str(run_dir)
    iteration = config.get("self_iteration")
    if iteration is not None:
        if parent_run is not None:
            parent = Path(site["runs_root"]) / parent_run
            if not (parent / "control/self_iteration/promotion.json").is_file():
                raise ValueError(f"parent run has no promotion decision: {parent}")
            iteration["parent"] = str(parent)
    elif parent_run is not None:
        raise ValueError("--parent-run requires an example with a self_iteration section")
    if from_node is not None:
        source, _, node = from_node.partition(":")
        source_dir = Path(site["runs_root"]) / source
        if not source or "/" in source or not (source_dir / "control/nodes" / (node or "startup") / "node.json").is_file():
            raise ValueError(f"run has no recorded node to start from: {from_node}")
        config["fork"] = {"source_run": str(source_dir), "node": node or "startup"}
    return config


def storage_check(site: dict) -> dict:
    """Refuse a launch below the site's free-space floor; report it below the warning level."""
    if "storage" not in site:
        return {}
    from multivac_rsi.storage import free_bytes, parse_storage
    limits = parse_storage(site["storage"])
    free = free_bytes(site["runs_root"])
    if limits["min_free_bytes"] is not None and free < limits["min_free_bytes"]:
        raise SystemExit(f"runs volume has {free} free bytes, below the site floor {limits['min_free_bytes']}; "
                         "free space first (python -m multivac_rsi.storage status) or lower "
                         "storage.min_free_bytes / storage.warn_free_bytes in site.json for smaller local volumes")
    if limits["warn_free_bytes"] is not None and free < limits["warn_free_bytes"]:
        return {"storage_warning": f"runs volume has {free} free bytes, below {limits['warn_free_bytes']}"}
    return {}


def refuse_taken_name(site: dict, run_id: str) -> None:
    """Refuse a run id that already names a launch record or a run directory.

    Both were checked -- the record directory here in ``main`` and the run
    directory inside ``derive_launch`` -- and both only after the whole tree
    had been archived. Those checks stay where they are; this one is the same
    answer given before the minutes are spent.
    """
    for field, what in (("records_root", "a launch record of that run id already exists"),
                        ("runs_root", "a run directory of that run id already exists")):
        root = site.get(field)
        if root and (Path(root) / run_id).exists():
            raise SystemExit(f"{what}: {Path(root) / run_id}")


def self_iteration_values(config: dict, config_dir: Path | None) -> dict[str, str]:
    """The ``{self_driver_*}``/``{self_harness*}`` values the controller will expand.

    A self-iteration run names its driver as ``{self_driver_base_url}`` and
    ``{self_driver_model}``; ``run_config`` binds them from the generation it
    resolves, not this script. The pre-flight used to probe the literal
    placeholder, so every self-iteration launch was refused as
    ``could_not_bill`` ("unknown url type") before anything was sent. The
    values come from the same resolution the controller runs.
    """
    raw = config.get("self_iteration")
    if not isinstance(raw, dict):
        return {}
    from multivac_rsi import self_iteration as iteration
    section = iteration.parse_section(raw, Path(config_dir) if config_dir is not None else Path.cwd())
    return iteration.placeholders(iteration.resolve_generation(section))


def _expand_values(value, values: dict[str, str]):
    if isinstance(value, str):
        for placeholder, replacement in values.items():
            value = value.replace(placeholder, replacement)
    return value


def probe_driver(config: dict, env: dict, config_dir: Path | None = None):
    """Ask the run's own driver credential whether it bills a call. One reading.

    Nothing else verifies this. ``run_config.check`` is static by design, and
    the ``health_path`` that shows up in a run's ``check.log`` is the driver
    spec being *recorded* -- no probe ran. ``AgentDriver.health()`` would not
    have answered it anyway: it GETs a listing path, and on these gateways
    ``/models`` returns 200 for a key that is refused on a completion in the
    same second.

    The key is taken from ``env`` -- the mapping ``controller_env`` built for
    the controller -- rather than re-read from the site profile, so the
    pre-flight offers exactly the credential the run would use and there is one
    resolution path, not two. A caller that passes an env without the driver's
    variable therefore gets NOT_PROBED, which is the correct reading: nothing
    was established, and nothing was sent anywhere.

    A run that deploys its own Driver (``driver_service``) is NOT_PROBED: the
    endpoint does not exist yet, and the service probes itself after it does.

    Scope, stated because it is narrower than "the launch is pre-flighted":
    this probes the top-level ``agent.driver`` only. A layer stack's lower
    layers, a ``loop.driver`` and a task evaluation's monitor driver each carry
    their own spec, and a run whose layers name different endpoints or key
    variables is pre-flighted on one of them.
    """
    from multivac_rsi.agent_driver import NOT_PROBED, AgentDriverSpec, DriverProbe, OpenAICompatibleDriver
    declared = (config.get("agent") or {}).get("driver")
    if not isinstance(declared, dict) or not declared:
        return DriverProbe(NOT_PROBED, reason="this run configuration declares no agent.driver, "
                                              "so there is no credential to pre-flight")
    service = config.get("driver_service")
    if isinstance(service, dict) and service:
        # A managed Driver has no endpoint before the run: the controller
        # leases the card, starts the server and binds agent.driver to it, so
        # the declared base_url is a placeholder (``*.invalid``) and a
        # completion sent to it is answered by the egress proxy -- a 502 that
        # reads as could_not_bill and refused every managed launch that did not
        # pass --no-probe-driver. The service checks itself once it exists: a
        # bounded completion, the replays and the tool-call round trip, in
        # control/driver_service/reviewed_receipt.json, before the Agent starts.
        return DriverProbe(NOT_PROBED, reason="agent.driver is served by this run's driver_service "
                                              f"({service.get('plugin', 'unnamed')!s}); its endpoint "
                                              "exists only once the run deploys it, and the service's "
                                              "own probe is recorded in its receipt")
    values = self_iteration_values(config, config_dir)
    if values:
        declared = {key: _expand_values(value, values) for key, value in declared.items()}
    spec = AgentDriverSpec(**{str(k): v for k, v in declared.items()})
    key = env.get(spec.api_key_env) if spec.api_key_env else None
    return OpenAICompatibleDriver(spec, api_key=key).probe()


#: Exit code the launch wrapper uses when the site's controller environment
#: script fails, chosen outside the range ``run_config.main`` returns (0, 1, 2,
#: 130) so that a check which ended this way is identifiable in the summary.
CONTROLLER_PROFILE_FAILED = 97


def controller_shell(site: dict) -> list[str]:
    """The wrapper that applies the site's controller environment, then execs.

    It used to be ``source "$1" >/dev/null 2>&1 || true``: the script's failing
    status was discarded along with everything it had to say about it, and the
    controller then started with a half-applied environment -- no proxy, no
    PATH, a module not loaded -- which surfaces later as a model request that
    cannot route or a binary that is not found, far from the cause.

    The two ways such a script can fail are not the same, and only one of them
    was being swallowed:

    * it *returns* a failing status, which is what a script ending in a command
      that failed does. ``|| true`` discarded exactly this, and the launch went
      on. It now stops with :data:`CONTROLLER_PROFILE_FAILED` and names the
      file and the status.
    * it calls ``exit``, which in a sourced script ends the sourcing shell --
      so the launch already stopped, but with a bare exit code and not one word
      about where it came from. An ``EXIT`` trap says so; the code stays the
      script's own, because nothing here runs after it.

    The script's stdout stays discarded, because a login profile's banner is
    not worth a run's log, but its stderr is kept: that is where it says why.

    The cost is stated plainly: a site script whose last command may fail
    benignly now blocks every launch until it ends in something that succeeds.
    That is the intended trade -- the alternative is the environment silently
    not being what the site says it is.
    """
    profile = str(site.get("controller_profile") or "/dev/null")
    if "'" in profile or '"' in profile:
        # The path is embedded in the wrapper as literal text, and a quote in
        # it would end the quoting around it. Refusing is the honest answer:
        # the alternative is a wrapper whose own syntax depends on the content
        # of a site value. The message names no value.
        raise SystemExit("the site profile's controller_profile path contains a quote character. "
                         "The launch wrapper embeds that path literally and cannot quote it "
                         "safely, so it is refused rather than mis-sourced; move the script to a "
                         "path without quotes.")
    # Nothing this wrapper says is read out of a shell variable at the moment
    # it says it. The script being sourced runs in this very shell and may
    # assign any name, which the first version of this had not accounted for:
    # with ``P`` holding the profile path and ``said`` marking "already
    # reported", a site script containing ``P=/opt/toolchain`` made the refusal
    # name the wrong file, and one containing ``said=1`` brought back exactly
    # the silence this was written to end -- a bare exit code and not one word
    # about where it came from.
    #
    # So the path is literal text in both messages, and the only variable
    # either reads is one the trap itself sets a statement earlier. The name is
    # prefixed as well, which is belt to that brace.
    names = "controller environment script " + profile
    # The trap body is double-quoted for the shell, so ``\$`` defers to when it
    # fires while the inner single quotes are still literal at that point and
    # quote the message then. A trap firing with this launcher's own code has
    # already had its say below, so it keeps quiet for that one; a site script
    # that itself exits with that code is the single corner this cannot
    # narrate, and it still stops the launch and still names the stage.
    trap = ("__rsi_rc=\\$?; "
            "if [ \\$__rsi_rc -ne 0 ] && [ \\$__rsi_rc -ne %d ]; then "
            "echo '%s ended the launch wrapper itself with exit '\\$__rsi_rc'; a sourced script "
            "that calls exit cannot be stopped any other way. The controller is not started with "
            "a half-applied environment.' >&2; fi" % (CONTROLLER_PROFILE_FAILED, names))
    script = ('trap "' + trap + '" EXIT; '
              + "source '" + profile + "' >/dev/null; __rsi_rc=$?; "
              + 'if [ "$__rsi_rc" -ne 0 ]; then echo \'' + names
              + " failed with exit '\"$__rsi_rc\"'. The controller is not started with a "
                "half-applied environment. Fix the script, or let it end in a command that "
                "succeeds if its last one may fail benignly.' >&2; "
              + f"exit {CONTROLLER_PROFILE_FAILED}; fi; "
              + 'trap - EXIT; exec "$@"')
    # The profile is no longer a positional argument: it is in the script text,
    # which is what makes it unclobberable. So ``$@`` is the command itself.
    return ["bash", "-c", script, "_"]


#: Key names that carry a model service without being spelled for one. A
#: plugin's own options section can hold an endpoint, a model and a credential
#: variable among its other settings, and then it bills calls like any driver:
#: ``policy_model`` in ``examples/run_configs/godel_gpqa_drop_configured.json``
#: has ``base_url``, ``model``, ``api_key_env`` and nine settings of its own.
#: Such a section is projected onto the driver spec's own fields before it is
#: probed, since the rest is the plugin's.
SERVICE_KEYS = ("policy_model",)


def is_service_key(name: str) -> bool:
    """Whether a configuration key holds a model service, by its name.

    The predicate itself, so a test can hold the shipped examples to the same
    rule the pre-flight uses rather than to a second copy of it.
    """
    return str(name) == "driver" or str(name).endswith("_driver") or str(name) in SERVICE_KEYS


def driver_sites(value, trail: str = "") -> list[tuple[str, dict]]:
    """``(where, declared)`` for every model service a bound configuration names.

    By key name (:func:`is_service_key`): ``driver``, anything ending in
    ``_driver``, and the names in :data:`SERVICE_KEYS`. Counted over the
    shipped examples, the ``driver`` family is ``agent.driver`` (104
    occurrences), a lower layer's inside
    ``task_setup.options.evaluation.options.base_patch[].agent.driver`` (54),
    ``task_setup.options.evaluation.options.driver`` (10), ``loop.driver`` (9),
    ``self_iteration.initial.driver`` (7), ``judge_driver`` (4),
    ``outer_driver`` (3), ``monitor_driver`` (1) and one bare top-level
    ``driver``.

    That this is every service the examples name is **not** a property of the
    rule, and claiming it here was wrong: a section that bills calls can be
    named anything, and one was --
    ``task_setup.options.evaluation.options.policy_model``, which this rule did
    not match, so a `godel_gpqa_drop` launch passed its pre-flight, leased its
    cards, and met the refusal on the evaluation's first row. What holds the
    claim now is a test over the shipped files
    (``test_every_service_shaped_section_in_the_examples_is_one_this_matches``):
    every section shaped like a service has to sit at a key this matches, or be
    named in that test as an exception. A new key name therefore turns up as a
    red test rather than as a silent gap.

    ``driver_transport`` and ``driver_service`` are not services: neither name
    matches, and neither carries an endpoint to probe.

    A spec's own fields are scalars, so a match is not descended into.
    """
    found: list[tuple[str, dict]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key)
            here = f"{trail}.{name}" if trail else name
            if is_service_key(name) and isinstance(item, dict) and item:
                found.append((here, item))
            else:
                found.extend(driver_sites(item, here))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(driver_sites(item, f"{trail}[{index}]"))
    return found


def _as_driver_spec(declared: dict, values: dict[str, str], *, whole: bool = True):
    """The driver spec a declared section describes.

    ``whole``: a section spelled ``driver`` *is* a driver spec, so a field the
    spec does not know is a configuration error and is left to raise. A service
    named otherwise (:data:`SERVICE_KEYS`) is a plugin's own options section
    that happens to hold an endpoint, so it is projected onto the spec's fields
    and the plugin's other settings are not mistaken for a malformed driver.
    """
    from dataclasses import fields as spec_fields

    from multivac_rsi.agent_driver import AgentDriverSpec
    if values:
        declared = {key: _expand_values(item, values) for key, item in declared.items()}
    if not whole:
        known = {field.name for field in spec_fields(AgentDriverSpec)}
        declared = {key: item for key, item in declared.items() if str(key) in known}
    return AgentDriverSpec(**{str(key): item for key, item in declared.items()})


def _service_identity(spec) -> tuple:
    """What makes two named drivers the same model service, hence one probe."""
    return (spec.base_url, spec.model, spec.api_key_env, spec.api_protocol)


#: Where the reading for a layered run's lower Agent is reported. Not a
#: trail in the file -- the lower run is not in the file -- so it is spelled in
#: a way no configuration can collide with.
LOWER_RUN_TRAIL = "task_setup.options.evaluation.options<lower run>.agent.driver"


def _served_placeholder(declared: dict) -> bool:
    """Whether a ``driver`` beside a ``serve`` names an endpoint that cannot exist yet.

    The convention, and the only form the tree uses: a host under the reserved
    ``.invalid`` top-level domain, which by RFC 2606 resolves nowhere --
    ``osworld-target.invalid``, ``wildclaw-target.invalid``, and the
    ``managed-driver.invalid`` a managed Driver's own placeholder uses.

    This exists so the skip tests the property it argues from. A ``serve``
    beside a ``driver`` is evidence the evaluation binds that endpoint itself,
    but it is evidence maintained by the task packages that consume
    ``target_serving.served_target`` -- three adapters today -- and not by the
    platform, whereas a ``driver_service`` makes the platform rebind
    ``agent.driver`` unconditionally. A configuration that serves a target per
    round and *also* names an endpoint that resolves is therefore possible, and
    without this it would be skipped with a confident reason nobody would
    question. With it, such a site is probed like any other: if the endpoint is
    real the pre-flight does its job, and if it is unreachable the launch is
    refused on a 502 -- loud, and the symptom this skip was written for.
    """
    url = declared.get("base_url")
    if not isinstance(url, str):
        return False
    return (urlsplit(url).hostname or "").endswith(".invalid")


def served_per_round_sites(value, trail: str = "") -> list[str]:
    """Trails of ``driver`` sections whose endpoint exists only while a round runs.

    The same fact a managed Driver has, one level in: an evaluation that
    configures ``serve`` starts the target model itself, on a lease of its own,
    for the duration of a round, and binds the endpoint then
    (``target_serving.served_target``). The ``driver`` beside that ``serve``
    therefore names a placeholder -- ``http://osworld-target.invalid/v1`` in the
    OSWorld examples, the same ``*.invalid`` convention
    ``http://managed-driver.invalid/v1`` uses.

    ``probe_driver`` already declines to dial a run's own ``driver_service`` for
    exactly this reason. This is that reasoning carried to the other place a
    model service is started by the platform rather than named by the operator.

    A site qualifies on both halves of that sentence: a non-empty ``serve``
    beside it, *and* a placeholder host (:func:`_served_placeholder`). The
    ``serve`` alone would skip a configuration that serves its own target and
    names an endpoint that resolves, and skipping is the silent direction --
    the pre-flight does not run and the reading explains why in a way that
    reads as considered.
    Measured on ``smoke_accept_06_osworld_layer2_harness_qwen27b_dsh`` as bound
    for launch: it has three driver sites, this returns the one of them that is
    served per round, and that one is precisely the site whose 502 refused the
    launch.

    A trail, not a section, because what the probe loop needs is to recognise a
    site it is about to dial; the trails are spelled exactly as
    :func:`driver_sites` spells them, and a test holds the two together.
    """
    found: list[str] = []
    if isinstance(value, dict):
        if (value.get("serve") and isinstance(value.get("driver"), dict)
                and _served_placeholder(value["driver"])):
            found.append(f"{trail}.driver" if trail else "driver")
        for key, item in value.items():
            here = f"{trail}.{key}" if trail else str(key)
            found.extend(served_per_round_sites(item, here))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(served_per_round_sites(item, f"{trail}[{index}]"))
    return found


def lower_run_sites(config: dict) -> list[tuple[str, dict]]:
    """The driver of a layered run's lower Agent, as the layer will build it.

    :func:`driver_sites` walks the configuration as written, and there a lower
    Agent's driver is a *patch* over another configuration: in the shipped
    ``val_tasr26_double_dsh`` that patch is one key, ``model``. Two things
    followed from that, both measured on the four TASR26 acceptance
    configurations. The patch on its own is not a readable spec, so it came
    back ``not_probed``; and the reading that did come back for that layer was
    the base config's *own* driver -- the model before the patch -- which
    billed, so the pre-flight reported a model that works while the model the
    lower Agent will actually use was never tried. Half of every two-layer run
    was outside the one step that exists to catch a wrong model name, and
    twelve of the eighteen final acceptance runs are two-layer.

    Resolved by the plugin's own
    :func:`multivac_rsi.task_evaluations.layer.lower_run_preview`, which the
    configuration check (``run_config._check_layer_lower_runs``) and the layer
    itself also use, so all three read one lower run. A lower run that cannot
    be resolved is not this function's to refuse -- the check says so in the
    plugin's own wording -- and a pre-flight that cannot see it has nothing to
    add, so it adds nothing.
    """
    evaluation = ((config.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
    if not isinstance(evaluation, dict) or evaluation.get("plugin") != "layer":
        return []
    options = evaluation.get("options") if isinstance(evaluation.get("options"), dict) else {}
    if options.get("base_config") is None:
        return []
    from multivac_rsi.task_evaluations.layer import lower_run_preview
    try:
        lower = lower_run_preview(options.get("base_config"), options.get("base_patch"))
    except (ValueError, TypeError, OSError, json.JSONDecodeError):
        return []
    declared = (lower.get("agent") or {}).get("driver") if isinstance(lower, dict) else None
    return [(LOWER_RUN_TRAIL, declared)] if isinstance(declared, dict) and declared else []


def _unreadable_spec(declared: dict, reason: Exception, *, where: str) -> str:
    """Why a section is not a spec, in the terms of the file rather than the exception.

    "this is not a readable driver spec (ValueError)" named the exception and
    nothing a reader could act on. For a layered run's lower Agent, which is a
    patch over another configuration, *partial* is the whole answer -- and since
    the merged lower run is now probed on its own, the reading says where that
    one is instead of leaving a hole where a model should be.
    """
    missing = [name for name in ("base_url", "model", "api_key_env") if not declared.get(name)]
    text = "this is not a readable driver spec (%s)" % type(reason).__name__
    if missing:
        text += "; it leaves out " + ", ".join(missing)
        if "base_patch" in where:
            text += (", so it is a patch over the base config's driver and not a spec of its own. "
                     "The merged lower run is probed at " + LOWER_RUN_TRAIL)
    return text


def probe_drivers(config: dict, env: dict, config_dir: Path | None = None) -> list[dict]:
    """One reading per distinct model service the configuration names.

    ``probe_driver`` pre-flighted ``agent.driver`` and said so itself: "a run
    whose layers name different endpoints or key variables is pre-flighted on
    one of them". Everything else a run talks to -- a lower layer's own driver,
    a loop operation's, an evaluation's judge or monitor -- was first tried by
    the run, after the cards were leased. On the gateway this deployment moved
    to on 2026-11-23, a model two of the acceptance configurations name has no
    channel at all; by the old flow that is knowable only once a run reaches
    the turn that uses it.

    Each reading carries where in the configuration the service is named, its
    model, its protocol and whether the key billed a call. Distinct means a
    distinct (endpoint, model, key variable, protocol): one service named in
    ninety-three places is one billed call, and the other places appear as
    ``also_at``. So the cost is one token and one round trip per *service*,
    which is the number the summary then reports.

    ``agent.driver`` keeps its own reading from ``probe_driver``, so there is
    one resolution path for it and its special cases -- a run that serves its
    own driver, a configuration that declares none -- read exactly as before.

    A layered run's lower Agent is not in the configuration at all: it is a
    patch over another one. :func:`lower_run_sites` resolves it and adds it as
    a service of its own, because the model the patch gives it was the one
    thing this pre-flight could not see.
    """
    from multivac_rsi.agent_driver import NOT_PROBED, DriverProbe, OpenAICompatibleDriver
    values = self_iteration_values(config, config_dir)
    declared_top = (config.get("agent") or {}).get("driver")
    protocol = ""
    seen: dict[tuple, int] = {}
    if isinstance(declared_top, dict) and declared_top:
        try:
            spec = _as_driver_spec(declared_top, values)
        except (TypeError, ValueError):
            protocol = str(declared_top.get("api_protocol") or "")
        else:
            protocol, seen[_service_identity(spec)] = spec.api_protocol, 0
    readings: list[dict] = [{"at": "agent.driver", "api_protocol": protocol,
                             **probe_driver(config, env, config_dir).to_dict()}]
    # The lower run last: it is not in the file, and a service it shares with
    # a section that is becomes that section's ``also_at`` rather than the
    # other way round.
    # An evaluation that serves its own target has no endpoint to dial either:
    # same fact as a managed Driver, one level in, and the reading says so
    # rather than the launch being refused over a placeholder.
    served_per_round = set(served_per_round_sites(config))
    for where, declared in [*driver_sites(config), *lower_run_sites(config)]:
        if where == "agent.driver":
            continue
        if where in served_per_round:
            readings.append({"at": where,
                             "api_protocol": str(declared.get("api_protocol") or ""),
                             **DriverProbe(NOT_PROBED, model=str(declared.get("model") or ""),
                                           reason="this evaluation serves its own target (serve); the"
                                                  " endpoint exists only while a round runs, and the"
                                                  " target's own readiness is checked on the lease that"
                                                  " serves it").to_dict()})
            continue
        named = where.rsplit(".", 1)[-1]
        try:
            spec = _as_driver_spec(declared, values,
                                   whole=named == "driver" or named.endswith("_driver"))
        except (TypeError, ValueError) as reason:
            # Not a pass and not a refusal: nothing was established, and the
            # configuration check is what answers for a spec it cannot read.
            readings.append({"at": where, "api_protocol": str(declared.get("api_protocol") or ""),
                             **DriverProbe(NOT_PROBED, model=str(declared.get("model") or ""),
                                           reason=_unreadable_spec(declared, reason,
                                                                   where=where)).to_dict()})
            continue
        identity = _service_identity(spec)
        if identity in seen:
            readings[seen[identity]].setdefault("also_at", []).append(where)
            continue
        key = env.get(spec.api_key_env) if spec.api_key_env else None
        seen[identity] = len(readings)
        readings.append({"at": where, "api_protocol": spec.api_protocol,
                         **OpenAICompatibleDriver(spec, api_key=key).probe().to_dict()})
    return readings


def controller_env(site: dict, snap: Path, run_id: str, profile: Path | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(snap / "src")
    if profile is not None:
        # The profile this launch was given, not whichever one the controller's
        # machine would have found for itself. Launched with --site against a
        # profile other than the machine's default, the controller used to
        # re-discover the default and could then resolve framework packages
        # through a different deployment's egress proxy.
        from multivac_rsi.site_profile import PROFILE_ENV
        env[PROFILE_ENV] = str(Path(profile).resolve())
    hosts = ",".join(site.get("no_proxy", []))
    if hosts:
        for name in ("no_proxy", "NO_PROXY"):
            env[name] = f"{env[name]},{hosts}" if env.get(name) else hosts
    tmp = Path(site["tmp_root"]) / f"rsi-{run_id}"
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    for name, path in site.get("credential_files", {}).items():
        env[name] = Path(path).expanduser().read_text(encoding="utf-8").strip()
    # Names only: which of these variables are credentials, so the controller
    # can redact their values from any error text it reports
    # (multivac_rsi.failure_text). A name the operator exported themselves is kept.
    from multivac_rsi.failure_text import CREDENTIAL_NAMES_ENV
    marked = {name for name in str(env.get(CREDENTIAL_NAMES_ENV) or "").split(",") if name.strip()}
    marked.update(site.get("credential_files", {}))
    if marked:
        env[CREDENTIAL_NAMES_ENV] = ",".join(sorted(marked))
    return env


def resolve_site(explicit: Path | None, repo: Path | None = None) -> Path:
    """The profile a launch acts on: the one named, else this machine's.

    ``repo`` is the checkout whose leftover ``examples/sites`` is consulted last
    (see ``multivac_rsi.site_profile.find_profiles``). It is an argument rather than
    this file's own location so a caller can point the search at a root it
    controls -- without that seam a test of "no profile anywhere" is really a
    test of whether this particular checkout still carries a leftover copy.
    """
    if explicit is not None:
        return explicit
    from multivac_rsi.site_profile import find_profiles, where_to_put_one
    profiles, _state, _searched = find_profiles(REPO if repo is None else repo)
    if not profiles:
        raise ValueError("no site profile for this machine, and --site names none. "
                         + where_to_put_one())
    return profiles[0]


#: A binding refusal names what was missing; this pulls the name out of it.
MISSING_SITE_VALUE = re.compile(r"(\{[a-z_:]+\}|\{site:[A-Za-z0-9_]+\}) needs the site profile's ([A-Za-z0-9_.]+)")


def check_report(log_text: str) -> dict:
    """The controller's own ``--check-plugins`` report: the last JSON line it printed."""
    for line in reversed(log_text.splitlines()):
        if line.startswith("{"):
            try:
                report = json.loads(line)
            except ValueError:
                return {}
            return report if isinstance(report, dict) else {}
    return {}


def check_warnings(log_text: str) -> list[str]:
    """``launch_readiness.warnings`` from the controller's ``--check-plugins`` report, if it gave any.

    A passing check can still warn (the worst case added up past a ceiling);
    its log goes away with the staging directory, so the summary carries them.
    """
    readiness = check_report(log_text).get("launch_readiness")
    warnings = readiness.get("warnings") if isinstance(readiness, dict) else None
    return [str(item) for item in warnings] if isinstance(warnings, list) else []


#: Report keys that say something about the run without refusing it. The
#: controller prints them at the top level of its ``--check-plugins`` report (and
#: ``ignored_agent_env`` to its stderr as well), which is exactly as far as they
#: got: none is a readiness finding, so none was in the summary, and all of them
#: went away with the staging directory.
#:
#: ``harness`` is which engine the configuration selected. The Agent is a
#: harness and a model together and the summary named only the model, so a
#: launch could not be read back for the half of the Agent that decides how it
#: is driven.
CHECK_NOTES = ("harness", "ignored_agent_env", "observation_digest", "layers", "evaluation_notes")


def check_notes(log_text: str) -> dict:
    """The report keys that report without refusing, kept with the summary."""
    report = check_report(log_text)
    return {key: report[key] for key in CHECK_NOTES if key in report}


def check_items(log_text: str) -> dict:
    """What each readiness item proved, since the report dies with the staging directory.

    ``check_ok`` is the check subprocess's exit code and nothing else. The
    controller's report does carry every readiness finding, but only the warnings
    were ever read out of it -- so a sweep over the examples could say that N
    check subprocesses exited 0 and nothing more: an item that was skipped, that
    ran over an empty set, or that was not in the report at all read exactly like
    one that passed.
    """
    readiness = check_report(log_text).get("launch_readiness")
    return item_statuses(readiness) if isinstance(readiness, dict) else {}


def configuration_failure(args, commit: str, snap: Path, error: ValueError) -> dict:
    """The launch summary for a configuration that could not be bound.

    The binding messages name a placeholder and a site field and never a value
    (``site_profile.bind_values``), so the message itself is safe to print.
    """
    message = str(error)
    found = MISSING_SITE_VALUE.search(message)
    return {"run_id": args.run_id, "example": args.example, "commit": commit, "snapshot": str(snap),
            "check_ok": False, "recorded": False, "failure_stage": "configuration_error",
            "missing": found.group(2) if found else None,
            "placeholder": found.group(1) if found else None,
            "error": message, "patches": args.patch, "parent_run": args.parent_run,
            "from_node": args.from_node}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", type=Path,
                        help="site profile; by default this machine's own "
                             "($XDG_CONFIG_HOME/multivac-rsi/site.json). A fresh worktree could not "
                             "launch anything while this was required and the profile lived in "
                             "the checkout: there was nothing to name until a copy was pasted in.")
    parser.add_argument("example", help="example name; with --config, the run id")
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--config", metavar="FILE|-",
                        help="launch this run config (a file, or - for JSON on stdin) instead of an "
                             "example; it is bound and checked exactly as an example would be")
    parser.add_argument("--check-only", action="store_true",
                        help="write launch.json and run --check-plugins without starting the controller")
    parser.add_argument("--parent-run", help="run id of the finished generation this run continues")
    parser.add_argument("--patch", action="append", default=[],
                        help="examples/config_fragments/<name>.json merged into the config, in order; "
                             "{config_dir} in a fragment is the example's folder")
    parser.add_argument("--json-patch", action="append", default=[], metavar="FILE|-",
                        help="RFC 6902 JSON Patch file (or - for stdin) applied after --patch fragments")
    parser.add_argument("--set", action="append", default=[], metavar="PATH=JSON",
                        help="RFC 6901 JSON Pointer override with JSON-parsed value, applied after --json-patch")
    parser.add_argument("--set-str", action="append", default=[], metavar="PATH=STR",
                        help="RFC 6901 JSON Pointer override with raw string value, applied after --json-patch")
    parser.add_argument("--from-node", help="SOURCE_RUN_ID[:NODE]: start from a recorded node of that run")
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="launch although the checkout differs from HEAD; a snapshot is an "
                             "archive of HEAD, so the differing paths are not in the run, and the "
                             "list of them is recorded in launch_inputs.json beside the launch")
    # One pair of flags over one default (PROBE_DRIVER_BY_DEFAULT), so the
    # choice is a one-line change and neither spelling ever stops working.
    parser.add_argument("--probe-driver", dest="probe_driver", action="store_true",
                        default=PROBE_DRIVER_BY_DEFAULT,
                        help="before starting the controller, bill one minimal completion on the run's "
                             "agent.driver and refuse the launch if the key cannot bill"
                             + (" (the default)" if PROBE_DRIVER_BY_DEFAULT else ""))
    parser.add_argument("--no-probe-driver", dest="probe_driver", action="store_false",
                        help="skip that pre-flight; the run's first turn becomes the first thing that "
                             "tries the credential"
                             + ("" if PROBE_DRIVER_BY_DEFAULT else " (the default)"))
    args = parser.parse_args(argv)
    if args.json_patch.count("-") > 1:
        parser.error("--json-patch - can only be given once")
    if args.config == "-" and "-" in args.json_patch:
        parser.error("--config - and --json-patch - cannot both read from stdin")
    caller_text = None
    if args.config is not None:
        # One positional is then the run id; an example name as well is ambiguous.
        if args.run_id is not None:
            parser.error("--config replaces the example name: give only RUN_ID")
        args.run_id, args.example = args.example, None
        try:
            caller_text = read_caller_config(args.config)
        except (OSError, ValueError) as reason:
            parser.error(str(reason))
    elif args.run_id is None:
        parser.error("EXAMPLE and RUN_ID are both required without --config")
    parsed_json_patches = []
    patch_provenance = []
    for src in args.json_patch:
        try:
            ops, meta = _read_json_patch(src)
        except (OSError, ValueError) as reason:
            parser.error(str(reason))
        parsed_json_patches.append(ops)
        patch_provenance.append(meta)
    set_overrides = []
    try:
        for spec in args.set:
            set_overrides.append(parse_set_override(spec, raw_string=False))
        for spec in args.set_str:
            set_overrides.append(parse_set_override(spec, raw_string=True))
    except ValueError as reason:
        parser.error(str(reason))
    try:
        args.site = resolve_site(args.site)
    except ValueError as reason:
        parser.error(str(reason))
    site = load_site(args.site)
    storage = storage_check(site)
    # Before the archive rather than after it. These two are the commonest
    # refusals a launch has, they cost one stat each, and archiving first spent
    # minutes of extraction on the shared volume to reach an answer that was
    # knowable at the start. The record directory is still claimed exclusively
    # further down, which is what separates two launches racing for one id.
    refuse_taken_name(site, args.run_id)
    # Also before the archive, and for the same reason: if the tree that would
    # be archived is not the tree the operator is looking at, that is knowable
    # now and it changes what the run is.
    uncommitted = uncommitted_paths()
    if uncommitted and not args.allow_uncommitted:
        refuse_uncommitted(uncommitted)
    snap, commit = (REPO, _read_head_short(REPO) or head_commit()) if args.check_only else snapshot(site)
    try:
        config = derive_launch(site, snap, args.example, args.run_id, args.parent_run, args.patch,
                               args.from_node, config_text=caller_text,
                               json_patches=parsed_json_patches, set_overrides=set_overrides)
    except ValueError as error:
        # A site profile without a value the example names is a configuration
        # failure, reported in the same JSON summary a failed check prints --
        # it used to end in a raw traceback, which a console could only show
        # as its last three lines and a script could not read at all.
        print(json.dumps(configuration_failure(args, commit, snap, error)))
        return 1
    launch_dir = Path(site["records_root"]) / args.run_id
    if launch_dir.exists():
        raise SystemExit(f"a launch record of that run id already exists: {launch_dir}")
    shell = controller_shell(site)
    command = [site["python"], "-m", "multivac_rsi.run_config", "launch.json"]
    if args.check_only:
        staging_ctx = tempfile.TemporaryDirectory(prefix="rsi-check-")
    else:
        records = Path(site["records_root"])
        records.mkdir(parents=True, exist_ok=True)
        staging_ctx = tempfile.TemporaryDirectory(prefix=f".checking-{args.run_id}-", dir=records)
    # The pre-check runs in an ephemeral local staging directory on --check-only
    # (never touching records_root, runs_root, snapshots_root, tmp_root or REPO),
    # or beside the records for a real launch. The record directory is still
    # created once, with exist_ok=False, at the moment a controller is about to
    # start, so two launches racing for one id still cannot share it.
    with staging_ctx as staging:
        stage = Path(staging)
        if args.check_only:
            check_tmp = stage / "tmp"
            check_tmp.mkdir(parents=True, exist_ok=True)
            env = controller_env({**site, "tmp_root": str(check_tmp)}, snap, args.run_id, args.site)
        else:
            env = controller_env(site, snap, args.run_id, args.site)
        (stage / "launch.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n",
                                           encoding="utf-8")
        # What this launch was given, so the run can be repeated. The bound config
        # beside it is the result, not the inputs: until this was written down, the
        # example name and fragments went to stdout and a finished run could not say
        # what produced it.
        caller = {}
        if caller_text is not None:
            # Not in any snapshot, so the text itself is what a repeat needs.
            (stage / CALLER_CONFIG_FILE).write_text(caller_text, encoding="utf-8")
            caller = {"config": CALLER_CONFIG_FILE,
                      "config_sha256": hashlib.sha256(caller_text.encode("utf-8")).hexdigest()}
        # What the run was launched over, when it was launched over something.
        # It belongs here and not in launch.json: launch.json is the run config
        # and ``run_config`` refuses a top-level field it does not know, and
        # this is provenance of the launch rather than a task setting.
        waived = ({"uncommitted_allowed": True, "uncommitted_paths": uncommitted}
                  if uncommitted and args.allow_uncommitted else {})
        overlays = {}
        if patch_provenance:
            overlays["json_patches"] = patch_provenance
        if args.set:
            overlays["sets"] = list(args.set)
        if args.set_str:
            overlays["set_strs"] = list(args.set_str)
        (stage / "launch_inputs.json").write_text(json.dumps({
            "schema_version": "multivac_rsi.launch_inputs.v1", "run_id": args.run_id,
            "example": args.example, "patches": list(args.patch), "parent_run": args.parent_run,
            "from_node": args.from_node, "commit": commit, "snapshot": str(snap),
            "site": str(args.site), **caller, **overlays, **waived,
        }, indent=2) + "\n", encoding="utf-8")
        with (stage / "check.log").open("w", encoding="utf-8") as log:
            checked = subprocess.run(shell + command + ["--check-plugins"], cwd=stage, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        # No ``launch`` here. Only a recorded run has a launch.json, and this
        # summary is also what --check-only and a failed check print: they keep
        # nothing, as the record directory below is created only once a
        # controller is about to start, so naming that path told a console and a
        # script to follow a file that was never written. The other summary
        # that keeps nothing, ``configuration_failure``, already omits it.
        summary = {"run_id": args.run_id, "example": args.example, "commit": commit, "snapshot": str(snap),
                   "check_ok": checked.returncode == 0,
                   "parent_run": args.parent_run, "patches": args.patch, "from_node": args.from_node,
                   "recorded": False, **storage, **caller, **overlays, **waived}
        check_text = (stage / "check.log").read_text(encoding="utf-8", errors="replace")
        warnings = check_warnings(check_text)
        if warnings:
            summary["check_warnings"] = warnings
        # Always, passing or not: this is the only place the per-item result survives.
        summary["check_items"] = check_items(check_text)
        notes = check_notes(check_text)
        if notes:
            summary["check_notes"] = notes
        if LAST_UNIT_CAPS:
            # Where each unit's placeholder cap came from: E.3 refuses a session
            # lease longer than its compute's, and this says which value it read.
            summary["unit_caps"] = list(LAST_UNIT_CAPS)
        if checked.returncode != 0 or args.check_only:
            # Nothing is kept, so the run id is still free -- which is also why a
            # failed check reports its own last lines here: its log goes with it.
            if checked.returncode != 0:
                lines = (stage / "check.log").read_text(encoding="utf-8", errors="replace").splitlines()
                summary["check_tail"] = [line for line in lines if line.strip()][-5:]
                if checked.returncode == CONTROLLER_PROFILE_FAILED:
                    # Not a configuration finding at all: the check never ran,
                    # because the site's own environment script failed first.
                    summary["failure_stage"] = "controller_profile"
            print(json.dumps(summary))
            return 0 if checked.returncode == 0 else 1
        if args.probe_driver:
            # Here and nowhere else: after the static check has passed, so a
            # configuration that cannot load never spends a token; before the
            # record directory is claimed, so a refusal leaves the run id free
            # exactly as a failed check does; and before any controller or
            # worker lease exists, so a key that cannot bill costs a round trip
            # rather than a run. --check-only returns above, so it never probes.
            readings = probe_drivers(config, env, stage)
            summary["driver_probes"] = readings
            # The top-level reading keeps its own key: it is what the console
            # and multivac_rsi.inbound read, and it is the first of the list.
            summary["driver_probe"] = readings[0]
            refused = [reading["at"] for reading in readings
                       if reading["outcome"] == COULD_NOT_BILL]
            if refused:
                summary["driver_probe_refused"] = refused
                # Refused, not warned: the first turn would fail, and the
                # reading names the endpoint, the status, the gateway's own
                # code/type and any balance, because a 401 has three readings
                # and the status code separates none of them.
                print(json.dumps(summary))
                return 1
        launch_dir.mkdir(parents=True, exist_ok=False)
        for item in sorted(stage.iterdir()):
            item.replace(launch_dir / item.name)
    # Named now that it is there, and in the same breath as the claim that
    # this run was recorded.
    summary["launch"] = str(launch_dir / "launch.json")
    summary["recorded"] = True
    with (launch_dir / "controller.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(shell + command, cwd=launch_dir, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    record = {"pid": process.pid, "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "commit": commit, "snapshot": str(snap)}
    (launch_dir / "controller.json").write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(json.dumps({**summary, "pid": process.pid}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
