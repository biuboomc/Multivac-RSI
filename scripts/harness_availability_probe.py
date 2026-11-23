#!/usr/bin/env python3
"""Probe the registered harness engines and write a matrix that cites only what exists.

``docs/HARNESS_AVAILABILITY.md`` is this script's output, so this script -- not
the document -- is where the document's claims come from.  Correcting the
document by hand is futile: the next run reverts the correction.  That is how
this file came to assert, for four engines, a ``tested_elsewhere`` real-rjob
status citing ``artifacts/real-rjob-harness-smoke-{codex,opencode,dsh,pi}/``.
None of those four directories has ever existed in this repository, so none of
those citations could be checked, and the document was corrected by hand on
2026-11-03 only for the correction to be one run away from being lost.

The fix is not a better hard-coded table.  It is that every status this
generator writes has to come from something it can check while it is writing:

* the probe's own in-process result, produced by this run (``start``,
  ``run_turn``, gate inject) -- a claim about this process and nothing else;
* a committed artifact directory that is actually there (``real rjob``);
* run configurations and example configurations that actually name the engine
  (``exercised``).

Nothing else can raise an engine above :data:`UNTESTED`, and a path is never
named in the prose unless the repository carries it -- :func:`citable`.  As a
backstop against a future hard-coded string, :func:`check_citations` re-reads
the rendered document, pulls out every repo-relative path it names outside a
code fence, and refuses to write a document that names one the repository does
not have.  ``tests/test_harness_availability_doc.py`` runs that check against
the generated document and against the output this replaced.

The set of engines comes from the one place that declares it,
:mod:`multivac_rsi.harness_engine`; no engine name is written down here.  What each
engine requires is read off its class the same way (``requirements()``), so
this document cannot drift from the code either.

    python scripts/harness_availability_probe.py              # surface only
    RSI_HAVAIL_LIVE=1 python scripts/harness_availability_probe.py   # + a model turn

Environment:
    RSI_HAVAIL_OUT        where matrix.json / matrix.md go
    RSI_HAVAIL_DOC        the generated document (default docs/HARNESS_AVAILABILITY.md)
    RSI_HAVAIL_RUNS_ROOT  the run root to count run configurations under
    RSI_HAVAIL_LIVE       1 to let each engine take one real model turn

Nothing read off the machine goes on the page
---------------------------------------------

The document is committed, so writing it is publishing it, and it is rewritten
unattended -- which makes it the worst place to decide what may be published.
So the rule this script follows, and which a new column must follow too: text
that came from the *machine* rather than from the repository does not reach the
page.  An exception's message, a tool's output, a resolved absolute path, a
directory listing: the page gets the exception's type, a character count, or a
file's name, and the full text goes to ``matrix.json`` beside it, which
``.gitignore`` keeps untracked.  :func:`page_row` is that boundary for a probed
engine, and ``tests/test_harness_availability_doc.py`` pins it by making an
engine raise an exception carrying a path.

Which fields hold machine-read text is declared, in :data:`MACHINE_READ_FIELDS`
and :data:`ROW_FIELDS_FROM_THE_REPOSITORY`, and the two together are asserted to
be the whole row -- so a new field has to be classified, and the test puts a
recognisable string in every declared one and renders.  Being the boundary is
not the same as being the only reader: a renderer can read a raw field beside
:func:`page_row`, which is what those sentinels are there to catch.

Names of the platform's *own* staged files are the repository's and may be
printed; names under the deployment's run root are the deployment's and may not
(:func:`count_runs`).

The declaration is per field, and ``notes`` is the one printable field whose
contents are put together while the probe runs -- so there it is per value, by
declared prefix (:data:`NOTE_PREFIXES`) and by declared interpolation
(:data:`NOTE_VALUES`), since a legitimate prefix with any tail at all was
otherwise enough to print whatever the tail read off the machine.

Regenerating it
---------------

Two things a regeneration has to survive, both learned by failing:

* **Read the whole page before committing, not the diff.**  A regeneration
  rewrites every line, so a name this script carried over from an earlier run
  is not an added line, and a scan that reads added lines only cannot see it.
  That is how 66 run directory names reached a commit on 2026-11-22.
* **Take the universe from the producer.**  The names that must not appear are
  the entries of the deployment's own run root; check the page against that
  listing rather than against a guess at the shape of a run id.  Two of the run
  names on an earlier version of this page were not even the generator's -- they
  had been typed in by hand -- so "the generator does not do that" is not an
  answer to "is the page clean".
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

from multivac_rsi.harness_engine import ENTRY_POINT_GROUP, harness_engines
from multivac_rsi.runner.harness import ACCEPTED_PROPRIETARY_ENV

#: The repository this script belongs to.  Citations are checked against it
#: rather than against the working directory, so where the generator is run
#: from cannot change whether a citation is considered checkable.
REPO = Path(__file__).resolve().parents[1]

#: The status an engine carries until something checkable supports a stronger
#: one.  Both of the stronger ones name what supports them.
UNTESTED = "untested"
EXERCISED = "exercised"
EVIDENCED = "evidenced"

#: Committed real-rjob smoke artifacts are looked for under this prefix.  The
#: four directories the old generator cited would have matched it, had they
#: existed; because the generator now looks instead of asserting, they simply
#: do not appear.
SMOKE_PREFIX = "real-rjob-harness-smoke-"

#: The top-level directories a repo-relative path can start with.  Used to
#: recognise a path in the rendered prose, so that a citation introduced by a
#: future edit is checked whether or not it goes through :func:`citable`.
REPO_PREFIXES = ("artifacts/", "docker/", "docs/", "examples/", "programs/",
                 "scripts/", "src/", "tests/")

#: What the document says the run root is.  The real path belongs to the
#: deployment and stays in its git-ignored site profile, never in a tracked
#: file; the document names the placeholder every run configuration uses.
RUNS_ROOT_LABEL = "{site:rsi_root}/runs/"


# --------------------------------------------------------------------------
# citations: a path may be named only when the repository carries it
# --------------------------------------------------------------------------

def tracked(repo: Path, relative: str) -> bool:
    """Whether git knows this path, when there is a git to ask.

    Existence alone is not enough for a citation: ``artifacts/`` output that
    a run produced locally exists for whoever ran it and for nobody reading
    the repository.  Where git cannot be asked, existence is all there is.
    """
    try:
        done = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch",
                               "--", relative], capture_output=True, text=True)
    except OSError:
        return True
    return done.returncode == 0


def citable(repo: Path, relative: str) -> bool:
    """Whether this repo-relative path may be named as evidence."""
    return (repo / relative).exists() and tracked(repo, relative)


def prose_only(text: str) -> str:
    """The document with fenced code blocks dropped.

    A path inside the Reproduce block is a command argument, not a claim about
    what the repository holds; only prose is checked.
    """
    kept, inside = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            inside = not inside
            continue
        if not inside:
            kept.append(line)
    return "\n".join(kept)


def cited_repo_paths(text: str) -> tuple[str, ...]:
    """Every repo-relative path the document names outside a code fence.

    Deliberately not restricted to backticked spans: the citations this
    replaced were bare words in a table cell (``see artifacts/...-codex-turnend/``)
    and would have slipped past a check that only read inline code.
    """
    found: list[str] = []
    for token in re.split(r"[\s(),;|*]+", prose_only(text)):
        # One strip, covering both the markup a path is wrapped in and the
        # punctuation a sentence ends with: a backtick behind a full stop is
        # exactly where a one-pass strip leaves markup on the path.
        token = token.strip("`'\"<>[]().,;:")
        if token.startswith(REPO_PREFIXES) and token not in found:
            found.append(token)
    return tuple(found)


def check_citations(text: str, repo: Path = REPO) -> tuple[str, ...]:
    """The paths this document names that the repository does not carry."""
    return tuple(path for path in cited_repo_paths(text) if not citable(repo, path))


# --------------------------------------------------------------------------
# evidence: counted, not asserted
# --------------------------------------------------------------------------

def git_config_profiles(repo: Path) -> list[Path]:
    """Site profiles this checkout names with ``git config multivac-rsi.siteprofile``."""
    try:
        done = subprocess.run(["git", "-C", str(repo), "config", "--get-all",
                               "multivac-rsi.siteprofile"], capture_output=True, text=True)
    except OSError:
        return []
    if done.returncode:
        return []
    return [Path(line).expanduser() for line in done.stdout.splitlines() if line.strip()]


def runs_root(repo: Path = REPO) -> Path | None:
    """The deployment's run root, or None when this checkout cannot name one.

    None is not an error and not a zero: a checkout with no site profile --
    every fresh clone -- cannot read the runs, and the document says so rather
    than reporting every engine as unexercised.
    """
    override = os.environ.get("RSI_HAVAIL_RUNS_ROOT", "").strip()
    if override:
        return Path(override)
    try:
        from multivac_rsi.runs import site_roots
        found, _store = site_roots()
    except Exception:  # noqa: BLE001 - a missing profile must not end generation
        found = None
    if found:
        return Path(found)
    for profile in git_config_profiles(repo):
        try:
            values = json.loads(profile.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        root = values.get("runs_root")
        if root:
            return Path(root)
    return None


def count_runs(root: Path | None) -> dict:
    """Engines named by ``agent.harness`` in every run configuration under root.

    A run keeps its configuration at ``<id>/control/run_config.json``; a couple
    of older ones keep it at ``<id>/run_config.json``.  A directory with
    neither is counted as read by nothing -- it is skipped and reported, not
    counted as a run that chose no engine.

    **Reported as a count, never by name.**  The run root is the deployment's
    own, and a run directory's name is the deployment's own too: a task, an
    experiment, a date.  Which of those may be published is the deployment's
    decision and not this script's, and a generated page is the worst place to
    make it -- it is rewritten unattended, so a name reaches the page with
    nobody reading the diff.  So nothing read out of the run root leaves this
    function except numbers and the engine ids found *inside* the
    configurations.  ``tests/test_harness_availability_doc.py`` pins that: the
    answer carries no name from the root, and a skipped directory is counted on
    the page without being named.
    """
    if root is None or not Path(root).is_dir():
        return {"readable": False, "directories": 0, "configurations": 0,
                "skipped_count": 0, "engines": {}, "unnamed": 0}
    engines: dict[str, int] = {}
    directories = configurations = unnamed = skipped = 0
    for entry in sorted(Path(root).iterdir()):
        if not entry.is_dir():
            continue
        directories += 1
        for candidate in (entry / "control" / "run_config.json", entry / "run_config.json"):
            if candidate.is_file():
                break
        else:
            skipped += 1
            continue
        try:
            config = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped += 1
            continue
        configurations += 1
        engine = (config.get("agent") or {}).get("harness")
        if isinstance(engine, str) and engine.strip():
            engines[engine.strip()] = engines.get(engine.strip(), 0) + 1
        else:
            unnamed += 1
    return {"readable": True, "directories": directories,
            "configurations": configurations, "skipped_count": skipped,
            "engines": engines, "unnamed": unnamed}


_HARNESS_KEY = re.compile(r'"harness"\s*:\s*"([^"]+)"')


def count_examples(repo: Path = REPO) -> dict:
    """Engines named by a ``"harness": "<id>"`` key under ``examples/``."""
    engines: dict[str, int] = {}
    files = 0
    root = repo / "examples"
    if not root.is_dir():
        return {"files": 0, "engines": {}}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        hits = _HARNESS_KEY.findall(text)
        if hits:
            files += 1
        for engine in hits:
            engines[engine] = engines.get(engine, 0) + 1
    return {"files": files, "engines": engines}


def image_variant(engine: str, repo: Path = REPO) -> str:
    """The engine's own agent-runner image build, when the repository has one.

    Looked up, not written down: an engine the default image cannot carry gets
    a ``Dockerfile.<engine>`` beside it, and that file either is there to be
    cited or is not mentioned.
    """
    relative = f"docker/agent-runner/Dockerfile.{engine}"
    return relative if citable(repo, relative) else ""


def smoke_artifacts(engine: str, repo: Path = REPO) -> tuple[str, ...]:
    """Committed real-rjob smoke artifact directories for this engine, if any.

    This is the one function that can raise an engine to :data:`EVIDENCED`,
    and it does so by finding a directory.  The generator it replaced wrote
    the four paths out by hand and never looked.
    """
    root = repo / "artifacts"
    if not root.is_dir():
        return ()
    found = []
    for path in sorted(root.glob(SMOKE_PREFIX + "*")):
        if not path.is_dir():
            continue
        suffix = path.name[len(SMOKE_PREFIX):]
        if suffix != engine and not suffix.startswith(engine + "-"):
            continue
        relative = path.relative_to(repo).as_posix() + "/"
        if citable(repo, relative):
            found.append(relative)
    return tuple(found)


# --------------------------------------------------------------------------
# the probe itself
# --------------------------------------------------------------------------

def probe_one(engine_id: str, engine_class: type, *, with_gate: bool, live: bool,
              stage_root: Path | None = None) -> dict:
    """Start the engine in this process and report only what happened here."""
    row: dict = {
        "engine": engine_id,
        "start": "no",
        "run_turn": "not run",
        "run_turn_status": None,
        "gate_inject": "no",
        # Read off this machine: the resolved path, the exception text, the
        # engine's reply. They stay in the payload; page_row says what the
        # document may print instead of each. MACHINE_READ_FIELDS names them,
        # and a test asserts that naming is complete, so a field added here
        # belongs in one of the two lists beside PAGE_ROW_FIELDS.
        "binary_or_sdk": None,
        "licence_refused": False,
        "error": None,
        "diagnostic": None,
        "trace": None,
        # What the document may print.
        "binary_name": None,
        "public_error": None,
        "notes": [],
    }
    stage = Path(tempfile.mkdtemp(prefix=f"havail-{engine_id}-", dir=stage_root))
    try:
        harness = engine_class()
        caps = harness.capabilities()
        row["notes"].append(f"caps={caps.name} open_source={caps.open_source}")
        binary = harness.resolve_binary() if hasattr(harness, "resolve_binary") else "sdk"
        row["binary_or_sdk"] = binary
        # The column asks whether this host can reach the binary, which the name
        # answers; the directory is the one part that varies with where someone
        # installed it, and under a home directory it names a user.
        row["binary_name"] = binary if binary in (None, "sdk") else Path(binary).name
        if binary is None:
            row["notes"].append("binary not on this host — engine turns would report not installed")

        gate_path = stage / "agent.gate.sock"
        config: dict = {}
        if with_gate:
            # The inject check is about environment and surface wiring, so the
            # UDS path need not be a live gate.
            gate_path.write_text("", encoding="utf-8")
            config["agent_gate"] = str(gate_path)
            os.environ["RSI_AGENT_GATE"] = str(gate_path)

        workspace = stage / "ws"
        workspace.mkdir(parents=True, exist_ok=True)
        harness.start(workdir=workspace, config=config)
        row["start"] = "yes"

        if with_gate:
            seen = os.environ.get("RSI_AGENT_GATE") == str(gate_path)
            skills = workspace / "harness" / engine_id / "skills"
            seeded = skills.is_dir() and any(skills.iterdir())
            row["gate_inject"] = "yes" if (seen or seeded) else "no"
            if seeded:
                row["notes"].append(
                    "skills_seeded=" + str(sorted(p.name for p in skills.iterdir())[:3]))

        if not live:
            row["run_turn"] = "not run"
            row["notes"].append("non-live: start and surface only; RSI_HAVAIL_LIVE=1 takes a turn")
            harness.stop()
            return row

        result = harness.run_turn("Reply with exactly PONG and stop.", session_id="havail")
        row["run_turn_status"] = result.status
        row["run_turn"] = "ok" if result.status == "ok" else f"failed ({result.status})"
        if result.messages:
            row["diagnostic"] = (result.messages[-1].content or "")[:240]
        if result.error:
            row["error"] = (result.error or "")[:400]
            row["public_error"] = "reported by the engine"
        harness.stop()
    except ValueError as e:
        # The licence gate is a ValueError raised out of start().  It is a
        # real, reproducible probe result about this engine, not a probe
        # failure, so it is reported as one.
        message = str(e)
        row["error"] = f"ValueError: {message}"
        if ACCEPTED_PROPRIETARY_ENV in message:
            row["licence_refused"] = True
            row["start"] = "refused"
            row["run_turn"] = "not reached"
            row["notes"].append("refused by require_open_source before start() did anything")
            # The one exception message the page keeps, and not by its shape: the
            # platform composed it (harness.require_open_source), it says the same
            # thing on every machine, and it is the answer to the question this
            # engine's row raises. A test compares it with what that function
            # raises, so the page cannot quote a wording the code no longer has.
            row["public_error"] = row["error"]
        else:
            row["trace"] = traceback.format_exc().splitlines()[-1]
            row["public_error"] = type(e).__name__
    except Exception as e:  # noqa: BLE001 - one engine must not end the matrix
        row["error"] = f"{type(e).__name__}: {e}"
        row["trace"] = traceback.format_exc().splitlines()[-1]
        # Not the message: the most common last line of a traceback here is
        # FileNotFoundError with a path in it.
        row["public_error"] = type(e).__name__
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if with_gate:
            os.environ.pop("RSI_AGENT_GATE", None)
    return row


def collect(repo: Path = REPO, *, live: bool | None = None) -> dict:
    """Probe every registered engine and gather the evidence for each."""
    if live is None:
        live = os.environ.get("RSI_HAVAIL_LIVE", "").strip() in {"1", "true", "yes"}
    engines = harness_engines()
    root = runs_root(repo)
    runs = count_runs(root)
    examples = count_examples(repo)

    rows = []
    for name, engine in engines.items():
        row = probe_one(name, engine.engine_class, with_gate=True, live=live)
        run_count = runs["engines"].get(name, 0) if runs["readable"] else None
        example_count = examples["engines"].get(name, 0)
        artifacts = smoke_artifacts(name, repo)
        row.update({
            "runs": run_count,
            "examples": example_count,
            "smoke_artifacts": list(artifacts),
            "image_variant": image_variant(name, repo),
            "exercised": EXERCISED if (run_count or 0) > 0 or example_count > 0 else UNTESTED,
            "real_rjob": EVIDENCED if artifacts else UNTESTED,
            "open_source": engine.open_source,
            "license": engine.license_note,
            "builtin": engine.builtin,
            "entry_point": engine.entry_point,
            "requirements": engine.requirements(),
        })
        rows.append(row)

    return {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": "scripts/harness_availability_probe.py",
        "registry_module": "src/multivac_rsi/harness_engine.py",
        "entry_point_group": ENTRY_POINT_GROUP,
        "engines": list(engines),
        "live_model": "1" if live else "0",
        "runs": runs,
        "examples": examples,
        "rows": rows,
        "statuses": {
            UNTESTED: "nothing checkable at generation time supports a stronger claim",
            EXERCISED: "a run configuration or an example configuration names this engine",
            EVIDENCED: "a committed artifact directory for this engine exists and is named",
        },
    }


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------

def _needs(requirements: dict, variant: str = "") -> str:
    """What the engine's own class declares it requires, in one cell."""
    image = requirements["image"]
    parts = []
    if image["in_process_sdk"]:
        parts.append("in-process SDK, no command on PATH")
    else:
        parts.append("binaries " + ", ".join(f"`{b}`" for b in image["binaries"]))
    if image["install_env"]:
        parts.append(f"install prefix `{image['install_env']}`")
    if requirements["credentials"]:
        parts.append("credential " + ", ".join(f"`{c}`" for c in requirements["credentials"]))
    config = requirements["config"]
    if config["required"]:
        parts.append("config requires " + ", ".join(f"`{k}`" for k in config["required"]))
    if config["harness_profile"]:
        parts.append("reads `agent.harness_profile`")
    if requirements["needs_pty"]:
        parts.append("needs a PTY")
    if requirements["native_trace_export"]:
        parts.append("native trace export")
    if variant:
        parts.append(f"addable to a base that lacks it by `{variant}`")
    return "; ".join(parts)


def _exercised_cell(row: dict) -> str:
    runs = row["runs"]
    counted = "run root unread" if runs is None else f"{runs} runs"
    cell = f"**{row['exercised']}** — {counted}, {row['examples']} example configs"
    if row["exercised"] == UNTESTED:
        cell += " (adapted, registered, surface-probed, never exercised)"
    return cell


#: What the document may print about a probed engine, and the field it comes
#: from. Every value is the generator's own word, a name from the repository, a
#: type, a count, or a file's name -- never text read off the machine. The
#: diagnostics block prints :func:`page_row` and nothing else.
PAGE_ROW_FIELDS = ("engine", "start", "run_turn", "error", "notes", "withheld")

#: The fields of a probed row that hold text read off this machine, with what
#: each one is: ``binary_or_sdk`` a resolved absolute path; ``error`` an
#: exception's message or the engine's own error text; ``diagnostic`` the
#: engine's last reply, which for a CLI engine is its stdout -- or its *stderr*
#: when stdout came back empty (``cli_glue._result_from_process``), so it is the
#: likeliest of the three to carry a path off this machine; ``trace`` a
#: traceback's last line.  None of them may reach the page: :func:`page_row`
#: turns the last three into a character count and the page prints a name
#: derived from the first.  The test renders a row with a recognisable string in
#: every field named here, which is what makes this a rule and not a comment.
MACHINE_READ_FIELDS = ("binary_or_sdk", "error", "diagnostic", "trace")

#: The machine-read fields the page reports a character count for.
#: ``binary_or_sdk`` is not one: the page prints the binary's name instead, so
#: there is something to show rather than a size.
WITHHELD_FIELDS = ("error", "diagnostic", "trace")

#: Every other key :func:`probe_one` puts on a row: this generator's own words,
#: a fixed vocabulary it computes (``start``, ``gate_inject``, and
#: ``run_turn_status``, which is the platform's own ``ok``/``error``), a
#: boolean, an exception's type name, or a file's name.  These may be printed --
#: ``notes`` only value by value, see :data:`NOTE_PREFIXES`.
#: A test asserts that these and :data:`MACHINE_READ_FIELDS` together are
#: exactly the row, so a field added to the probe has to be classified here
#: instead of arriving unexamined on the side that may be printed.
ROW_FIELDS_FROM_THE_REPOSITORY = (
    "engine", "start", "run_turn", "run_turn_status", "gate_inject",
    "licence_refused", "binary_name", "public_error", "notes")

#: ``notes`` is the one printable field whose contents are assembled while the
#: probe runs, so for it the rule has to hold per *value* and not just per
#: field: a note is printed only if it starts with one of these, and anything
#: else is counted instead.  Each prefix is here for a reason of provenance:
#:
#: * ``caps=`` -- the engine's own capability declaration, from the registry.
#: * ``skills_seeded=`` -- names of the *platform's* own staged files, out of
#:   the installed wheel, which a deployment cannot change.
#: * the other three are this generator's own sentences.
#:
#: A test reads every ``notes.append`` in this file and requires its literal
#: prefix to be one of these, and requires every prefix here to be used by one
#: of them -- so a new note has to be declared, a note with no literal prefix
#: at all (``append(proc.stderr)``) fails, and a prefix left here after its
#: note is gone fails too.  The prefix is not the whole note, so what a note
#: interpolates is declared as well: :data:`NOTE_VALUES`.  And an ``append``
#: is one verb rather than the channel, so the ways this file can reach the
#: list at all are declared too: :data:`NOTE_CHANNEL_USES`.
NOTE_PREFIXES = (
    "caps=",
    "skills_seeded=",
    "binary not on this host",
    "non-live:",
    "refused by require_open_source",
)

#: The only expressions a note may interpolate, written the way
#: ``ast.unparse`` prints them, because declaring the prefix is not enough: a
#: declared prefix with an undeclared *tail* was the way onto the page that was
#: left.  A review put this host's node name there with
#: ``f"caps=... on {os.uname().nodename}"`` and every test stayed green -- the
#: prefix is legitimate, the run-time filter can only see a prefix, and a node
#: name is not path-shaped, so the absolute-path scan has nothing to find.  On
#: this deployment the pod's hostname *is* the cluster login name that
#: ``docs/CONTROLLER_TAKEOVER.md`` had to stop printing, so that one line would
#: have put it straight back on a committed page.
#:
#: Each is here by provenance: ``caps.name`` and ``caps.open_source`` are the
#: engine's own declaration out of the registry, and the third is the names of
#: the *platform's* own staged files out of the installed wheel.  Prose typed
#: into this file is the repository's own words and is not declared here; what
#: has to be declared is what comes from outside it.
NOTE_VALUES = (
    "caps.name",
    "caps.open_source",
    "str(sorted((p.name for p in skills.iterdir()))[:3])",
)

#: Every place this file subscripts a dict with the key ``notes``: what is
#: subscripted, what is done with it, and how many times.
#:
#: The two declarations above are read off the five ``append`` calls, which
#: fastens them to a *verb* rather than to the channel.  A review measured what
#: that leaves: a sixth note written ``row["notes"].extend([...])`` or
#: ``row["notes"] += [...]`` is not an append, so the source scan never sees
#: it, while :func:`page_row` passes it on its prefix alone -- the route
#: :data:`NOTE_VALUES` closed, open again by changing one word.  A test
#: measures this census out of the source and requires equality, so another
#: verb, an alias (``notes = row["notes"]``), a whole reassignment, and a
#: sixth append beside the five all fail here whatever they interpolate.
#:
#: The net is cast by the key and not by the name in front of it: a receiver
#: can be called anything, while the key is what a note has to travel through,
#: and the printing side reads that same key back off two other dicts.
NOTE_CHANNEL_USES = {
    ("row", "append"): 5,
    ("row", "iterated"): 1,
    ("withheld", "assigned"): 1,
    ("shown", "formatted"): 1,
}

#: Every string constant equal to ``notes`` in this file, by the kind of node
#: that holds it.  The census above enumerates the *subscripts* of the key,
#: which is one way of naming it and not the only one:
#: ``row.setdefault("notes", []).append(...)`` subscripts nothing, so that
#: census counts eight either way, and the review that measured it got a
#: thirteenth note carrying this host's name onto the page with all eighteen
#: tests green.  It is not an exotic shape -- appending when you are not sure
#: the key is there is the ordinary idiom, it reads as an append, and the place
#: it appears is a new branch adding a sixth note, which is the edit these
#: declarations exist for.  Here it is a *call argument*, a kind nothing
#: declares, so the count moves to thirteen and the test fails.
#:
#: This is the end of that chain rather than one more link in it: getting past
#: a census of the key's own occurrences takes ``"no" + "tes"`` or the key in a
#: variable, which is not a thing anyone writes by accident.  Naming the field
#: in one of the declared tuples above moves one number here deliberately,
#: which is what the declarations above cost too.
NOTE_KEY_OCCURRENCES = {
    "subscript slice": 8,
    "dict key": 2,
    "tuple element": 2,
}


def page_row(row: dict) -> dict:
    """The parts of a probed row the document may print, with sizes for the rest.

    The withheld text is in ``matrix.json`` beside the document, which is not
    tracked. Saying how many characters were withheld is deliberate: a reader
    who needs them has to be told they exist.

    ``notes`` is filtered rather than taken whole, because it is the one
    printable field assembled at run time: see :data:`NOTE_PREFIXES`.
    """
    withheld = {name: len(row[name] or "") for name in WITHHELD_FIELDS}
    if row["public_error"] == row["error"]:
        # The licence refusal: printed whole, so nothing about it is withheld.
        withheld["error"] = 0
    notes, undeclared = [], 0
    for note in row["notes"]:
        if note.startswith(NOTE_PREFIXES):
            notes.append(note)
        else:
            undeclared += len(note)
    if undeclared:
        withheld["notes"] = undeclared
    return {"engine": row["engine"], "start": row["start"], "run_turn": row["run_turn"],
            "error": row["public_error"], "notes": notes,
            "withheld": {name: size for name, size in withheld.items() if size}}


def render(payload: dict, repo: Path = REPO) -> str:
    """The document, from the payload and nothing else."""
    runs = payload["runs"]
    proprietary = [row for row in payload["rows"] if not row["open_source"]]
    generator = payload["generator"]
    registry = payload["registry_module"]
    gate_module = "src/multivac_rsi/runner/harness.py"

    lines = [
        "# Harness availability matrix",
        "",
        f"- Generated: `{payload['ts']}` (UTC) by `{generator}`. This file is that script's",
        "  output; it is rewritten on every run, so an edit made here does not survive one.",
        "  Correct the generator instead.",
        f"- Registered engines: `{', '.join(payload['engines'])}` — read from `{registry}`",
        "  (`BUILTIN_ENGINES`, plus whatever the additive entry-point group",
        f"  `{payload['entry_point_group']}` installs). No engine name is written down in the",
        "  generator, so this list cannot fall behind the registry. `python -m",
        "  multivac_rsi.harness_engine` prints the same registry, with what each engine requires.",
        f"- Live model calls: `{payload['live_model']}` (default 0 = start and surface only;",
        "  `RSI_HAVAIL_LIVE=1` lets each engine take one real turn).",
    ]
    if proprietary:
        for row in proprietary:
            lines.extend([
                f"- **`{row['engine']}` is not open source** — {row['license']}. "
                f"`require_open_source` (`{gate_module}`) refuses it unless",
                f"  `{ACCEPTED_PROPRIETARY_ENV}` names it: a comma-separated list of exact engine",
                "  ids, read from the **process environment**, not from any run-configuration",
                "  field. Without it, `start()` raises before the engine does anything — which is",
                "  what the `start` column below reports for it.",
            ])
    else:
        lines.append("- Every registered engine declares an open-source licence.")
    lines.extend([
        "- What the columns are worth: `start`, `run_turn` and `gate inject` are this probe's",
        "  own in-process result from the run that wrote this file, and say nothing about a real",
        "  rjob. `exercised` is counted from configurations. `real rjob` is raised above",
        f"  `{UNTESTED}` only by a committed artifact directory that exists; the generator looks",
        "  for one instead of asserting it, which is why none is claimed here.",
        "- **`binary/sdk` is the machine this probe ran on, not the machine a run uses.** It is",
        "  `shutil.which` in this process, and it is deliberately that: the probe measures what",
        "  it can reach, and it cannot reach a registry image. A run's Agent does not execute",
        "  here — it executes in the agent-runner container — so `not found on this host` is a",
        "  fact about a control host and answers no question about whether a run can select the",
        "  engine. The engine itself agrees: it reports a missing binary when a turn is taken,",
        "  not when it is started, which is why such an engine still shows `start: yes` above.",
        "  The cell is the binary's **name**, not the path it resolved to: the name answers the",
        "  question the column asks, and the directory is the part that varies with where someone",
        "  installed it — under a home directory it would name a user. The resolved path is in",
        "  `matrix.json`, which is not tracked.",
    ])
    builds = "tests/test_portable_agent_runner_image.py"
    if citable(repo, builds):
        lines.extend([
            "  The question that column cannot answer — which *image* holds each binary — is",
            f"  answered by `RUNNER_BUILDS` and `SOLVER_BUILDS` in `{builds}`, which record what",
            "  each build held when somebody ran it. No digest is written here: the deployment's",
            "  runner is a site value and this document is tracked.",
        ])
    lines.extend([
        "",
        "| Engine | start | run_turn | gate inject | binary/sdk on the probe host | exercised | real rjob | requires |",
        "|--------|-------|----------|-------------|------------------------------|-----------|-----------|----------|",
    ])
    for row in payload["rows"]:
        rjob = row["real_rjob"]
        if row["smoke_artifacts"]:
            rjob += " — " + ", ".join(f"`{path}`" for path in row["smoke_artifacts"])
        lines.append(
            "| {engine} | {start} | {turn} | {gate} | `{binary}` | {exercised} | {rjob} | {needs} |".format(
                engine=row["engine"],
                start=row["start"],
                turn=row["run_turn"],
                gate=row["gate_inject"],
                binary=row["binary_name"] or "not found on this host",
                exercised=_exercised_cell(row),
                rjob=rjob,
                needs=_needs(row["requirements"], row.get("image_variant", "")),
            ))

    lines.extend([
        "",
        "## How `exercised` was counted",
        "",
    ])
    if runs["readable"]:
        skipped = runs["skipped_count"]
        lines.append(
            f"- **Runs:** every run configuration under this deployment's run root"
            f" (`{RUNS_ROOT_LABEL}`, which the site profile names and no tracked file does), read"
            f" at its `agent.harness` field. Of {runs['directories']} top-level run directories,"
            f" {runs['configurations']} carry a run configuration"
            f" (`<id>/control/run_config.json`, or `<id>/run_config.json` for the older ones) and"
            f" {runs['unnamed']} of those named no engine.")
        if skipped:
            lines.append(
                f"- The remaining {skipped} directories carry no run configuration at all and"
                f" were skipped rather than counted as runs that chose nothing. They are counted"
                f" and not named: a run directory's name is the deployment's, not this"
                f" document's.")
    else:
        lines.append(
            f"- **Runs:** not counted. The run root (`{RUNS_ROOT_LABEL}`) is named by the"
            " deployment's git-ignored site profile, and this checkout has none, so the `exercised`"
            " column reads `run root unread` and rests on the example configurations alone. A"
            " regeneration on the deployment fills the run counts in; that is the only respect in"
            " which this document is not reproducible from the repository by itself.")
    lines.extend([
        f"- **Example configurations:** occurrences of a `\"harness\": \"<id>\"` key under"
        f" `examples/` — {payload['examples']['files']} files name one.",
        "- Neither count is a correctness claim. Each says only that something real selected the",
        "  engine; an engine with none of either is adapted and registered and nothing more.",
        "",
        "## Probe diagnostics",
        "",
    ])
    reported = False
    for row in payload["rows"]:
        if row["error"] or row["start"] != "yes" or row["run_turn"] not in ("ok", "not run"):
            reported = True
            shown = page_row(row)
            withheld = ", ".join(f"{name} {size} characters"
                                 for name, size in sorted(shown["withheld"].items()))
            lines.extend([
                f"### `{shown['engine']}`",
                f"- start: `{shown['start']}`; run_turn: `{shown['run_turn']}`",
                f"- error: `{shown['error']}`",
                f"- notes: {shown['notes']}",
                (f"- read off the machine and left in `matrix.json` beside this file, not printed"
                 f" here: {withheld}" if withheld else "- nothing was withheld for this engine"),
                "",
            ])
    if not reported:
        lines.extend(["- Every registered engine started and no engine reported an error.", ""])

    lines.extend([
        "## What is not evidenced here",
        "",
        "- **No committed artifact in this repository evidences a real rjob run, for any engine.**",
        f"  The generator reports `{EVIDENCED}` only for an engine with a committed",
        f"  `{SMOKE_PREFIX}<engine>` directory under `artifacts/`, and there is none. An earlier",
        "  version of this document claimed `tested_elsewhere` for four engines and cited four such",
        "  directories that have never existed; the citations were hard-coded, so nothing checked",
        "  them. The real-rjob smoke is driven by `scripts/e2e-real-rjob-harness-smoke.sh` (and",
        "  `scripts/e2e-real-rjob-harness-smoke-gpu1.sh`), which writes wherever it is pointed and",
        "  commits nothing here; see `docs/CODEX_TURN_END.md` for how a codex rjob turn ends.",
        "- The probe's per-engine JSON goes to the output directory below, which is not committed",
        "  and so is absent from a fresh checkout. Run the probe to produce it.",
        "- An engine whose binary is not on the host running the probe still starts: the engine",
        "  reports the missing binary when a turn is taken, not when it is started.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "PYTHONPATH=src python3 scripts/harness_availability_probe.py",
        "# one real model turn per engine (keys from the environment only):",
        "RSI_HAVAIL_LIVE=1 PYTHONPATH=src python3 scripts/harness_availability_probe.py",
        "# outputs: docs/HARNESS_AVAILABILITY.md and artifacts/harness-availability/matrix.{json,md}",
        "# RSI_HAVAIL_OUT / RSI_HAVAIL_DOC / RSI_HAVAIL_RUNS_ROOT move each of those.",
        "```",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    out = Path(os.environ.get("RSI_HAVAIL_OUT") or (REPO / "artifacts/harness-availability"))
    doc = Path(os.environ.get("RSI_HAVAIL_DOC") or (REPO / "docs/HARNESS_AVAILABILITY.md"))
    payload = collect()
    text = render(payload)

    unchecked = check_citations(text)
    if unchecked:
        # Refused rather than written: a document that names what the
        # repository does not have is the defect this generator exists to not
        # reproduce, and writing it would overwrite a correct one.
        raise RuntimeError(
            "refusing to write " + str(doc) + ": it names "
            + str(len(unchecked)) + " path(s) this repository does not carry: "
            + ", ".join(unchecked))

    out.mkdir(parents=True, exist_ok=True)
    (out / "matrix.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "matrix.md").write_text(text, encoding="utf-8")
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(text, encoding="utf-8")
    print(json.dumps({"out": str(out), "docs": str(doc), "engines": len(payload["rows"]),
                      "runs_readable": payload["runs"]["readable"],
                      "citations_checked": len(cited_repo_paths(text))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
