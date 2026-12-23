"""Every command name the docs, the README and the skill show must be one an install provides.

The command and the package differ by one character -- ``multivac-rsi`` is typed,
``multivac_rsi`` is imported -- and the manual prints the two side by side, in a table
whose columns are the module form and the console script. Nothing breaks when a name
shown as a command is given the package's spelling: the prose still reads, every other
test still passes, and the reader who types it gets "command not found". A mechanical
edit over the whole tree does exactly that, because the two spellings are chosen from
the shape of the text around a name and a sentence can carry the wrong cue. So the
names shown as commands are checked here against the only list that decides what an
install provides, ``[project.scripts]`` in ``pyproject.toml``.

Three places are read -- the places where a name is decidably a command:

* the first word of a command in a ``bash`` block;
* the cell under a table column headed "Console script";
* a code span holding the bare name, where the text around it is naming console
  scripts rather than the package.

The third reads prose and is only as good as its cue: a command named with no cue
near it is not seen, and this test does not claim otherwise. :func:`flagged_spans` is
therefore pinned below to the real shapes, offenders and innocents both, so that the
cue cannot quietly stop matching the lines it was written for; and the scan over the
tree counts what it read, so it cannot pass by reading nothing.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: The pages a reader of this project types commands out of.
PAGES = ("docs/", "skills/", "README.md")
#: Records of what was true when they were written, and the two pages whose subject is
#: the names themselves (they print the old and the new spelling next to each other).
NOT_INSTRUCTIONS = ("docs/evidence/", "docs/progress/", "docs/development_records/", "docs/superpowers/",
                    "docs/MIGRATION_MULTIVAC_RSI.md", "docs/RELEASE_NOTES.md",
                    "docs/zh/MIGRATION_MULTIVAC_RSI.md", "docs/zh/RELEASE_NOTES.md")
PACKAGE = "multivac_rsi"
#: A name of this project's own family -- anything else in a command position belongs to
#: another tool and is not this test's business.
FAMILY = re.compile(r"multivac[-_]rsi(?:[-_][a-z0-9]+)*$")
SPAN = re.compile(r"`([^`\n]+)`")
FENCE = re.compile(r"^\s*```+\s*([A-Za-z0-9_+-]*)\s*$")
SHELL = ("bash", "sh", "shell", "console", "zsh")
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S*$")
PREFIX = ("sudo", "env", "exec", "time", "nohup")
EMPTY_CELL = ("", "-", "--", "—", "–", "n/a", "none")
#: What the text around a bare name in a code span must be doing for the name to be a
#: command: naming console scripts, standing beside the module form of the same entry
#: point, or listing the other commands.
CUE = re.compile(r"console scripts?|-m %s\.|multivac-rsi-(?:run|monitor|images)" % PACKAGE, re.I)
#: ... and what says that it is the package, the wheel or the distribution after all.
AS_PACKAGE = re.compile(r"(?:package|module|import|wheel|distribution|包)[^\w`]*$", re.I)


def installed_commands() -> set[str]:
    """The console scripts an install of this project provides."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = text.split("[project.scripts]")[1].split("\n[")[0]
    return {line.split("=")[0].strip() for line in block.splitlines() if "=" in line}


def shell_commands(text: str):
    """The first word of every command in a shell block: ``(line number, word)``."""
    shell = False
    for number, line in enumerate(text.split("\n"), 1):
        fence = FENCE.match(line)
        if fence:
            shell = fence.group(1).lower() in SHELL and not shell
            continue
        if not shell:
            continue
        words = line.strip().removeprefix("$ ").split()
        while words and (ASSIGNMENT.match(words[0]) or words[0] in PREFIX):
            words.pop(0)
        if words and FAMILY.match(words[0]):
            yield number, words[0]


def console_script_cells(text: str):
    """Every cell under a table column headed "Console script": ``(line number, cell)``."""
    column, inside = None, False
    for number, line in enumerate(text.split("\n"), 1):
        if not line.lstrip().startswith("|"):
            column, inside = None, False
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not inside:                                 # the first row of a table is its headers
            inside = True
            headers = [cell.strip("* ").lower() for cell in cells]
            column = headers.index("console script") if "console script" in headers else None
            continue
        if column is None:
            continue
        if set("".join(cells)) <= set("-: "):          # the row of dashes under the headers
            continue
        if column < len(cells):
            name = cells[column].strip("` ")
            if name.lower() not in EMPTY_CELL:
                yield number, name


def flagged_spans(text: str):
    """Bare names in a code span that the text around them presents as a command.

    Yields ``(line number, name, the text before it on its line)``.
    """
    lines = text.split("\n")
    for number, line in enumerate(lines, 1):
        window = (lines[number - 2] + "\n" if number >= 2 else "") + line
        if not CUE.search(window):
            continue
        for match in SPAN.finditer(line):
            name = match.group(1).strip()
            if not FAMILY.match(name) or "." in name or "/" in name:
                continue
            before = line[:match.start()]
            if AS_PACKAGE.search(before.rstrip("`")):
                continue
            yield number, name, before


def pages():
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listing.returncode:
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    for path in sorted(filter(None, listing.stdout.split("\0"))):
        if not path.startswith(PAGES) or path.startswith(NOT_INSTRUCTIONS) or "/development_records/" in path:
            continue
        if not path.endswith(".md"):
            continue
        try:
            yield path, (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue


def test_every_command_name_the_pages_show_is_one_an_install_provides():
    commands = installed_commands()
    read = {"shell block": 0, "console-script column": 0, "code span": 0}
    offenders = []
    for path, text in pages():
        for channel, found in (("shell block", shell_commands(text)),
                               ("console-script column", console_script_cells(text)),
                               ("code span", ((number, name) for number, name, _ in flagged_spans(text)))):
            for number, name in found:
                read[channel] += 1
                if name not in commands:
                    offenders.append("%s:%d %s shows `%s` as a command" % (path, number, channel, name))
    assert not offenders, (
        "a name shown as a command is not a console script this project installs (%s); either spell it "
        "the way the command is spelled, or register it in [project.scripts]: %s" % (sorted(commands), offenders))
    # Measured on this branch on 2026-11-21: 46 shell commands, 0 console-script columns (the
    # manual's table arrives with the trunk), 0 flagged spans. The floor is what is here now, so
    # that a channel going silent -- a fence tag renamed, a cue stopping matching -- is a failure
    # and not a quiet pass. The other two channels are pinned by the cases below instead.
    assert read["shell block"] >= 40, read


#: The real lines, in the spelling a whole-tree rename gives them (the offenders) and in the
#: spelling they should have (the innocents). Four come from the 2026-11-21 trunk; the rest are
#: the places where the same bare name in a code span really is the package.
OFFENDERS = [
    ("the manual's table",
     "| `python3 -m multivac_rsi.agent_cli` | `multivac_rsi` | the Agent-side CLI |", 1),
    ("the manual's sentence",
     "The Agent-side CLI (`multivac_rsi` / `python3 -m multivac_rsi.agent_cli`) and the", 1),
    ("the skill's list of console scripts",
     "An install also gives console scripts (`multivac-rsi-run`, `multivac-rsi-monitor`,\n"
     "`multivac_rsi`), which are the same entry points under different names.", 1),
    ("the skill's description, where the package is named first and the command second",
     "description: Put a task onto Multivac-RSI (the research platform, Python package `multivac_rsi`)"
     " on compute the user already has. Use it when a `multivac_rsi` / `python3 -m multivac_rsi.*`"
     " command refuses and they need to know why.", 1),
]
INNOCENTS = [
    ("the package, named as such",
     "The Python package is `multivac_rsi` — `import multivac_rsi`, the `src/multivac_rsi/` directory"),
    ("the wheel's row in a table",
     "| `multivac_rsi` wheel | `docker/agent-runner/wheels/multivac_rsi-0.1.0-py3-none-any.whl` | |"),
    ("the package, with no cue near it",
     "`multivac_rsi` has no runtime dependency, so the lean build needs no PyPI and no apt:"),
    ("the manual's table, spelled right",
     "| `python3 -m multivac_rsi.agent_cli` | `multivac-rsi` | the Agent-side CLI |"),
    ("the skill's list, spelled right",
     "An install also gives console scripts (`multivac-rsi-run`, `multivac-rsi-monitor`,\n"
     "`multivac-rsi`), which are the same entry points under different names."),
]


@pytest.mark.parametrize("what, text, expected", OFFENDERS, ids=[case[0] for case in OFFENDERS])
def test_a_command_given_the_package_spelling_is_seen(what, text, expected):
    """A flagged span is a candidate; what the gate reports is the ones no install provides."""
    commands = installed_commands()
    assert [name for _, name, _ in flagged_spans(text) if name not in commands] == [PACKAGE] * expected, what


@pytest.mark.parametrize("what, text", INNOCENTS, ids=[case[0] for case in INNOCENTS])
def test_the_package_named_as_the_package_is_left_alone(what, text):
    assert [(number, name) for number, name, _ in flagged_spans(text)
            if name not in installed_commands()] == [], what


def test_the_skill_description_flags_the_command_and_not_the_package():
    """Both spellings stand on one line there, and only the second one is a command."""
    (_, name, before), = flagged_spans(OFFENDERS[3][1])
    assert name == PACKAGE
    assert before.endswith("when a ")


def test_the_console_script_column_is_read_as_a_column():
    table = ("| Module form (this page) | Console script | What it does |\n"
             "|---|---|---|\n"
             "| `python3 -m multivac_rsi.run_config` | `multivac-rsi-run` | check or launch a run |\n"
             "| `python3 -m multivac_rsi.agent_cli` | `multivac_rsi` | the Agent-side CLI |\n"
             "| `python3 -m multivac_rsi.runs` | — | the runs console |\n")
    assert list(console_script_cells(table)) == [(3, "multivac-rsi-run"), (4, "multivac_rsi")]


def test_a_command_in_a_shell_block_is_read_and_a_module_form_is_not():
    block = ("```bash\n"
             "export PYTHONPATH=src\n"
             "multivac-rsi-run examples/run_configs/x.json --check\n"
             "python3 -m multivac_rsi.run_config examples/run_configs/x.json --check\n"
             "multivac_rsi lease request --role env\n"
             "```\n"
             "multivac_rsi outside a block is prose, not a command\n")
    assert list(shell_commands(block)) == [(3, "multivac-rsi-run"), (5, "multivac_rsi")]
