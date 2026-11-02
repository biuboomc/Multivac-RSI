"""The candidate representation shared by all three algorithms.

epfl6's candidate is a solver program: a directory holding ``run.sh``, invoked
``sh run.sh <circuit.aig> <out.blif> <time_limit_s>``. The baseline's ``run.sh``
is an ABC command script, so the thing an algorithm actually searches is that
command string. FlashRSI would call it the ``prompt`` component (the one
instruction file the target declares); RSIHub would call it the mutable surface
``target/**``.

Keeping the representation in one module is what lets the same mutate operator
serve a hill-climb, a hyperagents policy search and OPRO's instruction search.
"""
from __future__ import annotations

import os
from pathlib import Path

#: The baseline pipeline, read off the task package's own baseline/run.sh.
BASELINE = ("strash", "dch -f", "if -K 6 -a", "mfs2", "strash", "dch -f",
            "if -K 6 -a")

#: Commands the mutate operators may use. Every one is a yosys-abc builtin that
#: preserves combinational equivalence, which the checker verifies with cec.
SYNTH = ("strash", "balance", "rewrite", "rewrite -z", "refactor", "refactor -z",
         "resyn2", "resyn2rs", "compress2rs", "dc2", "dch", "dch -f", "dch -fm")
MAP = ("if -K 6 -a", "if -K 6", "if -K 6 -a -F 2", "if -K 6 -a -C 12")
POLISH = ("mfs2", "mfs", "lutpack", "lutpack -S 1")

READ = "read in.aig"
WRITE = "write_blif out.blif"

RUN_SH = """#!/bin/sh
# Solver entrypoint: run.sh <circuit.aig> <mapped.blif> <time_limit_s>
# Candidate pipeline written by %(author)s.
set -e
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$1" "$work/in.aig"
out="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
cd "$work"
${RSI_ABC:-yosys-abc} -c "%(script)s"
cp out.blif "$out"
"""


def script_of(pipeline) -> str:
    """The ABC ``-c`` argument one pipeline renders to."""
    return "; ".join((READ, *pipeline, WRITE))


def write_solver(directory, pipeline, *, author="an algorithm") -> Path:
    """Materialise one candidate as a solver program directory."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    body = RUN_SH % {"script": script_of(pipeline), "author": author}
    (out / "run.sh").write_text(body, encoding="utf-8")
    os.chmod(out / "run.sh", 0o755)
    (out / "pipeline.txt").write_text("\n".join(pipeline) + "\n", encoding="utf-8")
    return out


def read_pipeline(directory) -> tuple[str, ...]:
    text = (Path(directory) / "pipeline.txt").read_text(encoding="utf-8")
    return tuple(line for line in text.splitlines() if line.strip())


def normalise(pipeline) -> tuple[str, ...]:
    """A pipeline that ends in a mapping step and is not empty.

    ABC's ``write_blif`` after a bare AIG pipeline emits 2-input nodes, which
    the checker counts as LUTs; the mapping step is what makes the count a
    LUT-6 count, so a candidate that drops it is not a cheaper candidate, it is
    a different objective.
    """
    rows = [str(c).strip() for c in pipeline if str(c).strip()]
    if not rows:
        rows = list(BASELINE)
    if not any(c.startswith("if ") for c in rows):
        rows.append(MAP[0])
    while rows and not rows[-1].startswith(("if ", "mfs", "lutpack")):
        rows.pop()
    if not rows:
        rows = list(BASELINE)
    return tuple(rows[:24])
