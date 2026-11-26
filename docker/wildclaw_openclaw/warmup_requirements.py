"""What the pinned WildClawBench task statements ask pip to install.

The task image has to satisfy every one of these, because this deployment's
pip index is not routable from the nested container device the tasks run in
(``development_records/01_OFFLINE_GRADING.md``).  A satisfied requirement makes
upstream's own ``pip install`` line a no-op that exits 0 without reaching an
index, so nothing upstream is edited.

Run against the pinned checkout; it prints one requirement per line, and with
``--check`` it compares them against ``requirements.txt`` beside this file and
exits nonzero on any difference.  The build script calls it with ``--check``,
so the tracked list cannot drift from the task statements behind a build.
"""
import argparse
import pathlib
import re
import shlex
import sys

#: ``adapters/runner.py``'s ``PIP_WARMUP``: the lines the evaluator re-runs in
#: its verifier container.  Kept identical on purpose -- a line this does not
#: match is a line the verifier never runs, so the image need not satisfy it
#: for grading (the target container's own warmup may still need it).
PIP_WARMUP = re.compile(r"\s*(pip3?|python3? -m pip) install\b")
#: Flags a requirement line may carry that are not requirements.
NOT_A_REQUIREMENT = re.compile(r"^-")


def warmup_lines(task: pathlib.Path) -> list[str]:
    """The fenced commands under a task statement's ``## Warmup`` heading."""
    text = task.read_text(encoding="utf-8", errors="replace")
    section = re.search(r"^##+\s*Warmup[^\n]*\n(.*?)(?=^##\s|\Z)", text, re.S | re.M)
    if not section:
        return []
    lines: list[str] = []
    for block in re.findall(r"```[a-zA-Z0-9]*\n(.*?)```", section.group(1), re.S):
        lines.extend(line.rstrip() for line in block.splitlines() if line.strip())
    return lines


def pip_lines(source: pathlib.Path) -> list[str]:
    """The distinct foreground pip warmup lines, verbatim and sorted.

    These are the commands the verifier re-runs, so they are what an offline
    check of a built image has to be able to run.
    """
    found = set()
    for task in sorted((source / "tasks").rglob("*.md")):
        for line in warmup_lines(task):
            if PIP_WARMUP.match(line) and not line.rstrip().endswith("&"):
                found.add(line.strip())
    return sorted(found)


def requirements(source: pathlib.Path) -> list[str]:
    """Every requirement a foreground pip warmup line asks for, deduplicated.

    A line ending in ``&`` is a background command; the evaluator excludes
    those from its own re-run, so this excludes them too.
    """
    found: dict[str, str] = {}
    for task in sorted((source / "tasks").rglob("*.md")):
        for line in warmup_lines(task):
            if not PIP_WARMUP.match(line) or line.rstrip().endswith("&"):
                continue
            # ``pip install -q fastapi uvicorn 2>/dev/null``: take the words
            # between ``install`` and the first shell redirection.  A
            # redirection is ``>`` after whitespace (or after its optional file
            # descriptor); ``ortools>=9.0`` carries no whitespace, so a plain
            # split on ">" would silently drop upstream's version floor.
            command = re.split(r"\s+\d?>{1,2}", line)[0]
            words = shlex.split(command)
            for word in words[words.index("install") + 1:]:
                if NOT_A_REQUIREMENT.match(word):
                    continue
                name = re.split(r"[<>=!~\[]", word, maxsplit=1)[0]
                # A floor keeps the strongest form seen, so ``ortools>=9.0``
                # wins over a bare ``ortools``.
                if len(word) > len(found.get(name.lower(), "")):
                    found[name.lower()] = word
    return [found[name] for name in sorted(found)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=pathlib.Path,
                        help="the pinned WildClawBench checkout (the directory holding tasks/)")
    parser.add_argument("--check", action="store_true",
                        help="compare against requirements.txt beside this file instead of printing")
    parser.add_argument("--lines", action="store_true",
                        help="print the distinct foreground pip warmup lines verbatim instead of requirements")
    args = parser.parse_args(argv)
    if not (args.source / "tasks").is_dir():
        print(f"{args.source} holds no tasks/ directory", file=sys.stderr)
        return 2
    if args.lines:
        for line in pip_lines(args.source):
            print(line)
        return 0
    derived = requirements(args.source)
    if not derived:
        print(f"{args.source}/tasks named no pip warmup requirement; refusing to report an empty set",
              file=sys.stderr)
        return 2
    if not args.check:
        print("\n".join(derived))
        return 0
    tracked_path = pathlib.Path(__file__).resolve().parent / "requirements.txt"
    tracked = [line.strip() for line in tracked_path.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    if tracked == derived:
        print(f"requirements.txt matches the task statements ({len(derived)} requirements)")
        return 0
    missing = [r for r in derived if r not in tracked]
    extra = [r for r in tracked if r not in derived]
    print("requirements.txt does not match the pinned task statements:", file=sys.stderr)
    if missing:
        print("  the statements ask for, and the list omits: " + ", ".join(missing), file=sys.stderr)
    if extra:
        print("  the list carries, and no statement asks for: " + ", ".join(extra), file=sys.stderr)
    if not missing and not extra:
        print("  same set, different order: " + ", ".join(derived), file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
