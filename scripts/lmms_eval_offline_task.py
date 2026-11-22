"""Build the offline lmms-eval task directory an air-gapped lease needs.

Why this exists at all: on the digest-pinned GPU base, ``datasets`` raises
``ConnectionError(OfflineModeIsEnabled)`` rather than falling back to its
cache, so a stock lmms-eval task cannot resolve its hub id in a job with no
network. The fix the library lock used was to copy the task and repoint it at
the parquet shards that hub id resolves to. This script is that copy, written
down, because the first time it was done by hand and the result was not kept.

What it copies verbatim: the task's ``utils.py``. The yaml's ``!function
utils.X`` references resolve against the task directory, so the prompt, the
visual, the target, the filter and the metric stay the library's own.

What it changes, and nothing else:

* ``dataset_path`` from the hub id to ``parquet``, with
  ``dataset_kwargs.data_files`` naming the local shards. That is the form
  ``datasets.load_dataset`` reads with no network.
* ``dataset_kwargs.token``, removed -- there is nothing to authenticate to.
* the task name, suffixed, so a number produced from this copy cannot be read
  as a number on the stock task.

It prints the ``include_path_sha256`` the adapter configuration needs, using
the platform's own ``payload_digest`` so the value matches what
``LmmsEvalAdapter`` will compute. The adapter checks that digest before the
library starts and again after it finishes.

    lmms_eval_offline_task.py --wheel lmms_eval-0.7.4-py3-none-any.whl \\
        --task ai2d --split test --shards <dir with test-*.parquet> \\
        --out <tasks dir> [--shards-as <the path the LEASE will see>]

``--shards-as`` exists because the task file is written on one host and read
inside a lease, and the shards are not at the same path in both. The build host
sees the shared volume at its own mount point; the lease sees it wherever the
job mounted it. Globbing happens at ``--shards`` and the yaml records
``--shards-as``, so the paths the library opens are the lease's. Leaving it out
writes the build host's paths, which is right only when the two agree -- and
when they do not, the library fails late, inside its own dataset download, as
``tenacity.RetryError[... FileNotFoundError]`` with no mention of a path. That
is what one H200 lease was spent discovering.

The wheel is read, never installed and never executed: the task files are
pulled out of the archive with zipfile.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import multivac_rsi  # noqa: E402,F401 -- puts this checkout's plugins/ distributions on sys.path
from multivac_rsi_evals_frameworks.lmms_eval import task_source_digest  # noqa: E402


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wheel", type=Path, required=True,
                        help="the lmms_eval wheel to read the task files out of")
    parser.add_argument("--task", required=True, help="task directory name in the wheel, e.g. ai2d")
    parser.add_argument("--yaml", help="task yaml name; defaults to <task>.yaml")
    parser.add_argument("--split", default="test", help="split the shards hold")
    parser.add_argument("--shards", type=Path, required=True,
                        help="directory holding the split's parquet shards")
    parser.add_argument("--glob", default="*.parquet", help="shard glob within --shards")
    parser.add_argument("--shards-as", type=Path,
                        help="the directory the LEASE will see these shards at; the yaml records "
                             "this instead of --shards. Defaults to --shards.")
    parser.add_argument("--suffix", default="_cached",
                        help="appended to the task name so a result says it is this copy")
    parser.add_argument("--out", type=Path, required=True, help="task directory to write")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    name = args.task + args.suffix
    source_yaml = args.yaml or (args.task + ".yaml")
    shards = sorted(args.shards.glob(args.glob))
    if not shards:
        raise SystemExit(f"no shards matched {args.glob} under {args.shards}")

    with zipfile.ZipFile(args.wheel) as wheel:
        base = f"lmms_eval/tasks/{args.task}/"
        try:
            yaml_text = wheel.read(base + source_yaml).decode("utf-8")
            utils = wheel.read(base + "utils.py")
        except KeyError as error:
            raise SystemExit(f"{args.wheel.name} has no {base}{source_yaml} or utils.py") from error

    destination = args.out / name
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "utils.py").write_bytes(utils)

    seen_at = args.shards_as or args.shards
    recorded = [seen_at / shard.name for shard in shards]
    files = "\n".join(f"      - {shard}" for shard in recorded)
    # Line by line, so the commented-out hub id stays as provenance.
    lines = []
    for line in yaml_text.splitlines():
        if line.startswith("dataset_path:"):
            lines.append("dataset_path: parquet")
            lines.append("# " + line + "  <- the hub id these shards resolve to")
            continue
        if line.strip() in (f'task: "{args.task}"', f"task: {args.task}"):
            lines.append(line.replace(args.task, name))
            continue
        if line.strip() == "token: True":
            continue  # nothing to authenticate to offline
        lines.append(line)
    text = "\n".join(lines) + "\n"
    if "dataset_kwargs:" in text:
        text = text.replace("dataset_kwargs:",
                            "dataset_kwargs:\n  data_files:\n    "
                            + args.split + ":\n" + files, 1)
    else:
        text += ("dataset_kwargs:\n  data_files:\n    " + args.split + ":\n" + files + "\n")
    (destination / f"{name}.yaml").write_text(text, encoding="utf-8")

    digest = task_source_digest(args.out)
    report = {
        "task": name,
        "include_path": str(args.out),
        "include_path_sha256": digest,
        "wheel": args.wheel.name,
        "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
        "shards": [{"built_from": str(shard), "recorded_as": str(record),
                    "bytes": shard.stat().st_size}
                   for shard, record in zip(shards, recorded)],
        "copied_verbatim": ["utils.py"],
        "changed": ["dataset_path -> parquet (the hub id is kept as a comment)",
                    "dataset_kwargs.data_files -> the local shards",
                    "dataset_kwargs.token removed",
                    f"task renamed to {name}"],
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
