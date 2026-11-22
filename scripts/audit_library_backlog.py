"""What each unfinished catalog row needs before it can be smoke_verified.

`image_prepared` reads as "the image is ready, the adapter is the only missing
step". For most of these rows it is not: the library lock measured its real
result against a model or dataset it fetched into a throwaway pod, and nothing
staged that asset on shared storage, so the adapter is not the only thing
missing. This reports, per row, which rung it is on, whether a digest-pinned
image exists, what the lock measured it against, and whether that asset is
reachable now.

    python3 scripts/audit_library_backlog.py [--status image_prepared]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multivac_rsi import library_catalog  # noqa: E402

LOCKS = ROOT / "docs/evidence/2026-10-31-library-locks.json"
IMAGES = ROOT / "docs/evidence/2026-10-31-framework-images-pushed.json"
#: Where a staged asset would be, relative to the deployment's storage root.
ASSET_ROOTS = ("source/assets/models", "source/assets")
#: Keys a lock record uses to name what it ran against.
RAN_AGAINST = ("model", "dataset", "dataset_carrier", "suite", "benchmark", "task", "corpus",
               "endpoint", "base_url", "workload", "ran")
#: Of those, the ones that name an asset rather than describe a command. `ran`
#: is a sentence, and globbing the storage root for a word inside it reported a
#: checkpoint as staged for three libraries that never named one.
ASSET_FIELDS = ("model", "dataset", "dataset_carrier", "suite", "benchmark", "task", "corpus")
#: Every key a lock record puts a real measured result under. Reading only some
#: of them makes a measured library look unmeasured, which is the one mistake an
#: audit of what is still missing must not make.
RESULT_KEYS = ("cpu_result", "gpu_result", "endpoint_result", "offline_result", "result")


def result_blocks(entry):
    for key in RESULT_KEYS:
        block = entry.get(key)
        if isinstance(block, dict):
            yield key, block


def assets_named(entry):
    found = {}
    for key, block in result_blocks(entry):
        for name in RAN_AGAINST:
            if isinstance(block.get(name), str):
                found.setdefault(name, block[name])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--status", action="append", default=None,
                        help="only these statuses (repeatable); default is everything unfinished")
    parser.add_argument("--storage-root", type=Path, default=None,
                        help="deployment storage root to check staged assets under")
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    wanted = set(arguments.status or ("descriptor_only", "library_locked", "image_prepared"))

    locks = {item["id"]: item for item in json.loads(LOCKS.read_text(encoding="utf-8"))["libraries"]}
    images = {item["id"]: item for item in json.loads(IMAGES.read_text(encoding="utf-8"))["images"]}

    rows = []
    for item in library_catalog.CATALOG:
        if item.status not in wanted:
            continue
        lock = locks.get(item.id, {})
        image = images.get(item.id, {})
        named = assets_named(lock)
        staged = {}
        if arguments.storage_root is not None:
            for name, value in named.items():
                if name not in ASSET_FIELDS:
                    continue
                leaf = value.split()[-1].split("/")[-1]
                hits = []
                for relative in ASSET_ROOTS:
                    base = arguments.storage_root / relative
                    if base.is_dir():
                        hits += [str(path) for path in base.glob("*" + leaf + "*")][:1]
                staged[name] = hits[0] if hits else ""
        rows.append({
            "id": item.id, "role": item.role, "status": item.status,
            "adaptable": item.role not in ("base",),
            "locked": bool(lock),
            "image": bool(image.get("image")),
            "measured_in": sorted(key for key, _ in result_blocks(lock)),
            "ran_against": named,
            "staged": staged,
        })

    if arguments.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return
    print("%-14s %-6s %-15s %-4s %-4s %-5s %s" % ("id", "role", "status", "img", "adpt",
                                                   "where", "what the result was measured against"))
    for row in rows:
        against = "; ".join("%s=%s" % (key, value[:40]) for key, value in sorted(row["ran_against"].items()))
        if not row["locked"]:
            against = against or "(no lock record at all; only an image receipt)"
        print("%-14s %-6s %-15s %-4s %-4s %-5s %s" % (
            row["id"], row["role"], row["status"],
            "yes" if row["image"] else "-", "yes" if row["adaptable"] else "NO",
            ",".join(key.replace("_result", "") for key in row["measured_in"]) or "-",
            against or "(no measured result recorded)"))
        for key, path in sorted(row["staged"].items()):
            print("%-14s %s" % ("", ("  staged " + key + ": " + path) if path
                                else ("  NOT staged: " + key)))


if __name__ == "__main__":
    main()
