"""Build the authored, scenario-disjoint catalog from canonical upstream Git bytes.

Does not install dependencies, fetch weights, provision compute or call a model.
Usage: python prepare_source.py --source PATH --output eval/catalog.json
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

REVISION = "920cb49d016aca727f4c6fe24fe17f82a8bcdf99"
#: Scenarios per audio track in each Agent-facing split. Eight cases apiece.
DEV_SCENARIOS_PER_SUBSET = 6
GATE_SCENARIOS_PER_SUBSET = 13
SPLITS = ("dev", "validation", "unseen")


def catalog(source):
    # git archive runs checkout conversion too: Windows core.autocrlf=true
    # would fingerprint CRLF bytes even though the committed blobs are LF.
    archive = subprocess.check_output(["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf",
        "-C", str(source), "archive", REVISION, "cases/tool_free", "cases/tool_augmented"])
    cases = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for item in tar:
            if not item.isfile() or not item.name.endswith(".json"):
                continue
            raw = tar.extractfile(item).read()
            case = json.loads(raw)
            scenario = case["case_id"].split("__")[0]
            cases.append({"id": case["case_id"], "scenario": scenario, "domain": scenario.rsplit("_", 2)[0],
                          "subset": item.name.split("/")[1], "path": item.name,
                          "sha256": hashlib.sha256(raw).hexdigest()})
    # Domain prefix ends immediately before the scenario's numeric identifier.
    import re
    for case in cases:
        case["domain"] = re.split(r"_\d{2}_", case["scenario"], maxsplit=1)[0]
    assignment = {}
    # The splits the user set on 2026-11-25: a small development set the Agent
    # sees, a larger gate the attempts are scored on, and everything else held
    # out -- with the final arms measured on the whole catalog.
    #
    # Two facts decide the sizes. Every scenario's eight variants belong to one
    # audio track (49 scenarios are tool-free, 51 tool-augmented, measured on
    # the pinned release), and a scenario's variants may not be split apart, so
    # each track's count is a multiple of eight: the asked-for "50 each" is 48
    # (six scenarios) and "100 each" is 104 (thirteen). Within a track the
    # scenarios are taken one domain at a time, so the development set spans six
    # domains and the gate thirteen rather than a handful of neighbours.
    for subset in sorted({c["subset"] for c in cases}):
        by_domain = {}
        for domain in sorted({c["domain"] for c in cases if c["subset"] == subset}):
            by_domain[domain] = sorted(
                {c["scenario"] for c in cases if c["subset"] == subset and c["domain"] == domain},
                key=lambda s: hashlib.sha256(("mu-bench:23:" + s).encode()).hexdigest())
        ordered, rank = [], 0
        while len(ordered) < sum(len(v) for v in by_domain.values()):
            for domain in by_domain:
                if rank < len(by_domain[domain]):
                    ordered.append(by_domain[domain][rank])
            rank += 1
        for position, scenario in enumerate(ordered):
            assignment[scenario] = ("dev" if position < DEV_SCENARIOS_PER_SUBSET
                                    else "validation" if position < DEV_SCENARIOS_PER_SUBSET + GATE_SCENARIOS_PER_SUBSET
                                    else "unseen")
    for case in cases:
        case["split"] = assignment[case["scenario"]]
    if len(cases) != 800 or len({c["scenario"] for c in cases}) != 100:
        raise ValueError("unexpected upstream case catalog")
    counts = {split: sum(c["split"] == split for c in cases) for split in SPLITS}
    if counts != {"dev": 96, "validation": 208, "unseen": 496}:
        raise ValueError("unexpected split sizes: " + json.dumps(counts, sort_keys=True))
    return {"schema_version": "multivac.mu_bench.catalog.v1", "upstream_commit": REVISION,
            "split_origin": "platform-authored, revised 2026-11-25 on the user's instruction "
                            "(development ~50 per track, gate ~100 per track, final on every case): "
                            "per-track domain rotation, scenarios ordered inside a domain by "
                            "SHA256(seed23), first 6 scenarios per track to dev and the next 13 to "
                            "validation, the rest unseen; all eight variants of a scenario stay "
                            "together, which is why the per-track sizes are 48 and 104 rather than "
                            "50 and 100; the final arms score split \"all\", the whole catalog, and "
                            "the unseen group is reported beside the total",
            "cases": sorted(cases, key=lambda c: c["id"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "eval/catalog.json")
    args = parser.parse_args()
    body = catalog(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split + "." + subset: sum(c["split"] == split and c["subset"] == subset
                                                for c in body["cases"])
                      for split in SPLITS for subset in ("tool_free", "tool_augmented")}))


if __name__ == "__main__":
    main()
