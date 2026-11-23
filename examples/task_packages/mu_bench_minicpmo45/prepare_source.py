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
    for domain in sorted({c["domain"] for c in cases}):
        scenarios = sorted({c["scenario"] for c in cases if c["domain"] == domain},
                           key=lambda s: hashlib.sha256(("mu-bench:23:" + s).encode()).hexdigest())
        if len(scenarios) != 5:
            raise ValueError("the pinned release must contain five scenarios in each domain")
        assignment.update({s: "dev" if i < 3 else "validation" if i == 3 else "test" for i, s in enumerate(scenarios)})
    for case in cases:
        case["split"] = assignment[case["scenario"]]
    if len(cases) != 800 or len({c["scenario"] for c in cases}) != 100:
        raise ValueError("unexpected upstream case catalog")
    return {"schema_version": "multivac.mu_bench.catalog.v1", "upstream_commit": REVISION,
            "split_origin": "platform-authored; per-domain scenario SHA256(seed23), 3/1/1; all eight variants stay together",
            "cases": sorted(cases, key=lambda c: c["id"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "eval/catalog.json")
    args = parser.parse_args()
    body = catalog(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: sum(c["split"] == split for c in body["cases"]) for split in ("dev", "validation", "test")}))


if __name__ == "__main__":
    main()
