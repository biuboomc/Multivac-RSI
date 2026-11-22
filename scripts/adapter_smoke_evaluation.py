"""Drive one configured evaluation adapter end to end, Host-side, in its image.

The evaluation contract executes Host-side: ``CommandEvaluationAdapter`` runs
the evaluator command itself, and ``evaluation_runtime``'s own docstring says
the caller is responsible for running it inside a pinned image. So a real smoke
for an evaluator is this whole process run inside that image with the checkout
mounted -- registry lookup by name, protocol fingerprint, candidate identity
check, worker, library, receipt -- and *not* the platform's lease, confined
transfer and exec path that ``adapter_smoke_platform.py`` drives for an
inference or training adapter. The receipt records which of the two it was in a
``driven_on`` block rather than leaving it to a sentence someone writes
afterwards.

This exists as a committed script because the first evaluator smoke's driver
was not kept, and ``artifacts/adapter-smoke/HANDOFF.md`` says why that matters:
a receipt whose driver is gone can be read but not repeated.

Usage, inside the adapter's own pinned image::

    /usr/local/bin/python scripts/adapter_smoke_evaluation.py \\
        --config examples/adapter_smoke/<adapter>.json \\
        --run-dir <a writable directory> --receipt <where the receipt goes>

The config is ``{"evaluation": {"target": {...}, "candidate": {...}}, ...}``.
The candidate is written to a file, frozen by its digest, and the target's
``execution_context.candidate_sha256`` is set to that digest, so the run
exercises the identity check instead of skipping it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from multivac_rsi.evaluation_runtime import evaluation_adapter_from_config  # noqa: E402
from multivac_rsi.monitor import payload_digest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="the adapter smoke configuration")
    parser.add_argument("--run-dir", required=True, help="a writable directory for this run")
    parser.add_argument("--receipt", required=True, help="where to write the smoke receipt")
    arguments = parser.parse_args()

    config = json.loads(Path(arguments.config).read_text(encoding="utf-8"))
    evaluation = config["evaluation"]
    target = dict(evaluation["target"])
    run_dir = Path(arguments.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    candidate = run_dir / "candidate.json"
    candidate.write_text(json.dumps(evaluation["candidate"], indent=1) + "\n", encoding="utf-8")
    digest = payload_digest(kind="code", answers={}, path=candidate)
    target["execution_context"] = {**dict(target.get("execution_context") or {}),
                                   "candidate_sha256": digest}

    # By name through the registry, the way a run configuration reaches an
    # evaluator -- not by importing the class.
    adapter = evaluation_adapter_from_config(target)
    started = time.monotonic()
    receipt = {"adapter": adapter.name, "kind": "evaluation",
               "fingerprint": adapter.evaluator_fingerprint,
               "candidate_sha256": digest,
               "driven_on": {"through_platform_lease_path": False,
                             "platform_lease_id_present": bool(os.environ.get("RSI_LEASE_ID")),
                             "scheduler_pod": bool(os.environ.get("KUBEBRAIN_WORKER_NAME")),
                             "image_interpreter": sys.executable}}
    try:
        result = adapter.score(candidate, target, run_dir=run_dir / "score")
    except Exception as error:  # the failure is the result, and it is reported
        receipt.update(ok=False, error=f"{type(error).__name__}: {error}",
                       wall_s=round(time.monotonic() - started, 3))
        Path(arguments.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                           encoding="utf-8")
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 1
    body_path = run_dir / "score" / "receipt.json"
    receipt.update(ok=True, wall_s=round(time.monotonic() - started, 3),
                   evaluator_fingerprint=result.evaluator_fingerprint,
                   model_fingerprint=result.model_fingerprint,
                   metrics=dict(result.metrics),
                   receipt_body=json.loads(body_path.read_text(encoding="utf-8"))
                   if body_path.is_file() else None)
    Path(arguments.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
