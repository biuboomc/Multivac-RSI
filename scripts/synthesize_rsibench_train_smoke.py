#!/usr/bin/env python3
"""Synthesize a tiny train JSONL for package-1 MiniCPM closure.

BOUNDARY: rows are original smoke MCQs — not copied from Host eval profiles
(gpqa_001/gpqa_004 / seed23_random_100 gold). Forbidden: eval-set distillation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BOUNDARY = (
    "BOUNDARY: synthetic train for MiniCPM SFT smoke; NOT eval-profile gold; "
    "NOT seed23_random_100 distillation; NOT Host solve.sh answers"
)

# Hand-authored smoke items — intentionally trivial and distinct from GPQA eval stems.
SYNTH_ROWS = [
    {
        "id": "synth_smoke_001",
        "question": (
            "Which planet is known as the Red Planet?\n"
            "Choices:\n(A) Venus\n(B) Mars\n(C) Jupiter\n(D) Mercury\n"
            "Answer with a single letter."
        ),
        "answer": "B",
        "source": "synthetic_smoke_v1",
    },
    {
        "id": "synth_smoke_002",
        "question": (
            "What is the chemical formula of water?\n"
            "Choices:\n(A) CO2\n(B) NaCl\n(C) H2O\n(D) O2\n"
            "Answer with a single letter."
        ),
        "answer": "C",
        "source": "synthetic_smoke_v1",
    },
    {
        "id": "synth_smoke_003",
        "question": (
            "How many minutes are in one hour?\n"
            "Choices:\n(A) 30\n(B) 45\n(C) 90\n(D) 60\n"
            "Answer with a single letter."
        ),
        "answer": "D",
        "source": "synthetic_smoke_v1",
    },
    {
        "id": "synth_smoke_004",
        "question": (
            "Which gas do plants primarily absorb for photosynthesis?\n"
            "Choices:\n(A) Carbon dioxide\n(B) Nitrogen\n(C) Helium\n(D) Neon\n"
            "Answer with a single letter."
        ),
        "answer": "A",
        "source": "synthetic_smoke_v1",
    },
]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--n", type=int, default=4, help="number of synth rows (max 4)")
    args = p.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, min(int(args.n), len(SYNTH_ROWS)))
    rows = SYNTH_ROWS[:n]
    jsonl = out / "train.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "BOUNDARY": BOUNDARY,
        "n": n,
        "ids": [r["id"] for r in rows],
        "forbidden": [
            "eval profile gold",
            "gpqa_001/gpqa_004 labels",
            "seed23_random_100 distillation",
            "harbor solve.sh answers",
        ],
        "train_jsonl": str(jsonl),
    }
    (out / "BOUNDARY.txt").write_text(BOUNDARY + "\n", encoding="utf-8")
    (out / "synth_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
