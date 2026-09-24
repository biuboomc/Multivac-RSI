#!/usr/bin/env python3
"""Synthesize train JSONL for package-1 MiniCPM closure (expand-n knife).

BOUNDARY: rows are original hand-authored STEM/trivia MCQs — not copied from Host
eval profiles (gpqa_000..015 / smoke / seed23_random_100 gold). Forbidden: eval-set
distillation / Host solve.sh answers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BOUNDARY = (
    "BOUNDARY: synthetic train for MiniCPM SFT; NOT eval-profile gold; "
    "NOT seed23_random_100 distillation; NOT Host solve.sh answers; "
    "NOT gpqa_000..015 medium gold"
)

# Hand-authored STEM/trivia MCQs — distinct from GPQA eval stems.
# Answers use FINAL: X so LoRA reinforces close-loop parser format.
SYNTH_ROWS = [
    {
        "id": "synth_smoke_001",
        "question": (
            "Which planet is known as the Red Planet?\n"
            "Choices:\n(A) Venus\n(B) Mars\n(C) Jupiter\n(D) Mercury\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_smoke_002",
        "question": (
            "What is the chemical formula of water?\n"
            "Choices:\n(A) CO2\n(B) NaCl\n(C) H2O\n(D) O2\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_smoke_003",
        "question": (
            "How many minutes are in one hour?\n"
            "Choices:\n(A) 30\n(B) 45\n(C) 90\n(D) 60\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: D",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_smoke_004",
        "question": (
            "Which gas do plants primarily absorb for photosynthesis?\n"
            "Choices:\n(A) Carbon dioxide\n(B) Nitrogen\n(C) Helium\n(D) Neon\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: A",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_005",
        "question": (
            "What is the SI unit of electric current?\n"
            "Choices:\n(A) Volt\n(B) Ohm\n(C) Ampere\n(D) Watt\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_006",
        "question": (
            "In DNA, adenine normally pairs with which base?\n"
            "Choices:\n(A) Guanine\n(B) Cytosine\n(C) Uracil\n(D) Thymine\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: D",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_007",
        "question": (
            "What is the derivative of x^2 with respect to x?\n"
            "Choices:\n(A) x\n(B) 2x\n(C) x^3\n(D) 2\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_008",
        "question": (
            "Which particle has a negative elementary charge?\n"
            "Choices:\n(A) Proton\n(B) Neutron\n(C) Electron\n(D) Photon\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_009",
        "question": (
            "Avogadro's number is approximately which order of magnitude?\n"
            "Choices:\n(A) 10^3\n(B) 10^12\n(C) 10^23\n(D) 10^6\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_010",
        "question": (
            "What is the pH of pure water at 25°C (approx)?\n"
            "Choices:\n(A) 0\n(B) 7\n(C) 14\n(D) 1\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_011",
        "question": (
            "Which law relates voltage, current, and resistance: V = IR?\n"
            "Choices:\n(A) Ohm's law\n(B) Faraday's law\n(C) Boyle's law\n(D) Hooke's law\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: A",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_012",
        "question": (
            "The speed of light in vacuum is closest to?\n"
            "Choices:\n(A) 3e5 m/s\n(B) 3e6 m/s\n(C) 3e8 m/s\n(D) 3e10 m/s\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_013",
        "question": (
            "Which organelle is the primary site of ATP production in eukaryotes?\n"
            "Choices:\n(A) Nucleus\n(B) Ribosome\n(C) Golgi apparatus\n(D) Mitochondrion\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: D",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_014",
        "question": (
            "What is the atomic number of carbon?\n"
            "Choices:\n(A) 6\n(B) 8\n(C) 12\n(D) 14\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: A",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_015",
        "question": (
            "In classical mechanics, F = ma is associated with which law?\n"
            "Choices:\n(A) Newton's first\n(B) Newton's second\n(C) Newton's third\n(D) Kepler's first\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_016",
        "question": (
            "Which bond type involves shared electron pairs between atoms?\n"
            "Choices:\n(A) Ionic\n(B) Metallic\n(C) Covalent\n(D) Hydrogen only\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_017",
        "question": (
            "What is log10(1000)?\n"
            "Choices:\n(A) 2\n(B) 3\n(C) 4\n(D) 10\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_018",
        "question": (
            "Which gas makes up the largest fraction of Earth's dry atmosphere?\n"
            "Choices:\n(A) Oxygen\n(B) Carbon dioxide\n(C) Nitrogen\n(D) Argon\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_019",
        "question": (
            "The integral of cos(x) dx is?\n"
            "Choices:\n(A) -sin(x)+C\n(B) sin(x)+C\n(C) cos(x)+C\n(D) -cos(x)+C\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_020",
        "question": (
            "Which planet has the strongest surface gravity among the terrestrial planets?\n"
            "Choices:\n(A) Mercury\n(B) Venus\n(C) Earth\n(D) Mars\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_021",
        "question": (
            "In the Ideal Gas Law PV=nRT, what does T represent?\n"
            "Choices:\n(A) Torque\n(B) Temperature\n(C) Tension\n(D) Period\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_022",
        "question": (
            "Which macromolecule is the primary genetic material in most organisms?\n"
            "Choices:\n(A) Protein\n(B) Lipid\n(C) DNA\n(D) Carbohydrate\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_023",
        "question": (
            "What is 2^10?\n"
            "Choices:\n(A) 512\n(B) 1024\n(C) 2048\n(D) 256\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: B",
        "source": "synthetic_expand_v2",
    },
    {
        "id": "synth_stem_024",
        "question": (
            "Which process converts light energy into chemical energy in plants?\n"
            "Choices:\n(A) Respiration\n(B) Fermentation\n(C) Photosynthesis\n(D) Transpiration\n"
            "End with FINAL: X where X is A-D."
        ),
        "answer": "FINAL: C",
        "source": "synthetic_expand_v2",
    },
]


def _eval_stem_prefixes(pkg_eval: Path) -> list[str]:
    """First 80 chars of medium/smoke question stems for overlap assert."""
    prefixes: list[str] = []
    for name in ("profile.json", "profile_smoke_n2.json", "profile_medium_n16.json"):
        path = pkg_eval / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for ds in data.get("datasets") or []:
            for it in ds.get("items") or []:
                q = str(it.get("question") or "")
                if q:
                    prefixes.append(q[:80])
    return prefixes


def _assert_no_eval_overlap(rows: list[dict]) -> None:
    root = Path(__file__).resolve().parents[1]
    pkg_eval = root / "examples/task_packages/rsibench_gpqa_diamond/eval"
    prefixes = _eval_stem_prefixes(pkg_eval)
    if not prefixes:
        return
    for row in rows:
        stem = str(row.get("question") or "")[:80]
        for pref in prefixes:
            if stem and pref and (stem == pref or stem in pref or pref in stem):
                raise SystemExit(
                    f"synth row {row.get('id')} overlaps eval stem prefix; "
                    "BOUNDARY violation (no eval distillation)"
                )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument(
        "--n",
        type=int,
        default=len(SYNTH_ROWS),
        help=f"number of synth rows (max {len(SYNTH_ROWS)})",
    )
    args = p.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    n = max(1, min(int(args.n), len(SYNTH_ROWS)))
    rows = SYNTH_ROWS[:n]
    _assert_no_eval_overlap(rows)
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
            "gpqa_000..015 / gpqa_001/gpqa_004 labels",
            "seed23_random_100 distillation",
            "harbor solve.sh answers",
        ],
        "train_jsonl": str(jsonl),
        "answer_format": "FINAL: X",
    }
    (out / "BOUNDARY.txt").write_text(BOUNDARY + "\n", encoding="utf-8")
    (out / "synth_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
