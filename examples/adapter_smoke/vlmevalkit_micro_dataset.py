"""Generate a tiny, deterministic offline VLMEvalKit CustomMCQDataset TSV.

Uses only the Python standard library (``struct`` + ``zlib``) to encode valid
64x64 RGB PNG images as base64 in the ``image`` column that VLMEvalKit's
``CustomMCQDataset`` (``vlmeval/dataset/image_mcq.py``) loads offline from
``$LMUData/<dataset>.tsv`` with zero network access.

Usage::

    python3 examples/adapter_smoke/vlmevalkit_micro_dataset.py --out-dir /path/to/lmudata
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
import struct
import zlib

DATASET_NAME = "VLMColorMicro_v1"

#: Deterministic 4-item multimodal MCQ micro-split (solid 64x64 colored PNGs).
ITEMS = (
    {
        "index": 0,
        "rgb": (220, 20, 20),
        "question": "What is the dominant color shown in this image?",
        "A": "Red",
        "B": "Blue",
        "C": "Green",
        "D": "Yellow",
        "answer": "A",
        "category": "color_recognition",
    },
    {
        "index": 1,
        "rgb": (20, 60, 220),
        "question": "What is the dominant color shown in this image?",
        "A": "Red",
        "B": "Blue",
        "C": "Green",
        "D": "Yellow",
        "answer": "B",
        "category": "color_recognition",
    },
    {
        "index": 2,
        "rgb": (20, 180, 40),
        "question": "What is the dominant color shown in this image?",
        "A": "Red",
        "B": "Blue",
        "C": "Green",
        "D": "Yellow",
        "answer": "C",
        "category": "color_recognition",
    },
    {
        "index": 3,
        "rgb": (235, 215, 20),
        "question": "What is the dominant color shown in this image?",
        "A": "Red",
        "B": "Blue",
        "C": "Green",
        "D": "Yellow",
        "answer": "D",
        "category": "color_recognition",
    },
)


def encode_solid_png(rgb: tuple[int, int, int], *, width: int = 64, height: int = 64) -> bytes:
    """Return a deterministic 8-bit RGB PNG filled with ``rgb``."""
    r, g, b = rgb
    row = b"\x00" + bytes((r, g, b)) * width
    raw = row * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(raw, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def write_micro_dataset(out_dir: Path, *, dataset_name: str = DATASET_NAME) -> Path:
    """Write ``<out_dir>/<dataset_name>.tsv`` and return its path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tsv_path = out / f"{dataset_name}.tsv"
    fieldnames = ["index", "image", "question", "A", "B", "C", "D", "answer", "category"]
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for item in ITEMS:
            png_b64 = base64.b64encode(encode_solid_png(item["rgb"])).decode("ascii")
            writer.writerow({
                "index": item["index"],
                "image": png_b64,
                "question": item["question"],
                "A": item["A"],
                "B": item["B"],
                "C": item["C"],
                "D": item["D"],
                "answer": item["answer"],
                "category": item["category"],
            })
    return tsv_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    args = parser.parse_args()
    tsv_path = write_micro_dataset(args.out_dir, dataset_name=args.dataset_name)
    print(json.dumps({"dataset": args.dataset_name, "tsv": str(tsv_path), "rows": len(ITEMS)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
