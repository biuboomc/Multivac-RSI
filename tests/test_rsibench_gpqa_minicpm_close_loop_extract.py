"""Unit tests for MiniCPM close-loop letter extraction (no GPU / no serve)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "rsibench_gpqa_minicpm_close_loop.py"


def _load():
    spec = importlib.util.spec_from_file_location("close_loop_minicpm", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_letter_prefers_final():
    mod = _load()
    text = "Long reasoning mentioning B and C.\nFINAL: A\n"
    assert mod._extract_letter(text) == "A"


def test_extract_letter_final_inline():
    mod = _load()
    assert mod._extract_letter("I choose FINAL: D as the answer.") == "D"


def test_extract_letter_answer_fallback():
    mod = _load()
    assert mod._extract_letter("After thought,\nAnswer: C") == "C"


def test_extract_letter_trailing_standalone():
    mod = _load()
    assert mod._extract_letter("Because of X.\nB") == "B"


def test_extract_letter_empty():
    mod = _load()
    assert mod._extract_letter("") is None
    assert mod._extract_letter("no letter here") is None


def test_build_infer_prompt_requires_final():
    mod = _load()
    p = mod._build_infer_prompt("Q?")
    assert "FINAL: X" in p
    assert "A, B, C, or D" in p
