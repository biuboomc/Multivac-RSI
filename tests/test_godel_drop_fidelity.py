"""Semantic cases where the historical set-F1 / shortened prompt was incorrect."""
import gzip
import json

import pytest
pytest.importorskip("numpy", reason="requires the declared godel optional dependencies")
pytest.importorskip("scipy", reason="requires the declared godel optional dependencies")

from multivac_rsi_evals_solvers.godel_eval import _f1, drop_rows


@pytest.mark.parametrize("prediction,gold,expected", [
    ("5.0", ["5"], 1.0),
    ("Alice scored 6", ["Alice scored 5"], 0.0),
    ("red-blue", ["red blue"], 1.0),
    ("The U.S.", ["US"], 1.0),
])
def test_drop_preserves_upstream_numeric_and_punctuation_rules(prediction, gold, expected):
    assert _f1(prediction, gold) == expected


def test_drop_uses_exact_upstream_demonstration_and_excludes_endpoints(tmp_path):
    path = tmp_path / "drop.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for index in range(930):
            stream.write(json.dumps({"context": f"ROW{index}", "ref_text": "x|y"}) + "\n")
    validation = list(drop_rows(path, split="validation"))
    test = list(drop_rows(path, split="test"))
    assert len(validation) == 128 and len(test) == 800
    prompts = [p for p, _ in validation + test]
    assert all("Answer: 2.3" in p for p in prompts)
    assert all("How many more people, in terms of percentage" in p for p in prompts)
    assert len(set(prompts)) == 928
    assert all(not p.endswith("ROW0") and not p.endswith("ROW929") for p in prompts)


def test_invalid_split_does_not_silently_select_test(tmp_path):
    with pytest.raises(ValueError):
        list(drop_rows(tmp_path / "missing.gz", split="wrong"))
