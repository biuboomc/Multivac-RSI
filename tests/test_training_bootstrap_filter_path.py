"""The executor itself, run as a program: what the training command ends up seeing.

The sequence-length filter rebinds the dataset path when it dropped rows, and
every way the command can learn that path has to agree. The recipe JSON is one
of them; the environment is the other, and for a while it was built from the
bindings as they stood *before* the filter ran -- so an adapter that passes its
dataset through the environment would have trained on the rows the filter
dropped while the note beside it said ``rebound``. That is not visible in a
source reading of the bootstrap, so this runs it.

No lease and no /job: the executor resolves every logical path relative to the
request's own directory, so a temporary tree shaped like ``<root>/training`` is
the whole environment it needs.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from multivac_rsi.training import TRAINING_BOOTSTRAP

#: A tokenizer for the pre-scan: one token per character. See
#: ``tests/test_training_length_filter.py`` for the same stub's longer form.
STUB = '''
class _Tokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": list(range(len(str(text))))}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        return list(range(sum(len(str(m.get("content"))) for m in messages)))


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()


class AutoProcessor:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()
'''

#: What the training command records: the dataset path as the environment gives
#: it, and as the prepared recipe gives it. Written into the output directory,
#: which it creates, because nothing before it does.
COMMAND = ('import json,os,pathlib,sys\n'
           'out=pathlib.Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)\n'
           'recipe=json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))\n'
           'out.joinpath("seen.json").write_text(json.dumps('
           '{"env":os.environ["RSI_DATASET"],"recipe":recipe["dataset_name"]}),encoding="utf-8")\n')


def identity(path: Path) -> str:
    """The executor's own input digest, written a second time on purpose.

    A test that asked the executor for this number could not notice it
    changing. The algorithm is the one in ``TRAINING_BOOTSTRAP``: for a
    directory, each file's relative path length-prefixed and then its bytes, in
    sorted order.
    """
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file()) if path.is_dir() else [path]
    for item in files:
        if path.is_dir():
            relative = item.relative_to(path).as_posix().encode()
            digest.update(len(relative).to_bytes(4, "big") + relative)
        digest.update(item.read_bytes())
    return digest.hexdigest()


def reference(path: Path) -> dict:
    return {"id": path.name, "sha256": identity(path), "size_bytes": 1, "is_dir": path.is_dir()}


def run_bootstrap(tmp_path, rows, *, max_length, fraction):
    root = tmp_path / "training"
    inputs = root / "inputs"
    (inputs / "model").mkdir(parents=True)
    (inputs / "model" / "config.json").write_text("{}", encoding="utf-8")
    (inputs / "data").mkdir()
    (inputs / "data" / "train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    stub = inputs / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    recipe = inputs / "recipe"
    recipe.write_text(json.dumps({"dataset_name": "{input:data}"}), encoding="utf-8")

    plan = {
        "schema_version": "multivac_rsi.training_plan.v3", "adapter": "probe", "algorithm": "sft",
        "inputs": {name: reference(inputs / name) for name in ("model", "data", "stub")},
        "command": [sys.executable, "-c", COMMAND, "{output}", "{config:recipe}"],
        "lease": {}, "json_inputs": ["recipe"], "python": sys.executable,
        "env": {"PYTHONPATH": "{input:stub}", "RSI_DATASET": "{input:data}"},
        "dependencies": {}, "metadata": {}, "output_subdir": "",
        "executor_sha256": "", "input_paths": {}, "output_path": "/job/training/output",
        "output_type": "directory",
        "length_filter": {"dataset_input": "data", "tokenizer_input": "model",
                          "max_length": max_length, "text_field": "text",
                          "max_dropped_fraction": fraction},
    }
    plan["inputs"]["recipe"] = reference(recipe)
    (root / "request.json").write_text(json.dumps(plan), encoding="utf-8")
    completed = subprocess.run([sys.executable, "-c", TRAINING_BOOTSTRAP,
                                str(root / "request.json")], capture_output=True, text=True)
    seen_path = root / "output" / "seen.json"
    seen = json.loads(seen_path.read_text(encoding="utf-8")) if seen_path.is_file() else None
    note_path = root / "length_filter.json"
    note = json.loads(note_path.read_text(encoding="utf-8")) if note_path.is_file() else None
    return completed, seen, note, root


SHORT = {"text": "ab"}
LONG = {"text": "x" * 500}


def test_both_ways_the_command_learns_the_dataset_agree_after_a_drop(tmp_path):
    """The environment and the recipe name the same directory: the filtered one."""
    completed, seen, note, root = run_bootstrap(
        tmp_path, [SHORT, SHORT, SHORT, LONG], max_length=8, fraction=0.9)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert note["dropped_over_length"]["count"] == 1 and note["rebound"] is True
    filtered = str(root / "filtered")
    assert seen["recipe"] == filtered
    # The finding this test exists for: before the fix this was the unfiltered
    # input directory while the recipe pointed at the filtered copy.
    assert seen["env"] == filtered
    assert seen["env"] == seen["recipe"]


def test_nothing_dropped_leaves_both_on_the_verified_input(tmp_path):
    """No copy is written, so what trains is the input whose identity was checked."""
    completed, seen, note, root = run_bootstrap(
        tmp_path, [SHORT, SHORT], max_length=64, fraction=0.0)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert note["dropped_over_length"]["count"] == 0 and note["rebound"] is False
    original = str(root / "inputs" / "data")
    assert seen["env"] == original and seen["recipe"] == original
    assert not (root / "filtered").exists()


def test_the_note_is_written_where_the_service_fetches_it(tmp_path):
    """/job/training/length_filter.json, which is what _length_filter_note asks the lease for."""
    from multivac_rsi.training import _FILTER_NOTE, _FILTERED_DIR

    completed, _, note, root = run_bootstrap(tmp_path, [SHORT], max_length=64, fraction=0.0)
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert note is not None
    assert _FILTER_NOTE == "/job/training/length_filter.json"
    assert _FILTERED_DIR == "/job/training/filtered"
    # One spelling: the module's constants are substituted into the executor
    # rather than written again inside it.
    assert json.dumps(_FILTER_NOTE) in TRAINING_BOOTSTRAP
    assert json.dumps(_FILTERED_DIR) in TRAINING_BOOTSTRAP


def test_a_dataset_over_the_threshold_stops_before_the_command_runs(tmp_path):
    """The command never ran, so nothing trained on a shrunken set."""
    completed, seen, note, _ = run_bootstrap(
        tmp_path, [SHORT, LONG], max_length=8, fraction=0.0)
    assert completed.returncode != 0
    assert "does not fit the configured sequence length" in completed.stderr
    assert seen is None
    assert note["dropped_over_length"]["count"] == 1
