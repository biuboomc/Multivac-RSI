"""Samples that do not fit the trainer's sequence length are dropped, not truncated.

A trainer handed a sample longer than its sequence length truncates it, and
truncation removes the end of the sequence, which is the part being learned.
Nothing reports it: the loss on a truncated prefix looks like a loss. The
OSWorld weights lane made this concrete -- its recipe carried ``max_length``
4096 while one 1920x1080 screenshot alone is 2042 tokens and a step sends four
of them -- so the executor now measures every row before the trainer starts.

The filter runs in the unit because that is where the tokenizer, the chat
template and the image processor are. These tests run the real program with a
stub ``transformers`` on ``PYTHONPATH``: a stub whose image cost is the
measured 2042 tokens per screenshot, so a row measured without the processor
is visibly short rather than plausibly short.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rsiplat.compute.lease import LeaseSpec, Role
from rsiplat.candidate import ArtifactRef
from rsiplat.config_snapshot import thaw_json
from rsiplat.training import LENGTH_FILTER_SOURCE, TRAINING_BOOTSTRAP, TrainingPlan

#: One token per character for text, and the measured cost of one 1920x1080
#: screenshot for an image part. Stands in for a checkpoint's tokenizer so the
#: program under test is the real one.
STUB = '''
IMAGE_TOKENS = 2042


def _text_of(content):
    if isinstance(content, list):
        return sum(len(str(part.get("text", ""))) for part in content if isinstance(part, dict))
    return len(str(content))


def _images_of(messages):
    total = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and str(part.get("type", "")).startswith("image"):
                    total += 1
    return total


class _Tokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": list(range(len(str(text))))}

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        return list(range(sum(_text_of(m.get("content")) for m in messages)))


class _Processor:
    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False):
        text = sum(_text_of(m.get("content")) for m in messages)
        return {"input_ids": [list(range(text + IMAGE_TOKENS * _images_of(messages)))]}


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()


class AutoProcessor:
    @staticmethod
    def from_pretrained(path):
        return _Processor()
'''


def run_filter(tmp_path, rows, *, max_length, fraction=0.0, text_field="text"):
    """The real filter program, on these rows, with the stub tokenizer."""
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir(exist_ok=True)
    (dataset / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    filtered = tmp_path / "filtered"
    note = tmp_path / "length_filter.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": max_length,
            "text_field": text_field, "max_dropped_fraction": fraction}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    body = json.loads(note.read_text(encoding="utf-8")) if note.exists() else None
    # The copy carries the input file's own name, because the dataset's split
    # structure is the dataset's: these rows went in as train.jsonl and come
    # back as train.jsonl, not folded into one file with everything else.
    copy = filtered / "train.jsonl"
    kept = [json.loads(line) for line in copy.read_text(encoding="utf-8").splitlines()
            if line.strip()] if copy.exists() else None
    return completed, body, kept


# --------------------------------------------------------------- the measurement
def test_a_row_that_fits_is_kept_and_nothing_is_rewritten(tmp_path):
    """Nothing dropped: the trainer reads the verified input itself."""
    completed, body, kept = run_filter(tmp_path, [{"text": "x" * 100}], max_length=4096)
    assert completed.returncode == 0, completed.stderr
    assert body["samples"] == 1 and body["kept"] == 1
    assert body["dropped_over_length"]["count"] == 0
    assert body["rebound"] is False
    assert kept is None
    assert "filtered_path" not in body


def test_an_image_row_is_measured_with_the_processor(tmp_path):
    """Four screenshots are 8168 tokens, which no text-only count would see."""
    messages = [{"role": "user", "content": [{"type": "text", "text": "go"},
                                             *({"type": "image", "image": "/s%d.png" % index}
                                               for index in range(4))]}]
    completed, body, _ = run_filter(tmp_path, [{"messages": messages}], max_length=65536)
    assert completed.returncode == 0, completed.stderr
    assert body["longest_sample_tokens"] == 2 + 4 * 2042
    # The number the old recipe carried.
    assert body["longest_sample_tokens"] > 4096


def test_the_same_image_row_is_dropped_at_the_length_the_recipe_used_to_carry(tmp_path):
    messages = [{"role": "user", "content": [{"type": "image", "image": "/s.png"}] * 4}]
    completed, body, _ = run_filter(tmp_path, [{"messages": messages}, {"text": "ok"}],
                                    max_length=4096, fraction=0.5)
    assert completed.returncode == 0, completed.stderr
    assert body["dropped_over_length"]["count"] == 1
    assert body["dropped_over_length"]["longest_dropped_tokens"] == 4 * 2042
    assert body["kept"] == 1


def test_a_multi_turn_row_is_measured_over_every_turn(tmp_path):
    """Not the last turn: the trainer tokenizes the whole conversation."""
    turns = [{"role": "user", "content": "a" * 50}, {"role": "assistant", "content": "b" * 70},
             {"role": "user", "content": "c" * 30}, {"role": "assistant", "content": "d" * 10}]
    completed, body, _ = run_filter(tmp_path, [{"messages": turns}], max_length=4096)
    assert completed.returncode == 0, completed.stderr
    assert body["longest_sample_tokens"] == 160


def test_a_prompt_and_completion_row_counts_both(tmp_path):
    completed, body, _ = run_filter(
        tmp_path, [{"prompt": "p" * 30, "completion": "c" * 12}], max_length=4096)
    assert completed.returncode == 0, completed.stderr
    assert body["longest_sample_tokens"] == 42


def test_the_text_column_the_recipe_names_is_the_one_measured(tmp_path):
    completed, body, _ = run_filter(tmp_path, [{"body": "x" * 77}], max_length=4096,
                                    text_field="body")
    assert completed.returncode == 0, completed.stderr
    assert body["longest_sample_tokens"] == 77


def test_a_row_of_no_recognized_shape_is_refused(tmp_path):
    completed, _, _ = run_filter(tmp_path, [{"whatever": 1}], max_length=4096)
    assert completed.returncode != 0
    assert "none of the shapes" in completed.stderr


# ------------------------------------------------------------------ the dropping
def test_the_kept_rows_are_written_whole_and_in_order(tmp_path):
    rows = [{"text": "a" * 10}, {"text": "b" * 9000}, {"text": "c" * 20}, {"text": "d" * 30}]
    completed, body, kept = run_filter(tmp_path, rows, max_length=4096, fraction=0.5)
    assert completed.returncode == 0, completed.stderr
    assert kept == [rows[0], rows[2], rows[3]]
    assert body["rebound"] is True
    assert body["filtered_sha256"]
    assert body["dropped_over_length"]["rows"] == [{"file": "train.jsonl", "row": 1,
                                                    "tokens": 9000}]


def test_the_source_dataset_is_never_modified(tmp_path):
    """The verified input keeps its bytes, so its identity check still holds."""
    import hashlib

    rows = [{"text": "a" * 10}, {"text": "b" * 9000}]
    completed, body, _ = run_filter(tmp_path, rows, max_length=4096, fraction=0.9)
    assert completed.returncode == 0, completed.stderr
    source = tmp_path / "data" / "train.jsonl"
    after = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    assert after == rows
    # Something was dropped, so a filtered copy exists and is a different file.
    assert body["rebound"] is True
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert body["filtered_sha256"] != digest


# ----------------------------------------------------------------- the threshold
def test_one_drop_refuses_the_job_at_the_default_threshold(tmp_path):
    """Zero is the default: a recipe whose length comes from the evaluation has nothing to drop."""
    completed, body, _ = run_filter(tmp_path, [{"text": "a" * 10}, {"text": "b" * 9000}],
                                    max_length=4096)
    assert completed.returncode != 0
    assert "above the configured max_dropped_fraction" in completed.stderr
    assert "truncation removes the end of the sequence" in completed.stderr
    # Written before the refusal: the count is what explains it.
    assert body["dropped_over_length"]["count"] == 1
    assert body["samples"] == 2


def test_a_configured_threshold_allows_that_fraction(tmp_path):
    rows = [{"text": "a" * 10}] * 3 + [{"text": "b" * 9000}]
    completed, body, _ = run_filter(tmp_path, rows, max_length=4096, fraction=0.25)
    assert completed.returncode == 0, completed.stderr
    assert body["dropped_over_length"]["fraction"] == 0.25


def test_just_over_the_threshold_refuses(tmp_path):
    rows = [{"text": "a" * 10}, {"text": "b" * 9000}, {"text": "c" * 9000}]
    completed, _, _ = run_filter(tmp_path, rows, max_length=4096, fraction=0.5)
    assert completed.returncode != 0


def test_a_wholly_over_length_dataset_refuses_whatever_the_threshold(tmp_path):
    completed, _, _ = run_filter(tmp_path, [{"text": "b" * 9000}], max_length=4096, fraction=1.0)
    assert completed.returncode != 0
    assert "every sample was dropped" in completed.stderr


def test_an_empty_dataset_directory_is_refused(tmp_path):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    (tmp_path / "data").mkdir()
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(tmp_path / "data"),
         str(tmp_path / "filtered"), str(tmp_path / "note.json"), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode != 0
    assert "no .jsonl or .json file" in completed.stderr


# ------------------------------------------------------------- the plan's declaration
def lease():
    return LeaseSpec(role=Role.TRAIN, image="registry.example/trl@sha256:" + "a" * 64,
                     gpu=1, cpu=8, mem_gb=128, disk_gb=120, timeout_s=3600)


def refs():
    return {"model": ArtifactRef(id="m", sha256="b" * 64, size_bytes=1, is_dir=True),
            "data": ArtifactRef(id="d", sha256="c" * 64, size_bytes=1, is_dir=True)}


def plan(**overrides):
    return TrainingPlan("trl", "sft", refs(), ("python3", "-c", "pass"), lease(), **overrides)


SPEC = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 65536,
        "text_field": "text", "max_dropped_fraction": 0.0}


def test_a_plan_without_a_filter_is_unchanged():
    """Every adapter that does not declare one: nothing is measured, nothing runs."""
    assert plan().length_filter is None
    assert "length_filter" in plan().to_dict()
    assert plan().to_dict()["length_filter"] is None


def test_a_declared_filter_round_trips():
    one = plan(length_filter=SPEC)
    assert thaw_json(one.length_filter) == SPEC
    again = TrainingPlan.from_dict(one.to_dict())
    assert thaw_json(again.length_filter) == SPEC
    assert again.sha256 == one.sha256


def test_a_retained_plan_from_before_the_filter_still_reads():
    """The optional key: what refuses such a plan is its executor digest, not its shape."""
    body = plan().to_dict()
    del body["length_filter"]
    assert TrainingPlan.from_dict(body).length_filter is None


def test_the_filter_must_name_declared_directory_inputs():
    with pytest.raises(ValueError, match="declared directory inputs"):
        plan(length_filter={**SPEC, "dataset_input": "nowhere"})


def test_the_filter_rejects_an_unknown_key():
    with pytest.raises(ValueError, match="length_filter takes"):
        plan(length_filter={**SPEC, "truncate": True})


def test_the_filter_needs_a_positive_length():
    with pytest.raises(ValueError, match="max_length must be a positive integer"):
        plan(length_filter={**SPEC, "max_length": 0})


def test_the_threshold_is_a_fraction():
    with pytest.raises(ValueError, match="max_dropped_fraction is a fraction"):
        plan(length_filter={**SPEC, "max_dropped_fraction": 1.5})


def test_an_input_cannot_be_bound_over_the_filters_own_paths():
    """The filtered copy and the note are the executor's, like request.json."""
    with pytest.raises(ValueError, match="overlap each other or executor control files"):
        plan(input_paths={"data": "/job/training/filtered"})


def test_the_executor_carries_the_filter_program():
    """One program, hashed once: the bootstrap that runs is the one with the filter in it."""
    import hashlib

    assert "filter_source=''" not in TRAINING_BOOTSTRAP
    assert "length filter" in TRAINING_BOOTSTRAP
    assert plan().executor_sha256 == hashlib.sha256(TRAINING_BOOTSTRAP.encode()).hexdigest()


# ------------------------------------ the threshold a configuration actually sets
def adapter_from(**fields):
    from rsiplat.training_runtime import training_adapter_from_config

    return training_adapter_from_config({
        "adapter": "trl", "version": "1.17.1",
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 60},
        **fields})


def test_a_configuration_can_set_the_drop_threshold():
    """A field on the adapter that the factory does not forward is not a setting.

    The dataclass gained max_dropped_fraction and the configuration factory did
    not, so a run that named it was refused outright as an unknown TRL
    configuration field -- and one that did not name it got the default with no
    way to say otherwise. The same shape of defect as a RunnerSettings field
    that no plugin constructor takes.
    """
    assert adapter_from().max_dropped_fraction == 0.0
    assert adapter_from(max_dropped_fraction=0.5).max_dropped_fraction == 0.5


def test_the_threshold_is_still_validated_through_the_factory():
    with pytest.raises(ValueError, match="fraction between 0 and 1"):
        adapter_from(max_dropped_fraction=2.0)


def test_an_unknown_field_is_still_refused():
    with pytest.raises(ValueError, match="unknown TRL configuration fields"):
        adapter_from(max_dropped_fractions=0.5)


def test_the_declared_filter_carries_the_configured_threshold(tmp_path):
    """End to end: the configuration's number reaches the plan the unit runs."""
    adapter = adapter_from(max_dropped_fraction=0.25)
    assert adapter._length_filter({"max_length": 65536})["max_dropped_fraction"] == 0.25
    assert adapter._length_filter({})is None


# ----------------- every configuration that names this adapter gets the filter
def _run_configs():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "examples"
    # Fragments too: a fragment can introduce the adapter, or the recipe's
    # sequence length, into a configuration that did not name either.
    return sorted([*(root / "run_configs").glob("*.json"),
                   *(root / "config_fragments").glob("*.json")])


def _trl_paths(training):
    """Every adapter a run may train through, where its name is ``trl``.

    ``adapter_config`` is the one a request gets by default.
    ``alternative_adapters`` are the others a request may name, and a run that
    permits one permits training through it, so each carries its own recipe and
    its own mutable fields. A check that read only the default missed
    ``val_gpqa_two_training_libraries``, whose default is llamafactory and
    whose alternative is trl at ``max_length`` 512 -- and that alternative is
    also the one place a committed configuration lets the Agent rewrite
    ``/max_length`` itself.

    Each entry is ``(where, adapter_config, recipe, mutable_fields)``. An
    alternative that states no recipe or no mutable fields inherits the
    block's, the way a request that names it does.
    """
    out = []
    default = training.get("adapter_config")
    if isinstance(default, dict) and default.get("adapter") == "trl":
        out.append(("adapter_config", default,
                    training.get("recipe") or {},
                    tuple(training.get("mutable_fields") or ())))
    for index, entry in enumerate(training.get("alternative_adapters") or []):
        if not isinstance(entry, dict):
            continue
        # The alternative wraps its adapter: {"adapter_config": ..., "recipe":
        # ..., "mutable_fields": ...}. A bare adapter configuration is accepted
        # too, so this does not go quiet if that shape ever appears.
        config = entry.get("adapter_config") if "adapter_config" in entry else entry
        if not isinstance(config, dict) or config.get("adapter") != "trl":
            continue
        recipe = entry.get("recipe")
        mutable = entry.get("mutable_fields")
        out.append(("alternative_adapters[%d]" % index, config,
                    (recipe if isinstance(recipe, dict) else training.get("recipe")) or {},
                    tuple((mutable if mutable is not None
                           else training.get("mutable_fields")) or ())))
    return out


def _trl_configs():
    """Every committed configuration that can train through the trl adapter."""
    import json

    out = []
    for path in _run_configs():
        body = json.loads(path.read_text(encoding="utf-8"))
        training = body.get("training")
        if not isinstance(training, dict):
            continue
        for where, config, recipe, mutable in _trl_paths(training):
            out.append((path, config, recipe, where, mutable))
    return out


def _adapter_for(config):
    """Built the way a run builds it: through the registered name, not the class."""
    from rsiplat.training_runtime import training_adapter_from_config

    lease = {**dict(config.get("lease") or {}),
             "image": "registry.example/trl@sha256:" + "a" * 64}
    return _as_adapter({**config, "lease": lease})


def _as_adapter(config):
    from rsiplat.training_runtime import training_adapter_from_config

    return training_adapter_from_config(config)


def test_there_are_trl_configurations_to_check():
    """So the parametrised tests below cannot pass by having nothing to run."""
    assert _trl_configs(), "no committed run configuration names the trl adapter"


@pytest.mark.parametrize("case", _trl_configs(),
                         ids=lambda case: case[0].stem + ":" + case[3])
def test_a_trl_configuration_gets_the_filter_from_its_own_recipe(case):
    """The registered name and the class are one path, which is what matters here.

    A configuration says ``"adapter": "trl"``. Nothing in it names
    ``TrlSftAdapter``: the name goes through
    ``rsiplat.training_runtime.trl_factory``, which constructs that class, so a
    filter declared by the class is a filter every such configuration gets.
    This asserts it on the committed configurations rather than on a
    constructed one, because the ones that matter are the ones a run will use.
    """
    path, config, recipe, where, _ = case
    adapter = _adapter_for(config)
    declared = adapter._length_filter(recipe)
    stated = recipe.get("max_length")
    if type(stated) is int and stated > 0:
        assert declared is not None, (
            "%s %s states max_length %d and would be trained with truncation"
            % (path.stem, where, stated))
        assert declared["max_length"] == stated
        assert declared["dataset_input"] == "data" and declared["tokenizer_input"] == "model"
    else:
        # No sequence length stated: SFTTrainer's own default applies and this
        # adapter does not guess at it. Recorded rather than passed over.
        assert declared is None


@pytest.mark.parametrize("case", _trl_configs(),
                         ids=lambda case: case[0].stem + ":" + case[3])
def test_what_a_trl_configuration_does_with_a_sample_that_does_not_fit(case):
    """Zero is a refusal, not a trim: a configuration that wants drops says so.

    At ``max_dropped_fraction`` 0.0 the executor writes the count and then
    fails the job, so nothing trains on a shrunken set and nothing is silently
    dropped either. A configuration that wants the drop to happen and the run
    to continue has to name a threshold above zero. This test states which of
    the two each committed configuration has chosen, so neither is chosen by
    default without someone seeing it.
    """
    path, config, recipe, where, mutable = case
    adapter = _adapter_for(config)
    threshold = adapter.max_dropped_fraction
    assert 0.0 <= threshold <= 1.0
    # The assertion, rather than a tautology about the word for it: a
    # configuration that inherits the default gets a refusal, and one that
    # names a threshold gets drops. Both are allowed; what is not allowed is a
    # configuration that names a threshold and does not get it.
    named = "max_dropped_fraction" in config
    assert (threshold != 0.0) == (named and float(config["max_dropped_fraction"]) != 0.0)
    if named:
        assert threshold == float(config["max_dropped_fraction"])
    # A configuration whose Agent may rewrite the sequence length moves this
    # bound with it. Recorded here, because it is the one case where the number
    # the filter measures against is not a fixed property of the run.
    if "/max_length" in mutable:
        assert type(recipe.get("max_length")) is int, (
            "%s %s lets the Agent change /max_length, so the base value has to be one"
            % (path.stem, where))


# ------------------------------------- a stated length that is not a length is refused
def test_a_recipe_whose_max_length_is_not_an_integer_is_refused():
    """65536.0 is a number in JSON and not a sequence length.

    Before this, such a recipe got no filter and no complaint: the samples went
    unmeasured and TRL truncated at its own default, which is exactly the state
    the filter exists to prevent -- reached by a configuration that looks as if
    it bounded its samples.
    """
    from rsiplat.training import TrainingInputError

    adapter = adapter_from()
    for value in (65536.0, "65536", 0, -1, True, None):
        with pytest.raises(TrainingInputError, match="must be a positive integer"):
            adapter._length_filter({"max_length": value})


def test_a_recipe_that_states_no_length_is_still_fine():
    """Absent is not the same as unusable: SFTTrainer's default applies."""
    assert adapter_from()._length_filter({}) is None
    assert adapter_from()._length_filter({"num_train_epochs": 1}) is None


# -------------------------------------------- the filtered copy keeps the splits apart
def test_a_dropped_row_does_not_fold_the_validation_file_into_training(tmp_path):
    """The defect this file would otherwise have introduced.

    ``datasets.load_dataset`` reads a directory and infers its splits from the
    files in it. A filtered copy that concatenated them would turn a dataset of
    train.jsonl and validation.jsonl into one train split holding the
    validation rows -- and only once something was dropped, so a run would
    train on its own held-out data the first time one sample was too long. A
    filter added so that nothing is truncated must not be the thing that does
    that.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(
        json.dumps({"text": "a" * 10}) + "\n" + json.dumps({"text": "b" * 9000}) + "\n",
        encoding="utf-8")
    (dataset / "validation.jsonl").write_text(
        json.dumps({"text": "v" * 12}) + "\n", encoding="utf-8")
    filtered = tmp_path / "filtered"
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.9}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    assert body["dropped_over_length"]["count"] == 1
    assert sorted(path.name for path in filtered.iterdir()) == ["train.jsonl", "validation.jsonl"]
    train = [json.loads(line) for line in
             (filtered / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    validation = [json.loads(line) for line in
                  (filtered / "validation.jsonl").read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    assert train == [{"text": "a" * 10}]
    assert validation == [{"text": "v" * 12}]
    assert body["files"] == {"train.jsonl": 1, "validation.jsonl": 1}
    assert body["filtered_files"] == {"train.jsonl": 1, "validation.jsonl": 1}


def test_a_file_the_filter_emptied_is_left_out_and_named(tmp_path):
    """An empty file loads as an empty split; the note says which went."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(json.dumps({"text": "a" * 10}) + "\n", encoding="utf-8")
    (dataset / "extra.jsonl").write_text(json.dumps({"text": "b" * 9000}) + "\n", encoding="utf-8")
    filtered = tmp_path / "filtered"
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.9}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    assert [path.name for path in filtered.iterdir()] == ["train.jsonl"]
    assert body["emptied_files"] == ["extra.jsonl"]


def test_the_filter_reads_the_same_files_the_adapter_checked(tmp_path):
    """``iterdir``, like ``trl._data_files`` -- not a walk into subdirectories."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    (dataset / "nested").mkdir(parents=True)
    (dataset / "train.jsonl").write_text(json.dumps({"text": "a" * 10}) + "\n", encoding="utf-8")
    (dataset / "nested" / "ignored.jsonl").write_text(
        json.dumps({"text": "b" * 9000}) + "\n", encoding="utf-8")
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    # The nested over-length row is not the trainer's and not measured, so this
    # passes at a threshold of zero.
    assert completed.returncode == 0, completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    assert body["samples"] == 1 and body["files"] == {"train.jsonl": 1}
