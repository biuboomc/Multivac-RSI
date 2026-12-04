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

from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.training import LENGTH_FILTER_SOURCE, TRAINING_BOOTSTRAP, TrainingPlan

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


class _Encoding(dict):
    """Stands in for a BatchEncoding: a mapping, so list() of it gives keys."""


class _Tokenizer:
    # The plausibility floor is drawn from the vocabulary, so a stub has to
    # have one. Sixteen characters is an ordinary longest piece; the filter
    # doubles it, so the floor here is one token per 32 characters.
    def get_vocab(self):
        return {"a" * 16: 0, "short": 1}

    def get_added_vocab(self):
        return {}

    all_special_tokens = ("<|endoftext|>",)

    def __call__(self, text, add_special_tokens=True):
        return _Encoding({"input_ids": list(range(len(str(text)))),
                          "attention_mask": [1] * len(str(text))})

    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False):
        # A mapping, whatever return_dict says. The trl configurations pin
        # transformers 5.2.0 and 5.22.1, which is not the version a dev box
        # has, and this is the shape that version returns -- so the filter has
        # to read a key rather than trust a default. A stub that returned a
        # bare list could not fail when the filter stopped reading the key, and
        # that is exactly what it did not fail on.
        ids = list(range(sum(_text_of(m.get("content")) for m in messages)))
        return _Encoding({"input_ids": ids, "attention_mask": [1] * len(ids)})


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


#: A tokenizer whose return shape the filter does not read: two ids for every
#: row, which is what counting a BatchEncoding's keys produced.
STUB_TWO_IDS = STUB.replace(
    'ids = list(range(sum(_text_of(m.get("content")) for m in messages)))',
    'ids = [0, 1]').replace(
    '"input_ids": list(range(len(str(text)))),\n                          '
    '"attention_mask": [1] * len(str(text))',
    '"input_ids": [0, 1], "attention_mask": [1, 1]')


def run_filter(tmp_path, rows, *, max_length, fraction=0.0, text_field="text",
               stub_source=None, extra=None):
    """The real filter program, on these rows, with the stub tokenizer.

    ``stub_source`` swaps the stub module (a tokenizer or processor whose
    return shape the filter does not read). ``extra`` writes further entries
    into the dataset directory, which the filter carries across rather than
    rewriting.
    """
    stub = tmp_path / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "transformers.py").write_text(stub_source or STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir(exist_ok=True)
    for name, content in (extra or {}).items():
        (dataset / name).write_text(content, encoding="utf-8")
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
                                             *({"type": "image", "image": "s%d.png" % index}
                                               for index in range(4))]}]
    completed, body, _ = run_filter(
        tmp_path, [{"messages": messages}], max_length=65536,
        extra={"s%d.png" % index: "img" for index in range(4)})
    assert completed.returncode == 0, completed.stderr
    assert body["longest_sample_tokens"] == 2 + 4 * 2042
    # The number the old recipe carried.
    assert body["longest_sample_tokens"] > 4096


def test_the_same_image_row_is_dropped_at_the_length_the_recipe_used_to_carry(tmp_path):
    messages = [{"role": "user", "content": [{"type": "image", "image": "s.png"}] * 4}]
    completed, body, _ = run_filter(tmp_path, [{"messages": messages}, {"text": "ok"}],
                                    max_length=4096, fraction=0.5, extra={"s.png": "img"})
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
    from multivac_rsi.training_runtime import training_adapter_from_config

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
    assert adapter_from().max_dropped_fraction is None
    assert adapter_from(max_dropped_fraction=0.0).max_dropped_fraction == 0.0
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
    declared = adapter._length_filter({"max_length": 65536})
    assert declared["max_dropped_fraction"] == 0.25
    # And the length it will measure against is the recipe's, recorded in the
    # declaration that reaches the unit -- so a recipe whose max_length the
    # Agent moved is measured against the number it moved it to, and the note
    # says which number that was.
    assert declared["max_length"] == 65536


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
            if not isinstance((config.get("lease") or {}).get("image"), str):
                # An assembly fragment, not a complete adapter configuration:
                # its lease's ``image`` is a recipe for building one, and the
                # adapter's pinned ``version`` comes from the distribution
                # probed during that build (``framework_images``) rather than
                # from the fragment. The assembly path completes it and
                # ``tests/test_image_assembly.py`` exercises it; constructing
                # it straight through the registry factory here would be
                # testing a shape no launch builds.
                continue
            out.append((path, config, recipe, where, mutable))
    return out


def _adapter_for(config):
    """Built the way a run builds it: through the registered name, not the class."""
    from multivac_rsi.training_runtime import training_adapter_from_config

    # A stub image, because which registry the lease names is not what these
    # tests measure. Every other lease field is the configuration's own, so a
    # configuration missing one still fails here rather than being filled in.
    lease = {**dict(config.get("lease") or {}),
             "image": "registry.example/trl@sha256:" + "a" * 64}
    return _as_adapter({**config, "lease": lease})


def _as_adapter(config):
    from multivac_rsi.training_runtime import training_adapter_from_config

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
    ``multivac_rsi.training_runtime.trl_factory``, which constructs that class, so a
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
    assert threshold is not None and 0.0 <= threshold <= 1.0
    # The assertion, rather than a tautology about the word for it: a
    # configuration that inherits the default gets a refusal, and one that
    # names a threshold gets drops. Both are allowed; what is not allowed is a
    # configuration that names a threshold and does not get it.
    # Stated, not defaulted: this is the assertion that the silent default is
    # gone. A configuration that has not chosen cannot build its filter at all,
    # so reaching here means it chose.
    assert "max_dropped_fraction" in config, (
        "%s %s declares the trl adapter and has not said what a sample that does not fit "
        "means; there is no default for that any more" % (path.stem, where))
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
    from multivac_rsi.training import TrainingInputError

    adapter = adapter_from()
    for value in (65536.0, "65536", 0, -1, True, None):
        with pytest.raises(TrainingInputError, match="must be a positive integer"):
            adapter._length_filter({"max_length": value})


def test_a_recipe_that_states_no_length_is_refused_too():
    """Because the configuration that states nothing is the one that truncates.

    "SFTTrainer's own default applies" was a true sentence about a
    configuration that trains with silent truncation -- the thing this filter
    exists to prevent. Returning None for it meant the one configuration that
    most needed stopping was the one that got no filter.
    """
    from multivac_rsi.training import TrainingInputError

    adapter = adapter_from(max_dropped_fraction=0.0)
    for recipe in ({}, {"num_train_epochs": 1}):
        with pytest.raises(TrainingInputError, match="has to state max_length"):
            adapter._length_filter(recipe)


def test_a_configuration_that_has_not_said_what_a_drop_means_is_refused():
    """0.0 and 0.5 are different answers, and the platform cannot pick one.

    0.0 fails the job on the first sample that does not fit, which is right
    when a drop means the submission is malformed. A positive fraction drops
    those samples, counts them in the receipt and trains on the rest, which is
    right when a drop is expected. The old default was 0.0, so every committed
    configuration quietly answered "fail" while what had been asked for was
    "drop and count" -- a default answering a question about someone else's
    data.
    """
    from multivac_rsi.training import TrainingInputError

    with pytest.raises(TrainingInputError, match="not .*max_dropped_fraction"):
        adapter_from()._length_filter({"max_length": 4096})
    # Stated, either way, is fine -- including stating the old default.
    assert adapter_from(max_dropped_fraction=0.0)._length_filter(
        {"max_length": 4096})["max_dropped_fraction"] == 0.0
    assert adapter_from(max_dropped_fraction=0.5)._length_filter(
        {"max_length": 4096})["max_dropped_fraction"] == 0.5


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
    """An empty file loads as an empty split; the note says which went.

    Only reachable at a threshold of 1.0, because losing a whole file is a
    fraction of 1.0 for that file and the threshold now applies per file.
    """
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
            "text_field": "text", "max_dropped_fraction": 1.0}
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


# --------------------------------- the measurement is a measurement, not a key count
def test_a_mapping_return_is_measured_by_its_ids_and_not_its_keys(tmp_path):
    """The defect that made the whole filter a no-op under the pinned version.

    ``apply_chat_template`` returns a mapping, and ``list()`` of a mapping is
    its keys, so every row measured as 2 -- ``input_ids`` and
    ``attention_mask`` -- whatever it held. Every row then fitted, nothing was
    dropped, and the note recorded ``count: 0``: the filter asserting it had
    measured the data while it had measured nothing. The stub here returns the
    mapping, so a filter that went back to counting keys would measure 2 for a
    9000-character row and this test would fail.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "a" * 10}]}) + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "b" * 9000}]}) + "\n",
        encoding="utf-8")
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.9}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    assert body["longest_sample_tokens"] == 9000
    assert body["dropped_over_length"]["count"] == 1


def test_a_count_that_cannot_be_right_is_refused_rather_than_used(tmp_path):
    """The guard for the next shape change, whatever it turns out to be.

    Reading ``input_ids`` fixes the shape we know about. This refuses any count
    that is impossible for the row's own text -- no vocabulary produces one
    token per 64 characters, let alone fewer -- so a future return shape that
    this filter again does not read stops the job instead of passing everything
    and reporting that it measured.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB_TWO_IDS, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(
        json.dumps({"messages": [{"role": "user", "content": "b" * 9000}]}) + "\n",
        encoding="utf-8")
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(tmp_path / "note.json"), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 4, completed.stderr
    assert "below the floor" in completed.stderr
    assert "no sample has actually been measured" in completed.stderr


def test_a_short_row_is_not_mistaken_for_an_unmeasured_one(tmp_path):
    """The floor is a lower bound on a real tokenizer, so it has no false reds."""
    completed, body, _ = run_filter(tmp_path, [{"text": "a"}, {"text": ""}], max_length=4096)
    assert completed.returncode == 0, completed.stderr
    assert body["samples"] == 2 and body["dropped_over_length"]["count"] == 0


# ------------------------------------------- the threshold is per file, and a file is a split
def test_the_threshold_is_per_file_because_a_file_is_a_split(tmp_path):
    """train.jsonl wholly over length used to pass at 0.5 and leave no train split.

    The fraction was the whole dataset's: with thirty good validation rows
    beside two bad training ones, dropping both training rows is 1/16 of the
    dataset and under any ordinary threshold -- while the split the recipe
    names (``dataset_train_split``) has stopped existing. The filtered
    directory then held validation.jsonl alone.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(
        json.dumps({"text": "b" * 9000}) + "\n" + json.dumps({"text": "c" * 9000}) + "\n",
        encoding="utf-8")
    (dataset / "validation.jsonl").write_text(
        "".join(json.dumps({"text": "v" * 12}) + "\n" for _ in range(30)), encoding="utf-8")
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.5}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 3, completed.stderr
    assert "train.jsonl (2 of 2)" in completed.stderr
    assert "a file is a split" in completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    # Dataset-wide it was well under the threshold, which is why it passed.
    assert body["dropped_over_length"]["fraction"] < 0.5
    assert body["dropped_fraction_per_file"] == {"train.jsonl": 1.0}
    assert body["dropped_per_file"] == {"train.jsonl": 2}


# ------------------------------------ the copy is the dataset, not only its rows
def test_the_filtered_copy_carries_what_is_not_a_data_file(tmp_path):
    """An images/ directory whose paths are relative to the dataset root.

    The filter measures image rows itself, so an image dataset is a case it
    expects; the rebound dataset is the filtered directory, so anything the
    copy does not carry stops existing for the trainer. And only once a row is
    dropped, which is the same invisible-until-it-matters shape as the splits.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    (dataset / "images").mkdir(parents=True)
    (dataset / "images" / "shot.png").write_bytes(b"\x89PNG\r\n")
    (dataset / "README.md").write_text("how this set was built", encoding="utf-8")
    (dataset / "train.jsonl").write_text(
        json.dumps({"text": "a" * 10}) + "\n" + json.dumps({"text": "b" * 9000}) + "\n",
        encoding="utf-8")
    filtered = tmp_path / "filtered"
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.9}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    assert sorted(path.name for path in filtered.iterdir()) == [
        "README.md", "images", "train.jsonl"]
    # Reachable by the relative path a row would carry.
    assert (filtered / "images" / "shot.png").read_bytes() == b"\x89PNG\r\n"
    assert json.loads(note.read_text(encoding="utf-8"))["carried_over"] == ["README.md", "images"]


# --------------------------------------------- a .json source stays a .json document
def test_a_json_source_is_written_back_as_a_json_document(tmp_path):
    """Not JSON Lines under a .json name: the loader decides by content."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.json").write_text(
        json.dumps([{"text": "a" * 10}, {"text": "b" * 9000}]), encoding="utf-8")
    filtered = tmp_path / "filtered"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.9}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(filtered), str(tmp_path / "note.json"), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    body = json.loads((filtered / "train.json").read_text(encoding="utf-8"))
    assert body == [{"text": "a" * 10}]


# ------------------------------- a refusal says which kind of refusal it is
def test_the_two_kinds_of_refusal_use_different_exit_codes(tmp_path):
    """So the caller does not report every failure as a length problem."""
    completed, _, _ = run_filter(tmp_path, [{"text": "b" * 9000}], max_length=4096)
    assert completed.returncode == 3, completed.stderr

    dataset = tmp_path / "bare"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(json.dumps({"text": "a"}) + "\n", encoding="utf-8")
    empty = tmp_path / "empty-stub"
    empty.mkdir()
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    # PYTHONNOUSERSITE, because a bare PYTHONPATH still picks up ~/.local and
    # this machine has a transformers there. Without it this test measured the
    # developer's own install -- and it found, by doing so, that a tokenizer
    # that will not load was leaving a traceback and exit 1 instead of a
    # refusal, which is now the case below.
    missing = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "f2"), str(tmp_path / "n2.json"), str(tmp_path / "model")],
        capture_output=True, text=True,
        env={"PYTHONPATH": str(empty), "PATH": "/usr/bin:/bin", "PYTHONNOUSERSITE": "1"})
    assert missing.returncode == 4, missing.stderr
    assert "transformers is not importable" in missing.stderr


def test_a_tokenizer_that_will_not_load_is_a_refusal_and_not_a_traceback(tmp_path):
    """Importable but unusable is the same situation: nothing can be measured.

    Found by the test above, which had been reading this machine's own
    transformers instead of hiding it: the real library imports, then
    ``from_pretrained`` fails on a path that is not a checkpoint, and that was
    an uncaught exception -- a traceback and exit 1, which the caller can only
    report as an unexplained failure.
    """
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(json.dumps({"text": "a"}) + "\n", encoding="utf-8")
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "f3"), str(tmp_path / "n3.json"), str(tmp_path / "not-a-checkpoint")],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    if "transformers is not importable" in completed.stderr:
        pytest.skip("this machine has no transformers, so there is nothing to fail to load")
    assert completed.returncode == 4, completed.stderr
    assert "would not load, so no sample can be measured" in completed.stderr
    assert "Traceback" not in completed.stderr


# ----------------------------------- the floor is the tokenizer's, not a guess
#: A tokenizer that compresses the way a real one does on whitespace: this
#: checkpoint's own measured worst case was 126.6 characters a token for a run
#: of spaces, and its longest vocabulary entry is 128 characters.
STUB_COMPRESSING = """
class _Tokenizer:
    def get_vocab(self):
        return {"x" * 128: 0, "short": 1}

    def get_added_vocab(self):
        return {}

    all_special_tokens = ()

    def _ids(self, text):
        # 126 characters a token, just inside the vocabulary's longest piece.
        return list(range(max(1, -(-len(str(text)) // 126))))

    def __call__(self, text, add_special_tokens=True):
        ids = self._ids(text)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(self, messages, tokenize=True, return_dict=True,
                            add_generation_prompt=False):
        total = sum(len(str(m.get("content", ""))) for m in messages)
        ids = self._ids("x" * total)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path):
        return _Tokenizer()


class AutoProcessor:
    @staticmethod
    def from_pretrained(path):
        raise RuntimeError("no image rows here")
"""


def test_a_row_a_real_tokenizer_compresses_hard_is_not_refused(tmp_path):
    """The defect the first version of this floor had, measured not argued.

    It assumed no tokenizer beats 64 characters a token. The checkpoint these
    runs use turns 10000 spaces into 79 tokens -- 126.6 characters each -- so a
    row holding a long whitespace run, which is an indented code block or a
    padded table or an accessibility-tree dump, was refused as "not measured"
    on data that was entirely correct. The bound is now the longest entry in
    the tokenizer's own vocabulary, doubled.
    """
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB_COMPRESSING, encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    # 10000 characters at 126 a token is 80 tokens. The old constant put the
    # floor at 157 and refused it; the derived bound puts it at 40.
    (dataset / "train.jsonl").write_text(
        json.dumps({"text": " " * 10000}) + "\n", encoding="utf-8")
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    body = json.loads(note.read_text(encoding="utf-8"))
    assert body["samples"] == 1 and body["dropped_over_length"]["count"] == 0
    # Doubled longest vocabulary entry, drawn from the tokenizer rather than
    # written here: 128 * 2.
    assert body["max_chars_per_token"] == 256
    # And the floor it implies is one the measured count clears.
    assert body["longest_sample_tokens"] >= -(-10000 // 256)


def test_the_receipt_records_the_bound_the_floor_used(tmp_path):
    """So a reader does not have to re-derive it from a checkpoint."""
    _, body, _ = run_filter(tmp_path, [{"text": "a" * 10}], max_length=4096)
    # The ordinary stub's longest piece is 16 characters.
    assert body["max_chars_per_token"] == 32


def test_the_bound_is_drawn_from_added_and_special_tokens_too(tmp_path):
    """A special token can be the longest entry in the vocabulary a run uses."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "transformers.py").write_text(STUB.replace(
        'all_special_tokens = ("<|endoftext|>",)',
        'all_special_tokens = ("<|" + "e" * 60 + "|>",)'), encoding="utf-8")
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(json.dumps({"text": "a" * 10}) + "\n", encoding="utf-8")
    note = tmp_path / "note.json"
    spec = {"dataset_input": "data", "tokenizer_input": "model", "max_length": 4096,
            "text_field": "text", "max_dropped_fraction": 0.0}
    completed = subprocess.run(
        [sys.executable, "-c", LENGTH_FILTER_SOURCE, json.dumps(spec), str(dataset),
         str(tmp_path / "filtered"), str(note), str(tmp_path / "model")],
        capture_output=True, text=True, env={"PYTHONPATH": str(stub), "PATH": "/usr/bin:/bin"})
    assert completed.returncode == 0, completed.stderr
    # 64 characters of special token, doubled, beats the 16-character piece.
    assert json.loads(note.read_text(encoding="utf-8"))["max_chars_per_token"] == 128


# ------------------- F2: an image row's floor has to count its images
#: A processor whose return shape the filter does not read: a tiny constant for
#: every row, however many screenshots it carries.
STUB_IMAGE_TWO_IDS = STUB.replace(
    'return {"input_ids": [list(range(text + IMAGE_TOKENS * _images_of(messages)))]}',
    'return {"input_ids": [[0, 1]]}')

#: The same, with a processor that states its own smallest pixel budget:
#: 3136 // (14 * 14 * 2 * 2) == 4 tokens for the smallest image it will accept.
STUB_IMAGE_DERIVED = STUB_IMAGE_TWO_IDS.replace(
    "class _Processor:",
    """class _ImageProcessor:
    min_pixels = 3136
    patch_size = 14
    merge_size = 2


class _Processor:
    image_processor = _ImageProcessor()""")

#: An OSWorld-shaped row: almost no text, several screenshots.
IMAGE_ROW = {"messages": [{"role": "user", "content": [
    {"type": "text", "text": "click it"},
    {"type": "image", "image": "a.png"},
    {"type": "image", "image": "b.png"},
    {"type": "image", "image": "c.png"}]}]}


def test_an_image_row_whose_count_is_a_tiny_constant_is_refused(tmp_path):
    """The floor used to come from the characters alone, and an image scores 0.

    This row is eight characters and three screenshots, so the text floor is 1
    and a processor returning two tokens for every row cleared it -- on exactly
    the rows this filter exists for. The images have to be in the floor.
    """
    completed, body, _ = run_filter(tmp_path, [IMAGE_ROW], max_length=4096,
                                    stub_source=STUB_IMAGE_TWO_IDS,
                                    extra={"a.png": "img", "b.png": "img", "c.png": "img"})
    assert completed.returncode == 4, completed.stderr
    assert "3 image(s)" in completed.stderr
    assert "below the floor of 7" in completed.stderr, completed.stderr
    assert "2 a token for each image" in completed.stderr
    assert body is None or not body.get("rebound")


def test_the_per_image_floor_is_derived_from_the_processor_when_it_states_one(tmp_path):
    """A constant here would be a guess about a model.

    ``min_pixels // (patch_size ** 2 * merge_size ** 2)`` is the fewest patch
    positions the smallest acceptable image occupies, and each becomes a token:
    3136 // (14 ** 2 * 2 ** 2) == 4, so the floor is 1 + 3 * 4.
    """
    completed, _, _ = run_filter(tmp_path, [IMAGE_ROW], max_length=4096,
                                 stub_source=STUB_IMAGE_DERIVED,
                                 extra={"a.png": "img", "b.png": "img", "c.png": "img"})
    assert completed.returncode == 4, completed.stderr
    assert "4 a token for each image" in completed.stderr, completed.stderr
    assert "below the floor of 13" in completed.stderr, completed.stderr


def test_an_honest_image_row_is_not_refused_by_the_image_floor(tmp_path):
    """The floor must not fire on a real count: 2042 tokens an image here."""
    completed, body, kept = run_filter(tmp_path, [IMAGE_ROW], max_length=1 << 20,
                                       extra={"a.png": "img", "b.png": "img", "c.png": "img"})
    assert completed.returncode == 0, completed.stderr
    assert body["dropped_over_length"]["count"] == 0
    # Nothing was dropped, so nothing was rewritten and there is no copy: the
    # filter leaves a dataset it did not change alone.
    assert kept is None
    assert not body["rebound"]


def test_a_text_only_row_keeps_the_character_floor_alone(tmp_path):
    """No images, so nothing is added: the text bound is unchanged."""
    completed, _, _ = run_filter(tmp_path, [{"text": "x" * 320}], max_length=4096,
                                 stub_source=STUB_TWO_IDS)
    assert completed.returncode == 4, completed.stderr
    assert "0 image(s)" in completed.stderr
    assert "a token for each image" not in completed.stderr


#: An honest processor that also states its pixel budget: the count is the
#: real one and the floor is derived rather than the fallback.
STUB_IMAGE_HONEST_DERIVED = STUB.replace(
    "class _Processor:",
    """class _ImageProcessor:
    min_pixels = 3136
    patch_size = 14
    merge_size = 2


class _Processor:
    image_processor = _ImageProcessor()""")


def test_the_note_says_the_per_image_floor_it_derived(tmp_path):
    """Which of the two bounds was in force is part of what a count means.

    ``_derive_tokens_per_image`` falls back to a constant inside a bare
    ``except``, and the fallback is the weaker bound -- a floor of 2 a screenshot
    where the processor's own budget says 4. With only ``max_chars_per_token``
    in the note, somebody comparing one job's dropped count with another's
    could not tell which one each had used, and the silent case was the one
    that lets more through.
    """
    _, body, _ = run_filter(tmp_path, [IMAGE_ROW], max_length=1 << 20,
                            stub_source=STUB_IMAGE_HONEST_DERIVED,
                            extra={"a.png": "img", "b.png": "img", "c.png": "img"})
    assert body["tokens_per_image"] == 4
    assert body["tokens_per_image_from"].startswith("derived from min_pixels")


def test_the_note_says_when_the_per_image_floor_is_the_fallback(tmp_path):
    """And names what went wrong, so the fallback is not read as a measurement."""
    _, body, _ = run_filter(tmp_path, [IMAGE_ROW], max_length=1 << 20,
                            extra={"a.png": "img", "b.png": "img", "c.png": "img"})
    assert body["tokens_per_image"] == 2
    assert body["tokens_per_image_from"].startswith("fallback")
    assert "AttributeError" in body["tokens_per_image_from"], body["tokens_per_image_from"]
    assert "min_pixels" in body["tokens_per_image_from"]


def test_a_text_only_run_says_nothing_about_images(tmp_path):
    """The floor is resolved on first use, so a text-only dataset has no figure.

    Reporting one would mean loading a vision processor for a dataset that has
    no images in it, and a number reported for a run that never consulted it
    would be the opposite of what these two keys are for.
    """
    _, body, _ = run_filter(tmp_path, [{"text": "x" * 32}], max_length=4096)
    assert "tokens_per_image" not in body
    assert "tokens_per_image_from" not in body
    assert "max_chars_per_token" in body


# ------------------- F5: the digest covers every entry the trainer will read
def test_the_filtered_digest_covers_the_entries_carried_across(tmp_path):
    """``filtered_sha256`` summarises the directory the dataset is rebound to.

    A carried entry is part of that directory -- the trainer reads it -- so a
    digest that ignored it described less than what is read. The entry's bytes
    are the dataset input's own, pinned upstream and linked rather than copied,
    so what the digest adds is which entries were carried.
    """
    rows = [{"text": "x" * 32}, {"text": "y" * 4096}]
    plain = tmp_path / "plain"
    plain.mkdir()
    with_extra = tmp_path / "withextra"
    with_extra.mkdir()
    _, bare, _ = run_filter(plain, rows, max_length=64, fraction=0.5)
    _, carried, _ = run_filter(with_extra, rows, max_length=64, fraction=0.5,
                               extra={"README.md": "how this dataset was built"})
    assert bare["rebound"] and carried["rebound"]
    assert "carried_over" not in bare
    assert carried["carried_over"] == ["README.md"]
    # Same rows, same kept files -- so a digest that only summarised the
    # rewritten data would be identical for both.
    assert bare["filtered_files"] == carried["filtered_files"]
    assert bare["filtered_sha256"] != carried["filtered_sha256"]
