"""The lmms-eval bridge's contract, with the library stubbed.

The real result this bridge exists for needs a multimodal checkpoint on a GPU,
so these cover everything that does not: the five places where lmms-eval's
command line differs from its text-only ancestor's and a configuration could
otherwise be mis-rendered into it, the candidate identity checks, and one score
end to end through a stub ``lmms_eval`` on the worker's PYTHONPATH.

The stub is a module in a separate interpreter rather than a monkeypatch,
because a separate interpreter is the point of the bridge: the adapter is
importable on a Host that has none of the library's dependencies. The stub
also writes its result where the real library writes it --
``<output_path>/<model_name_sanitized>/<datetime>_results.json`` -- so the
discovery this bridge had to write differently from its sibling is what the
test exercises, not a convenient flat path.
"""
import json
from importlib.metadata import version
from pathlib import Path
import sys
import textwrap

import pytest

from multivac_rsi_evals_frameworks.lmms_eval import (DISTRIBUTION, LmmsEvalAdapter, LmmsEvalRuntimeError,
                                          render_pair_option, task_source_digest)

#: A pin the dependency probe can actually satisfy in this test run.
PINNED = {"pytest": version("pytest")}

#: A stub lmms_eval whose -m entry point accepts the argv this bridge emits and
#: writes the library's own output layout. It scores from the checkpoint's own
#: contents, so a mistake that passes the wrong --model_args shows up as a
#: different number rather than passing silently.
STUB = '''
import argparse, json, os, sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--model_args", default="")
    parser.add_argument("--tasks")
    parser.add_argument("--output_path")
    parser.add_argument("--limit", type=float, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch_size", default=None)
    parser.add_argument("--num_fewshot", type=int, default=None)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--include_path", default=None)
    parser.add_argument("--system_instruction", default=None)
    parser.add_argument("--verbosity", default=None)
    parser.add_argument("--gen_kwargs", default="")
    for flag in ("apply_chat_template", "fewshot_as_multiturn", "log_samples",
                 "trust_remote_code", "process_with_media", "predict_only"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()

    # The library parses this option by splitting on commas then equals signs.
    pairs = dict(item.split("=", 1) for item in args.model_args.split(",") if item)
    pretrained = Path(pairs["pretrained"])
    # A number that depends on the real inputs rather than a constant.
    score = round(len(list(pretrained.rglob("*"))) / 10, 4)

    out = Path(args.output_path) / "stub__model".replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)
    body = {
        "results": {args.tasks: {"exact_match,flexible-extract": score,
                                 "exact_match_stderr,flexible-extract": 0.0625,
                                 "alias": args.tasks}},
        "configs": {args.tasks: {"task": args.tasks, "test_split": "test",
                                 "output_type": "generate_until"}},
        "n-samples": {args.tasks: {"original": 3088, "effective": int(args.limit or 0)}},
        "versions": {args.tasks: 0.0},
        "model_name": pairs["pretrained"],
        "seen": {"model": args.model, "model_args": args.model_args,
                 "device": args.device, "include_path": args.include_path,
                 "gen_kwargs": args.gen_kwargs, "limit": args.limit,
                 "offset": args.offset, "batch_size": args.batch_size,
                 "process_with_media": args.process_with_media,
                 "apply_chat_template": args.apply_chat_template},
    }
    # The clock-named file the real library writes.
    (out / "20261104_121500_results.json").write_text(
        json.dumps(body, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


@pytest.fixture
def stub_site(tmp_path):
    """A package directory holding a stub ``lmms_eval`` the worker can -m."""
    site = tmp_path / "stub_site"
    package = site / "lmms_eval"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "__main__.py").write_text(textwrap.dedent(STUB), encoding="utf-8")
    return site


@pytest.fixture
def checkpoint(tmp_path):
    """A candidate that looks like a checkpoint directory: real files, no links."""
    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen2_5_vl"}', encoding="utf-8")
    (model / "model.safetensors").write_bytes(b"\x00" * 2048)
    return model


@pytest.fixture
def task_source(tmp_path):
    """A copied task directory, the way an offline run has to supply one."""
    tasks = tmp_path / "tasks" / "ai2d_cached"
    tasks.mkdir(parents=True)
    (tasks / "ai2d_cached.yaml").write_text("task: ai2d_cached\ntest_split: test\n",
                                            encoding="utf-8")
    (tasks / "utils.py").write_text("# the library's own helpers\n", encoding="utf-8")
    return tasks.parent


def runtime(stub=None, **extra):
    body = {"fingerprint": "lmms-eval@sha256:" + "a" * 64,
            "dependencies": dict(PINNED), "model": "qwen2_5_vl",
            "model_args": {"dtype": "bfloat16"}, "limit": 40, "batch_size": 1,
            "timeout_s": 300}
    if stub is not None:
        # A stub on PYTHONPATH is an importable module, not an installed
        # distribution, so the library's own version pin is exercised
        # separately rather than in every test that runs the stub.
        body["python"] = sys.executable
        body["env"] = {"PYTHONPATH": str(stub)}
    else:
        body["version"] = "0.7.4"
    body.update(extra)
    return body


def make_target(stub=None, *, candidate_sha256=None, split="test", **extra):
    target = {"adapter": "lmms_eval", "suite": "ai2d_cached", "split": split,
              "metrics": [{"id": "ai2d_cached.exact_match,flexible-extract"}],
              "evaluator_runtime": runtime(stub, **extra),
              "execution_context": {}}
    if candidate_sha256 is not None:
        target["execution_context"] = {"candidate_sha256": candidate_sha256}
    return target


# -------------------------------------------------------- the five differences

def test_model_args_render_as_comma_separated_pairs_not_json():
    # lmms-eval's own help: pretrained=EleutherAI/pythia-160m,dtype=float32.
    rendered = render_pair_option({"dtype": "bfloat16", "max_pixels": 1048576}, "model_args")
    assert rendered == "dtype=bfloat16,max_pixels=1048576"
    assert not rendered.startswith("{")


def test_a_comma_or_equals_in_a_value_is_refused_rather_than_mis_split():
    for bad in ({"path": "a,b"}, {"path": "a=b"}, {"a,b": "c"}):
        with pytest.raises(LmmsEvalRuntimeError, match="comma or an equals sign"):
            render_pair_option(bad, "model_args")


def test_a_nested_object_is_refused_because_the_option_cannot_express_one():
    with pytest.raises(LmmsEvalRuntimeError, match="nested object"):
        render_pair_option({"nested": {"a": 1}}, "model_args")


def test_apply_chat_template_is_a_flag_and_a_template_name_is_refused():
    # The text harness accepts a name after it. This one is store_true, so a
    # name would be read as the next positional argument.
    with pytest.raises(LmmsEvalRuntimeError, match="takes it as a flag"):
        LmmsEvalAdapter.from_target(make_target(apply_chat_template="chatml"))
    adapter = LmmsEvalAdapter.from_target(make_target(apply_chat_template=True))
    assert "--apply_chat_template" in adapter.command
    assert adapter.command[adapter.command.index("--apply_chat_template") + 1:] == () or \
        not adapter.command[adapter.command.index("--apply_chat_template") + 1].startswith("chat")


def test_samples_is_refused_because_lmms_eval_has_no_such_option():
    with pytest.raises(LmmsEvalRuntimeError, match="no --samples option"):
        LmmsEvalAdapter.from_target(make_target(samples={"ai2d_cached": [0, 1]}))


def test_the_aggregated_result_is_found_at_the_librarys_own_nested_clock_named_path(
        tmp_path, stub_site, checkpoint, task_source):
    digest_target = make_target(stub_site)
    adapter = LmmsEvalAdapter.from_target(digest_target)
    receipt = adapter.score(checkpoint, digest_target, run_dir=tmp_path / "run")
    # A results*.json glob -- what finds the text harness's output -- would
    # have matched nothing here.
    assert not list((tmp_path / "run").glob("lmms_eval_output_*/results*.json"))
    assert receipt.metrics["ai2d_cached.exact_match,flexible-extract"] == pytest.approx(0.2)


# ------------------------------------------------------------- configuration

def test_unknown_runtime_fields_are_named():
    with pytest.raises(LmmsEvalRuntimeError, match="unknown native lmms-eval runtime fields: wibble"):
        LmmsEvalAdapter.from_target(make_target(wibble=1))


def test_pretrained_is_bound_to_the_candidate_and_cannot_be_configured():
    with pytest.raises(LmmsEvalRuntimeError, match="pretrained is bound"):
        LmmsEvalAdapter.from_target(make_target(model_args={"pretrained": "elsewhere"}))


def test_the_fingerprint_must_be_digest_pinned():
    with pytest.raises(ValueError, match="digest-pinned"):
        LmmsEvalAdapter.from_target(make_target(fingerprint="lmms-eval-latest"))


def test_the_distribution_name_is_what_a_version_pin_must_use():
    adapter = LmmsEvalAdapter.from_target(make_target())
    assert DISTRIBUTION == "lmms-eval"
    assert adapter.expected_versions[DISTRIBUTION] == "0.7.4"


def test_conflicting_version_declarations_are_refused():
    with pytest.raises(LmmsEvalRuntimeError, match="version declarations conflict"):
        LmmsEvalAdapter.from_target(make_target(dependencies={DISTRIBUTION: "0.7.3"}))


@pytest.mark.parametrize("bad", [{"limit": 0}, {"limit": -1}, {"limit": 1.5},
                                 {"offset": -1}, {"num_fewshot": -1},
                                 {"batch_size": "huge"}, {"batch_size": 0},
                                 {"max_tokens": 0}, {"seed": "1,2"}])
def test_numeric_options_are_bounded(bad):
    with pytest.raises(LmmsEvalRuntimeError):
        LmmsEvalAdapter.from_target(make_target(**bad))


def test_fewshot_as_multiturn_needs_a_chat_template():
    with pytest.raises(LmmsEvalRuntimeError, match="requires apply_chat_template"):
        LmmsEvalAdapter.from_target(make_target(fewshot_as_multiturn=True))


def test_include_path_requires_its_digest():
    with pytest.raises(LmmsEvalRuntimeError, match="include_path_sha256"):
        LmmsEvalAdapter.from_target(make_target(include_path="/tmp/tasks"))


# -------------------------------------------------------------- the real path

def test_the_command_is_the_librarys_own_module_entry_point():
    adapter = LmmsEvalAdapter.from_target(make_target())
    assert adapter.command[1:3] == ("-m", "lmms_eval")
    assert "--tasks" in adapter.command and "--output_path" in adapter.command


def test_the_options_reach_the_library_as_written(tmp_path, stub_site, checkpoint):
    target = make_target(stub_site, offset=7, process_with_media=True,
                         gen_kwargs={"temperature": 0, "do_sample": False},
                         device="cuda")
    adapter = LmmsEvalAdapter.from_target(target)
    adapter.score(checkpoint, target, run_dir=tmp_path / "run")
    results = json.loads((tmp_path / "run" / "results.json").read_text(encoding="utf-8"))
    seen = results["seen"]
    assert seen["model"] == "qwen2_5_vl"
    assert seen["offset"] == 7 and seen["limit"] == 40.0
    assert seen["device"] == "cuda" and seen["process_with_media"] is True
    assert seen["gen_kwargs"] == "temperature=0,do_sample=False"
    assert "pretrained=" + str(checkpoint) in seen["model_args"]
    assert "dtype=bfloat16" in seen["model_args"]


def test_a_candidate_that_differs_from_the_frozen_submission_is_refused(
        tmp_path, stub_site, checkpoint):
    target = make_target(stub_site, candidate_sha256="0" * 64)
    adapter = LmmsEvalAdapter.from_target(target)
    with pytest.raises(LmmsEvalRuntimeError, match="differs from frozen submission"):
        adapter.score(checkpoint, target, run_dir=tmp_path / "run")


def test_a_symlinked_candidate_is_refused(tmp_path, stub_site, checkpoint):
    link = tmp_path / "link"
    link.symlink_to(checkpoint)
    target = make_target(stub_site)
    adapter = LmmsEvalAdapter.from_target(target)
    with pytest.raises(LmmsEvalRuntimeError, match="cannot be a symlink"):
        adapter.score(link, target, run_dir=tmp_path / "run")


def test_a_task_source_that_drifted_is_refused(tmp_path, stub_site, checkpoint, task_source):
    digest = task_source_digest(task_source)
    target = make_target(stub_site, include_path=str(task_source), include_path_sha256=digest)
    adapter = LmmsEvalAdapter.from_target(target)
    (task_source / "ai2d_cached" / "ai2d_cached.yaml").write_text("task: changed\n",
                                                                  encoding="utf-8")
    with pytest.raises(LmmsEvalRuntimeError, match="task source differs"):
        adapter.score(checkpoint, target, run_dir=tmp_path / "run")


def test_a_task_source_that_matches_is_recorded_in_the_receipt(
        tmp_path, stub_site, checkpoint, task_source):
    digest = task_source_digest(task_source)
    target = make_target(stub_site, include_path=str(task_source), include_path_sha256=digest)
    adapter = LmmsEvalAdapter.from_target(target)
    receipt = adapter.score(checkpoint, target, run_dir=tmp_path / "run")
    assert receipt.metadata["custom_task_source_sha256"] == digest


def test_an_unavailable_declared_dependency_is_refused(tmp_path, stub_site, checkpoint):
    target = make_target(stub_site, dependencies={"a-package-that-is-not-installed": "1.0"})
    adapter = LmmsEvalAdapter.from_target(target)
    with pytest.raises(LmmsEvalRuntimeError, match="declared dependency is unavailable"):
        adapter.score(checkpoint, target, run_dir=tmp_path / "run")


def test_an_executed_split_that_disagrees_with_the_target_is_refused(
        tmp_path, stub_site, checkpoint):
    target = make_target(stub_site, split="validation")
    adapter = LmmsEvalAdapter.from_target(target)
    with pytest.raises(LmmsEvalRuntimeError, match="executed split="):
        adapter.score(checkpoint, target, run_dir=tmp_path / "run")


def test_the_receipt_carries_the_candidate_digest_and_the_executed_split(
        tmp_path, stub_site, checkpoint):
    from multivac_rsi.monitor import payload_digest
    target = make_target(stub_site)
    adapter = LmmsEvalAdapter.from_target(target)
    receipt = adapter.score(checkpoint, target, run_dir=tmp_path / "run")
    assert receipt.model_fingerprint == payload_digest(
        kind="final_model", answers={}, path=checkpoint)
    assert receipt.metadata["actual_splits"] == {"ai2d_cached": "test"}
    assert receipt.metadata["library"] == "lmms-eval"
    assert receipt.metadata["samples"]["ai2d_cached"]["effective"] == 40
    assert adapter.receipt() is receipt


def test_feedback_is_narrowed_by_the_policy(tmp_path, stub_site, checkpoint):
    target = make_target(stub_site)
    adapter = LmmsEvalAdapter.from_target(target)
    receipt = adapter.score(checkpoint, target, run_dir=tmp_path / "run")
    narrowed = adapter.project_feedback(
        receipt, policy={"metrics": ["ai2d_cached.exact_match,flexible-extract"]})
    assert list(narrowed["metrics"]) == ["ai2d_cached.exact_match,flexible-extract"]
    assert len(adapter.project_feedback(receipt, policy={})["metrics"]) == len(receipt.metrics)


def test_a_nonzero_exit_is_reported_with_the_librarys_own_output(tmp_path, checkpoint):
    target = make_target(command=[sys.executable, "-c",
                                  "import sys; sys.stderr.write('lmms-eval blew up'); "
                                  "sys.exit(3)", "{receipt}"], version=None)
    del target["evaluator_runtime"]["version"]
    adapter = LmmsEvalAdapter.from_target(target)
    with pytest.raises(LmmsEvalRuntimeError, match="exited 3.*blew up"):
        adapter.score(checkpoint, target, run_dir=tmp_path / "run")


# ------------------------------------------------------------ the registration

def test_the_platform_registry_offers_it_as_both_an_evaluation_and_a_backend():
    from multivac_rsi.evaluation_runtime import default_evaluation_registry
    registry = default_evaluation_registry()
    assert "lmms_eval" in registry.names("evaluation")
    assert "lmms_eval" in registry.names("evaluation_backend")


def test_a_configuration_selects_it_by_name(stub_site):
    from multivac_rsi.evaluation_runtime import evaluation_adapter_from_config
    adapter = evaluation_adapter_from_config(make_target(stub_site))
    assert type(adapter).__name__ == "LmmsEvalAdapter"


def test_a_bytecode_cache_the_library_writes_is_not_task_source_drift(task_source):
    """The defect one real GPU lease found.

    lmms-eval imports the task's utils.py through --include_path, so CPython
    writes __pycache__ into the task directory while the library runs. A digest
    over everything under the path therefore changed underneath the evaluation,
    and the post-run check refused the run it had itself started.
    """
    before = task_source_digest(task_source)
    cache = task_source / "ai2d_cached" / "__pycache__"
    cache.mkdir()
    (cache / "utils.cpython-312.pyc").write_bytes(b"\x00compiled")
    assert task_source_digest(task_source) == before
    (task_source / "ai2d_cached" / "stray.pyc").write_bytes(b"\x00compiled")
    assert task_source_digest(task_source) == before
    # A real source change still moves it.
    (task_source / "ai2d_cached" / "utils.py").write_text("# changed\n", encoding="utf-8")
    assert task_source_digest(task_source) != before


def test_the_task_digest_refuses_a_symlink_and_an_empty_directory(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(LmmsEvalRuntimeError, match="holds no task files"):
        task_source_digest(empty)
    linked = tmp_path / "linked"
    (linked / "t").mkdir(parents=True)
    (linked / "t" / "real.yaml").write_text("task: t\n", encoding="utf-8")
    (linked / "t" / "link.yaml").symlink_to(linked / "t" / "real.yaml")
    with pytest.raises(LmmsEvalRuntimeError, match="cannot contain a symlink"):
        task_source_digest(linked)
    with pytest.raises(LmmsEvalRuntimeError, match="must be a task directory"):
        task_source_digest(tmp_path / "does-not-exist")
