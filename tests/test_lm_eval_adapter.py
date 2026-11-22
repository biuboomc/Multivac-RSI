from __future__ import annotations

import json
import sys
from pathlib import Path

from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter
from multivac_rsi.monitor import payload_digest


def test_lm_eval_adapter_parses_results_and_projects_metrics(tmp_path: Path):
    script = (
        "import json,sys; "
        "out=sys.argv[1]; "
        "json.dump({'results': {'demo': {'acc,none': 0.75, 'alias': 'demo'}}}, open(out, 'w'))"
    )
    adapter = LmEvalHarnessAdapter(
        evaluator_fingerprint="lm-eval@sha256:" + "a" * 64,
        command=(sys.executable, "-c", script, "{results}"),
    )
    receipt = adapter.score(
        str(tmp_path / "candidate"),
        {"suite": "demo", "split": "test"},
        run_dir=tmp_path / "run",
    )
    assert receipt.metrics == {"demo.acc,none": 0.75}
    assert receipt.evaluator_fingerprint.endswith("a" * 64)
    assert json.loads((tmp_path / "run" / "receipt.json").read_text())[
        "metrics"
    ] == {"demo.acc,none": 0.75}
    projected = adapter.project_feedback(receipt, policy={"metrics": ["demo.acc,none"]})
    assert projected == {"metrics": {"demo.acc,none": 0.75}}


def test_lm_eval_adapter_requires_results_and_pinned_fingerprint(tmp_path: Path):
    adapter = LmEvalHarnessAdapter(
        evaluator_fingerprint="lm-eval@sha256:" + "b" * 64,
        command=(sys.executable, "-c", "pass"),
    )
    try:
        adapter.score("candidate", {"suite": "demo"}, run_dir=tmp_path / "run")
    except RuntimeError as exc:
        assert "results" in str(exc) or "exit" in str(exc)
    else:
        raise AssertionError("missing lm-eval results must fail")


def test_lm_eval_native_directory_output_and_multiple_placeholders(tmp_path):
    script = (
        "import json,sys,pathlib; out=pathlib.Path(sys.argv[1])/'model'; out.mkdir(parents=True); "
        "json.dump({'results': {'arc_easy': {'acc,none': .5}}},open(out/'results_2026-10-08.json','w')); "
        "assert sys.argv[2]=='arc_easy:test'"
    )
    adapter = LmEvalHarnessAdapter("lm-eval@sha256:" + "c" * 64,
        (sys.executable, "-c", script, "{results_dir}", "{suite}:{split}"))
    receipt = adapter.score(tmp_path / "model", {"suite": "arc_easy", "split": "test"}, run_dir=tmp_path / "run")
    assert receipt.metrics == {"arc_easy.acc,none": .5}
    assert (tmp_path / "run" / "results.json").is_file()


def test_lm_eval_can_build_official_cli_from_task_configuration(tmp_path):
    target = {"adapter": "lm_eval_harness", "suite": "arc_easy", "candidate_kind": "final_model",
              "evaluator_runtime": {"fingerprint": "lm-eval@sha256:" + "d" * 64, "python": "python-custom",
                                    "model_args": {"device": "cpu", "dtype": "float32"}, "limit": 2, "batch_size": 1}}
    adapter = LmEvalHarnessAdapter.from_target(target)
    argv = adapter._argv(candidate="/models/tiny", target_path=tmp_path / "target.json", results_path=tmp_path / "results.json", run_dir=tmp_path, target=target)
    assert argv[:3] == ["python-custom", "-m", "lm_eval"]
    assert json.loads(argv[argv.index("--model_args") + 1]) == {
        'pretrained':'/models/tiny','device':'cpu','dtype':'float32'}
    assert argv[argv.index("--tasks") + 1] == "arc_easy"
    assert argv[argv.index("--limit") + 1] == "2"


def test_native_library_receipt_verifies_split_and_keeps_actual_sample_counts(tmp_path):
    import pytest
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalRuntimeError
    script = (
        "import json,sys; json.dump({'results': {'arc_easy': {'acc,none': .5}}, "
        "'configs': {'arc_easy': {'test_split': 'test'}}, 'versions': {'arc_easy': 1}, "
        "'n-samples': {'arc_easy': {'original': 2376, 'effective': 2}}},open(sys.argv[1],'w'))"
    )
    adapter = LmEvalHarnessAdapter("lm-eval@sha256:" + "e" * 64,
                                  (sys.executable, "-c", script, "{results}"), native_cli=True)
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    receipt = adapter.score(model, {"suite": "arc_easy", "split": "test"}, run_dir=tmp_path / "test")
    assert receipt.metadata["samples"]["arc_easy"]["effective"] == 2
    assert receipt.metadata["actual_splits"] == {"arc_easy": "test"}
    with pytest.raises(LmEvalRuntimeError, match="expected 'validation'"):
        adapter.score(model, {"suite": "arc_easy", "split": "validation"}, run_dir=tmp_path / "validation")


def test_failed_library_run_preserves_host_diagnostics(tmp_path):
    import pytest
    adapter = LmEvalHarnessAdapter("lm-eval@sha256:" + "f" * 64,
        (sys.executable, "-c", "import sys; print('dependency failed',file=sys.stderr); sys.exit(7)"))
    with pytest.raises(RuntimeError, match="exited 7"):
        adapter.score("model", {"suite": "arc_easy"}, run_dir=tmp_path / "run")
    assert "dependency failed" in (tmp_path / "run/stderr.log").read_text()


def test_native_lm_eval_receipt_binds_complete_candidate_and_rejects_mutation(tmp_path):
    import pytest
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalRuntimeError

    candidate = tmp_path / "final_model"
    candidate.mkdir()
    weights = candidate / "model.safetensors"
    weights.write_bytes(b"frozen-weights")
    digest = payload_digest(kind="final_model", answers={}, path=candidate)
    results = "{'results': {'arc_easy': {'acc,none': .5}}, 'configs': {'arc_easy': {'test_split': 'test'}}}"
    script = f"import json,sys; json.dump({results},open(sys.argv[1],'w'))"
    adapter = LmEvalHarnessAdapter("lm-eval@sha256:" + "a" * 64,
                                   (sys.executable, "-c", script, "{results}"), native_cli=True)
    target = {"suite": "arc_easy", "split": "test",
              "execution_context": {"candidate_sha256": digest}}
    receipt = adapter.score(candidate, target, run_dir=tmp_path / "valid")
    assert receipt.model_fingerprint == digest
    assert json.loads((tmp_path / "valid/receipt.json").read_text())["model_fingerprint"] == digest

    mutate = f"import json,sys,pathlib; pathlib.Path(sys.argv[2]).write_bytes(b'changed'); json.dump({results},open(sys.argv[1],'w'))"
    mutated = LmEvalHarnessAdapter("lm-eval@sha256:" + "a" * 64,
                                   (sys.executable, "-c", mutate, "{results}", str(weights)), native_cli=True)
    with pytest.raises(LmEvalRuntimeError, match="changed during evaluation"):
        mutated.score(candidate, target, run_dir=tmp_path / "mutated")
    assert not (tmp_path / "mutated/receipt.json").exists()


def test_declared_versions_use_selected_python_environment_before_scoring(tmp_path):
    import pytest
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalRuntimeError
    packages=tmp_path/'packages';metadata=packages/'rsi_version_fixture-1.2.3.dist-info'
    metadata.mkdir(parents=True)
    (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: rsi-version-fixture\nVersion: 1.2.3\n')
    script="import json,sys;json.dump({'results':{'demo':{'acc,none':1.0}}},open(sys.argv[1],'w'))"
    adapter=LmEvalHarnessAdapter('lm-eval@sha256:'+'f'*64,(sys.executable,'-c',script,'{results}'),
        env={'PYTHONPATH':str(packages)},expected_versions={'rsi-version-fixture':'1.2.3'})
    receipt=adapter.score('candidate',{'suite':'demo'},run_dir=tmp_path/'valid')
    assert receipt.metadata['dependency_versions']=={'rsi-version-fixture':'1.2.3'}
    adapter.expected_versions={'rsi-version-fixture':'2.0.0'}
    with pytest.raises(LmEvalRuntimeError,match='differs'):
        adapter.score('candidate',{'suite':'demo'},run_dir=tmp_path/'wrong')
    assert adapter.receipt() is None
    assert not (tmp_path/'wrong/results.json').exists()
    assert not (tmp_path/'wrong/receipt.json').exists()
    adapter.expected_versions={'rsi-version-fixture':'1.2.3'}
    metadata_file=metadata/'METADATA'
    mutate_script="import json,sys,pathlib;pathlib.Path(sys.argv[2]).write_text('Metadata-Version: 2.1\\nName: rsi-version-fixture\\nVersion: 2.0.0\\n');json.dump({'results':{'demo':{'acc,none':1.0}}},open(sys.argv[1],'w'))"
    adapter.command=(sys.executable,'-c',mutate_script,'{results}',str(metadata_file))
    with pytest.raises(LmEvalRuntimeError,match='differs'):
        adapter.score('candidate',{'suite':'demo'},run_dir=tmp_path/'mutated')
    assert adapter.receipt() is None
    assert not (tmp_path/'mutated/receipt.json').exists()


def test_native_configuration_carries_explicit_library_and_dependency_versions():
    target={'suite':'arc_easy','evaluator_runtime':{'fingerprint':'lm-eval@sha256:'+'e'*64,
        'version':'0.4.9.2','dependencies':{'transformers':'4.57.6'}}}
    adapter=LmEvalHarnessAdapter.from_target(target)
    assert adapter.expected_versions=={'lm_eval':'0.4.9.2','transformers':'4.57.6'}


def test_backend_rejects_conflicting_pins_before_starting_lifecycle():
    import pytest
    from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
    from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalRuntimeError
    target={'adapter':'lm_eval_harness','suite':'arc_easy','modality':'llm','candidate_kind':'weights',
        'evaluator_runtime':{'fingerprint':'lm-eval@sha256:'+'c'*64,
            'version':'0.4.9.2','dependencies':{'lm_eval':'0.4.0'}}}
    with pytest.raises(LmEvalRuntimeError,match='conflict'):
        evaluation_backend_from_config(target)
