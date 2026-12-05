"""Batch 86 regression tests: WildClaw large unchanged inputs and spacious temp staging."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace

from multivac_rsi_evals_wildclaw import evaluation as wcw_eval
from multivac_rsi_evals_wildclaw import runner as wcw_runner


def _make_minimal_source(tmp_path: Path, *, large_bytes: int = 4096) -> tuple[Path, Path]:
    source = tmp_path / "source"
    (source / "src/utils").mkdir(parents=True)
    (source / "src/utils/transcript_loader.py").write_text(
        "def load_transcript(path):\n    return []\n",
        encoding="utf-8",
    )
    ws_root = source / "workspace/05_Creative_Synthesis/task_2_goal_highlights"
    (ws_root / "exec").mkdir(parents=True)
    (ws_root / "gt").mkdir(parents=True)
    (ws_root / "exec/first_half.mp4").write_bytes(b"V" * large_bytes)
    (ws_root / "exec/run.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
    (ws_root / "gt/secret.txt").write_text("private-gt\n", encoding="utf-8")
    task_md = source / "tasks/05_Creative_Synthesis/task_2_goal_highlights.md"
    task_md.parent.mkdir(parents=True)
    task_md.write_text(
        "---\n"
        "id: 05_Creative_Synthesis_task_2_goal_highlights\n"
        "timeout_seconds: 60\n"
        "---\n"
        "## Prompt\n\nProduce highlights.\n"
        "## Automated Checks\n\n```python\n"
        "def grade(transcript, workspace_path):\n"
        "    return {'overall_score': 1.0}\n"
        "```\n"
        "## Workspace Path\n\n```\n"
        "workspace/05_Creative_Synthesis/task_2_goal_highlights\n"
        "```\n"
        "## Skills\n\n```\n```\n"
        "## Env\n\n```\nOPENROUTER_API_KEY\n```\n"
        "## Warmup\n\n```\n# no warmup\n```\n",
        encoding="utf-8",
    )
    return source, task_md


def test_large_unchanged_input_passes_workspace_delta_and_skips_redundant_change(tmp_path: Path):
    source, task_md = _make_minimal_source(tmp_path, large_bytes=4096)
    task = wcw_runner.parse_task(task_md, source_root=source)
    public = wcw_runner.stage_public_workspace(task.workspace, tmp_path / "public")
    assert (public / "first_half.mp4").stat().st_size == 4096

    output = tmp_path / "target-output"
    wcw_runner._copy_safe_tree(public, output, max_bytes=16384, label="test output")
    # Simulate _prepare_workspace `chmod -R u+rwX /workspace` on read-only staged inputs.
    for item in output.rglob("*"):
        if item.is_file():
            item.chmod((item.stat().st_mode & 0o777) | 0o600)
    (output / "highlights.txt").write_text("goal at 12:34\n", encoding="utf-8")

    delta = wcw_runner.workspace_delta(public, output, input_max_bytes=16384, output_max_bytes=1024)
    assert "first_half.mp4" not in delta["changed"]
    assert "run.sh" not in delta["changed"]
    assert "highlights.txt" in delta["changed"]
    assert delta["deleted"] == []

    reconstructed = wcw_runner.apply_workspace_delta(
        task.workspace, output, delta, tmp_path / "verifier",
        input_max_bytes=16384, output_max_bytes=1024,
    )
    assert (reconstructed / "first_half.mp4").stat().st_size == 4096
    assert (reconstructed / "highlights.txt").read_text(encoding="utf-8") == "goal at 12:34\n"


def test_mode_only_chmod_on_large_input_propagates_without_charging_output_bytes(tmp_path: Path):
    source, task_md = _make_minimal_source(tmp_path, large_bytes=4096)
    task = wcw_runner.parse_task(task_md, source_root=source)
    public = wcw_runner.stage_public_workspace(task.workspace, tmp_path / "public")
    output = tmp_path / "target-output"
    wcw_runner._copy_safe_tree(public, output, max_bytes=16384, label="test output")
    # Genuine executable-bit change on a file larger than output_max_bytes (content unchanged).
    (output / "first_half.mp4").chmod(0o755)

    delta = wcw_runner.workspace_delta(public, output, input_max_bytes=16384, output_max_bytes=1024)
    assert "first_half.mp4" in delta["changed"]
    reconstructed = wcw_runner.apply_workspace_delta(
        task.workspace, output, delta, tmp_path / "verifier",
        input_max_bytes=16384, output_max_bytes=1024,
    )
    assert stat.S_IMODE((reconstructed / "first_half.mp4").stat().st_mode) & 0o100


def test_oversized_added_output_still_rejected_with_large_input_or_empty_input(tmp_path: Path):
    # Case 1: empty input -> exact output_max_bytes ceiling
    empty_in = tmp_path / "empty_in"
    empty_in.mkdir()
    big_out = tmp_path / "big_out"
    big_out.mkdir()
    (big_out / "dump.bin").write_bytes(b"X" * 2048)
    try:
        wcw_runner.workspace_delta(empty_in, big_out, input_max_bytes=16384, output_max_bytes=1024)
        raise AssertionError("expected ValueError for oversized output on empty input")
    except ValueError as exc:
        assert "exceeds its byte limit" in str(exc)

    # Case 2: large unchanged input + oversized added output
    source, task_md = _make_minimal_source(tmp_path / "case2", large_bytes=4096)
    task = wcw_runner.parse_task(task_md, source_root=source)
    public = wcw_runner.stage_public_workspace(task.workspace, tmp_path / "public2")
    output = tmp_path / "output2"
    wcw_runner._copy_safe_tree(public, output, max_bytes=16384, label="test output")
    (output / "huge_new.bin").write_bytes(b"Y" * 1500)
    try:
        wcw_runner.workspace_delta(public, output, input_max_bytes=16384, output_max_bytes=1024)
        raise AssertionError("expected ValueError for oversized added output over large input")
    except ValueError as exc:
        assert "exceeds its byte limit" in str(exc)


def test_delete_and_replace_or_in_place_overwrite_cannot_bypass_output_max_bytes(tmp_path: Path):
    source, task_md = _make_minimal_source(tmp_path, large_bytes=4096)
    task = wcw_runner.parse_task(task_md, source_root=source)
    public = wcw_runner.stage_public_workspace(task.workspace, tmp_path / "public")

    # Attack A: delete 4096-byte input and write 2048-byte new file (total tree < 4096 + 1024, but delta > 1024).
    out_delete = tmp_path / "out_delete"
    wcw_runner._copy_safe_tree(public, out_delete, max_bytes=16384, label="test output")
    (out_delete / "first_half.mp4").unlink()
    (out_delete / "smuggled.bin").write_bytes(b"S" * 2048)
    try:
        wcw_runner.workspace_delta(public, out_delete, input_max_bytes=16384, output_max_bytes=1024)
        raise AssertionError("expected ValueError for delete-and-replace > output_max_bytes")
    except ValueError as exc:
        assert "exceeds its byte limit" in str(exc)

    # Attack B: overwrite 4096-byte input in-place with different content of identical size.
    out_overwrite = tmp_path / "out_overwrite"
    wcw_runner._copy_safe_tree(public, out_overwrite, max_bytes=16384, label="test output")
    (out_overwrite / "first_half.mp4").write_bytes(b"Z" * 4096)
    try:
        wcw_runner.workspace_delta(public, out_overwrite, input_max_bytes=16384, output_max_bytes=1024)
        raise AssertionError("expected ValueError for in-place overwrite > output_max_bytes")
    except ValueError as exc:
        assert "exceeds its byte limit" in str(exc)


def test_spacious_staging_dir_used_cleaned_and_symlink_refused(tmp_path: Path):
    source, _ = _make_minimal_source(tmp_path, large_bytes=64)
    settings = wcw_runner.RunnerSettings(
        image="wildclaw@sha256:" + "1" * 64,
        proxy_advertise_host="host.docker.internal",
    )
    staging = tmp_path / "run_dir" / "transfer_temp"
    runner = wcw_runner.WildClawOpenClawRunner(settings, source_root=source, staging_dir=staging)
    assert runner.staging_dir == staging.resolve()

    # Normal exit cleanup
    with runner._temp_directory("rsi-wildclaw-task-") as created:
        created_path = Path(created)
        assert created_path.parent == staging.resolve()
        assert created_path.name.startswith("rsi-wildclaw-task-")
        (created_path / "probe.bin").write_bytes(b"ok")
    assert not created_path.exists()
    assert list(staging.iterdir()) == []

    # Exception exit cleanup
    errored_path = None
    try:
        with runner._temp_directory("rsi-wildclaw-grade-") as created:
            errored_path = Path(created)
            assert errored_path.parent == staging.resolve()
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert errored_path is not None and not errored_path.exists()
    assert list(staging.iterdir()) == []

    # Symlink refusal
    real_dir = tmp_path / "real_staging"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_staging"
    os.symlink(real_dir, sym_dir)
    try:
        wcw_runner.WildClawOpenClawRunner(settings, source_root=source, staging_dir=sym_dir)
        raise AssertionError("expected ValueError for symlink staging_dir")
    except ValueError as exc:
        assert "symlink" in str(exc)

    # Empty string refusal
    try:
        wcw_runner.WildClawOpenClawRunner(settings, source_root=source, staging_dir="  ")
        raise AssertionError("expected ValueError for empty staging_dir")
    except ValueError as exc:
        assert "empty" in str(exc)


def test_host_staging_dir_and_runner_factory_kwargs(tmp_path: Path):
    assert wcw_eval.host_staging_dir(SimpleNamespace()) is None
    assert wcw_eval.host_staging_dir(SimpleNamespace(run_dir=tmp_path / "r1")) == tmp_path / "r1/transfer_temp"

    staging = tmp_path / "r1/transfer_temp"
    assert wcw_eval.runner_factory_kwargs(wcw_runner.WildClawOpenClawRunner, staging_dir=staging) == {
        "staging_dir": staging,
    }
    assert wcw_eval.runner_factory_kwargs(wcw_runner.WildClawOpenClawRunner, staging_dir=None) == {}

    def legacy_factory(settings, *, source_root, containers):
        return (settings, source_root, containers)

    def modern_factory(settings, *, source_root, containers, staging_dir=None):
        return (settings, source_root, containers, staging_dir)

    def kwargs_factory(settings, **kwargs):
        return (settings, kwargs)

    assert wcw_eval.runner_factory_kwargs(legacy_factory, staging_dir=staging) == {}
    assert wcw_eval.runner_factory_kwargs(modern_factory, staging_dir=staging) == {"staging_dir": staging}
    assert wcw_eval.runner_factory_kwargs(kwargs_factory, staging_dir=staging) == {"staging_dir": staging}


def test_evaluate_e2e_large_input_and_staging_dir_cleanup(tmp_path: Path):
    import json
    from contextlib import contextmanager

    source, task_md = _make_minimal_source(tmp_path, large_bytes=4096)
    task = wcw_runner.parse_task(task_md, source_root=source)
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "AGENTS.md").write_text("Solve carefully.\n", encoding="utf-8")
    staging = tmp_path / "run_dir" / "transfer_temp"
    evidence = tmp_path / "evidence"

    observed_parents: list[Path] = []
    copied_in_public: list[Path] = []

    class _FakeContainers:
        @contextmanager
        def lease(self, name, image, **kwargs):
            yield name

        def stop(self, name, **kwargs):
            pass

        def exec(self, name, argv, **kwargs):
            cmd = " ".join(argv)
            if "rsi-wildclaw-grade" in cmd:
                return wcw_runner.CommandResult(returncode=0, stdout=json.dumps({"overall_score": 0.75}))
            return wcw_runner.CommandResult(returncode=0, stdout="ok")

        def copy_in(self, name, src, dst, **kwargs):
            src_path = Path(src)
            if dst == wcw_runner._APP_PATH and src_path.name == "public":
                copied_in_public.append(src_path)
                observed_parents.append(src_path.parent.parent)
            if dst == wcw_runner._GRADER_RUNNER_PATH:
                observed_parents.append(src_path.parent.parent)

        def copy_out(self, name, src, dst, **kwargs):
            dst_path = Path(dst)
            if src == wcw_runner._WORKSPACE_PATH:
                # Copy back the staged large input with u+rwX normalization + a small output file.
                wcw_runner._copy_safe_tree(copied_in_public[-1], dst_path, max_bytes=16384, label="fake out")
                for item in dst_path.rglob("*"):
                    if item.is_file():
                        item.chmod((item.stat().st_mode & 0o777) | 0o600)
                (dst_path / "highlights.txt").write_text("goal!\n", encoding="utf-8")
            elif src == wcw_runner._TRANSCRIPT_PATH:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                dst_path.write_text("", encoding="utf-8")
            return wcw_runner.CommandResult(returncode=0)

    settings = wcw_runner.RunnerSettings(
        image="wildclaw@sha256:" + "1" * 64,
        proxy_advertise_host="host.docker.internal",
        input_max_bytes=16384,
        output_max_bytes=1024,
        gateway_ready_s=0.001,
    )
    runner = wcw_runner.WildClawOpenClawRunner(
        settings, source_root=source, containers=_FakeContainers(), staging_dir=staging,
    )
    proxy = wcw_runner.ProxyEndpoint("http://host.docker.internal:4321/v1", "scoped-key", "wildclaw-target", "scope-1")
    results = runner.evaluate(candidate, [task], proxy, evidence_dir=evidence)
    assert len(results) == 1
    res = results[0]
    assert res.error is None, res.error
    assert res.scored is True
    assert res.overall_score == 0.75
    assert "first_half.mp4" not in res.delta["changed"]
    assert "highlights.txt" in res.delta["changed"]
    # Both rsi-wildclaw-task-* and rsi-wildclaw-grade-* lived under staging_dir and were cleaned up.
    assert len(observed_parents) == 2
    assert all(p == staging.resolve() for p in observed_parents)
    assert staging.is_dir() and list(staging.iterdir()) == []
