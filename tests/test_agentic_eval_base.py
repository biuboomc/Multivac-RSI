"""Tests for the shared agentic evaluation base modules in multivac_rsi_evals_harness_support."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import multivac_rsi  # noqa: F401 - activates plugins/*/src on sys.path

SUPPORT_DIR = (
    Path(__file__).resolve().parents[1]
    / "plugins"
    / "multivac-rsi-evals-harness-support"
    / "src"
    / "multivac_rsi_evals_harness_support"
)
SHARED_MODULES = (
    "unit_pool.py",
    "paired_scoring.py",
    "agentic_eval_base.py",
    "outer_harness_base.py",
)
FORBIDDEN_SCHEDULER_WORDS = ("rjob", "pjlab", "brainpp", "rlaunch", "slurm", "k8s")
FORBIDDEN_TASK_WORDS = ("osworld", "wildclaw", "mubench", "robocasa")


# ---------------------------------------------------------------------------
# Guardrail #1: Scheduler-agnostic & task-agnostic AST/text invariants
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("filename", SHARED_MODULES)
def test_shared_modules_are_scheduler_and_task_agnostic(filename):
    path = SUPPORT_DIR / filename
    assert path.is_file(), f"missing shared module {path}"
    text = path.read_text(encoding="utf-8")
    ast.parse(text, filename=str(path))
    lowered = text.lower()
    for word in FORBIDDEN_SCHEDULER_WORDS + FORBIDDEN_TASK_WORDS:
        assert word not in lowered, f"forbidden reference {word!r} found in {filename}"


# ---------------------------------------------------------------------------
# unit_pool.py
# ---------------------------------------------------------------------------

def test_unit_pool_container_device_config_and_wall_checks():
    from multivac_rsi_evals_harness_support import unit_pool

    compute, unit = unit_pool.container_device_config(
        {"backend": "fake", "options": {"host_data_dirs": ["/data/a"]}},
        {"image": "img@sha256:" + "a" * 64, "cpu": 4, "mem_gb": 16, "wall_s": 7200},
        subject="Sample",
        min_cpu=2,
        min_mem_gb=8,
        extra_host_data_dirs=["/data/a/sub", "/data/b"],
    )
    assert compute["backend"] == "fake"
    assert compute["options"]["host_data_dirs"] == ["/data/a", "/data/b"]
    assert unit["max_leases"] == 64

    with pytest.raises(ValueError, match="fit inside container_unit"):
        unit_pool.container_device_config(
            {"backend": "fake"},
            {"image": "img@sha256:" + "a" * 64, "cpu": 2, "mem_gb": 8},
            min_cpu=4,
            min_mem_gb=8,
        )

    assert unit_pool.concurrency_option(None) == 1
    assert unit_pool.concurrency_option(2, max_concurrent_units=4) == 2
    with pytest.raises(ValueError, match="positive integer"):
        unit_pool.concurrency_option(True)
    with pytest.raises(ValueError, match="shared-file"):
        unit_pool.concurrency_option(2, transport={"delivery": "shared_file"}, forbid_shared_file=True)
    with pytest.raises(ValueError, match="at most 4"):
        unit_pool.concurrency_option(5, max_concurrent_units=4, max_unit_cpu=8, max_unit_mem_gb=16)

    unit_pool.assert_round_fits_its_units(
        {"cpu": 8, "mem_gb": 16}, 4, max_unit_cpu=8, max_unit_mem_gb=16, max_concurrent_units=4
    )
    with pytest.raises(ValueError, match="at most 8 CPU"):
        unit_pool.assert_round_fits_its_units(
            {"cpu": 12, "mem_gb": 16}, 2, max_unit_cpu=8, max_unit_mem_gb=16, max_concurrent_units=4
        )

    # Strided wall check: 4 tasks of 1000s over concurrency 2 -> 2000s + 600s setup + 3600s margin = 6200s
    tasks = [1000, 1000, 1000, 1000]
    unit_pool.assert_lease_wall_fits(
        tasks, task_cost_fn=lambda t: t, setup_s=600, unit={"wall_s": 6200}, concurrency=2, margin_s=3600
    )
    with pytest.raises(ValueError, match="wall_s"):
        unit_pool.assert_lease_wall_fits(
            tasks, task_cost_fn=lambda t: t, setup_s=600, unit={"wall_s": 6199}, concurrency=2, margin_s=3600
        )


def test_unit_pool_leases_rollback_and_parallel_sharding(monkeypatch):
    from multivac_rsi.compute import containers as containers_mod
    from multivac_rsi.compute import readiness as readiness_mod
    from multivac_rsi_evals_harness_support import unit_pool

    released = []
    closed = []
    requested = []

    class FakeCompute:
        def request(self, spec):
            if len(requested) == 1 and spec.label.endswith("-2-containers"):
                raise RuntimeError("second unit denied")
            lid = f"lease-{len(requested) + 1}"
            requested.append((lid, spec))
            return lid

        def release(self, lid):
            released.append(lid)

    class FakeBoxes:
        def __init__(self, lid):
            self.lid = lid

        def close(self):
            closed.append(self.lid)

    fake_compute = FakeCompute()
    fake_host = SimpleNamespace(host_compute=lambda: fake_compute)
    monkeypatch.setattr(readiness_mod, "wait_compute_ready", lambda c, l, t: "READY")
    monkeypatch.setattr(containers_mod.LeaseContainers, "on_lease", classmethod(lambda cls, c, l, label="": FakeBoxes(l)))

    unit = {"image": "img@sha256:" + "a" * 64, "cpu": 4, "mem_gb": 16, "wall_s": 3600, "ready_timeout_s": 60}
    with pytest.raises(RuntimeError, match="second unit denied"):
        with unit_pool.container_leases(fake_host, unit, count=2, label="test"):
            pass
    # First lease and its boxes must be cleaned up on second lease failure
    assert closed == ["lease-1"]
    assert released == ["lease-1"]

    requested.clear()
    closed.clear()
    released.clear()

    class GoodCompute:
        def request(self, spec):
            lid = f"ok-{len(requested) + 1}"
            requested.append(lid)
            return lid

        def release(self, lid):
            released.append(lid)

    good_host = SimpleNamespace(host_compute=lambda: GoodCompute())
    with unit_pool.container_leases(good_host, unit, count=2, label="u") as leases:
        assert len(leases) == 2
        tasks = [f"t{i}" for i in range(5)]
        seen_shares = []

        def run_share(unit_item, share):
            seen_shares.append((unit_item[1], list(share)))
            return [f"{s}-done" for s in share]

        results = unit_pool.evaluate_in_parallel(leases, tasks, run_share, task_key=lambda t: t)
        assert results == [f"t{i}-done" for i in range(5)]
        assert sorted(seen_shares) == [("ok-1", ["t0", "t2", "t4"]), ("ok-2", ["t1", "t3"])]
    assert closed == ["ok-2", "ok-1"]
    assert released == ["ok-2", "ok-1"]


# ---------------------------------------------------------------------------
# paired_scoring.py
# ---------------------------------------------------------------------------

def test_paired_scoring_receipts_gain_outcomes_and_splits(tmp_path):
    from multivac_rsi import outcome_classes
    from multivac_rsi_evals_harness_support import paired_scoring

    ref_dir = tmp_path / "ref"
    for name, payload in [
        ("task-001", {"task_id": "t1", "overall_score": 0.2, "scored": True}),
        ("task-002", {"task_id": "t2", "overall_score": 0.8, "scored": True}),
        ("task-003", {"task_id": "t3", "overall_score": 0.0, "scored": False}),
    ]:
        d = ref_dir / name
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    (ref_dir / "receipt.json").write_text(
        json.dumps({"evaluator_fingerprint": "fp1", "model_fingerprint": "m1"}), encoding="utf-8"
    )

    pair = paired_scoring.paired_reference_round(
        {"paired_reference": {"run_dir": str(ref_dir)}}, fingerprint="fp1", expected_model="m1"
    )
    assert pair is not None and pair[0] == ref_dir
    with pytest.raises(ValueError, match="different protocol"):
        paired_scoring.checked_reference_receipt(
            {"evaluator_fingerprint": "other"}, fingerprint="fp1", what="receipt"
        )

    cand = [
        SimpleNamespace(task_id="t1", overall_score=0.6, scored=True, error=None, agent_timed_out=False),
        SimpleNamespace(task_id="t2", overall_score=0.0, scored=False, error="agent_timeout", agent_timed_out=True),
        SimpleNamespace(task_id="t3", overall_score=1.0, scored=True, error=None, agent_timed_out=False),
    ]
    # Intersection of scored tasks is {t1}: 0.6 - 0.2 = 0.4
    gain, count = paired_scoring.checked_paired_scored_gain(cand, ref_dir, where="gate")
    assert count == 1 and gain == pytest.approx(0.4)

    unpaired = [SimpleNamespace(task_id="t3", overall_score=1.0, scored=True)]
    with pytest.raises(ValueError, match="nothing to compare"):
        paired_scoring.checked_paired_scored_gain(unpaired, ref_dir, where="gate")

    summary = paired_scoring.task_outcomes(
        cand,
        outcome_fn=lambda r: paired_scoring.task_outcome(
            r, force_error_prefixes=("no_model_answer",), timeout_attr="agent_timed_out"
        ),
        key_fn=lambda i, r: r.task_id,
    )
    assert summary["classes"]["t1"] == outcome_classes.SCORED
    assert summary["classes"]["t2"] == outcome_classes.TIMEOUT
    assert summary["classes"]["t3"] == outcome_classes.SCORED

    # TaskSetSplits disjointness & held-out guard
    class StrictSplits(paired_scoring.TaskSetSplits):
        REQUIRE_HELD_OUT = True

    with pytest.raises(ValueError, match="held-out split"):
        StrictSplits({"gate": {"id": "gate", "upstream_git_commit": "abc"}}, gate="gate")

    splits = StrictSplits(
        {
            "gate": {"id": "gate", "sha256": "s1", "upstream_git_commit": "abc", "items": ["t1"]},
            "final": {"id": "final", "sha256": "s2", "upstream_git_commit": "abc", "items": ["t1"]},
        },
        gate="gate",
    )
    with pytest.raises(ValueError, match="disjoint"):
        splits.parse_splits(
            tmp_path,
            parse_split_fn=lambda root, split, prof: [SimpleNamespace(id=x) for x in prof["items"]],
            task_key_fn=lambda t: t.id,
            manifest_fn=lambda tasks: {"ids": [t.id for t in tasks]},
        )


# ---------------------------------------------------------------------------
# agentic_eval_base.py
# ---------------------------------------------------------------------------

def test_agentic_eval_base_cap_gpu_leases_pre_lease_and_paired_passes(tmp_path, monkeypatch):
    from multivac_rsi_evals_harness_support import agentic_eval_base, served_weights

    class SubWeights(agentic_eval_base.ServedAgenticWeightsBase):
        OUTPUT_CAP_PATH = ("model_max_tokens",)
        OUTPUT_CAP_LABEL = "enforced by sample unit loop"

    # Guardrail #2: classmethod preserved via inspect.getattr_static
    assert isinstance(inspect.getattr_static(SubWeights, "enforced_output_cap"), classmethod)
    assert SubWeights.enforced_output_cap({"model_max_tokens": 8192}) == (
        8192,
        "model_max_tokens (enforced by sample unit loop)",
    )
    assert SubWeights.enforced_output_cap({}) is None

    serve = served_weights.ServeSettings(
        image="reg/vllm@sha256:" + "a" * 64, context=4096, served_model="m", gpu=2
    )
    inst = SubWeights(serve=serve, unit_lease_count=3)
    assert inst.required_gpu_leases() == [
        {"gpu": 2, "role": "deploy", "label": "the candidate's weights served for one round"},
        {"gpu": 0, "role": "heval", "label": "container task unit 1"},
        {"gpu": 0, "role": "heval", "label": "container task unit 2"},
        {"gpu": 0, "role": "heval", "label": "container task unit 3"},
    ]
    assert inst.required_candidate_producer() == "training_service"

    # Pre-lease adapter_form_check: full checkpoint refused before any lease
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    (full_dir / "config.json").write_text("{}", encoding="utf-8")
    (full_dir / "model-00001-of-00001.safetensors").write_bytes(b"w")
    assert agentic_eval_base.adapter_form_check(full_dir, baseline=True, pair_base=True)[0] == "full"
    with pytest.raises(ValueError, match="PEFT adapter"):
        agentic_eval_base.adapter_form_check(full_dir, baseline=False, pair_base=True)

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"a")
    assert agentic_eval_base.adapter_form_check(adapter_dir, baseline=False, pair_base=True) == ("adapter", 8)

    # Paired served passes
    @contextmanager
    def fake_served(host, settings, weights, *, adapter=None, label=None, journal_fields=None):
        yield "http://127.0.0.1:8000/v1", {"form": "adapter_over_base" if adapter else "full"}

    monkeypatch.setattr(agentic_eval_base, "served_target", fake_served)
    seen_models = []
    results, paired, facts = agentic_eval_base.run_paired_served_passes(
        object(),
        serve,
        weights=full_dir,
        adapter=adapter_dir,
        pair_base=True,
        run_pass=lambda url, model, _facts, is_base: (seen_models.append((model, is_base)), [model])[1],
    )
    assert seen_models == [("m", False), ("m-base", True)]
    assert results == ["m"] and paired == ["m-base"] and facts["form"] == "adapter_over_base"


# ---------------------------------------------------------------------------
# outer_harness_base.py
# ---------------------------------------------------------------------------

def test_outer_harness_base_worker_and_failure_manifest(tmp_path, monkeypatch):
    from multivac_rsi.runner import engines
    from multivac_rsi_evals_harness_support import outer_harness_base

    settings = outer_harness_base.OuterWorkerSettings(
        image="img@sha256:" + "a" * 64, runtime_source_root=tmp_path
    )
    assert settings.protocol()["runtime"] == "staged-multivac-rsi-source"
    score = outer_harness_base.OuterHarnessScore(results=(), builder_manifest={"status": "ok"})
    assert score.builder_deadline is False

    outer_dir = tmp_path / "outer"
    outer_dir.mkdir()
    (outer_dir / "AGENTS.md").write_text("Outer instructions.\n", encoding="utf-8")
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    (seed_dir / "AGENTS.md").write_text("Seed.\n", encoding="utf-8")
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Build target.\n", encoding="utf-8")
    cred = tmp_path / "cred"
    cred.write_text("super-secret-token", encoding="utf-8")

    class FakeDsh:
        def start(self, *, workdir, config):
            self.workdir = Path(workdir)

        def run_turn(self, prompt_text, *, session_id):
            (self.workdir / "self" / "harness" / "AGENTS.md").write_text("Updated.\n", encoding="utf-8")
            return SimpleNamespace(status="ok")

        def stop(self):
            pass

    monkeypatch.setattr(engines, "DshHarness", FakeDsh)
    out_dir = tmp_path / "out"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps(
            {
                "schema_version": "sample.v1",
                "outer_harness": str(outer_dir),
                "inner_seed": str(seed_dir),
                "workdir": str(tmp_path / "work"),
                "output": str(out_dir),
                "prompt": str(prompt),
                "credential_file": str(cred),
                "session_id": "s1",
                "driver": {"kind": "openai_compatible", "api_key_env": "RSI_SAMPLE_OUTER_KEY"},
            }
        ),
        encoding="utf-8",
    )
    worker_cfg = outer_harness_base.OuterHarnessWorkerConfig(schema_version="sample.v1")
    rc = outer_harness_base.worker_main([str(cfg)], worker_config=worker_cfg)
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "ok"
    assert manifest["generated_harness"]["files"] == ["AGENTS.md"]
    assert "super-secret-token" not in json.dumps(manifest)

    # Bad schema writes failure manifest without leaking exception details
    bad_out = tmp_path / "bad_out"
    bad_cfg = tmp_path / "bad_cfg.json"
    bad_cfg.write_text(json.dumps({"schema_version": "wrong", "output": str(bad_out)}), encoding="utf-8")
    assert outer_harness_base.worker_main([str(bad_cfg)], worker_config=worker_cfg) == 2
    bad_manifest = json.loads((bad_out / "manifest.json").read_text(encoding="utf-8"))
    assert bad_manifest == {"schema_version": "sample.v1", "status": "error", "error_kind": "builder_failed"}


def test_outer_harness_evaluators_stage_harness_support_package():
    import importlib
    from multivac_rsi_evals_harness_support import outer_harness_base

    assert "stage_platform_runtime(" in inspect.getsource(outer_harness_base)
    for mod_name in (
        "multivac_rsi_evals_osworld.outer_harness_evaluation",
        "multivac_rsi_evals_wildclaw.outer_harness_evaluation",
    ):
        mod = importlib.import_module(mod_name)
        assert "multivac_rsi_evals_harness_support" in getattr(mod, "WORKER_PACKAGES", ())
        source = inspect.getsource(mod)
        assert "WORKER_PACKAGES" in source
        assert "build_inner_harness(" in source


def test_wildclaw_evaluator_fingerprint_hashes_agentic_eval_base(tmp_path, monkeypatch):
    import importlib
    from multivac_rsi_evals_harness_support import agentic_eval_base

    wc_eval = importlib.import_module("multivac_rsi_evals_wildclaw.evaluation")
    fake_base = tmp_path / "agentic_eval_base.py"
    fake_base.write_text("# v1\n", encoding="utf-8")
    monkeypatch.setattr(agentic_eval_base, "__file__", str(fake_base))
    fp1 = wc_eval.evaluator_fingerprint({"concurrency": 1})
    fake_base.write_text("# v2\n", encoding="utf-8")
    fp2 = wc_eval.evaluator_fingerprint({"concurrency": 1})
    assert fp1 != fp2
