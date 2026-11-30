"""Sealed run-local training weights, intra-run hardlink dedup, and promote-on-finalize."""
from __future__ import annotations

from dataclasses import replace
import errno
import json
import os
from pathlib import Path
import shutil
import stat
import sys

import pytest

from conftest import make_task
from multivac_rsi import weight_sets
from multivac_rsi.adapters import ArtifactStoreAdapter
from multivac_rsi.artifacts import (
    SEALED_MARKER,
    SHARE_REFUSAL_RECORD,
    ArtifactStore,
    ObjectStore,
    _check_scoped_no_links,
    is_sealed_artifact,
    object_store_scope,
)
from multivac_rsi.candidate import CandidateArtifactBinding
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import LeaseSpec, Requester, Role
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.host import Host
from multivac_rsi.run_config import RunConfig, run_from_config
from multivac_rsi.storage import StorageGuard
from multivac_rsi.task_setup import DefaultTaskSetup
from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.training_runtime import training_adapter_from_config
from test_eval_broker_adapter import _external_package
from test_python_method_training import METHOD
from test_run_config import setup_config, worker_settings


class _Journal:
    def __init__(self):
        self.rows: list[dict] = []

    def append(self, event: str, **fields):
        self.rows.append({"event": event, **fields})


def _make_evaluator(tmp_path: Path) -> dict:
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(
        """import json, pathlib, sys
model = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
raw = (model / "model.safetensors").read_text(); value = 0.1 if raw == "initial" else float(raw)
out.write_text(json.dumps({"metrics": {"score": value}}))
""",
        encoding="utf-8",
    )
    return {
        "adapter": "command",
        "candidate_kind": "final_model",
        "modality": "llm",
        "suite": "protocol",
        "feedback": "aggregate",
        "backend_api_version": "multivac_rsi.evaluation_backend.v1",
        "execution_mode": "async",
        "baseline": {"reference_id": "ref0", "metric": "score"},
        "metrics": [{"id": "score", "direction": "maximize"}],
        "evaluator_runtime": {
            "fingerprint": "fixed-cpu-protocol",
            "command": [sys.executable, str(evaluator), "{candidate}", "{receipt}"],
        },
    }


def _make_method_host(tmp_path: Path, *, objects_dir: Path | None = None, share_base: bool = False):
    task = make_task(strict=False, train_gpu=0, extra={"service_only_roles": ["train"]})
    base = tmp_path / "base_model"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"initial")
    if objects_dir is not None and share_base:
        with object_store_scope(objects_dir):
            host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
            model = host.artifacts.add_path(base)
    elif objects_dir is not None:
        host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
        model = host.artifacts.add_path(base)
    else:
        host = Host.create(task, LocalProcessBackend(tmp_path / "units"), tmp_path / "run")
        model = host.artifacts.add_path(base)
    bundle = host.workspace / "methods/one"
    bundle.mkdir(parents=True)
    (bundle / "run.py").write_text(METHOD, encoding="utf-8")
    (bundle / "aux.txt").write_text("1", encoding="utf-8")
    cfg = {
        "adapter": "python_method",
        "algorithm": "custom-research",
        "entrypoint": "run.py",
        "python": sys.executable,
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 30},
        "output_subdir": "final_model",
        "required_output_files": ["config.json"],
        "nonempty_output_globs": ["*.safetensors"],
    }
    return host, model, bundle, cfg


def _assert_sealed_tree(path: Path) -> None:
    marker = path.parent / SEALED_MARKER
    assert marker.is_file() and not marker.is_symlink()
    assert is_sealed_artifact(path)
    root_mode = stat.S_IMODE(path.stat().st_mode)
    assert (root_mode & 0o700) == 0o700 and (root_mode & 0o022) == 0, (
        f"expected owner rwx and no group/other write on {path}, got {oct(root_mode)}"
    )
    for item in path.rglob("*"):
        mode = stat.S_IMODE(item.stat().st_mode)
        if item.is_dir():
            assert (mode & 0o700) == 0o700 and (mode & 0o022) == 0, (
                f"expected owner rwx and no group/other write on dir {item}, got {oct(mode)}"
            )
        elif item.is_file():
            assert (mode & 0o222) == 0, f"expected no write bits on {item}, got {oct(mode)}"
            assert (mode & 0o555) == mode, f"expected <= 0o555 on {item}, got {oct(mode)}"


def test_training_output_stays_run_local_and_sealed(tmp_path: Path):
    objects_dir = tmp_path / "objects"
    with object_store_scope(objects_dir):
        host, model, bundle, cfg = _make_method_host(tmp_path, objects_dir=objects_dir, share_base=False)
        try:
            # Verify PolicyGateway.get(..., share=False, seal=True) directly.
            lid = host.gateway.request(LeaseSpec(Role.WORKER, "cpu-label", 30, gpu=0))
            host.gateway.wait(lid, "READY", 5)
            try:
                unit_dir = Path(host.backend._units[host.gateway._live[lid].handle].dir) / "gw_out"
                unit_dir.mkdir(parents=True, exist_ok=True)
                (unit_dir / "weights.safetensors").write_bytes(b"gw-weights")
                (unit_dir / "sub").mkdir(exist_ok=True)
                (unit_dir / "sub" / "cfg.json").write_text("{}", encoding="utf-8")
                gw_ref = host.gateway.get(lid, "/gw_out", share=False, seal=True)
            finally:
                host.gateway.release(lid)

            assert [p.name for p in (objects_dir / "objects").iterdir()] == [model.sha256]
            assert not (objects_dir / "objects" / gw_ref.sha256).exists()
            gw_path = host.artifacts.resolve(gw_ref)
            _assert_sealed_tree(gw_path)
            assert host.artifacts.is_sealed(gw_path)
            assert host.artifacts.resolve(replace(gw_ref, name="")) == gw_path

            # Verify TrainService output collection stays run-local and sealed.
            adapter = training_adapter_from_config(cfg)
            data = host.artifacts.add_path(bundle)
            plan = adapter.prepare(model=model, data=data, recipe={"steps": 1}, artifacts=host.artifacts)
            result = adapter.train(plan, service=host.agent_context().train, artifacts=host.artifacts)
            assert result.ok and result.candidate is not None
            train_ref = result.candidate.artifacts[0]
            train_path = host.artifacts.resolve(train_ref)
            _assert_sealed_tree(train_path)
            assert host.artifacts.is_sealed(train_path)
            assert host.artifacts.resolve(replace(train_ref, name="")) == train_path
            # Only data/base might be in objects if added with share=True; training output is NOT.
            # Here base and data were added inside object_store_scope, so verify train_ref.sha256 is NOT in objects/.
            assert not (objects_dir / "objects" / train_ref.sha256).exists()
        finally:
            host.close()


def test_bound_training_artifact_freeze_and_restore_share_three_run_local_inodes(tmp_path: Path):
    objects_dir = tmp_path / "objects"
    with object_store_scope(objects_dir):
        host, model, _bundle, cfg = _make_method_host(tmp_path, objects_dir=objects_dir, share_base=True)
        try:
            adapter = training_adapter_from_config(cfg)
            action = TrainingAction(
                adapter=adapter,
                service=host.agent_context().train,
                artifacts=host.artifacts,
                model=model,
                policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)),
                workroot=host.workspace,
                data_roots=("methods",),
                run_dir=host.run_dir / "control/training",
                journal=host.trajectory_journal(),
                startup_authority={"fixture": "method"},
            )
            host.bind_training_action(action)
            broker = EvalBroker.open_from_package(
                _external_package(_make_evaluator(tmp_path)),
                workroot=host.workspace,
                run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(),
            )
            host.bind_eval_session(broker=broker)
            action.bind_evaluator(broker)

            (host.workspace / "request.json").write_text(
                json.dumps({"data_path": "methods/one", "changes": {"/steps": 2}}),
                encoding="utf-8",
            )
            action.submit({"path": "request.json", "request_id": "job1"})
            assert action.call("wait", {"job_id": "job1", "timeout_s": 60})["state"] == "completed"

            cand_ref = action.candidate_for_job("job1").artifacts[0]
            art_path = host.artifacts.resolve(cand_ref)
            binding = CandidateArtifactBinding(cand_ref, {"source": "training", "job_id": "job1"}, art_path)
            broker.submit_artifact(
                {
                    "kind": "final_model",
                    "attempt_id": "att-1",
                    "rationale": "bound training candidate",
                    "changed_surface": "training_data",
                    "async": True,
                },
                binding,
            )
            assert broker.wait_attempt({"attempt_id": "att-1", "timeout_s": 30})["status"] == "completed"

            frozen_path = Path(broker._history[-1].candidate_ref["frozen_path"])
            cand_art_ref = broker._history[-1].candidate_ref["artifact"]
            from multivac_rsi.candidate import ArtifactRef
            cand_art_path = broker.artifact_adapter._store.resolve(ArtifactRef(**cand_art_ref))

            assert art_path.is_relative_to(host.run_dir)
            assert cand_art_path.is_relative_to(host.run_dir)
            assert frozen_path.is_relative_to(host.run_dir)

            f1 = (art_path / "model.safetensors").stat()
            f2 = (cand_art_path / "model.safetensors").stat()
            f3 = (frozen_path / "model.safetensors").stat()
            assert f1.st_ino == f2.st_ino == f3.st_ino
            assert f1.st_nlink == 3
            assert not (objects_dir / "objects" / cand_ref.sha256).exists()

            census = weight_sets.census(host.run_dir)
            matched = [s for s in census.sets if art_path in s.paths]
            assert len(matched) == 1
            ws = matched[0]
            assert len(ws.paths) == 3
            assert ws.links_outside is False
            assert ws.frees_bytes == ws.bytes > 0
        finally:
            host.close()


def test_mutable_workspace_submission_is_never_hardlinked(tmp_path: Path):
    objects_dir = tmp_path / "objects"
    with object_store_scope(objects_dir):
        host, _model, _bundle, _cfg = _make_method_host(tmp_path, objects_dir=objects_dir, share_base=True)
        try:
            broker = EvalBroker.open_from_package(
                _external_package(_make_evaluator(tmp_path)),
                workroot=host.workspace,
                run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(),
            )
            cand_dir = host.workspace / "mutable_cand"
            cand_dir.mkdir(parents=True)
            (cand_dir / "config.json").write_text("{}", encoding="utf-8")
            (cand_dir / "model.safetensors").write_text("0.42", encoding="utf-8")
            ws_ino = (cand_dir / "model.safetensors").stat().st_ino

            broker.submit_attempt(
                {
                    "kind": "final_model",
                    "path": "mutable_cand",
                    "attempt_id": "agent-mutable",
                    "rationale": "agent workspace candidate",
                    "changed_surface": "weights",
                    "async": True,
                },
                requester=Requester.AGENT,
            )
            assert broker.wait_attempt({"attempt_id": "agent-mutable", "timeout_s": 30})["status"] == "completed"
            frozen_path = Path(broker._history[-1].candidate_ref["frozen_path"])
            assert (frozen_path / "model.safetensors").stat().st_ino != ws_ino

            (cand_dir / "model.safetensors").write_bytes(b"mutated-in-workspace")
            assert (frozen_path / "model.safetensors").read_text() == "0.42"
            from multivac_rsi.candidate import ArtifactRef
            stored = broker.artifact_adapter._store.resolve(
                ArtifactRef(**broker._history[-1].candidate_ref["artifact"])
            )
            assert (stored / "model.safetensors").read_text() == "0.42"
        finally:
            host.close()


def test_storage_guard_eviction_reclaims_all_three_run_local_paths_without_orphan_objects(tmp_path: Path):
    objects_dir = tmp_path / "objects"
    with object_store_scope(objects_dir):
        host, model, _bundle, cfg = _make_method_host(tmp_path, objects_dir=objects_dir, share_base=True)
        try:
            base_objects = [p.name for p in (objects_dir / "objects").iterdir()]
            assert base_objects == [model.sha256]

            adapter = training_adapter_from_config(cfg)
            action = TrainingAction(
                adapter=adapter,
                service=host.agent_context().train,
                artifacts=host.artifacts,
                model=model,
                policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)),
                workroot=host.workspace,
                data_roots=("methods",),
                run_dir=host.run_dir / "control/training",
                journal=host.trajectory_journal(),
                startup_authority={"fixture": "method"},
            )
            host.bind_training_action(action)
            broker = EvalBroker.open_from_package(
                _external_package(_make_evaluator(tmp_path)),
                workroot=host.workspace,
                run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(),
            )
            host.bind_eval_session(broker=broker)
            action.bind_evaluator(broker)

            guard_journal = _Journal()
            guard = StorageGuard(
                host.run_dir,
                {},
                guard_journal,
                weight_sets=3,
                object_store=objects_dir,
            )

            # Run 3 training+eval rounds with decreasing/non-improving scores after round 1
            # so round 1 stays best, round 2 is superseded once round 3 starts.
            # Round 1: steps=10 -> score 11.0 (best)
            # Round 2: steps=5  -> score 6.0 (superseded once round 3 is submitted!)
            # Wait: at round 3 submit, census has: base (1) + round 1 (1) + round 2 (1) = 3 > room(2),
            # so round 2 is evicted right before round 3!
            r2_paths = None
            r2_expected_bytes = None
            for idx, steps in enumerate((10, 5, 2), start=1):
                guard.check("train.submit")
                req_path = host.workspace / f"req_{idx}.json"
                req_path.write_text(
                    json.dumps({"data_path": "methods/one", "changes": {"/steps": steps}}),
                    encoding="utf-8",
                )
                jid = f"r{idx}"
                action.submit({"path": req_path.name, "request_id": jid})
                assert action.call("wait", {"job_id": jid, "timeout_s": 60})["state"] == "completed"
                aid = f"eval-{idx}"
                resp = action.evaluate(
                    {
                        "job_id": jid,
                        "attempt_id": aid,
                        "rationale": f"round {idx}",
                        "changed_surface": "training_data",
                    }
                )
                assert resp["status"] in ("pending", "running", "completed")
                assert broker.wait_attempt({"attempt_id": aid, "timeout_s": 30})["status"] == "completed"
                if idx == 2:
                    c_ref = action.candidate_for_job(jid).artifacts[0]
                    r2_art = host.artifacts.resolve(c_ref)
                    census_now = weight_sets.census(host.run_dir)
                    ws2 = [s for s in census_now.sets if r2_art in s.paths][0]
                    assert len(ws2.paths) == 3
                    assert ws2.links_outside is False
                    assert ws2.frees_bytes == ws2.bytes > 0
                    assert (r2_art / "model.safetensors").stat().st_nlink == 3
                    r2_paths = list(ws2.paths)
                    r2_expected_bytes = ws2.bytes
                    r2_sha = c_ref.sha256

            evictions = [row for row in guard_journal.rows if row["event"] == "weight_set_evicted"]
            assert len(evictions) == 1
            assert evictions[0]["freed_bytes"] == r2_expected_bytes > 0
            for p in r2_paths:
                assert not p.exists(), f"evicted path still exists: {p}"

            # 0 orphan objects in store/objects/ from any training output; shared base remains untouched!
            stored_objects = {p.name for p in (objects_dir / "objects").iterdir()}
            assert model.sha256 in stored_objects
            assert r2_sha not in stored_objects
            for jid in ("r1", "r2", "r3"):
                if jid == "r2":
                    continue
                assert action.candidate_for_job(jid).artifacts[0].sha256 not in stored_objects
            assert (objects_dir / "objects" / model.sha256 / "payload" / "model.safetensors").read_bytes() == b"initial"
            assert host.artifacts.resolve(model).is_dir()
        finally:
            host.close()


def _setup_run_config_with_training(
    tmp_path: Path,
    *,
    objects_dir: Path,
    select_reference: bool = False,
    finalize_ok: bool = True,
    self_iteration_cfg: dict | None = None,
):
    run_root = tmp_path / "cfg_root"
    run_root.mkdir(parents=True, exist_ok=True)
    path, raw = setup_config(run_root)
    raw["artifact_object_store"] = str(objects_dir)
    raw["agent"].update(transport="compute_worker", worker=worker_settings())
    if self_iteration_cfg is not None:
        raw["self_iteration"] = self_iteration_cfg
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    shutil.rmtree(config.run_dir, ignore_errors=True)

    manifest = config.package / "manifest.json"
    m_raw = json.loads(manifest.read_text(encoding="utf-8"))
    m_raw["evaluation_config"]["targets"][0].update(
        candidate_kind="final_model", execution_mode="async"
    )
    manifest.write_text(json.dumps(m_raw), encoding="utf-8")

    return config


def _run_finalize_case(
    tmp_path: Path,
    monkeypatch,
    *,
    name: str,
    objects_dir: Path,
    base_dir: Path,
    select_reference: bool = False,
    finalize_ok: bool = True,
    steps: int = 7,
):
    sub_tmp = tmp_path / name
    config = _setup_run_config_with_training(sub_tmp, objects_dir=objects_dir)
    cfg = {
        "adapter": "python_method",
        "algorithm": "custom-research",
        "entrypoint": "run.py",
        "python": sys.executable,
        "lease": {"image": "cpu-label", "gpu": 0, "cpu": 1, "mem_gb": 1, "timeout_s": 30},
        "output_subdir": "final_model",
        "required_output_files": ["config.json"],
        "nonempty_output_globs": ["*.safetensors"],
    }

    class Setup(DefaultTaskSetup):
        evaluation_binding = "worker_ready"

        def bind_worker(self, host, package, compute, lease):
            bundle = host.workspace / "methods/one"
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "run.py").write_text(METHOD, encoding="utf-8")
            (bundle / "aux.txt").write_text("1", encoding="utf-8")
            model_ref = host.artifacts.add_path(base_dir)
            adapter = training_adapter_from_config(cfg)
            action = TrainingAction(
                adapter=adapter,
                service=host.agent_context().train,
                artifacts=host.artifacts,
                model=model_ref,
                policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)),
                workroot=host.workspace,
                data_roots=("methods",),
                run_dir=host.run_dir / "control/training",
                journal=host.trajectory_journal(),
                startup_authority={"fixture": "method"},
            )
            host.bind_training_action(action)
            broker = EvalBroker.open_from_package(
                _external_package(_make_evaluator(sub_tmp)),
                workroot=host.workspace,
                run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(),
            )
            broker.bind_reference("ref0", base_dir)
            host.bind_eval_session(broker=broker)
            action.bind_evaluator(broker)
            self._broker = broker
            self._action = action

        def selected_candidate(self):
            return self._broker.selected_payload_path() if self._broker.selected_attempt_id else None

        def finalize(self, host, package, report):
            if not finalize_ok:
                return {"ok": False}
            if select_reference:
                return {
                    "ok": True,
                    "selected_attempt_id": self._broker.selected_attempt_id,
                    "selected_reference_id": "ref0",
                }
            return {"ok": True, "selected_attempt_id": self._broker.selected_attempt_id}

    class Entry:
        name = "opt2_setup"

        def load(self):
            return Setup

    monkeypatch.setattr(
        "multivac_rsi.plugin_reference.metadata.entry_points",
        lambda: {"multivac_rsi.task_setups": [Entry()]},
    )
    config = replace(config, task_setup="opt2_setup")

    captured = {}

    def launch(host, spec, worker, *, stage_dir, on_ready, continuation=None, finalize_context=None):
        compute = host.host_compute()
        lease = compute.request(LeaseSpec(Role.AGENT, worker["image"], 60, gpu=0, cpu=1, mem_gb=1))
        compute.wait(lease, "READY", 1)
        try:
            on_ready(compute, lease)
            action = host.training_action()
            broker = host.evaluation_session()
            for ridx, st in enumerate((1, steps), start=1):
                req = host.workspace / f"req_{ridx}.json"
                req.write_text(json.dumps({"data_path": "methods/one", "changes": {"/steps": st}}))
                jid = f"job{ridx}"
                action.submit({"path": req.name, "request_id": jid})
                assert action.call("wait", {"job_id": jid, "timeout_s": 60})["state"] == "completed"
                aid = f"eval-{ridx}"
                action.evaluate(
                    {
                        "job_id": jid,
                        "attempt_id": aid,
                        "rationale": f"r{ridx}",
                        "changed_surface": "weights",
                    }
                )
                assert broker.wait_attempt({"attempt_id": aid, "timeout_s": 30})["status"] == "completed"
            captured["loser_sha"] = action.candidate_for_job("job1").artifacts[0].sha256
            captured["winner_sha"] = action.candidate_for_job("job2").artifacts[0].sha256
            captured["winner_art"] = host.artifacts.resolve(action.candidate_for_job("job2").artifacts[0])
            if select_reference:
                ref_sub = broker.submit_reference({"reference_id": "ref0"})
                assert broker.wait_attempt({"attempt_id": ref_sub["attempt_id"], "timeout_s": 30})["status"] == "completed"
                broker.request_final({"reference_id": "ref0"})
            else:
                broker.request_final({"attempt_id": "eval-2"})
            captured["winner_frozen"] = broker.selected_payload_path()
            return {"ok": True, "stop": "agent"}
        finally:
            compute.release(lease)

    monkeypatch.setattr("multivac_rsi.agent_worker.run_configured_worker", launch)
    report = run_from_config(config)
    return config, report, captured


def test_promote_on_finalize_adopts_winner_only_and_deduplicates_across_runs(tmp_path: Path, monkeypatch):
    objects_dir = tmp_path / "objects"
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"initial")
    with object_store_scope(objects_dir):
        base_ref = ArtifactStore(tmp_path / "seed_artifacts").add_path(base_dir)
    base_sha = base_ref.sha256

    def _run_one(name: str, *, select_reference: bool = False, finalize_ok: bool = True, steps: int = 7):
        return _run_finalize_case(
            tmp_path,
            monkeypatch,
            name=name,
            objects_dir=objects_dir,
            base_dir=base_dir,
            select_reference=select_reference,
            finalize_ok=finalize_ok,
            steps=steps,
        )

    # 1) Reference kept or finalize ok=False -> trained candidate NOT adopted
    _, _, cap_fail = _run_one("run_fail", select_reference=False, finalize_ok=False, steps=5)
    assert not (objects_dir / "objects" / cap_fail["winner_sha"]).exists()
    assert not (objects_dir / "objects" / cap_fail["loser_sha"]).exists()

    _, _, cap_ref = _run_one("run_ref", select_reference=True, finalize_ok=True, steps=6)
    assert not (objects_dir / "objects" / cap_ref["winner_sha"]).exists()
    assert not (objects_dir / "objects" / cap_ref["loser_sha"]).exists()

    # 2) Trained winner selected with ok=True -> winner adopted, loser NOT adopted
    _, report1, cap1 = _run_one("run_win1", select_reference=False, finalize_ok=True, steps=7)
    assert report1["task_finalization"]["ok"] is True
    winner_obj = objects_dir / "objects" / cap1["winner_sha"] / "payload"
    assert winner_obj.is_dir()
    assert not (objects_dir / "objects" / cap1["loser_sha"]).exists()
    assert (winner_obj / "model.safetensors").stat().st_ino == (
        cap1["winner_frozen"] / "model.safetensors"
    ).stat().st_ino
    assert (winner_obj / "model.safetensors").stat().st_ino == (
        cap1["winner_art"] / "model.safetensors"
    ).stat().st_ino
    nlink_after_first = (winner_obj / "model.safetensors").stat().st_nlink
    assert nlink_after_first >= 4

    # 3) Second run / parent-run producing the same winner sha256 deduplicates into same inode
    _, _, cap2 = _run_one("run_win2", select_reference=False, finalize_ok=True, steps=7)
    assert cap2["winner_sha"] == cap1["winner_sha"]
    assert (winner_obj / "model.safetensors").stat().st_ino == (
        cap2["winner_frozen"] / "model.safetensors"
    ).stat().st_ino
    assert (winner_obj / "model.safetensors").stat().st_nlink > nlink_after_first
    stored_final = {p.name for p in (objects_dir / "objects").iterdir()}
    assert base_sha in stored_final and cap1["winner_sha"] in stored_final
    assert cap1["loser_sha"] not in stored_final
    assert cap_fail["winner_sha"] not in stored_final
    assert cap_ref["winner_sha"] not in stored_final


def test_promote_on_finalize_oserror_does_not_fail_finalized_run(tmp_path: Path, monkeypatch):
    from multivac_rsi import artifacts as artifacts_mod

    objects_dir = tmp_path / "objects"
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"initial")

    def failing_share(_path):
        raise OSError(errno.EIO, "transient shared store error")

    monkeypatch.setattr(artifacts_mod, "share_private_copy", failing_share)
    _, report, cap = _run_finalize_case(
        tmp_path,
        monkeypatch,
        name="run_promote_oserror",
        objects_dir=objects_dir,
        base_dir=base_dir,
        select_reference=False,
        finalize_ok=True,
        steps=7,
    )
    assert report["ok"] is True
    assert report["task_finalization"]["ok"] is True
    assert not (objects_dir / "objects" / cap["winner_sha"]).exists()


def test_gateway_get_move_fast_path_and_exdev_fallback(tmp_path: Path, monkeypatch):
    from multivac_rsi import artifacts as artifacts_mod

    host, _model, _bundle, _cfg = _make_method_host(tmp_path)
    try:
        lid = host.gateway.request(LeaseSpec(Role.WORKER, "cpu-label", 30, gpu=0))
        host.gateway.wait(lid, "READY", 5)
        try:
            unit_root = Path(host.backend._units[host.gateway._live[lid].handle].dir)
            out1 = unit_root / "fast_out"
            out1.mkdir(parents=True)
            (out1 / "model.safetensors").write_bytes(b"fast-move-bytes")

            rename_calls: list[tuple[Path, Path]] = []
            orig_rename = os.rename

            def spy_rename(src, dst, *args, **kwargs):
                rename_calls.append((Path(src), Path(dst)))
                return orig_rename(src, dst, *args, **kwargs)

            monkeypatch.setattr(artifacts_mod.os, "rename", spy_rename)
            ref1 = host.gateway.get(lid, "/fast_out", share=False, seal=True)
            assert any(src.name == "fast_out" and dst.parent.name.startswith("art-") for src, dst in rename_calls)
            p1 = host.artifacts.resolve(ref1)
            assert (p1 / "model.safetensors").read_bytes() == b"fast-move-bytes"
            _assert_sealed_tree(p1)
            assert not list(host.gateway._scratch.iterdir())

            # Now force EXDEV on os.rename inside artifacts module -> must fall back cleanly to copy
            out2 = unit_root / "exdev_out"
            out2.mkdir(parents=True)
            (out2 / "model.safetensors").write_bytes(b"exdev-fallback-bytes")
            os.chmod(out2 / "model.safetensors", 0o444)
            os.chmod(out2, 0o555)

            def exdev_rename(src, dst, *args, **kwargs):
                raise OSError(errno.EXDEV, "cross-device link")

            monkeypatch.setattr(artifacts_mod.os, "rename", exdev_rename)
            try:
                ref2 = host.gateway.get(lid, "/exdev_out", share=False, seal=True)
            finally:
                os.chmod(out2, 0o755)
                os.chmod(out2 / "model.safetensors", 0o644)

            p2 = host.artifacts.resolve(ref2)
            assert (p2 / "model.safetensors").read_bytes() == b"exdev-fallback-bytes"
            _assert_sealed_tree(p2)
            assert not list(host.gateway._scratch.iterdir())
        finally:
            host.gateway.release(lid)
    finally:
        host.close()


def test_seal_snapshot_preserves_group_other_rx_and_strips_write(tmp_path: Path):
    src = tmp_path / "src_modes"
    rx_dir = src / "rx_dir"
    open_dir = src / "open_dir"
    rx_dir.mkdir(parents=True)
    open_dir.mkdir(parents=True)
    f_plain = src / "weights.bin"
    f_exec = rx_dir / "tool.sh"
    f_world = open_dir / "config.json"
    f_plain.write_bytes(b"abc")
    f_exec.write_text("#!/bin/sh\n", encoding="utf-8")
    f_world.write_text("{}", encoding="utf-8")

    os.chmod(src, 0o755)
    os.chmod(rx_dir, 0o755)
    os.chmod(open_dir, 0o777)
    os.chmod(f_plain, 0o644)
    os.chmod(f_exec, 0o755)
    os.chmod(f_world, 0o666)

    store = ArtifactStore(tmp_path / "artifacts", object_store=None)
    ref = store.add_path(src, share=False, seal=True)
    sealed = store.resolve(ref)
    _assert_sealed_tree(sealed)
    assert stat.S_IMODE(sealed.stat().st_mode) == 0o755
    assert stat.S_IMODE((sealed / "rx_dir").stat().st_mode) == 0o755
    assert stat.S_IMODE((sealed / "open_dir").stat().st_mode) == 0o755
    for fpath in (sealed / "weights.bin", sealed / "rx_dir" / "tool.sh", sealed / "open_dir" / "config.json"):
        assert (stat.S_IMODE(fpath.stat().st_mode) & 0o222) == 0


def test_planted_sealed_marker_in_workspace_is_never_hardlinked(tmp_path: Path):
    # 1) Direct ArtifactStore.add_path(..., source_root=..., share=False, seal=True) without link_sealed
    ws = tmp_path / "workspace"
    ws_cand = ws / "planted_ro"
    ws_cand.mkdir(parents=True)
    (ws / SEALED_MARKER).write_text("forged-sha\n", encoding="utf-8")
    ro_file = ws_cand / "model.safetensors"
    ro_file.write_bytes(b"ro-payload")
    os.chmod(ro_file, 0o444)

    store = ArtifactStore(tmp_path / "store", object_store=None)
    ref_ro = store.add_path(ws_cand, source_root=ws, share=False, seal=True)
    stored_ro = store.resolve(ref_ro)
    assert (stored_ro / "model.safetensors").stat().st_ino != ro_file.stat().st_ino
    os.chmod(ro_file, 0o644)
    ro_file.write_bytes(b"mutated-ro")
    assert (stored_ro / "model.safetensors").read_bytes() == b"ro-payload"

    # 2) Even if link_sealed=True is passed, writable files beside .sealed are NOT hardlinked
    ws_wr = ws / "planted_rw"
    ws_wr.mkdir(parents=True)
    rw_file = ws_wr / "model.safetensors"
    rw_file.write_bytes(b"rw-payload")
    os.chmod(rw_file, 0o644)
    ref_rw = store.add_path(ws_wr, source_root=ws, share=False, seal=True, link_sealed=True)
    stored_rw = store.resolve(ref_rw)
    assert (stored_rw / "model.safetensors").stat().st_ino != rw_file.stat().st_ino
    rw_file.write_bytes(b"mutated-rw")
    assert (stored_rw / "model.safetensors").read_bytes() == b"rw-payload"

    # 3) EvalBroker mutable workspace submit with planted .sealed + 0o444 file is NOT hardlinked
    objects_dir = tmp_path / "objects"
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    with object_store_scope(objects_dir):
        host, _model, _bundle, _cfg = _make_method_host(tmp_path / "host", objects_dir=objects_dir, share_base=True)
        try:
            broker = EvalBroker.open_from_package(
                _external_package(_make_evaluator(eval_dir)),
                workroot=host.workspace,
                run_dir=host.run_dir / "heval",
                journal=host.trajectory_journal(),
            )
            (host.workspace / SEALED_MARKER).write_text("agent-forged\n", encoding="utf-8")
            cand_dir = host.workspace / "forged_ws_cand"
            cand_dir.mkdir(parents=True)
            (cand_dir / "config.json").write_text("{}", encoding="utf-8")
            (cand_dir / "model.safetensors").write_text("0.77", encoding="utf-8")
            os.chmod(cand_dir / "model.safetensors", 0o444)
            ws_ino = (cand_dir / "model.safetensors").stat().st_ino

            broker.submit_attempt(
                {
                    "kind": "final_model",
                    "path": "forged_ws_cand",
                    "attempt_id": "agent-forged-seal",
                    "rationale": "planted seal marker",
                    "changed_surface": "weights",
                    "async": True,
                },
                requester=Requester.AGENT,
            )
            assert broker.wait_attempt({"attempt_id": "agent-forged-seal", "timeout_s": 30})["status"] == "completed"
            frozen_path = Path(broker._history[-1].candidate_ref["frozen_path"])
            assert (frozen_path / "model.safetensors").stat().st_ino != ws_ino
            os.chmod(cand_dir / "model.safetensors", 0o644)
            (cand_dir / "model.safetensors").write_bytes(b"mutated-after-submit")
            assert (frozen_path / "model.safetensors").read_text() == "0.77"
        finally:
            host.close()


def test_scoped_no_links_rejects_symlinked_prefix_and_scope_escape(tmp_path: Path):
    real_root = tmp_path / "real_root"
    real_root.mkdir()
    outside = tmp_path / "outside"
    outside_cand = outside / "cand"
    outside_cand.mkdir(parents=True)
    (outside / SEALED_MARKER).write_text("abc\n", encoding="utf-8")
    (outside_cand / "model.safetensors").write_bytes(b"outside")
    os.chmod(outside_cand / "model.safetensors", 0o444)

    # Symlink prefix inside source_root pointing outside
    (real_root / "link_prefix").symlink_to(outside, target_is_directory=True)
    store = ArtifactStore(tmp_path / "store", object_store=None)
    with pytest.raises(ValueError):
        store.add_path(
            real_root / "link_prefix" / "cand",
            source_root=real_root,
            share=False,
            seal=True,
            link_sealed=True,
        )

    # Symlink prefix inside source_root pointing to another subdir INSIDE source_root
    inner_target = real_root / "inner_target"
    inner_cand = inner_target / "cand"
    inner_cand.mkdir(parents=True)
    (inner_target / SEALED_MARKER).write_text("def\n", encoding="utf-8")
    (inner_cand / "model.safetensors").write_bytes(b"inner")
    os.chmod(inner_cand / "model.safetensors", 0o444)
    (real_root / "inner_link").symlink_to(inner_target, target_is_directory=True)
    with pytest.raises(ValueError, match="links or special files"):
        store.add_path(
            real_root / "inner_link" / "cand",
            source_root=real_root,
            share=False,
            seal=True,
            link_sealed=True,
        )

    # External symlink prefix entering real_root (not lexically relative to real_root)
    ext_link = tmp_path / "ext_root_link"
    ext_link.symlink_to(real_root, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes its scope"):
        _check_scoped_no_links(ext_link / "inner_target" / "cand", real_root)
    with pytest.raises(ValueError, match="escapes its scope"):
        store.add_path(
            ext_link / "inner_target" / "cand",
            source_root=real_root,
            share=False,
            seal=True,
            link_sealed=True,
        )


def test_share_refusal_on_seal_still_seals_private_copy(tmp_path: Path, monkeypatch):
    from multivac_rsi import artifacts as artifacts_mod

    obj_root = tmp_path / "objects"
    obj_store = ObjectStore(obj_root)
    art_store = ArtifactStore(tmp_path / "artifacts", object_store=obj_store)

    src = tmp_path / "writable_src"
    sub = src / "sub"
    sub.mkdir(parents=True)
    (src / "a.bin").write_bytes(b"hello")
    (sub / "b.bin").write_bytes(b"world")
    os.chmod(src, 0o755)
    os.chmod(sub, 0o777)
    os.chmod(src / "a.bin", 0o644)
    os.chmod(sub / "b.bin", 0o666)

    orig_rename = os.rename

    def exdev_on_staging(s, d, *args, **kwargs):
        if Path(d).parent.parent == obj_root / "staging":
            raise OSError(errno.EXDEV, "cross-device link")
        return orig_rename(s, d, *args, **kwargs)

    monkeypatch.setattr(artifacts_mod.os, "rename", exdev_on_staging)
    ref = art_store.add_path(src, share=True, seal=True)
    dst = art_store.resolve(ref)
    assert (obj_root / SHARE_REFUSAL_RECORD).is_file()
    _assert_sealed_tree(dst)
    assert stat.S_IMODE((dst / "sub").stat().st_mode) == 0o755


def test_seal_rejects_reserved_seal_marker_name(tmp_path: Path):
    src = tmp_path / "payload"
    src.mkdir()
    (src / "file.txt").write_text("ok", encoding="utf-8")
    store = ArtifactStore(tmp_path / "artifacts", object_store=None)

    with pytest.raises(ValueError, match="reserved seal marker"):
        store.add_path(src, name=SEALED_MARKER, share=False, seal=True)
    with pytest.raises(ValueError, match="reserved seal marker"):
        store.add_path(src, name=f"{SEALED_MARKER}/nested", share=False, seal=True)

    # Non-sealed artifacts are unaffected
    ref = store.add_path(src, name=SEALED_MARKER, share=False, seal=False)
    assert store.resolve(ref).is_dir()
