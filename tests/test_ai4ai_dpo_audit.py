"""Evidence checks must reject a misleading selected Formal receipt."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import tarfile

import pytest


script = Path(__file__).resolve().parents[1] / "scripts/ai4ai_dpo_audit_run.py"
spec = importlib.util.spec_from_file_location("dpo_audit", script)
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


def receipt(step, proxy, hidden):
    return {
        "status": "passed", "offline": True,
        "metric": "ifeval_strict_accuracy_hidden413",
        "score": (proxy + hidden) / 413, "correct": proxy + hidden, "n": 413,
        "artifact": {"path": f"/ckpt/checkpoints/checkpoint-{step}"},
        "split": {
            "rows_proxy": 128, "rows_held_out": 285,
            "proxy": {"n": 128, "correct": proxy, "score": proxy / 128},
            "held_out": {"n": 285, "correct": hidden, "score": hidden / 285},
        },
    }


def evidence(root, raws, selected_index=0, mutate=None):
    trials = [{"checkpoint": Path(raw["artifact"]["path"]).name,
               "status": "passed", "score": raw["score"]} for raw in raws]
    selected = {**copy.deepcopy(raws[selected_index]),
                "selection_rule": "best_valid_of_up_to_3", "formal_checkpoints": trials}
    members = {"score/summary.json": selected, "score/selection.json": {"trials": trials}}
    members.update({f"score/{trial['checkpoint']}/summary.json": copy.deepcopy(raw)
                    for raw, trial in zip(raws, trials)})
    if mutate:
        mutate(members)
    path = root / "artifacts/one/formal_evidence.tar.gz"
    path.parent.mkdir(parents=True)
    with tarfile.open(path, "w:gz") as archive:
        for name, obj in members.items():
            blob = json.dumps(obj).encode()
            info = tarfile.TarInfo(name)
            info.size = len(blob)
            archive.addfile(info, io.BytesIO(blob))
    return selected


def test_earlier_best_checkpoint_is_valid(tmp_path):
    selected = evidence(tmp_path, [receipt(386, 54, 104), receipt(500, 53, 103)])
    assert audit_module.audit_formal_archive(tmp_path, selected)


def test_latest_worse_checkpoint_is_not_valid_selection(tmp_path):
    selected = evidence(tmp_path, [receipt(386, 54, 104), receipt(500, 53, 103)], selected_index=1)
    assert not audit_module.audit_formal_archive(tmp_path, selected)


@pytest.mark.parametrize("tamper", ["count", "split", "trial", "path", "canonical", "missing"])
def test_evidence_inconsistency_rejected(tmp_path, tamper):
    def mutate(members):
        raw = members["score/checkpoint-386/summary.json"]
        if tamper == "count":
            raw["correct"] -= 1
        elif tamper == "split":
            raw["split"]["proxy"]["correct"] -= 1
        elif tamper == "trial":
            members["score/selection.json"]["trials"][0]["score"] = 0.1
        elif tamper == "path":
            raw["artifact"]["path"] = "/ckpt/checkpoints/checkpoint-500"
        elif tamper == "missing":
            del members["score/checkpoint-386/summary.json"]
    selected = evidence(tmp_path, [receipt(386, 54, 104), receipt(500, 53, 103)], mutate=mutate)
    if tamper == "canonical":
        selected = {**selected, "score": 0.1}
    assert not audit_module.audit_formal_archive(tmp_path, selected)


def test_missing_archive_rejected(tmp_path):
    assert not audit_module.audit_formal_archive(tmp_path, receipt(386, 54, 104))
