"""Regression tests for Batch 85: Few Shots p006 & p008 official fslib scoring, all-solutions staging & v3 sources."""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "examples/task_packages"
CONFIGS = ROOT / "examples/run_configs"

B85_PACKAGES = (
    ("fewshots_p006_labs_100", "p006"),
    ("fewshots_p008_aes_sbox_circuit", "p008"),
)

B85_V3_SHA256SUMS = {
    "fewshots_p006_labs_100": "902ffcfdcbca3dca024798b8df20150fc5038e66a2d07b46b6ae07646fdcdbb8",
    "fewshots_p008_aes_sbox_circuit": "026356f5f7f997d8f30ab7eeba18595ca4833b9eac7be7789fae2fd587b0cafe",
}


def _live_v3_dir(pkg_name: str) -> Path | None:
    rsi_root = os.environ.get("RSI_ROOT", "").strip()
    if not rsi_root:
        return None
    candidate = Path(rsi_root) / "source/sources" / f"{pkg_name}_v3"
    return candidate if candidate.is_dir() else None

FAKE_VERIFIER = """import hashlib, json, sys
from pathlib import Path
try:
    data = json.loads((Path(sys.argv[1]) / "certificate.json").read_text())
    value = data["value"]
except Exception:
    print(json.dumps({"valid": False, "score": None, "canonical_hash": None, "message": "unreadable"}))
    sys.exit(0)
if isinstance(value, bool) or not isinstance(value, (int, str)):
    print(json.dumps({"valid": False, "score": None, "canonical_hash": None, "message": "bad_value"}))
    sys.exit(0)
s = str(value)
if s == "bad":
    print(json.dumps({"valid": False, "score": None, "canonical_hash": None, "message": "invalid_cert"}))
    sys.exit(0)
canon = data.get("hash") or hashlib.sha256(s.encode("utf-8")).hexdigest()
print(json.dumps({"valid": True, "score": s, "canonical_hash": canon, "message": "ok"}))
"""


def _load_score_module(pkg_name: str):
    path = PACKAGES / pkg_name / "checker/score.py"
    spec = importlib.util.spec_from_file_location(f"{pkg_name}_score", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_score(score_py: Path, instance: Path, cert_obj: dict) -> dict:
    out_dir = instance / "_cand"
    out_dir.mkdir(exist_ok=True)
    cert = out_dir / "certificate.json"
    cert.write_text(json.dumps(cert_obj), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(score_py), str(instance), str(cert)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(done.stdout)


def _make_instance(
    base: Path,
    *,
    problem_id: str = "p008",
    direction: str = "min",
    baseline: str = "106",
    record: str = "101",
    epsilon: str = "1",
    epsilon_mode: str = "absolute",
    progress_transform: str | None = "linear",
    merged_shots: list[dict] | None = None,
    include_optional_fields: bool = True,
) -> Path:
    inst = base / problem_id
    (inst / "verify").mkdir(parents=True, exist_ok=True)
    (inst / "baseline").mkdir(exist_ok=True)
    (inst / "verify/verify.py").write_text(FAKE_VERIFIER, encoding="utf-8")
    (inst / "baseline/certificate.json").write_text(json.dumps({"value": baseline}), encoding="utf-8")
    rec_payload = {
        "id": problem_id,
        "slug": "test",
        "title_en": "test",
        "direction": direction,
        "metric_en": "score",
        "record": record,
        "epsilon": epsilon,
        "epsilon_mode": epsilon_mode,
        "verifier_timeout_sec": 60,
        "max_certificate_bytes": 65536,
    }
    if include_optional_fields:
        rec_payload["shipped_baseline"] = baseline
        if progress_transform is not None:
            rec_payload["progress_transform"] = progress_transform
    (inst / "record.json").write_text(json.dumps(rec_payload), encoding="utf-8")
    if merged_shots is not None:
        (inst / "known_shots.json").write_text(
            json.dumps({"id": problem_id, "merged_shots": merged_shots}),
            encoding="utf-8",
        )
    return inst


def test_p006_and_p008_score_py_identical_and_prepare_source_parity():
    p6_score = (PACKAGES / "fewshots_p006_labs_100/checker/score.py").read_bytes()
    p8_score = (PACKAGES / "fewshots_p008_aes_sbox_circuit/checker/score.py").read_bytes()
    assert p6_score == p8_score

    p6_prep = (PACKAGES / "fewshots_p006_labs_100/prepare_source.py").read_text(encoding="utf-8").splitlines()
    p8_prep = (PACKAGES / "fewshots_p008_aes_sbox_circuit/prepare_source.py").read_text(encoding="utf-8").splitlines()
    diffs = [ln for ln in difflib.unified_diff(p6_prep, p8_prep, n=0) if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
    assert len(diffs) == 6
    assert any('PROBLEM = "p006-labs-100"' in d for d in diffs)
    assert any('PROBLEM = "p008-aes-sbox-circuit"' in d for d in diffs)


def test_checker_score_verdicts_and_fslib_alignment(tmp_path):
    mod = _load_score_module("fewshots_p008_aes_sbox_circuit")
    score_py = PACKAGES / "fewshots_p008_aes_sbox_circuit/checker/score.py"

    for bad in ("NaN", "nan", "Inf", "-Infinity", "1e5", "1_000", " 5", "5 ", "1/0", "+5", "05", "", ".", ".5", "5."):
        with pytest.raises(ValueError):
            mod.parse_rational(bad)
    for bad_obj in (None, 5, 1.5, True):
        with pytest.raises(ValueError):
            mod.parse_rational(bad_obj)
    assert mod.fmt_rational(mod.parse_rational("22/7")) == "22/7"
    assert mod.fmt_rational(mod.parse_rational("0.125")) == "1/8"
    assert mod.fmt_rational(mod.parse_rational("-10")) == "-10"

    dup_hash = "d" * 64
    inst = _make_instance(
        tmp_path / "all_verdicts",
        problem_id="p008",
        direction="min",
        baseline="106",
        record="101",
        epsilon="1",
        epsilon_mode="absolute",
        merged_shots=[{"rank": 1, "ref": "alice/shot-101", "score": "101", "canonical_hash": dup_hash}],
    )
    r_bt = _run_score(score_py, inst, {"value": "100"})
    assert r_bt["feasible"] is True and r_bt["objective"] == 100.0 and r_bt["score_exact"] == "100"
    assert r_bt["fewshots_status"] == "breakthrough"
    assert r_bt["beats_record"] is True and r_bt["beats_baseline"] is True
    assert r_bt["is_duplicate"] is False and r_bt["duplicate_of"] is None
    assert r_bt["required_score"] == "100" and r_bt["progress"] == "6"
    assert r_bt["shipped_baseline"] == "106" and r_bt["record"] == "101"
    assert "merit_factor" not in r_bt

    r_dup = _run_score(score_py, inst, {"value": "101", "hash": dup_hash})
    assert r_dup["feasible"] is True and r_dup["objective"] == 101.0
    assert r_dup["fewshots_status"] == "duplicate"
    assert r_dup["is_duplicate"] is True and r_dup["duplicate_of"] == "alice/shot-101"
    assert r_dup["beats_record"] is False and r_dup["beats_baseline"] is True

    r_nr = _run_score(score_py, inst, {"value": "103"})
    assert r_nr["fewshots_status"] == "not_record"
    assert r_nr["beats_record"] is False and r_nr["beats_baseline"] is True

    r_bb = _run_score(score_py, inst, {"value": "108"})
    assert r_bb["fewshots_status"] == "below_baseline"
    assert r_bb["beats_record"] is False and r_bb["beats_baseline"] is False
    assert r_bb["progress"] == "-2"

    r_inv = _run_score(score_py, inst, {"value": "bad"})
    assert r_inv["feasible"] is False and r_inv["reason"] == "invalid"

    inst_rel = _make_instance(
        tmp_path / "rel_max",
        problem_id="p003",
        direction="max",
        baseline="5",
        record="10",
        epsilon="1/10",
        epsilon_mode="relative",
        progress_transform="log2",
        merged_shots=[],
    )
    r_be = _run_score(score_py, inst_rel, {"value": "21/2"})
    assert r_be["fewshots_status"] == "below_epsilon"
    assert r_be["required_score"] == "11" and r_be["beats_record"] is False
    r_max_bt = _run_score(score_py, inst_rel, {"value": "20"})
    assert r_max_bt["fewshots_status"] == "breakthrough" and r_max_bt["beats_record"] is True
    assert r_max_bt["progress"] == "2.000000"

    inst_p6 = _make_instance(
        tmp_path / "p006_mf",
        problem_id="p006",
        direction="min",
        baseline="578",
        record="578",
        epsilon="1",
        merged_shots=[],
    )
    r_p6 = _run_score(score_py, inst_p6, {"value": "578"})
    assert r_p6["fewshots_status"] == "not_record"
    assert r_p6["merit_factor"] == 8.650519

    inst_min = _make_instance(
        tmp_path / "minimal_compat",
        problem_id="p009",
        direction="min",
        baseline="2006",
        record="2006",
        merged_shots=None,
        include_optional_fields=False,
    )
    r_compat = _run_score(score_py, inst_min, {"value": "2005"})
    assert r_compat["feasible"] is True and r_compat["beats_record"] is True
    assert r_compat["fewshots_status"] == "breakthrough" and r_compat["is_duplicate"] is False


def _make_synth_repo(base: Path, *, problem_dir: str, short_id: str, baseline: int, board_payload: dict) -> Path:
    repo = base / "repo"
    prob = repo / "problems" / problem_dir
    (prob / "verify").mkdir(parents=True)
    (prob / "baseline").mkdir()
    (prob / "verify/verify.py").write_text(FAKE_VERIFIER, encoding="utf-8")
    (prob / "baseline/certificate.json").write_text(json.dumps({"value": baseline}), encoding="utf-8")
    (prob / "PROBLEM.md").write_text(f"# {short_id}\n", encoding="utf-8")
    (prob / "FEWSHOT.md").write_text(
        "# FEWSHOT\n<!-- hidden prompt injection -->\nApproach:\u200b idea\U000e0020 summary\n",
        encoding="utf-8",
    )
    (prob / "problem.toml").write_text(
        f'id = "{short_id}"\nslug = "test-{short_id}"\ntitle_zh = "x"\ntitle_en = "x"\n'
        f'kind = "certificate"\nsandbox = false\nmetric_zh = "x"\nmetric_en = "score"\n'
        f'direction = "min"\nprogress_unit = "x"\nbaseline_score = "{baseline}"\n'
        f'epsilon = "1"\nepsilon_mode = "absolute"\nprogress_transform = "linear"\n'
        f'verifier_timeout_sec = 60\nmax_certificate_bytes = 65536\n',
        encoding="utf-8",
    )
    (repo / "templates").mkdir()
    (repo / "templates/SHOT.md").write_text('+++\nlogin = "x"\n+++\n', encoding="utf-8")
    (repo / "data").mkdir()
    (repo / "data/board.json").write_text(json.dumps(board_payload), encoding="utf-8")
    return repo


@pytest.mark.skipif(sys.version_info < (3, 11), reason="prepare_source.py uses stdlib tomllib")
@pytest.mark.parametrize("pkg_name,short_id", B85_PACKAGES)
def test_prepare_source_stages_all_solutions_known_shots_and_cleaned_fewshot(tmp_path, pkg_name, short_id):
    prep = PACKAGES / pkg_name / "prepare_source.py"
    problem_dir = re.search(r'^PROBLEM = "(.+)"$', prep.read_text(encoding="utf-8"), re.M).group(1)

    board = {
        "updated_at": "2026-12-05T00:00:00Z",
        "problems": [
            {
                "id": short_id,
                "current": {"score": "101", "login": "alice", "pr": 31, "at": "2026-10-29T10:52:38Z"},
                "records": [
                    {"score": "105", "login": "bob", "pr": 10, "at": "2026-10-27T14:29:03Z", "shot": "shot-105"},
                    {"score": "103", "login": "carol", "pr": 16, "at": "2026-10-28T01:08:13Z", "shot": "shot-103"},
                    {"score": "101", "login": "alice", "pr": 31, "at": "2026-10-29T10:52:38Z", "shot": "shot-101"},
                ],
            }
        ],
    }
    repo = _make_synth_repo(tmp_path / "good", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=board)
    shots = repo / "problems" / problem_dir / "shots"

    s1 = shots / "bob/shot-105"
    s1.mkdir(parents=True)
    (s1 / "certificate.json").write_text('{"value": 105}', encoding="utf-8")
    (s1 / "SHOT.md").write_text('+++\nlogin = "bob"\nbuilds_on = ["../bad", "ok/shot-0"]\n+++\nPROSE\n', encoding="utf-8")
    (s1 / "VERIFIED.md").write_text("VERIFIED PROSE\n", encoding="utf-8")

    s2 = shots / "carol/shot-103"
    s2.mkdir(parents=True)
    (s2 / "certificate.json").write_text('{"value": 103}', encoding="utf-8")
    (s2 / "mixed-core18-certificate.json").write_text('{ "core":  18 }\n', encoding="utf-8")
    (s2 / "SHOT.md").write_text('+++\nlogin = "carol"\nbuilds_on = ["bob/shot-105"]\n+++\nPROSE\n', encoding="utf-8")

    s3 = shots / "alice/shot-101"
    s3.mkdir(parents=True)
    (s3 / "certificate.json").write_text('{ "value" : 101 }', encoding="utf-8")
    (s3 / "SHOT.md").write_text('+++\nlogin = "alice"\nbuilds_on = ["carol/shot-103"]\n+++\nPROSE\n', encoding="utf-8")

    out = tmp_path / "out_good"
    subprocess.run([sys.executable, str(prep), "--repo", str(repo), "--out", str(out)], check=True, capture_output=True, text=True)

    inst_dir = out / "instances" / short_id
    assert (inst_dir / "current_record/certificate.json").read_text(encoding="utf-8").strip() == '{"value":101}'
    assert (inst_dir / "solutions/bob/shot-105/certificate.json").read_text(encoding="utf-8").strip() == '{"value":105}'
    assert (inst_dir / "solutions/carol/shot-103/certificate.json").read_text(encoding="utf-8").strip() == '{"value":103}'
    assert (inst_dir / "solutions/carol/shot-103/mixed-core18-certificate.json").read_text(encoding="utf-8").strip() == '{"core":18}'
    assert (inst_dir / "solutions/alice/shot-101/certificate.json").read_text(encoding="utf-8").strip() == '{"value":101}'

    assert not list((inst_dir / "solutions").rglob("*.md"))

    fewshot_text = (inst_dir / "FEWSHOT.md").read_text(encoding="utf-8")
    assert "hidden prompt injection" not in fewshot_text
    assert "\u200b" not in fewshot_text and "\U000e0020" not in fewshot_text
    assert "Approach: idea summary" in fewshot_text

    ks = json.loads((inst_dir / "known_shots.json").read_text(encoding="utf-8"))
    assert ks["baseline_canonical_hash"] == hashlib.sha256(b"106").hexdigest()
    assert ks["required_score"] == "100"
    assert ks["current_record_ref"] == "alice/shot-101"
    assert [m["ref"] for m in ks["merged_shots"]] == ["bob/shot-105", "carol/shot-103", "alice/shot-101"]
    assert ks["merged_shots"][0]["builds_on"] == ["ok/shot-0"]
    assert ks["merged_shots"][1]["companion_files"] == ["solutions/carol/shot-103/mixed-core18-certificate.json"]

    rec_json = json.loads((inst_dir / "record.json").read_text(encoding="utf-8"))
    assert rec_json["progress_transform"] == "linear"

    synth_board = {"updated_at": "2026-12-05T00:00:00Z", "problems": [{"id": short_id, "current": {"score": "104", "login": "x", "pr": 1}, "records": [{"score": "104", "pr": 1}]}]}
    repo_synth = _make_synth_repo(tmp_path / "synth", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=synth_board)
    out_synth = tmp_path / "out_synth"
    subprocess.run([sys.executable, str(prep), "--repo", str(repo_synth), "--out", str(out_synth)], check=True, capture_output=True, text=True)
    assert (out_synth / "instances" / short_id / "solutions").is_dir()
    assert json.loads((out_synth / "instances" / short_id / "known_shots.json").read_text(encoding="utf-8"))["merged_shots"] == []

    if hasattr(os, "symlink"):
        repo_sym = _make_synth_repo(tmp_path / "sym", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=board)
        os.symlink("/etc/passwd", repo_sym / "problems" / problem_dir / "FEWSHOT.md.tmp")
        (repo_sym / "problems" / problem_dir / "FEWSHOT.md").unlink()
        os.symlink(repo_sym / "problems" / problem_dir / "FEWSHOT.md.tmp", repo_sym / "problems" / problem_dir / "FEWSHOT.md")
        bad_sym = subprocess.run([sys.executable, str(prep), "--repo", str(repo_sym), "--out", str(tmp_path / "out_sym")], capture_output=True, text=True)
        assert bad_sym.returncode != 0

    repo_miss = _make_synth_repo(tmp_path / "miss", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=board)
    bad_miss = subprocess.run([sys.executable, str(prep), "--repo", str(repo_miss), "--out", str(tmp_path / "out_miss")], capture_output=True, text=True)
    assert bad_miss.returncode != 0

    # Tampered / score-mismatched shot certificate must be rejected.
    repo_tamper = _make_synth_repo(tmp_path / "tamper", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=board)
    for login, sid, val in (("bob", "shot-105", 105), ("carol", "shot-103", 103), ("alice", "shot-101", 102)):
        sd = repo_tamper / "problems" / problem_dir / "shots" / login / sid
        sd.mkdir(parents=True)
        (sd / "certificate.json").write_text(json.dumps({"value": val}), encoding="utf-8")
    bad_tamper = subprocess.run([sys.executable, str(prep), "--repo", str(repo_tamper), "--out", str(tmp_path / "out_tamper")], capture_output=True, text=True)
    assert bad_tamper.returncode != 0

    # Path traversal in shot segment must be rejected.
    trav_board = {"updated_at": "2026-12-05T00:00:00Z", "problems": [{"id": short_id, "current": {"score": "101", "login": "alice", "pr": 31}, "records": [{"score": "101", "login": "alice", "pr": 31, "shot": "../escape"}]}]}
    repo_trav = _make_synth_repo(tmp_path / "trav", problem_dir=problem_dir, short_id=short_id, baseline=106, board_payload=trav_board)
    bad_trav = subprocess.run([sys.executable, str(prep), "--repo", str(repo_trav), "--out", str(tmp_path / "out_trav")], capture_output=True, text=True)
    assert bad_trav.returncode != 0


def test_live_v3_gpfs_sources_and_six_accept_configs(tmp_path):
    for pkg_name, expected_sha in B85_V3_SHA256SUMS.items():
        cfgs = sorted(CONFIGS.glob(f"accept_{pkg_name[:14]}*.json"))
        assert len(cfgs) == 3
        for cfg in cfgs:
            raw = json.loads(cfg.read_text(encoding="utf-8"))
            src = raw["task_setup"]["options"]["evaluation"]["options"]["base_patch"][2]["task_setup"]["options"]["sources"]["data"]
            assert src["path"] == f"{{site:rsi_root}}/source/sources/{pkg_name}_v3"
            assert re.fullmatch(r"[0-9a-f]{64}", src["files"]["SHA256SUMS"])
            assert src["files"]["SHA256SUMS"] == expected_sha

    p6_sha = B85_V3_SHA256SUMS["fewshots_p006_labs_100"]
    p8_sha = B85_V3_SHA256SUMS["fewshots_p008_aes_sbox_circuit"]
    p6_dir = _live_v3_dir("fewshots_p006_labs_100")
    p8_dir = _live_v3_dir("fewshots_p008_aes_sbox_circuit")
    if p6_dir is None or p8_dir is None:
        pytest.skip("live _v3 sources not configured via RSI_ROOT on this host")

    assert hashlib.sha256((p6_dir / "SHA256SUMS").read_bytes()).hexdigest() == p6_sha
    assert hashlib.sha256((p8_dir / "SHA256SUMS").read_bytes()).hexdigest() == p8_sha

    p6_inst = p6_dir / "instances/p006"
    assert (p6_inst / "FEWSHOT.md").is_file() and (p6_inst / "solutions").is_dir()
    p6_ks = json.loads((p6_inst / "known_shots.json").read_text(encoding="utf-8"))
    assert p6_ks["merged_shots"] == [] and p6_ks["required_score"] == "577"

    p8_inst = p8_dir / "instances/p008"
    assert (p8_inst / "FEWSHOT.md").is_file()
    assert (p8_inst / "current_record/certificate.json").is_file()
    assert not list((p8_inst / "solutions").rglob("*.md"))
    p8_ks = json.loads((p8_inst / "known_shots.json").read_text(encoding="utf-8"))
    assert len(p8_ks["merged_shots"]) == 5
    assert [m["score"] for m in p8_ks["merged_shots"]] == ["105", "104", "103", "102", "101"]
    assert (p8_inst / "solutions/fancify/aes103-joint-plane-orientations/mixed-core18-certificate.json").is_file()

    if sys.version_info >= (3, 12) and os.name == "posix":
        p6_out = tmp_path / "p6_out/certificate.json"
        subprocess.run(["sh", str(PACKAGES / "fewshots_p006_labs_100/baseline/run.sh"), str(p6_inst), str(p6_out), "30"], check=True)
        p6_res = json.loads(subprocess.run([sys.executable, str(p6_dir / "checker/score.py"), str(p6_inst), str(p6_out)], capture_output=True, text=True, check=True).stdout)
        assert p6_res["feasible"] is True and p6_res["objective"] == 578.0
        assert p6_res["fewshots_status"] == "not_record" and p6_res["merit_factor"] == 8.650519

        p8_out = tmp_path / "p8_out/certificate.json"
        subprocess.run(["sh", str(PACKAGES / "fewshots_p008_aes_sbox_circuit/baseline/run.sh"), str(p8_inst), str(p8_out), "30"], check=True)
        p8_res = json.loads(subprocess.run([sys.executable, str(p8_dir / "checker/score.py"), str(p8_inst), str(p8_out)], capture_output=True, text=True, check=True).stdout)
        assert p8_res["feasible"] is True and p8_res["objective"] == 101.0
        assert p8_res["fewshots_status"] == "duplicate" and p8_res["is_duplicate"] is True
        assert p8_res["duplicate_of"] == "chunfeng11221/aes101-nist-interface-resub"
