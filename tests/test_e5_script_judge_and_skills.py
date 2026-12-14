"""Tests for E5 script-judge plugin, run_result E5 fields, and external-agent skills."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO / "plugins/multivac-rsi-evals-script-judge/src"
if str(PLUGIN_SRC) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SRC))

from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi.run_result import _Paths, _receipt
from multivac_rsi.task_evaluation import registered_roles, resolve_task_evaluation
from multivac_rsi_evals_script_judge.backend import NAME, ScriptJudgeRunner
from multivac_rsi_evals_script_judge.evaluation import ScriptJudgeEvaluation


FORBIDDEN_LOCAL_CLUSTER = re.compile(
    r"\b(?:rjob|rlaunch|pjlab|brainpp|kubebrain|gpfs1|chenguanxu|intern-ai|tensoris)\b",
    re.IGNORECASE,
)


def _make_bundle(root: Path, *, noisy: bool = False) -> Path:
    for sub in ("judge", "splits/practice", "splits/sealed", "cand_good", "cand_bad"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "splits/practice/cases.json").write_text(
        json.dumps([{"id": "p1", "x": [1, 2], "y": 3}, {"id": "p2", "x": [4, 5], "y": 9}]),
        encoding="utf-8",
    )
    (root / "splits/sealed/cases.json").write_text(
        json.dumps([{"id": "s1", "x": [10, 20], "y": 30}, {"id": "s2", "x": [-1, 1], "y": 0}]),
        encoding="utf-8",
    )
    (root / "cand_good/solution.py").write_text("def solve(x): return sum(x)\n", encoding="utf-8")
    (root / "cand_bad/solution.py").write_text("def solve(x): return 0\n", encoding="utf-8")

    judge_code = """import argparse, importlib.util, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--candidate", required=True)
p.add_argument("--split", required=True)
p.add_argument("--data", required=True)
p.add_argument("--repeat", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

cases = json.loads((Path(a.data) / "cases.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("sol", Path(a.candidate) / "solution.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
per_task = {c["id"]: (1.0 if mod.solve(c["x"]) == c["y"] else 0.0) for c in cases}
base = sum(per_task.values()) / len(per_task)
noise = (0.1 * a.repeat) if %s else 0.0
Path(a.out).write_text(json.dumps({
    "metrics": {"accuracy": base + noise},
    "per_task": per_task,
    "notes": f"split={a.split} repeat={a.repeat} seed={a.seed}"
}), encoding="utf-8")
""" % ("True" if noisy else "False")
    (root / "judge/judge.py").write_text(judge_code, encoding="utf-8")
    return root


def _plugin_options(*, repeats: int = 1, final_repeats: int = 3, dispersion_max_std=None,
                    aggregate: str = "mean", seeds=None, agent_split="practice") -> dict:
    opts = {
        "judge": {
            "path": "judge/judge.py",
            "argv": [
                "{python}", "{judge}",
                "--candidate", "{candidate}",
                "--split", "{split}",
                "--data", "{data}",
                "--repeat", "{repeat}",
                "--seed", "{seed}",
                "--out", "{out}",
            ],
            "timeout_s": 30,
            "name": "test-judge",
            "version": "2.0",
        },
        "splits": {
            "practice": "splits/practice",
            "sealed": "splits/sealed",
        },
        "feedback_split": "practice",
        "final_split": "sealed",
        "agent_split": agent_split,
        "metrics": [{"id": "accuracy", "direction": "maximize", "primary": True, "aggregate": aggregate}],
        "repeats": repeats,
        "final_repeats": final_repeats,
        "dispersion_max_std": dispersion_max_std,
        "execution": "local",
    }
    if seeds is not None:
        opts["seeds"] = seeds
    return opts


def test_script_judge_registered_as_scorer():
    roles = registered_roles()
    assert roles.get("script-judge") == "scorer"
    entry, _ = resolve_task_evaluation("script-judge", _plugin_options())
    assert entry.load() is ScriptJudgeEvaluation


def test_script_judge_identity_dispersion_and_sealed_isolation(tmp_path: Path):
    bundle = _make_bundle(tmp_path / "pkg", noisy=False)
    private_dir = tmp_path / "private"
    stage_dir = tmp_path / "stage"
    private_dir.mkdir()
    stage_dir.mkdir()

    plugin = ScriptJudgeEvaluation(**_plugin_options(repeats=1, final_repeats=3))
    ctx = SimpleNamespace(
        package=SimpleNamespace(root=bundle),
        sources={},
        private_dir=private_dir,
        host=SimpleNamespace(run_dir=tmp_path / "run", resumed=False),
    )
    target = plugin.prepare(ctx)
    assert target["adapter"] == NAME
    assert target["split"] == "practice"
    assert target["evaluator_runtime"]["judge_identity"]["name"] == "test-judge"

    inv = plugin.freeze(ctx)
    assert inv["judge_sha256"] == plugin.protocol["judge_identity"]["sha256"]
    assert "sealed" not in json.dumps(inv)

    # stage() must only copy practice, never sealed
    plugin.stage(ctx, stage_dir)
    assert (stage_dir / "practice/practice/cases.json").is_file() or (stage_dir / "practice").is_dir()
    assert not any("sealed" in p.as_posix() for p in stage_dir.rglob("*"))

    reg = AdapterRegistry()
    plugin.bind(ctx, reg, tmp_path / "workspace")
    adapter = reg.create("evaluation", NAME, target=target)

    # Gate (practice, repeats=1)
    r_gate = adapter.score(bundle / "cand_good", target, run_dir=tmp_path / "eval_gate")
    assert r_gate.metrics["accuracy"] == pytest.approx(1.0)
    assert r_gate.metadata["judge_identity"]["sha256"] == inv["judge_sha256"]
    assert r_gate.metadata["judge_dispersion"]["accuracy"]["n"] == 1
    assert r_gate.metadata["judge_dispersion"]["accuracy"]["std"] == 0.0
    assert r_gate.metadata["judge_dispersion"]["accuracy"]["consistent"] is True

    # Final (sealed, final_repeats=3)
    final_target = {**target, "split": "sealed"}
    r_final = adapter.score(bundle / "cand_good", final_target, run_dir=tmp_path / "eval_final")
    assert r_final.metrics["accuracy"] == pytest.approx(1.0)
    disp = r_final.metadata["judge_dispersion"]["accuracy"]
    assert disp["n"] == 3
    assert disp["values"] == [1.0, 1.0, 1.0]
    assert disp["std"] == 0.0
    assert disp["consistent"] is True

    # Verify _receipt() in run_result.py surfaces judge_identity & judge_dispersion
    rec_file = tmp_path / "run/final_evaluation/selected/receipt.json"
    rec_file.parent.mkdir(parents=True, exist_ok=True)
    rec_file.write_text(json.dumps({
        "adapter": r_final.adapter,
        "evaluator_fingerprint": r_final.evaluator_fingerprint,
        "metrics": dict(r_final.metrics),
        "metadata": dict(r_final.metadata),
    }), encoding="utf-8")
    parsed = _receipt(rec_file, _Paths(tmp_path / "run"))
    assert parsed["judge_identity"]["sha256"] == inv["judge_sha256"]
    assert parsed["judge_dispersion"]["accuracy"]["n"] == 3


def test_script_judge_noisy_dispersion_and_median(tmp_path: Path):
    bundle = _make_bundle(tmp_path / "pkg", noisy=True)
    private_dir = tmp_path / "private"
    private_dir.mkdir()

    # With noise = 0.1 * repeat over 3 repeats: [1.0, 1.1, 1.2], median=1.1, pstdev=sqrt(2/300)~0.08165
    plugin = ScriptJudgeEvaluation(
        **_plugin_options(repeats=1, final_repeats=3, dispersion_max_std=0.05, aggregate="median", seeds=[11, 22, 33])
    )
    ctx = SimpleNamespace(package=SimpleNamespace(root=bundle), sources={}, private_dir=private_dir)
    target = plugin.prepare(ctx)
    plugin.freeze(ctx)
    reg = AdapterRegistry()
    plugin.bind(ctx, reg, tmp_path / "workspace")
    adapter = reg.create("evaluation", NAME, target={**target, "split": "sealed"})

    r = adapter.score(bundle / "cand_good", {**target, "split": "sealed"}, run_dir=tmp_path / "eval_noisy")
    disp = r.metadata["judge_dispersion"]["accuracy"]
    assert r.metrics["accuracy"] == pytest.approx(1.1)
    assert disp["aggregate"] == "median"
    assert disp["seeds"] == [11, 22, 33]
    assert disp["range"] == pytest.approx(0.2)
    assert disp["std"] > 0.05
    assert disp["consistent"] is False


def test_script_judge_fail_closed_security(tmp_path: Path):
    # 1. agent_split == final_split refused at init
    with pytest.raises(ValueError, match="agent_split must never equal final_split"):
        ScriptJudgeEvaluation(**_plugin_options(agent_split="sealed"))

    bundle = _make_bundle(tmp_path / "pkg", noisy=False)
    private_dir = tmp_path / "private"
    private_dir.mkdir()
    plugin = ScriptJudgeEvaluation(**_plugin_options())
    ctx = SimpleNamespace(package=SimpleNamespace(root=bundle), sources={}, private_dir=private_dir)
    target = plugin.prepare(ctx)
    plugin.freeze(ctx)
    reg = AdapterRegistry()
    plugin.bind(ctx, reg, tmp_path / "workspace")
    adapter = reg.create("evaluation", NAME, target=target)

    # 2. Scoring live agent workspace is refused
    live_root = bundle / "cand_good"
    with pytest.raises(EvaluationExecutionError, match="live agent workspace"):
        adapter.score(live_root, {**target, "forbidden_agent_root": str(live_root)}, run_dir=tmp_path / "eval_live")

    # 3. Post-freeze judge tampering is detected and refused
    frozen_judge = private_dir / "script_judge/judge/judge.py"
    frozen_judge.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(EvaluationExecutionError, match="judge bundle digest mismatch"):
        adapter.score(bundle / "cand_good", target, run_dir=tmp_path / "eval_tamper")


def test_script_judge_compute_lease_mode(tmp_path: Path):
    bundle = _make_bundle(tmp_path / "pkg", noisy=False)
    private_dir = tmp_path / "private"
    private_dir.mkdir()

    # Freeze protocol in local mode first, then test runner in compute mode with mock compute client
    plugin = ScriptJudgeEvaluation(**_plugin_options(repeats=2, final_repeats=2))
    ctx = SimpleNamespace(package=SimpleNamespace(root=bundle), sources={}, private_dir=private_dir)
    plugin.prepare(ctx)
    plugin.freeze(ctx)

    calls = []

    class FakeCompute:
        @contextmanager
        def lease(self, spec):
            calls.append(("lease", spec.role.value))
            yield "lease-fake-1"

        def put(self, lid, src, dst):
            calls.append(("put", lid, dst))

        def exec(self, lid, argv, **kwargs):
            calls.append(("exec", lid, argv[0]))
            return SimpleNamespace(
                exit_code=0,
                stdout=json.dumps({"metrics": {"accuracy": 0.75}, "notes": "via compute"}),
                stderr="",
            )

        def get(self, lid, src, dst):
            calls.append(("get", lid, src))
            raise FileNotFoundError("use stdout fallback")

    proto = {**plugin.protocol, "execution": "compute", "resources": {**plugin.protocol["resources"], "image": "python:3.10-slim"}}
    runner = ScriptJudgeRunner(
        proto,
        judge_root=private_dir / "script_judge/judge",
        splits_root=private_dir / "script_judge/splits",
        eval_host=SimpleNamespace(compute=FakeCompute()),
    )
    out = runner.evaluate(candidate_path=bundle / "cand_good", split="practice", run_dir=tmp_path / "eval_compute")
    assert out["metrics"]["accuracy"] == pytest.approx(0.75)
    assert out["metadata"]["judge_dispersion"]["accuracy"]["n"] == 2
    assert any(c == ("lease", "heval") for c in calls)


def test_scaffold_problem_is_stdlib_only_and_scorable(tmp_path: Path):
    script = REPO / "skills/multivac-rsi-run/scripts/scaffold_problem.py"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("multivac_rsi")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("multivac_rsi")

    out_dir = tmp_path / "demo_prob"
    proc = subprocess.run(
        [sys.executable, "-I", str(script), "--output", str(out_dir), "--task-id", "demo-prob",
         "--metric", "score", "--repeats", "1", "--final-repeats", "2", "--backend", "local"],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(proc.stdout)
    assert info["ok"] is True

    # Edit solution to be correct and verify ScriptJudgeEvaluation scores it to 1.0!
    (out_dir / "workspace_seed/solution.py").write_text("def solve(x): return sum(x)\n", encoding="utf-8")
    cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    eval_opts = cfg["task_setup"]["options"]["evaluation"]["options"]
    plugin = ScriptJudgeEvaluation(**eval_opts)
    private_dir = tmp_path / "priv"
    private_dir.mkdir()
    ctx = SimpleNamespace(package=SimpleNamespace(root=out_dir), sources={}, private_dir=private_dir)
    target = plugin.prepare(ctx)
    plugin.freeze(ctx)
    reg = AdapterRegistry()
    plugin.bind(ctx, reg, tmp_path / "ws")
    adapter = reg.create("evaluation", NAME, target={**target, "split": "sealed"})
    r = adapter.score(out_dir / "workspace_seed", {**target, "split": "sealed"}, run_dir=tmp_path / "eval_out")
    assert r.metrics["score"] == pytest.approx(1.0)
    assert r.metadata["judge_dispersion"]["score"]["n"] == 2


def test_multivac_rsi_run_skill_frontmatter_and_links():
    skill_md = REPO / "skills/multivac-rsi-run/SKILL.md"
    text = skill_md.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    front = text.split("---\n", 2)[1]
    fields = dict(re.findall(r"^([a-z_]+):\s*(.+)$", front, flags=re.MULTILINE))
    assert fields.get("name") == "multivac-rsi-run"
    assert "multivac_rsi" in fields.get("description", "")
    assert "script-judge" in fields.get("description", "")

    for md in (skill_md, REPO / "skills/multivac-rsi-run/references/judge-contract.md"):
        for target in re.findall(r"\]\(([^)\s]+)\)", md.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://")):
                continue
            path_part = target.split("#", 1)[0]
            if path_part:
                assert (md.parent / path_part).resolve().exists(), f"{md}: broken link {target}"


def test_zero_local_cluster_vocabulary_in_skills_and_e5_plugin():
    roots = [
        REPO / "skills/multivac-deploy",
        REPO / "skills/multivac-rsi-run",
        REPO / "plugins/multivac-rsi-evals-script-judge",
        REPO / "examples/task_packages/script_judge_example",
        REPO / "examples/run_configs/script_judge_example_local.json",
    ]
    offenders: list[str] = []
    for root in roots:
        files = [root] if root.is_file() else [
            p for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts and ".egg-info" not in p.as_posix()
        ]
        for path in files:
            content = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(content.splitlines(), 1):
                match = FORBIDDEN_LOCAL_CLUSTER.search(line)
                if match:
                    offenders.append(f"{path.relative_to(REPO)}:{idx}: {match.group(0)!r}")
    assert offenders == [], "Forbidden local-cluster terms found:\n" + "\n".join(offenders)
