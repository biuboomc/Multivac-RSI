"""Red-first tests for Track P2-A: Unified Arbitrary Atomic Operation + Sandboxed Capability Handles."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import TokenBudgetRejected
from multivac_rsi.compute.lease import ExecResult, LeaseState, Role
from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.op_definitions import (
    OpDefError,
    OpDefStore,
    definition_digest,
    path_flags,
    read_definition,
)
from tests.test_adapted_algorithms import HELPER, RUN_SH, Evaluator, Model, services, world  # noqa: F401
from tests.test_loop_patch import patch, structure


def _base_atomic(**overrides):
    base = {
        "schema_version": "multivac_rsi.opdef.v1",
        "name": "custom_atomic",
        "kind": "atomic",
        "files": {"main.py": "import argparse, json, pathlib\nprint('ok')\n"},
        "entry": "main.py",
        "argv": [],
        "inputs": ["candidate"],
        "outputs": ["candidate", "report"],
        "capabilities": ["model", "workspace_edit"],
        "cpu": 1,
        "mem_gb": 2,
        "timeout_s": 120,
    }
    base.update(overrides)
    return base


# ============================================================
# Guardrail #1: OpDef contract, capabilities, opdef-path-scan
# ============================================================

def test_atomic_kind_registered_and_canonical_capabilities_sorted(tmp_path):
    from multivac_rsi.op_definitions import (
        ATOMIC_CAPABILITIES,
        ATOMIC_KEYS,
        ATOMIC_MAX_MODEL_CALLS_CAP,
        ATOMIC_MAX_OUTPUT_BYTES_CAP,
        ATOMIC_MAX_OUTPUT_FILES_CAP,
        INTERPRETERS,
        KINDS,
    )

    assert "atomic" in KINDS
    assert "atomic" in INTERPRETERS
    assert {"prompt", "prompt_edit", "script", "atomic"}.issubset(KINDS)
    assert ATOMIC_CAPABILITIES == frozenset({"model", "workspace_edit", "probe_eval"})
    assert {"capabilities", "max_model_calls", "max_output_files", "max_output_bytes"}.issubset(ATOMIC_KEYS)
    assert ATOMIC_MAX_MODEL_CALLS_CAP == 32
    assert ATOMIC_MAX_OUTPUT_FILES_CAP == 64
    assert ATOMIC_MAX_OUTPUT_BYTES_CAP == 10_000_000

    d1 = read_definition(_base_atomic(capabilities=["workspace_edit", "model"]))
    d2 = read_definition(_base_atomic(capabilities=["model", "workspace_edit"]))
    assert d1["capabilities"] == ["model", "workspace_edit"]
    assert definition_digest(d1) == definition_digest(d2)
    assert d1["max_model_calls"] == 8
    assert d1["max_output_files"] == 32
    assert d1["max_output_bytes"] == 2_000_000
    assert d1["max_evaluations"] == 0

    store = OpDefStore(tmp_path / "opdefs")
    ref, is_new = store.put(d1, author="L1", round_=1)
    assert is_new and store.get(ref) == d1


@pytest.mark.parametrize("bad_caps,match", [
    ("model", "capabilities"),
    (123, "capabilities"),
    (None, "capabilities"),
    (["model", "model"], "duplicate"),
    (["network"], "capabilities"),
    (["exec"], "capabilities"),
])
def test_atomic_rejects_invalid_or_duplicate_capabilities(bad_caps, match):
    with pytest.raises(OpDefError, match=match):
        read_definition(_base_atomic(capabilities=bad_caps))


@pytest.mark.parametrize("extra", [
    {"image": "evil:latest"},
    {"network": "open"},
    {"mount": "/data"},
    {"level": "gate"},
    {"path": "/etc/passwd"},
    {"budget": 999},
    {"template": "hi"},
])
def test_atomic_closed_schema_forbids_privileged_keys(extra):
    with pytest.raises(OpDefError, match="declares what no interpreter reads"):
        read_definition(_base_atomic(**extra))


def test_atomic_capability_knob_crosschecks():
    # max_model_calls without "model"
    with pytest.raises(OpDefError, match="model"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_model_calls=2))
    with pytest.raises(OpDefError, match="max_model_calls"):
        read_definition(_base_atomic(capabilities=["model", "workspace_edit"], max_model_calls=0))
    with pytest.raises(OpDefError, match="max_model_calls"):
        read_definition(_base_atomic(capabilities=["model", "workspace_edit"], max_model_calls=True))
    with pytest.raises(OpDefError, match="max_model_calls"):
        read_definition(_base_atomic(capabilities=["model", "workspace_edit"], max_model_calls=33))

    # max_evaluations without "probe_eval"
    with pytest.raises(OpDefError, match="probe_eval"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_evaluations=1))
    with pytest.raises(OpDefError, match="max_evaluations"):
        read_definition(_base_atomic(capabilities=["probe_eval", "workspace_edit"], max_evaluations=5))
    with pytest.raises(OpDefError, match="max_evaluations"):
        read_definition(_base_atomic(capabilities=["probe_eval", "workspace_edit"], max_evaluations=False))
    with pytest.raises(OpDefError, match="max_evaluations"):
        read_definition(_base_atomic(capabilities=["probe_eval", "workspace_edit"], max_evaluations=-1))

    # max_output_files / max_output_bytes without "workspace_edit"
    with pytest.raises(OpDefError, match="workspace_edit"):
        read_definition(_base_atomic(capabilities=["model"], outputs=["report"], max_output_files=2))
    with pytest.raises(OpDefError, match="workspace_edit"):
        read_definition(_base_atomic(capabilities=["model"], outputs=["report"], max_output_bytes=1024))
    with pytest.raises(OpDefError, match="max_output_files"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_output_files=0))
    with pytest.raises(OpDefError, match="max_output_files"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_output_files=65))
    with pytest.raises(OpDefError, match="max_output_files"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_output_files=True))
    with pytest.raises(OpDefError, match="max_output_bytes"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_output_bytes=0))
    with pytest.raises(OpDefError, match="max_output_bytes"):
        read_definition(_base_atomic(capabilities=["workspace_edit"], max_output_bytes=10_000_001))

    # "candidate" in outputs requires "workspace_edit"
    with pytest.raises(OpDefError, match="workspace_edit"):
        read_definition(_base_atomic(capabilities=["model"], outputs=["candidate", "report"]))


def test_opdef_path_scan_covers_files_keys_values_entry_and_argv():
    # Flag in files value
    with pytest.raises(OpDefError, match="opdef-path-scan"):
        read_definition(_base_atomic(files={"main.py": "open('/heval/secret').read()"}))
    # Flag in files key / entry (e.g. run_config.json or gate_audit.jsonl)
    flags_key = path_flags({"files": {"gate_audit.jsonl": "x"}, "entry": "main.py", "argv": []})
    assert any("gate_audit.jsonl" in f["names"] for f in flags_key)
    with pytest.raises(OpDefError, match="opdef-path-scan"):
        read_definition(_base_atomic(
            files={"main.py": "print(1)", "run_config.json": "{}"},
            entry="main.py",
        ))
    # Flag in entry
    flags_entry = path_flags({"files": {"main.py": "x"}, "entry": "ledger.jsonl", "argv": []})
    assert any("ledger.jsonl" in f["names"] for f in flags_entry)
    # Flag in argv
    with pytest.raises(OpDefError, match="opdef-path-scan"):
        read_definition(_base_atomic(argv=["--input", "/checker/eval.py"]))


# ============================================================
# Guardrail #2: SharedFileModelBridge & ScriptLeases handles
# ============================================================

def test_shared_file_model_bridge_security_limits_and_cleanup(tmp_path):
    from multivac_rsi.driver_file_bridge import BRIDGE_LIMIT_DEFAULTS, STOP_MARKER
    from multivac_rsi.model_file_bridge import MAX_TOKENS_CAP, SharedFileModelBridge

    seen = []

    class FakeModel:
        def complete(self, prompt, *, system=None, max_tokens=256):
            seen.append((prompt, system, max_tokens))
            if "budget_boom" in prompt:
                raise TokenBudgetRejected("budget gone")
            if "secret_boom" in prompt:
                raise RuntimeError("upstream failed with sk-secret-12345 at https://internal.secret/v1")
            return f"reply:{prompt}:{system}:{max_tokens}"

    root_parent = tmp_path / "shared"
    root_parent.mkdir()
    bridge = SharedFileModelBridge(
        FakeModel(),
        root_parent=root_parent,
        max_calls=3,
        **BRIDGE_LIMIT_DEFAULTS,
    ).start()
    bridge_root = bridge.root

    def _roundtrip(req_id: str, raw_bytes: bytes) -> dict:
        req = bridge_root / "requests" / f"{req_id}.json"
        req.write_bytes(raw_bytes)
        resp = bridge_root / "responses" / f"{req_id}.json"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if resp.is_file():
                data = json.loads(resp.read_text(encoding="utf-8"))
                resp.unlink()
                return data
            time.sleep(0.01)
        raise TimeoutError(req_id)

    try:
        # Token is strong random, non-trivial
        assert isinstance(bridge.token, str) and len(bridge.token) >= 32

        # 1. Valid request
        r1 = _roundtrip(
            "0" * 32,
            json.dumps({"token": bridge.token, "prompt": "hello", "system": "sys", "max_tokens": 128}).encode(),
        )
        assert r1 == {"ok": True, "text": "reply:hello:sys:128"}

        # 2. Bad token
        r_bad_tok = _roundtrip(
            "1" * 32,
            json.dumps({"token": "wrong", "prompt": "hi", "system": None, "max_tokens": 64}).encode(),
        )
        assert r_bad_tok["ok"] is False and r_bad_tok["code"] == "unauthorized"

        # 3. Unknown key
        r_unk = _roundtrip(
            "2" * 32,
            json.dumps({"token": bridge.token, "prompt": "hi", "system": None, "max_tokens": 64, "url": "x"}).encode(),
        )
        assert r_unk["ok"] is False

        # 4. Duplicate JSON key
        r_dup = _roundtrip(
            "3" * 32,
            f'{{"token":"{bridge.token}","prompt":"a","prompt":"b","system":null,"max_tokens":64}}'.encode(),
        )
        assert r_dup["ok"] is False

        # 5. Invalid max_tokens (bool, 0, > MAX_TOKENS_CAP) & non-string prompt/system
        for idx, bad_payload in enumerate([
            {"token": bridge.token, "prompt": 123, "system": None, "max_tokens": 64},
            {"token": bridge.token, "prompt": "hi", "system": 99, "max_tokens": 64},
            {"token": bridge.token, "prompt": "hi", "system": None, "max_tokens": True},
            {"token": bridge.token, "prompt": "hi", "system": None, "max_tokens": 0},
            {"token": bridge.token, "prompt": "hi", "system": None, "max_tokens": MAX_TOKENS_CAP + 1},
        ], start=4):
            r = _roundtrip(f"{idx}" * 32, json.dumps(bad_payload).encode())
            assert r["ok"] is False

        # 6. Symlink in requests is rejected safely
        secret_file = tmp_path / "secret.txt"
        secret_file.write_text("do-not-read")
        sym = bridge_root / "requests" / ("9" * 32 + ".json")
        sym.symlink_to(secret_file)
        resp_sym = bridge_root / "responses" / ("9" * 32 + ".json")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not resp_sym.is_file():
            time.sleep(0.01)
        assert resp_sym.is_file()
        assert json.loads(resp_sym.read_text())["ok"] is False
        resp_sym.unlink()

        # 7. Unexpected error does not leak secret
        r_err = _roundtrip(
            "a" * 32,
            json.dumps({"token": bridge.token, "prompt": "secret_boom", "system": None, "max_tokens": 64}).encode(),
        )
        assert r_err["ok"] is False and r_err["code"] == "model_call_failed"
        assert "sk-secret" not in json.dumps(r_err) and "internal.secret" not in json.dumps(r_err)

        # 8. Budget exhausted mapped cleanly
        r_bud = _roundtrip(
            "b" * 32,
            json.dumps({"token": bridge.token, "prompt": "budget_boom", "system": None, "max_tokens": 64}).encode(),
        )
        assert r_bud["ok"] is False and r_bud["code"] == "budget_exhausted"

        # 9. max_calls=3 already reached (hello, secret_boom, budget_boom) -> limit enforced!
        r_lim = _roundtrip(
            "c" * 32,
            json.dumps({"token": bridge.token, "prompt": "4th", "system": None, "max_tokens": 64}).encode(),
        )
        assert r_lim["ok"] is False and r_lim["code"] == "model_call_limit"
        assert bridge.calls_used == 3
    finally:
        bridge.close()

    assert not bridge_root.exists(), "close() must remove bridge dir and token"

    # Concurrent max_calls race check
    bridge2 = SharedFileModelBridge(FakeModel(), root_parent=root_parent, max_calls=2, **BRIDGE_LIMIT_DEFAULTS).start()
    try:
        def _send(i: int):
            rid = f"{i:032x}"
            (bridge2.root / "requests" / f"{rid}.json").write_text(
                json.dumps({"token": bridge2.token, "prompt": f"p{i}", "system": None, "max_tokens": 32})
            )
            rp = bridge2.root / "responses" / f"{rid}.json"
            end = time.monotonic() + 5.0
            while time.monotonic() < end:
                if rp.is_file():
                    return json.loads(rp.read_text())
                time.sleep(0.01)
            raise TimeoutError(rid)

        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(_send, range(5)))
        assert sum(1 for r in results if r["ok"]) == 2
        assert sum(1 for r in results if not r["ok"] and r["code"] == "model_call_limit") == 3
    finally:
        bridge2.close()

    # Limit breach writes stopped.json and stops serving
    bridge3 = SharedFileModelBridge(
        FakeModel(), root_parent=root_parent, max_calls=5, max_files=2, max_bytes=256 << 20, max_in_flight=4
    ).start()
    try:
        for i in range(4):
            (bridge3.root / "requests" / f"junk_{i}.txt").write_text("x")
        end = time.monotonic() + 3.0
        while time.monotonic() < end and not (bridge3.root / STOP_MARKER).is_file():
            time.sleep(0.01)
        assert (bridge3.root / STOP_MARKER).is_file()
        assert bridge3.limit_breach is not None and bridge3.stopped is not None
    finally:
        bridge3.close()


def test_sandbox_handles_source_has_no_multivac_imports():
    from multivac_rsi.model_file_bridge import SANDBOX_HANDLES_SOURCE

    tree = ast.parse(SANDBOX_HANDLES_SOURCE)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("multivac_rsi")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("multivac_rsi")


# ============================================================
# Guardrail #3: Multi-file workspace_edit containment
# ============================================================

def test_validate_relative_part_path_and_stage_candidate_files_security(tmp_path):
    from multivac_rsi.loop_operations.part_edit import (
        PartEditRefused,
        already_staged,
        stage_candidate_files,
        tree_digest,
        validate_relative_part_path,
    )

    for bad in ("", "   ", "a\x00b", "a\rb", "a\nb", "a\\b", "C:foo", "C:/foo",
                "//server/share", "/etc/passwd", ".", "..", "../x", "a/../b", "./a", "a/", "a//b"):
        with pytest.raises(PartEditRefused):
            validate_relative_part_path(bad, source_is_dir=True)

    with pytest.raises(PartEditRefused):
        validate_relative_part_path("sub/file.py", source_is_dir=False)

    assert validate_relative_part_path("sub/file.py", source_is_dir=True) == "sub/file.py"
    assert validate_relative_part_path("run.sh", source_is_dir=False) == "run.sh"

    source = tmp_path / "part"
    source.mkdir()
    (source / "run.sh").write_text("#!/bin/sh\necho 1\n")
    (source / "helper.txt").write_text("old helper\n")
    (source / "obsolete.txt").write_text("delete me\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    call = {"workspace": ws, "state": {}, "step": "round/1/change/0"}

    # Overlap between files & deletes rejected
    with pytest.raises(PartEditRefused, match="overlap"):
        stage_candidate_files(call, source, files={"helper.txt": "x"}, deletes=["helper.txt"], name="c1")

    # max_files / max_bytes enforced BEFORE writing
    with pytest.raises(PartEditRefused, match="max_output_files"):
        stage_candidate_files(call, source, files={"a.py": "1", "b.py": "2"}, name="c_over_files", max_files=1)
    assert not (ws / "c_over_files").exists()

    with pytest.raises(PartEditRefused, match="max_output_bytes"):
        stage_candidate_files(call, source, files={"a.py": "你好世界"}, name="c_over_bytes", max_bytes=5)
    assert not (ws / "c_over_bytes").exists()

    # Delete non-existent path rejected
    with pytest.raises(PartEditRefused):
        stage_candidate_files(call, source, deletes=["nope.txt"], name="c_del_missing")

    # Delete all files in part rejected
    with pytest.raises(PartEditRefused):
        stage_candidate_files(call, source, deletes=["run.sh", "helper.txt", "obsolete.txt"], name="c_del_all")

    # Valid multi-file edit + nested create + delete
    staged_path, info = stage_candidate_files(
        call,
        source,
        files={"run.sh": "#!/bin/sh\necho 2\n", "nested/lib.py": "X = 42\n"},
        deletes=["obsolete.txt"],
        name="c_ok",
        max_files=8,
        max_bytes=10_000,
    )
    assert (staged_path / "run.sh").read_text() == "#!/bin/sh\necho 2\n"
    assert (staged_path / "nested/lib.py").read_text() == "X = 42\n"
    assert (staged_path / "helper.txt").read_text() == "old helper\n"
    assert not (staged_path / "obsolete.txt").exists()
    assert info["digest"] == tree_digest(staged_path)
    assert info["staged_files"] == ["nested/lib.py", "run.sh"]
    assert info["deleted_files"] == ["obsolete.txt"]
    assert already_staged(call) == ()  # stage_candidate_files does not mutate remember_staged itself

    # Symlink inside source/target refused
    sym_source = tmp_path / "sym_part"
    sym_source.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "pwn.txt").write_text("pwn")
    (sym_source / "link").symlink_to(outside)
    (sym_source / "ok.txt").write_text("ok")
    with pytest.raises(PartEditRefused):
        stage_candidate_files(call, sym_source, files={"link/pwn.txt": "bad"}, name="c_sym")


# ============================================================
# End-to-end Sandbox Flows: SharedFileModelBridge & Mountless
# ============================================================

class _FakeCompute:
    def __init__(self, root: Path, artifacts: ArtifactStore, *, with_shared_mount: bool = False):
        self.root = root
        self.artifacts = artifacts
        self.with_shared_mount = with_shared_mount
        self.specs = []
        self.puts = []
        self.execs = []
        self.released = []
        self.shared_dir = root / "shared_mount"

    def _local(self, path: str) -> Path:
        assert path == "/job" or path.startswith("/job/"), path
        return self.root / path.lstrip("/")

    def request(self, spec):
        self.specs.append(spec)
        return "lease-%012x" % len(self.specs)

    def wait(self, lease, until="READY", timeout_s=3600):
        if self.with_shared_mount:
            self.shared_dir.mkdir(parents=True, exist_ok=True)
        return LeaseState.READY

    def host_mount_path(self, lease):
        if not self.with_shared_mount:
            raise RuntimeError("no shared mount")
        return self.shared_dir

    def agent_mount_path(self, lease):
        if not self.with_shared_mount:
            raise RuntimeError("no shared mount")
        return str(self.shared_dir)

    def put(self, lease, src, dst):
        source = self.artifacts.resolve(src)
        target = self._local(dst)
        if target.exists():
            subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, target)
        self.puts.append((dst, src.sha256))

    def exec(self, lease, argv, timeout_s, env=None, *, inactivity_timeout_s=0):
        self.execs.append(list(argv))
        text = [arg.replace("/job", str(self.root / "job")) for arg in argv]
        done = subprocess.run(text, capture_output=True, text=True, timeout=60)
        return ExecResult(exit_code=done.returncode, stdout=done.stdout, stderr=done.stderr, duration_s=0.1)

    def get(self, lease, src):
        return self.artifacts.add_path(self._local(src))

    def release(self, lease):
        self.released.append(lease)
        return SimpleNamespace(final_state=LeaseState.RELEASED, held_s=0.5, gpu_count=0)


def _atomic_runner(tmp_path: Path, *, with_shared_mount: bool = False):
    from multivac_rsi.script_lease import ScriptLeases
    from multivac_rsi.spec import strict_role_table

    artifacts = ArtifactStore(tmp_path / "artifacts", object_store=None)
    compute = _FakeCompute(tmp_path / "unit", artifacts, with_shared_mount=with_shared_mount)
    rows = []
    journal = SimpleNamespace(append=lambda event, **kw: rows.append({"event": event, **kw}))
    runner = ScriptLeases(
        compute,
        artifacts,
        image="registry.example/agent-runner:1",
        run_dir=tmp_path / "run",
        journal=journal,
        policy=strict_role_table()[Role.ENV],
    )
    return runner, compute, rows


def test_atomic_live_shared_file_bridge_python_and_shell(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import atomic

    py_script = r'''
import argparse, json, pathlib
from multivac_handles import model_complete

ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
assert inputs["handles"]["model"]["transport"] == "shared_file"
hint = model_complete("suggest flag", system="terse", max_tokens=64)
run_sh = (pathlib.Path(a.part) / "run.sh").read_text()
out = {
    "candidate_files": {
        "run.sh": run_sh + f"# {hint}\n",
        "extra/notes.txt": "generated\n",
    },
    "candidate_deletes": ["helper.txt"],
    "report": {"hint": hint},
}
pathlib.Path(a.out).write_text(json.dumps(out))
'''
    defn = _base_atomic(
        name="live_bridge_py",
        files={"main.py": py_script},
        entry="main.py",
        capabilities=["model", "workspace_edit"],
        max_model_calls=4,
    )
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, compute, _rows = _atomic_runner(tmp_path, with_shared_mount=True)
    model = Model(answer="-K 6 -C 16")
    call = {
        "step": "round/1/change/0",
        "position": "change",
        "round": 1,
        "options": {"definition": ref},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(world, model=model),
        "script_leases": runner,
    }
    out = atomic(call)
    assert out["report"] == {"hint": "-K 6 -C 16"}
    staged = Path(world["workspace"]) / out["candidate"]["path"]
    assert "# -K 6 -C 16" in (staged / "run.sh").read_text()
    assert (staged / "extra/notes.txt").read_text() == "generated\n"
    assert not (staged / "helper.txt").exists()
    assert out["atomic_meta"]["evidence_kind"] == "agent_atomic"
    assert out["atomic_meta"]["transport"] == "shared_file"
    assert out["atomic_meta"]["model_calls"] == 1
    assert out["atomic_meta"]["staged_files"] == ["extra/notes.txt", "run.sh"]
    assert out["atomic_meta"]["deleted_files"] == ["helper.txt"]
    assert out["atomic_meta"]["lease_id"] == "lease-000000000001"
    assert compute.released == ["lease-000000000001"]
    # Bridge directory was removed cleanly on exit
    assert list(compute.shared_dir.iterdir()) == []
    # Check /job/handles was staged and has no raw API key
    assert any(dst == "/job/handles" for dst, _ in compute.puts)

    # Also test .sh script using multivac_handles.py CLI
    sh_script = r'''#!/bin/sh
set -e
OUT_PATH=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --out) OUT_PATH="$2"; shift 2 ;;
    *) shift ;;
  esac
done
printf "sh prompt" > /tmp/p_$$.txt
ANS=$(python3 "$(dirname "$0")/../handles/multivac_handles.py" model --prompt-file /tmp/p_$$.txt --max-tokens 32)
rm -f /tmp/p_$$.txt
python3 -c 'import json,sys; print(json.dumps({"report": {"ans": sys.argv[1]}}))' "$ANS" > "$OUT_PATH"
'''
    sh_defn = _base_atomic(
        name="live_bridge_sh",
        files={"main.sh": sh_script},
        entry="main.sh",
        outputs=["report"],
        capabilities=["model"],
        max_model_calls=2,
    )
    sh_ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(sh_defn, author="L1", round_=2)
    out_sh = atomic({
        "step": "round/2/change/0",
        "position": "change",
        "round": 2,
        "options": {"definition": sh_ref},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(world, model=Model(answer="from_cli")),
        "script_leases": runner,
    })
    assert out_sh["report"] == {"ans": "from_cli"}
    assert out_sh["atomic_meta"]["model_calls"] == 1


def test_atomic_mountless_multiphase_model_edit_and_probe_eval(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import atomic

    multi_py = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
assert inputs["handles"]["model"]["transport"] == "phase_return"
run_sh = (pathlib.Path(a.part) / "run.sh").read_text()
if "model_responses" not in inputs and "evaluations" not in inputs:
    out = {
        "model_requests": [{"prompt": "idea1", "max_tokens": 64}, {"prompt": "idea2", "max_tokens": 64}],
        "report": {"phase": 1},
    }
elif "evaluations" not in inputs:
    ideas = [r["text"] for r in inputs["model_responses"]]
    out = {
        "evaluate_requests": [
            {"files": {"run.sh": run_sh + f"# {ideas[0]}\n"}, "note": ideas[0]},
            {"files": {"run.sh": run_sh + f"# {ideas[1]}\n", "new.txt": "hi\n"}, "note": ideas[1]},
        ],
    }
else:
    best = min(inputs["evaluations"], key=lambda e: e["metrics"]["mean_lut_ratio"])
    out = {
        "candidate_files": {"run.sh": run_sh + f"# BEST {best['note']}\n", "meta.txt": "ok\n"},
        "report": {"picked": best["note"], "evals": len(inputs["evaluations"])},
    }
pathlib.Path(a.out).write_text(json.dumps(out))
'''
    defn = _base_atomic(
        name="multiphase_op",
        files={"main.py": multi_py},
        entry="main.py",
        capabilities=["model", "workspace_edit", "probe_eval"],
        max_model_calls=4,
        max_evaluations=2,
    )
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, compute, _rows = _atomic_runner(tmp_path, with_shared_mount=False)
    answers = iter(["optA", "optB"])
    model = Model(answer=lambda _idx: next(answers))
    evaluator = Evaluator(lambda name: 1.1 if "e2" in name else 1.5)
    out = atomic({
        "step": "round/1/change/0",
        "position": "change",
        "round": 1,
        "options": {"definition": ref, "evaluate_level": "probe"},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(world, model=model, evaluate=evaluator, levels=("gate", "probe")),
        "script_leases": runner,
    })
    assert out["report"] == {"picked": "optB", "evals": 2}
    meta = out["atomic_meta"]
    assert meta["transport"] == "phase_return"
    assert meta["phases"] == 3
    assert meta["model_calls"] == 2
    assert meta["evaluations"] == 2
    assert meta["staged_files"] == ["meta.txt", "run.sh"]
    assert [c["level"] for c in evaluator.calls] == ["probe", "probe"]
    assert compute.released == ["lease-000000000001"]
    # Repeat staging records canonical tree_digest
    out2 = atomic({
        "step": "round/2/change/0",
        "position": "change",
        "round": 2,
        "options": {"definition": ref, "evaluate_level": "probe"},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(world, model=Model(answer=lambda idx: "optA" if idx % 2 else "optB"),
                   evaluate=evaluator, levels=("gate", "probe")),
        "script_leases": runner,
    })
    assert out2["candidate"]["repeats_earlier"] is False  # separate state dict per services()


def test_atomic_runtime_capability_and_bound_refusals(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_host import NoModelConfigured
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, atomic

    # 1. Script returns candidate_files without "workspace_edit" -> refused at runtime
    no_edit_py = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
pathlib.Path(a.out).write_text(json.dumps({"report": {"ok": 1}, "candidate_files": {"run.sh": "x"}}))
'''
    d_no_edit = _base_atomic(name="no_edit", files={"main.py": no_edit_py}, outputs=["report"], capabilities=[])
    ref_ne, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_no_edit, author="L1", round_=1)
    runner, compute, _ = _atomic_runner(tmp_path, with_shared_mount=False)
    with pytest.raises(DeclaredOpRefused, match="workspace_edit"):
        atomic({
            "step": "round/1/change/0", "round": 1,
            "options": {"definition": ref_ne}, "inputs": {}, "run_dir": tmp_path / "run",
            **services(world), "script_leases": runner,
        })

    # 2. Script returns model_requests without "model" -> refused
    no_model_py = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
pathlib.Path(a.out).write_text(json.dumps({"model_requests": [{"prompt": "x"}], "report": {}}))
'''
    d_nm = _base_atomic(name="no_model", files={"main.py": no_model_py}, outputs=["report"], capabilities=[])
    ref_nm, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_nm, author="L1", round_=1)
    with pytest.raises(DeclaredOpRefused, match="model"):
        atomic({
            "step": "round/1/change/0", "round": 1,
            "options": {"definition": ref_nm}, "inputs": {}, "run_dir": tmp_path / "run",
            **services(world), "script_leases": runner,
        })

    # 3. Pre-lease refusal when "model" capability declared but NoModelConfigured
    d_m = _base_atomic(name="needs_model", outputs=["report"], capabilities=["model"], max_model_calls=2)
    ref_m, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_m, author="L1", round_=1)
    svc = services(world)
    svc["model"] = NoModelConfigured("no driver")
    specs_before = len(compute.specs)
    with pytest.raises(DeclaredOpRefused, match="model"):
        atomic({
            "step": "round/1/change/0", "round": 1,
            "options": {"definition": ref_m}, "inputs": {}, "run_dir": tmp_path / "run",
            **svc, "script_leases": runner,
        })
    assert len(compute.specs) == specs_before, "NoModelConfigured must refuse pre-lease"

    # 4. Empty continuation requests refused fail-closed
    empty_cont_py = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
pathlib.Path(a.out).write_text(json.dumps({"model_requests": [], "report": {}}))
'''
    d_ec = _base_atomic(name="empty_cont", files={"main.py": empty_cont_py}, outputs=["report"],
                        capabilities=["model"], max_model_calls=2)
    ref_ec, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_ec, author="L1", round_=1)
    with pytest.raises(DeclaredOpRefused, match="empty"):
        atomic({
            "step": "round/1/change/0", "round": 1,
            "options": {"definition": ref_ec}, "inputs": {}, "run_dir": tmp_path / "run",
            **services(world), "script_leases": runner,
        })

    # 5. Unbilled evaluate_level validated pre-lease when probe_eval + max_evaluations > 0
    d_pe = _base_atomic(name="needs_probe", outputs=["report"], capabilities=["probe_eval"], max_evaluations=1)
    ref_pe, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_pe, author="L1", round_=1)
    specs_before = len(compute.specs)
    with pytest.raises(DeclaredOpRefused, match="billed"):
        atomic({
            "step": "round/1/change/0", "round": 1,
            "options": {"definition": ref_pe, "evaluate_level": "gate"},
            "inputs": {}, "run_dir": tmp_path / "run",
            **services(world), "script_leases": runner,
        })
    assert len(compute.specs) == specs_before


# ============================================================
# Wiring: REGISTERED_OPERATIONS, KNOWN_OPERATION_SCHEMAS,
# options_refusal, define_op + PluginAllowlist, Dual-Decoupling
# ============================================================

def test_atomic_wiring_allowlist_schema_and_options_refusal(tmp_path):
    from multivac_rsi.algorithm_library import KNOWN_OPERATION_SCHEMAS
    from multivac_rsi.loop_host import NoModelConfigured, options_refusal, stored_definition
    from multivac_rsi.loop_operations import PART_FILE_OPERATIONS, REGISTERED_OPERATIONS
    from multivac_rsi.loop_patch import PluginAllowlist, apply_patch, check_committed, interpreter_of
    from multivac_rsi.op_definitions import definer
    from tests.test_loop_options_check import GATE, probe_level, services_with, structure_of

    assert REGISTERED_OPERATIONS["atomic"] == "multivac_rsi.loop_operations.declared:atomic"
    assert "atomic" not in PART_FILE_OPERATIONS
    assert interpreter_of("atomic") == "atomic"
    schema = KNOWN_OPERATION_SCHEMAS["atomic"]
    assert schema.required_keys == frozenset({"definition"})
    assert schema.allow_unknown is False

    # define_op + PluginAllowlist + check_committed
    defn = _base_atomic(capabilities=["model", "workspace_edit", "probe_eval"], max_evaluations=1)
    op = {"name": "custom", "plugin": "atomic", "inputs": ["candidate"], "outputs": ["candidate", "report"],
          "options": {"definition": "custom_atomic", "evaluate_level": "probe"}}
    p = patch(
        {"op": "define_op", "name": "custom_atomic", "definition": defn},
        {"op": "insert_op", "position": "change->experiment", "operation": op},
    )
    out = apply_patch(structure(), p, define=definer(None))
    allow = PluginAllowlist.for_launch(structure())
    check_committed(out.structure, resolve=False, allowed=allow, definitions=out.definitions.__getitem__)

    # options_refusal for atomic
    (ref,) = out.definitions
    svc = services_with(tmp_path, {"gate": GATE, "probe": probe_level(4)})
    svc["model"] = Model()
    # Multi-file atomic without options.file passes!
    s_ok = structure_of("atomic", {"definition": ref, "evaluate_level": "probe"})
    assert options_refusal(s_ok, svc, stored_definition(None, out.definitions)) is None

    # Bad options.file rejected
    s_bad_file = structure_of("atomic", {"definition": ref, "evaluate_level": "probe", "file": "../escape.py"})
    assert options_refusal(s_bad_file, svc, stored_definition(None, out.definitions)) is not None

    # Billed evaluate_level rejected
    s_billed = structure_of("atomic", {"definition": ref, "evaluate_level": "gate"})
    assert "billed" in (options_refusal(s_billed, svc, stored_definition(None, out.definitions)) or "")

    # NoModelConfigured rejected when "model" in capabilities
    svc_no_model = {**svc, "model": NoModelConfigured("missing")}
    assert options_refusal(s_ok, svc_no_model, stored_definition(None, out.definitions)) is not None

    # No mutable part rejected when "workspace_edit" or "probe_eval" in capabilities
    ro_decl = ObjectDeclaration(
        object_id="l0.solver", kind=ObjectKind.HARNESS, declared_by="task",
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=False),),
    )
    svc_ro = {**svc, "declaration": ro_decl}
    assert options_refusal(s_ok, svc_ro, stored_definition(None, out.definitions)) is not None


def test_dual_decoupling_zero_scheduler_or_task_tokens_in_p2a_modules():
    root = Path(__file__).resolve().parents[1] / "src" / "multivac_rsi"
    forbidden = re.compile(r"(rjob|pjlab|brainpp|rlaunch|slurm|k8s|osworld|wildclaw|tasr|pka|mubench)", re.I)
    for rel in (
        "model_file_bridge.py",
        "op_definitions.py",
        "script_lease.py",
        "loop_operations/declared.py",
    ):
        text = (root / rel).read_text(encoding="utf-8")
        matches = forbidden.findall(text)
        assert matches == [], f"{rel} contains forbidden scheduler/task tokens: {matches}"

    # AST identifier check across all P2-A modules including part_edit.py (preserving existing docstrings)
    for rel in (
        "model_file_bridge.py",
        "op_definitions.py",
        "script_lease.py",
        "loop_operations/part_edit.py",
        "loop_operations/declared.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not forbidden.search(alias.name), f"{rel}:{node.lineno} {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert not forbidden.search(node.module or ""), f"{rel}:{node.lineno} {node.module}"
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert not forbidden.search(node.name), f"{rel}:{node.lineno} {node.name}"
            elif isinstance(node, ast.arg):
                assert not forbidden.search(node.arg), f"{rel}:{node.lineno} {node.arg}"


def test_atomic_repeat_tree_digest_and_no_model_mountless_and_cleanup_on_failure(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, atomic

    # 1. Atomic without "model": stages /job/handles/multivac_handles.py, no model_bridge.json, mounts=[]
    py_no_model = r'''
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
assert "handles" not in inputs
out = {
    "candidate_files": {"run.sh": "#!/bin/sh\necho fixed\n", "extra.txt": "1\n"},
    "report": {"ok": True},
}
pathlib.Path(a.out).write_text(json.dumps(out))
'''
    defn = _base_atomic(name="edit_only", files={"main.py": py_no_model}, capabilities=["workspace_edit"])
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, compute, _ = _atomic_runner(tmp_path, with_shared_mount=True)
    shared_state = {}
    svc1 = {**services(world), "state": shared_state}
    out1 = atomic({
        "step": "round/1/change/0", "round": 1,
        "options": {"definition": ref}, "inputs": {}, "run_dir": tmp_path / "run",
        **svc1, "script_leases": runner,
    })
    assert out1["candidate"]["repeats_earlier"] is False
    assert out1["atomic_meta"]["transport"] == "none"
    assert not (tmp_path / "unit/job/handles/model_bridge.json").exists()
    assert (tmp_path / "unit/job/handles/multivac_handles.py").exists()

    # Repeat in round 2 with shared state -> repeats_earlier=True via canonical tree_digest
    svc2 = {**services(world), "state": shared_state}
    out2 = atomic({
        "step": "round/2/change/0", "round": 2,
        "options": {"definition": ref}, "inputs": {}, "run_dir": tmp_path / "run",
        **svc2, "script_leases": runner,
    })
    assert out2["candidate"]["repeats_earlier"] is True
    assert out2["candidate"]["digest"] == out1["candidate"]["digest"]

    # 2. Script failure still closes SharedFileModelBridge and releases lease
    boom_py = r'''
import sys
sys.exit(2)
'''
    d_boom = _base_atomic(name="boom_atomic", files={"main.py": boom_py}, outputs=["report"], capabilities=["model"])
    ref_b, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(d_boom, author="L1", round_=3)
    with pytest.raises(DeclaredOpRefused, match="exit code 2"):
        atomic({
            "step": "round/3/change/0", "round": 3,
            "options": {"definition": ref_b}, "inputs": {}, "run_dir": tmp_path / "run",
            **services(world), "script_leases": runner,
        })
    assert len(compute.released) == 3
    assert list(compute.shared_dir.iterdir()) == []


def test_stage_candidate_files_refuses_directory_delete_and_indirect_source_symlink(tmp_path):
    from multivac_rsi.loop_operations.part_edit import PartEditRefused, stage_candidate_files

    ws = tmp_path / "ws"
    ws.mkdir()
    src = tmp_path / "part"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a.py").write_text("a = 1\n", encoding="utf-8")
    (src / "keep.py").write_text("k = 1\n", encoding="utf-8")
    call = {"workspace": ws}

    # Directory delete must be refused (must list individual files)
    with pytest.raises(PartEditRefused, match="directory"):
        stage_candidate_files(call, src, files={}, deletes=["sub"], name="dir-del")

    # Indirect symlink inside source (even if not edited) must be refused before copytree
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP_SECRET", encoding="utf-8")
    (src / "sneaky_link.txt").symlink_to(outside)
    with pytest.raises(PartEditRefused, match="symlink"):
        stage_candidate_files(call, src, files={"keep.py": "k = 2\n"}, deletes=(), name="sym-src")


def test_shared_file_model_bridge_reserve_external_calls_atomic_cap(tmp_path):
    from multivac_rsi.model_file_bridge import SharedFileModelBridge

    class FakeModel:
        def complete(self, prompt, *, system=None, max_tokens=4096):
            return f"ok:{prompt}"

    with SharedFileModelBridge(FakeModel(), root_parent=tmp_path, max_calls=2) as bridge:
        assert bridge.reserve_external_calls(1) is True
        assert bridge.calls_used == 1
        assert bridge.reserve_external_calls(2) is False
        assert bridge.calls_used == 1
        assert bridge.reserve_external_calls(1) is True
        assert bridge.calls_used == 2
        assert bridge.reserve_external_calls(1) is False


# ============================================================
# Polish Regression Tests (Must-Change #1-#3 & Should-Change #1-#3)
# ============================================================

def test_shared_file_model_bridge_permissions_and_symlink_tamper(tmp_path):
    import stat as stat_mod
    from multivac_rsi.model_file_bridge import SharedFileModelBridge

    class FakeModel:
        def complete(self, prompt, *, system=None, max_tokens=4096):
            return f"ok:{prompt}"

    # 1. private=False: root=0o755, claims=0o700, requests/responses=0o777
    pub_parent = tmp_path / "pub"
    pub_parent.mkdir()
    with SharedFileModelBridge(FakeModel(), root_parent=pub_parent, max_calls=2, private=False) as bridge:
        assert stat_mod.S_IMODE(bridge.root.stat().st_mode) == 0o755
        assert stat_mod.S_IMODE(bridge.claims.stat().st_mode) == 0o700
        assert stat_mod.S_IMODE(bridge.requests.stat().st_mode) == 0o777
        assert stat_mod.S_IMODE(bridge.responses.stat().st_mode) == 0o777

    # 2. private=True: root/claims/requests/responses all 0o700
    priv_parent = tmp_path / "priv"
    priv_parent.mkdir()
    with SharedFileModelBridge(FakeModel(), root_parent=priv_parent, max_calls=2, private=True) as bridge:
        assert stat_mod.S_IMODE(bridge.root.stat().st_mode) == 0o700
        assert stat_mod.S_IMODE(bridge.claims.stat().st_mode) == 0o700
        assert stat_mod.S_IMODE(bridge.requests.stat().st_mode) == 0o700
        assert stat_mod.S_IMODE(bridge.responses.stat().st_mode) == 0o700

    # 3. Symlinked claims or responses fails closed on _write_response and _serve
    tamper_parent = tmp_path / "tamper"
    tamper_parent.mkdir()
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    with SharedFileModelBridge(FakeModel(), root_parent=tamper_parent, max_calls=2, private=False) as bridge:
        bridge.claims.rmdir()
        bridge.claims.symlink_to(outside)
        with pytest.raises(OSError, match="symlink"):
            bridge._write_response("deadbeef" * 4, {"ok": True, "text": "x"})
        assert bridge.limit_breach is not None
        assert bridge.limit_breach["reason"] == "bridge_symlink_tamper"
        assert bridge.limit_breach["fault"] == "consumer"
        assert (bridge.root / "stopped.json").is_file()

    tamper_parent2 = tmp_path / "tamper2"
    tamper_parent2.mkdir()
    with SharedFileModelBridge(FakeModel(), root_parent=tamper_parent2, max_calls=2, private=False) as bridge2:
        bridge2.responses.rmdir()
        bridge2.responses.symlink_to(outside)
        deadline = time.monotonic() + 2.0
        while not (bridge2.root / "stopped.json").is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert (bridge2.root / "stopped.json").is_file()
        assert bridge2.limit_breach == {"reason": "bridge_symlink_tamper", "fault": "consumer"}
        assert bridge2.stopped == {"reason": "bridge_symlink_tamper", "fault": "consumer"}


def test_shared_file_model_bridge_isolates_value_error_from_model_complete(tmp_path):
    from multivac_rsi.model_file_bridge import SANDBOX_HANDLES_SOURCE, SharedFileModelBridge

    secret_msg = "https://secret.internal/api?token=XYZ-999"

    class ValueErrorModel:
        def complete(self, prompt, *, system=None, max_tokens=4096):
            raise ValueError(secret_msg)

    with SharedFileModelBridge(ValueErrorModel(), root_parent=tmp_path, max_calls=2) as bridge:
        cfg_path = tmp_path / "model_bridge.json"
        cfg_path.write_text(
            json.dumps({"root": str(bridge.root), "token": bridge.token, "max_calls": 2, "max_tokens_cap": 4096}),
            encoding="utf-8",
        )
        ns = {}
        exec(compile(SANDBOX_HANDLES_SOURCE, "<handles>", "exec"), ns)
        with pytest.raises(ns["ModelHandleError"]) as exc_info:
            ns["model_complete"]("hello", max_tokens=32, config_path=cfg_path)
        assert exc_info.value.code == "model_call_failed"
        err_text = str(exc_info.value)
        assert "ValueError" in err_text
        assert "secret.internal" not in err_text
        assert "XYZ-999" not in err_text


def test_stage_candidate_files_collisions_missing_source_and_delete_max_files(tmp_path):
    from multivac_rsi.loop_operations.part_edit import PartEditRefused, stage_candidate_files

    ws = tmp_path / "ws"
    ws.mkdir()
    call = {"workspace": ws}

    # 1. Missing source raises recoverable PartEditRefused
    missing_src = tmp_path / "does_not_exist"
    with pytest.raises(PartEditRefused, match="does not exist") as exc_missing:
        stage_candidate_files(call, missing_src, files={"a.py": "1"}, name="c_missing")
    assert exc_missing.value.lap_recoverable is True

    src = tmp_path / "part"
    src.mkdir()
    (src / "helper.txt").write_text("helper\n", encoding="utf-8")
    (src / "keep.py").write_text("k = 1\n", encoding="utf-8")
    (src / "obsolete.txt").write_text("del\n", encoding="utf-8")

    # 2. File-vs-dir collision within norm_files
    with pytest.raises(PartEditRefused, match="path collision") as exc_col1:
        stage_candidate_files(call, src, files={"a": "1", "a/b": "2"}, name="c_col1")
    assert exc_col1.value.lap_recoverable is True
    assert not (ws / "c_col1").exists()

    # 3. Collision with existing regular file in source
    with pytest.raises(PartEditRefused, match="collides with an existing file") as exc_col2:
        stage_candidate_files(call, src, files={"helper.txt/sub": "x"}, name="c_col2")
    assert exc_col2.value.lap_recoverable is True
    assert not (ws / "c_col2").exists()

    # 4. Deletes count toward max_files
    with pytest.raises(PartEditRefused, match="max_output_files") as exc_max:
        stage_candidate_files(
            call,
            src,
            files={"keep.py": "k = 2\n"},
            deletes=["obsolete.txt"],
            name="c_max_del",
            max_files=1,
        )
    assert exc_max.value.lap_recoverable is True
    assert not (ws / "c_max_del").exists()


def test_atomic_chained_single_file_part_candidate(tmp_path):
    from multivac_rsi.loop_operations.declared import atomic

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "solver.py").write_text("def solve():\n    return 1\n", encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="single-file-obj",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver.py", mutable=True),),
    )
    broker_workroot = tmp_path / "workroot"
    broker_workroot.mkdir()
    single_world = {
        "root": root,
        "declaration": declaration,
        "workspace": broker_workroot,
        "ledger": VersionLedger(tmp_path / "versions"),
    }

    step_py = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
cur = (pathlib.Path(a.part) / "solver.py").read_text()
tag = inputs["round"]
out = {
    "candidate_files": {"solver.py": cur + f"# round {tag}\\n"},
    "report": {"round": tag},
}
pathlib.Path(a.out).write_text(json.dumps(out))
"""
    defn = _base_atomic(
        name="single_file_chain",
        files={"main.py": step_py},
        capabilities=["workspace_edit"],
    )
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, _compute, _rows = _atomic_runner(tmp_path, with_shared_mount=False)
    shared_state = {}

    out1 = atomic({
        "step": "round/1/change/0",
        "round": 1,
        "options": {"definition": ref, "file": "solver.py"},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(single_world),
        "state": shared_state,
        "script_leases": runner,
    })
    assert out1["atomic_meta"]["from"] == "part"
    assert out1["atomic_meta"]["staged_files"] == ["solver.py"]

    out2 = atomic({
        "step": "round/2/change/0",
        "round": 2,
        "options": {"definition": ref, "file": "solver.py"},
        "inputs": {"candidate": out1["candidate"]},
        "run_dir": tmp_path / "run",
        **services(single_world),
        "state": shared_state,
        "script_leases": runner,
    })
    assert out2["atomic_meta"]["from"].startswith("candidate:")
    assert out2["atomic_meta"]["staged_files"] == ["solver.py"]
    staged2 = broker_workroot / out2["candidate"]["path"]
    assert "# round 1" in staged2.read_text(encoding="utf-8")
    assert "# round 2" in staged2.read_text(encoding="utf-8")


def test_atomic_validates_all_model_and_eval_requests_upfront_before_quota(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, atomic

    bad_mreq_py = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
out = {
    "model_requests": [
        {"prompt": "valid first", "max_tokens": 32},
        {"prompt": 12345, "max_tokens": 32},
    ],
}
pathlib.Path(a.out).write_text(json.dumps(out))
"""
    defn = _base_atomic(
        name="bad_mreq_batch",
        files={"main.py": bad_mreq_py},
        outputs=["report"],
        capabilities=["model"],
        max_model_calls=4,
    )

    for shared_mount in (False, True):
        run_dir = tmp_path / f"run_{shared_mount}"
        (run_dir / "loop/opdefs").mkdir(parents=True, exist_ok=True)
        ref, _ = OpDefStore(run_dir / "loop/opdefs").put(defn, author="L1", round_=1)
        runner, _compute, rows = _atomic_runner(tmp_path / f"u_{shared_mount}", with_shared_mount=shared_mount)
        orig_session = runner.session
        sessions = []

        def tracked_session(*args, **kwargs):
            s = orig_session(*args, **kwargs)
            sessions.append(s)
            return s

        runner.session = tracked_session
        model = Model(answer="should-not-run")
        with pytest.raises(DeclaredOpRefused, match="prompt must be a string"):
            atomic({
                "step": "round/1/change/0",
                "round": 1,
                "options": {"definition": ref},
                "inputs": {},
                "run_dir": run_dir,
                **services(world, model=model),
                "script_leases": runner,
            })
        assert model.prompts == []
        assert sessions and (not shared_mount or sessions[-1].model_bridge.calls_used == 0)
        finished = [r for r in rows if r["event"] == "script_lease_finished"]
        assert finished and finished[-1]["ok"] is False

    # Also test malformed 2nd evaluate_request spends 0 evaluations and 0 model calls
    bad_ereq_py = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
out = {
    "model_requests": [{"prompt": "ok", "max_tokens": 16}],
    "evaluate_requests": [
        {"files": {"run.sh": "#!/bin/sh\\necho ok\\n"}, "note": "first"},
        {"files": {"../escape.sh": "bad"}, "note": "second"},
    ],
}
pathlib.Path(a.out).write_text(json.dumps(out))
"""
    defn_e = _base_atomic(
        name="bad_ereq_batch",
        files={"main.py": bad_ereq_py},
        outputs=["report"],
        capabilities=["model", "probe_eval"],
        max_model_calls=2,
        max_evaluations=2,
    )
    ref_e, _ = OpDefStore(tmp_path / "run_e/loop/opdefs").put(defn_e, author="L1", round_=1)
    runner_e, _compute_e, _rows_e = _atomic_runner(tmp_path / "u_e", with_shared_mount=False)
    model_e = Model(answer="unused")
    eval_e = Evaluator(lambda _n: 1.0)
    with pytest.raises(DeclaredOpRefused, match="invalid path components"):
        atomic({
            "step": "round/1/change/0",
            "round": 1,
            "options": {"definition": ref_e, "evaluate_level": "probe"},
            "inputs": {},
            "run_dir": tmp_path / "run_e",
            **services(world, model=model_e, evaluate=eval_e),
            "script_leases": runner_e,
        })
    assert model_e.prompts == []
    assert eval_e.calls == []


def test_atomic_part_refusal_symlink_source_and_invalid_options_file_and_handles_unshared(tmp_path):
    from multivac_rsi.artifacts import ObjectStore
    from multivac_rsi.loop_host import atomic_part_refusal
    from multivac_rsi.loop_operations.declared import DeclaredOpRefused, atomic
    from multivac_rsi.script_lease import ScriptLeases
    from multivac_rsi.spec import strict_role_table

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "run.sh").write_text("#!/bin/sh\necho x\n", encoding="utf-8")
    (ws / "solver_link").symlink_to(outside)

    sym_decl = ObjectDeclaration(
        object_id="sym-obj",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver_link", mutable=True),),
    )
    assert "symlink" in (atomic_part_refusal(sym_decl, {"sym-obj": ws}, {"file": "run.sh"}) or "")
    assert "symlink" in (atomic_part_refusal(sym_decl, {"sym-obj": ws}, {}) or "")

    real_dir = tmp_path / "real_ws"
    (real_dir / "solver").mkdir(parents=True)
    (real_dir / "solver" / "run.sh").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    real_decl = ObjectDeclaration(
        object_id="real-obj",
        kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER, location="solver", mutable=True),),
    )
    for bad_file in (123, "", "   ", ["run.sh"]):
        assert atomic_part_refusal(real_decl, {"real-obj": real_dir}, {"file": bad_file}) is not None

    # declared.py:atomic also rejects non-string/whitespace options.file and "." input candidate
    defn = _base_atomic(name="opt_check", capabilities=["workspace_edit"], outputs=["report"])
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, _compute, _rows = _atomic_runner(tmp_path, with_shared_mount=False)
    real_world = {
        "root": real_dir,
        "declaration": real_decl,
        "workspace": tmp_path / "workroot",
        "ledger": VersionLedger(tmp_path / "versions"),
    }
    real_world["workspace"].mkdir()
    for bad_file in (123, "   "):
        with pytest.raises(DeclaredOpRefused):
            atomic({
                "step": "round/1/change/0",
                "round": 1,
                "options": {"definition": ref, "file": bad_file},
                "inputs": {},
                "run_dir": tmp_path / "run",
                **services(real_world),
                "script_leases": runner,
            })

    with pytest.raises(DeclaredOpRefused, match="outside the workspace"):
        atomic({
            "step": "round/1/change/0",
            "round": 1,
            "options": {"definition": ref},
            "inputs": {"candidate": {"path": "."}},
            "run_dir": tmp_path / "run",
            **services(real_world),
            "script_leases": runner,
        })

    # handles/ with model_bridge.json is staged with share=False (not adopted into object_store)
    obj_store = ObjectStore(tmp_path / "objects")
    artifacts = ArtifactStore(tmp_path / "shared_artifacts", object_store=obj_store)
    compute = _FakeCompute(tmp_path / "unit_share", artifacts, with_shared_mount=True)
    rows = []
    journal = SimpleNamespace(append=lambda event, **kw: rows.append({"event": event, **kw}))
    share_runner = ScriptLeases(
        compute,
        artifacts,
        image="registry.example/agent-runner:1",
        run_dir=tmp_path / "run_share",
        journal=journal,
        policy=strict_role_table()[Role.ENV],
    )
    handles_py = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
pathlib.Path(a.out).write_text(json.dumps({"report": {"ok": True}}))
"""
    defn_h = _base_atomic(
        name="handles_unshared",
        files={"main.py": handles_py},
        outputs=["report"],
        capabilities=["model"],
        max_model_calls=2,
    )
    ref_h, _ = OpDefStore(tmp_path / "run_share/loop/opdefs").put(defn_h, author="L1", round_=1)
    atomic({
        "step": "round/1/change/0",
        "round": 1,
        "options": {"definition": ref_h},
        "inputs": {},
        "run_dir": tmp_path / "run_share",
        **services(real_world),
        "script_leases": share_runner,
    })
    handles_puts = [p for p in compute.puts if p[0] == "/job/handles"]
    assert handles_puts
    assert obj_store.lookup(handles_puts[0][1]) is None


def test_atomic_mountless_supports_sequential_phases_above_16(world, tmp_path):  # noqa: F811
    from multivac_rsi.loop_operations.declared import atomic

    seq_py = """
import argparse, json, pathlib
ap = argparse.ArgumentParser()
ap.add_argument("--inputs"); ap.add_argument("--part"); ap.add_argument("--out")
a = ap.parse_args()
inputs = json.loads(pathlib.Path(a.inputs).read_text())
state_file = pathlib.Path(a.out).parent / "count.txt"
n = int(state_file.read_text()) if state_file.exists() else 0
if n < 18:
    state_file.write_text(str(n + 1))
    out = {"model_requests": [{"prompt": f"step-{n}", "max_tokens": 16}]}
else:
    out = {"report": {"steps": n}}
pathlib.Path(a.out).write_text(json.dumps(out))
"""
    defn = _base_atomic(
        name="seq_18_phases",
        files={"main.py": seq_py},
        outputs=["report"],
        capabilities=["model"],
        max_model_calls=32,
    )
    ref, _ = OpDefStore(tmp_path / "run/loop/opdefs").put(defn, author="L1", round_=1)
    runner, _compute, _rows = _atomic_runner(tmp_path, with_shared_mount=False)
    out = atomic({
        "step": "round/1/change/0",
        "round": 1,
        "options": {"definition": ref},
        "inputs": {},
        "run_dir": tmp_path / "run",
        **services(world, model=Model(answer="ok")),
        "script_leases": runner,
    })
    assert out["report"] == {"steps": 18}
    assert out["atomic_meta"]["phases"] == 19
    assert out["atomic_meta"]["model_calls"] == 18
