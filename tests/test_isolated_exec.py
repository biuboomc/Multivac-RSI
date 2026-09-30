import copy

import pytest

from rsiplat.isolated_exec import clean_environment, isolated_command, validate_boundary
from rsiplat import isolated_exec
import json
import sys


def snapshot():
    return {"uids": [65534] * 3, "gids": [65534] * 3, "groups": [],
            "capabilities": {name: 0 for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")},
            "no_new_privileges": 1, "network_namespace": "net:[2]",
            "interfaces": ["lo"], "route_rows": 0}


def test_complete_boundary_accepted():
    validate_boundary(snapshot(), uid=65534, gid=65534, parent_net="net:[1]")


@pytest.mark.parametrize("part", ["uid", "gid", "groups", "cap", "bounding", "privilege", "network", "interface", "routes"])
def test_incomplete_boundary_rejected(part):
    state = copy.deepcopy(snapshot())
    if part == "uid": state["uids"] = [0] * 3
    if part == "gid": state["gids"] = [0] * 3
    if part == "groups": state["groups"] = [0]
    if part == "cap": state["capabilities"]["CapEff"] = 1 << 21
    if part == "bounding": state["capabilities"]["CapBnd"] = 1 << 21
    if part == "privilege": state["no_new_privileges"] = 0
    if part == "network": state["network_namespace"] = "net:[1]"
    if part == "interface": state["interfaces"].append("eth0")
    if part == "routes": state["route_rows"] = 1
    with pytest.raises(RuntimeError, match="incomplete"):
        validate_boundary(state, uid=65534, gid=65534, parent_net="net:[1]")


def test_launcher_has_no_root_or_network_fallback():
    command = isolated_command(["/usr/bin/python3", "/job/candidate.py"],
                              python="/usr/bin/python3", guard="/job/guard.py", parent_net="net:[1]")
    assert command[:4] == ["/usr/bin/unshare", "--net", "--", "/usr/bin/setpriv"]
    assert "--clear-groups" in command and "--bounding-set=-all" in command
    assert "--no-new-privs" in command
    with pytest.raises(ValueError, match="nonroot"):
        isolated_command(["true"], python="/usr/bin/python3", guard="/job/guard.py", parent_net="net:[1]", uid=0)


def test_environment_does_not_forward_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-forwarded")
    assert "OPENAI_API_KEY" not in clean_environment({"HF_HUB_OFFLINE": "1"})
    with pytest.raises(ValueError, match="credential"):
        clean_environment({"RSI_LLM_API_KEY": "forbidden"})


def test_candidate_loader_environment_is_not_used_by_privileged_bootstrap(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "argv", ["guard", "--environment",
        json.dumps({"LD_PRELOAD": "/tmp/candidate.so", "PYTHONPATH": "/tmp/candidate"}),
        "--", "/usr/bin/python3", "/job/candidate.py"])
    monkeypatch.setattr(isolated_exec.os, "readlink", lambda _path: "net:[1]")
    def executed(path, argv, env):
        assert path == "/usr/bin/unshare"
        assert "LD_PRELOAD" not in env and "PYTHONPATH" not in env
        assert "/tmp/candidate.so" in argv[argv.index("--environment") + 1]
        raise SystemExit(0)
    monkeypatch.setattr(isolated_exec.os, "execve", executed)
    with pytest.raises(SystemExit) as result:
        isolated_exec.main()
    assert result.value.code == 0
