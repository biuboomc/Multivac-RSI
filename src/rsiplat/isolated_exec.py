"""Fail-closed Linux entrypoint for editable code on root-owned workers.

Creates a network namespace, drops UID/groups/capabilities, verifies the
kernel boundary, then execs the candidate with an explicitly clean environment.
Filesystem mounts and file permissions remain the task launcher's responsibility.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys


_SECRET = re.compile(r"(?:^|_)(?:KEY|TOKEN|PASSWORD|SECRET|CREDENTIALS?|COOKIE)(?:$|_)", re.I)
_CAPS = ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")


def clean_environment(extra: dict[str, str]) -> dict[str, str]:
    result = {"PATH": "/opt/conda/bin:/usr/local/bin:/usr/bin:/bin",
              "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
              "PYTHONDONTWRITEBYTECODE": "1"}
    for name, value in extra.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("invalid candidate environment name")
        if _SECRET.search(name):
            raise ValueError(f"credential environment is forbidden: {name}")
        if not isinstance(value, str) or "\0" in value:
            raise ValueError("invalid candidate environment value")
        result[name] = value
    return result


def isolated_command(argv: list[str], *, python: str, guard: str, parent_net: str,
                     uid: int = 65534, gid: int = 65534, environment=None) -> list[str]:
    if type(uid) is not int or type(gid) is not int or uid <= 0 or gid <= 0:
        raise ValueError("isolated source must use nonroot UID and GID")
    if not argv or not all(isinstance(part, str) and part and "\0" not in part for part in argv):
        raise ValueError("invalid candidate command")
    if not Path(python).is_absolute() or not Path(guard).is_absolute():
        raise ValueError("Python and guard paths must be absolute")
    if not re.fullmatch(r"net:\[[0-9]+\]", parent_net):
        raise ValueError("missing worker parent network namespace")
    env = clean_environment(environment or {})
    return ["/usr/bin/unshare", "--net", "--", "/usr/bin/setpriv",
            f"--reuid={uid}", f"--regid={gid}", "--clear-groups",
            "--bounding-set=-all", "--inh-caps=-all", "--ambient-caps=-all",
            "--no-new-privs", "--", python, "-I", guard, "--child",
            "--uid", str(uid), "--gid", str(gid), "--parent-net", parent_net,
            "--environment", json.dumps(env), "--", *argv]


def boundary_snapshot() -> dict:
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    interfaces = [line.split(":")[0].strip() for line in
                  Path("/proc/self/net/dev").read_text().splitlines() if ":" in line]
    routes = [line for line in Path("/proc/self/net/route").read_text().splitlines()
              if line.strip() and not line.startswith("Iface")]
    return {"uids": list(os.getresuid()), "gids": list(os.getresgid()), "groups": os.getgroups(),
            "capabilities": {name: int(status[name].strip(), 16) for name in _CAPS},
            "no_new_privileges": int(status["NoNewPrivs"].strip()),
            "network_namespace": os.readlink("/proc/self/ns/net"),
            "interfaces": interfaces, "route_rows": len(routes)}


def validate_boundary(snapshot: dict, *, uid: int, gid: int, parent_net: str) -> None:
    if (snapshot["uids"] != [uid] * 3 or snapshot["gids"] != [gid] * 3
            or snapshot["groups"] or set(snapshot["capabilities"]) != set(_CAPS)
            or any(snapshot["capabilities"].values()) or snapshot["no_new_privileges"] != 1
            or snapshot["interfaces"] != ["lo"] or snapshot["route_rows"] != 0
            or snapshot["network_namespace"] == parent_net):
        raise RuntimeError("editable-code isolation boundary is incomplete")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--uid", type=int, default=65534)
    parser.add_argument("--gid", type=int, default=65534)
    parser.add_argument("--parent-net")
    parser.add_argument("--environment", default="{}")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("isolated source execution requires Linux")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    env = clean_environment(json.loads(args.environment))
    if args.child:
        if args.uid <= 0 or args.gid <= 0 or not command or not args.parent_net:
            parser.error("invalid protected child command")
        snapshot = boundary_snapshot()
        validate_boundary(snapshot, uid=args.uid, gid=args.gid, parent_net=args.parent_net)
        print("RSI_ISOLATION_BOUNDARY " + json.dumps(snapshot), flush=True)
        # Do not inherit namespace descriptors or other privileged handles.
        for name in os.listdir("/proc/self/fd"):
            if name.isdigit() and int(name) > 2:
                try:
                    os.close(int(name))
                except OSError:
                    pass
        os.execvpe(command[0], command, env)
    else:
        parent_net = os.readlink("/proc/self/ns/net")
        protected = isolated_command(command, python=str(Path(sys.executable).resolve()),
            guard=str(Path(__file__).resolve()), parent_net=parent_net,
            uid=args.uid, gid=args.gid, environment=env)
        # Candidate loader variables must not reach privileged unshare/setpriv
        # or the guard interpreter. Apply them only after boundary validation.
        os.execve(protected[0], protected, clean_environment({}))


if __name__ == "__main__":
    main()
