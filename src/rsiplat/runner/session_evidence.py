"""Collect sanitized session JSONL without configuration or shell snapshots."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile


def env_secrets(environ):
    return [value for name, value in environ.items()
            if value and re.search(r"(?:^|_)(?:KEY|TOKEN|PASSWORD|SECRET|CREDENTIALS?|COOKIE)(?:$|_)", name, re.I)]


def runner_secrets():
    values = env_secrets(os.environ)
    # Used for a live SSH snapshot: the SSH shell does not inherit runner env.
    for process in Path("/proc").glob("[0-9]*"):
        try:
            if b"rsiplat.runner.main" not in (process / "cmdline").read_bytes():
                continue
            env = dict(item.split("=", 1) for item in
                       (process / "environ").read_text().split("\0") if "=" in item)
            values.extend(env_secrets(env))
        except (OSError, UnicodeError):
            continue
    return values


def capture(root: Path, output: Path, secrets=()):
    root = root.resolve()
    files = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for session_root in (root / ".codex/sessions", root / ".pi/agent/sessions"):
            if not session_root.resolve().is_relative_to(root):
                raise ValueError("session root escapes worker workspace")
            for path in sorted(session_root.rglob("*.jsonl")):
                if not path.resolve().is_relative_to(root) or not path.is_file():
                    raise ValueError("session file escapes worker workspace")
                if path.stat().st_size > 64 * 1024 * 1024:
                    raise ValueError("session evidence file exceeds 64 MiB")
                text = path.read_text(encoding="utf-8")
                for secret in sorted(set(secrets), key=len, reverse=True):
                    if secret:
                        text = text.replace(secret, "[REDACTED]")
                text = re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", text)
                blob = text.encode("utf-8")
                name = path.relative_to(root).as_posix()
                info = tarfile.TarInfo(name)
                info.size = len(blob)
                archive.addfile(info, io.BytesIO(blob))
                files.append({"path": name, "bytes": len(blob),
                              "sha256": hashlib.sha256(blob).hexdigest()})
        manifest = {"files": files, "sanitized": True,
                    "excluded": ["configuration", "shell_snapshots", "environment_dumps"]}
        blob = (json.dumps(manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo("manifest.json")
        info.size = len(blob)
        archive.addfile(info, io.BytesIO(blob))
    return {"session_files": len(files), "sanitized": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--discover-runner-env", action="store_true")
    args = parser.parse_args()
    secrets = runner_secrets() if args.discover_runner_env else env_secrets(os.environ)
    print(json.dumps(capture(args.root, args.output, secrets)))
