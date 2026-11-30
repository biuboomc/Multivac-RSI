"""Offline solver actor. This file receives prompts, never gold or credentials."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

_DEFAULT_FORBIDDEN_ENVS = (
    "RSI_SOLVER_KEY",
    "RSI_DRIVER_KEY",
    "RSI_LLM_API_KEY",
    "OPENAI_API_KEY",
    "SSH_AUTH_SOCK",
)
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_env_name(name: str) -> str:
    """Validate that ``name`` is a well-formed environment variable identifier."""
    if not isinstance(name, str) or not _ENV_NAME_RE.fullmatch(name):
        raise ValueError(f"invalid forbidden env name: {name!r}")
    return name


def _cli_env_name(name: str) -> str:
    try:
        return _validate_env_name(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def require_offline_boundary(extra_forbidden_envs=()):
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
    caps = {name: int(status[name].strip(), 16) for name in ("CapEff", "CapPrm", "CapInh", "CapAmb")}
    interfaces = [line.split(":")[0].strip() for line in Path("/proc/self/net/dev").read_text().splitlines() if ":" in line]
    routes = [line for line in Path("/proc/self/net/route").read_text().splitlines()[1:] if line.strip()]
    if extra_forbidden_envs is None:
        extra = ()
    elif isinstance(extra_forbidden_envs, (str, bytes)):
        raise TypeError("extra_forbidden_envs must be an iterable of env variable names")
    else:
        extra = tuple(_validate_env_name(name) for name in extra_forbidden_envs)
    credentials = tuple(dict.fromkeys(_DEFAULT_FORBIDDEN_ENVS + extra))
    try:
        with Path(__file__).open("ab"):
            pass
        protected = False
    except PermissionError:
        protected = True
    snapshot = {"capabilities": caps, "no_new_privileges": int(status["NoNewPrivs"].strip()),
        "interfaces": interfaces, "route_rows": len(routes), "protected_program": protected,
        "credentials_absent": not any(os.environ.get(name) for name in credentials),
        "uid": os.getuid(), "network_namespace": os.readlink("/proc/self/ns/net")}
    if (any(caps.values()) or snapshot["no_new_privileges"] != 1 or interfaces != ["lo"]
            or routes or not protected or not snapshot["credentials_absent"]):
        raise RuntimeError("solver offline/protected execution boundary is incomplete")
    return snapshot


_ROW = {}


def _load_solver(path):
    spec = importlib.util.spec_from_file_location("frozen_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _solve(module, client, row, rpc_timeout):
    def model_call(prompt):
        return client.call("model.complete", {"index": row["index"], "prompt": prompt}, timeout_s=rpc_timeout)
    answer = module.solve(row["prompt"], model_call)
    if not isinstance(answer, str) or len(answer) > 100_000:
        raise ValueError("solver must return a bounded answer string")
    return answer


def _init_row_process(solver, queue, rpc_timeout):
    # Each process loads its own copy of the frozen solver; processes share no solver state.
    from multivac_rsi.tool_rpc import FileToolRpcClient
    _ROW.update(module=_load_solver(solver), client=FileToolRpcClient(queue), timeout=rpc_timeout)


def _solve_row(row):
    return row["index"], _solve(_ROW["module"], _ROW["client"], row, _ROW["timeout"])


def _write(output, index, answer, source_sha, total):
    output.write(json.dumps({"index": index, "answer": answer, "solver_sha256": source_sha}) + "\n")
    output.flush()
    print(json.dumps({"completed": index + 1, "total": total}), flush=True)


def _solve_concurrently(args, rows, source_sha, output):
    import multiprocessing
    from concurrent.futures import FIRST_EXCEPTION, ProcessPoolExecutor, wait
    pool = ProcessPoolExecutor(max_workers=args.concurrency, mp_context=multiprocessing.get_context("fork"),
                               initializer=_init_row_process, initargs=(args.solver, args.queue, args.rpc_timeout))
    try:
        pending = {pool.submit(_solve_row, row) for row in rows}
        answers, written = {}, 0
        while pending:
            done, pending = wait(pending, return_when=FIRST_EXCEPTION)
            for future in done:
                index, answer = future.result()
                answers[index] = answer
            # Keep the retained prediction file an in-order prefix, as in serial mode.
            while written < len(rows) and rows[written]["index"] in answers:
                _write(output, rows[written]["index"], answers.pop(rows[written]["index"]), source_sha, len(rows))
                written += 1
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rpc-timeout", type=int, default=7200)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--require-boundary", action="store_true")
    parser.add_argument("--forbidden-env", action="append", default=[], type=_cli_env_name, metavar="NAME")
    # The directory holding the multivac_rsi package this worker imports its
    # transport from: the bundle's src/, beside this file's package, by default.
    parser.add_argument("--runtime-src", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    if not 1 <= args.concurrency <= 64:
        parser.error("--concurrency must be from 1 to 64")
    if args.require_boundary:
        print("RSI_SOLVER_BOUNDARY " + json.dumps(require_offline_boundary(extra_forbidden_envs=args.forbidden_env)), flush=True)
    # Import only the protected transport bundle, not research workspace code.
    sys.path.insert(0, str(args.runtime_src))
    from multivac_rsi.tool_rpc import FileToolRpcClient
    source_sha = hashlib.sha256(args.solver.read_bytes()).hexdigest()
    rows = json.loads(args.inputs.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.concurrency > 1:
        with args.output.open("x", encoding="utf-8") as output:
            _solve_concurrently(args, rows, source_sha, output)
        return
    module = _load_solver(args.solver)
    client = FileToolRpcClient(args.queue)
    try:
        with args.output.open("x", encoding="utf-8") as output:
            for row in rows:
                _write(output, row["index"], _solve(module, client, row, args.rpc_timeout), source_sha, len(rows))
    finally:
        client.close()

if __name__ == "__main__":
    main()
