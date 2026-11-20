"""Run nodes: sealed points a new run can start from instead of starting over.

A node is recorded only where everything the rest of the run depends on is
retained evidence. The startup node is the moment the configured reference
evaluation has finished and the Agent has not started yet.

A run started from a node (``fork`` in the run config) replays the
deterministic startup itself (staging, worker binding, freezing references)
and adopts the node's expensive part instead of repeating it: the completed
reference evaluation, the usage it charged and the wall time it took. From
there it continues exactly as the recorded run did. Before anything is
adopted the new run must match the node's run: the same configuration (apart
from its own run directory, session and node settings), the same platform
snapshot, task authority, Agent starting material, frozen reference and
evaluation target.

Layout: ``<run_dir>/control/nodes/<node_id>/node.json`` plus the evidence
files it lists, sealed by digest. A fork's own startup node carries the same
evidence forward, so forks of forks work the same way.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
import uuid
from typing import Mapping

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi import legacy_identifiers

NODE_SCHEMA = "multivac_rsi.run_node.v1"
NODES_DIR = "control/nodes"
STARTUP = "startup"
KINDS = (STARTUP,)
#: Ledger rows a node carries: usage that was charged before the node.
CHARGE_KINDS = frozenset({"lease", "infra_failure", "llm", "child_run"})
NODE_DEFAULTS = {"record": [], "keep": {"startup": True, "latest": 2}, "max_node_bytes": 2 << 30}
PIN = "pinned"


def _digest(value) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _keys(raw, allowed, label):
    if not isinstance(raw, Mapping):
        raise ValueError(label + " must be an object")
    unknown = set(raw) - set(allowed)
    if unknown:
        raise ValueError(label + " has unknown fields: " + ", ".join(sorted(unknown)))
    return dict(raw)


def _positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(label + " must be a positive integer")
    return value


# Configuration -----------------------------------------------------------

def parse_nodes(raw) -> dict:
    """``nodes``: which nodes this run records, how many it keeps and their size cap."""
    raw = _keys(raw, ("record", "keep", "max_node_bytes"), "nodes")
    record = raw.get("record", NODE_DEFAULTS["record"])
    if (not isinstance(record, list) or any(kind not in KINDS for kind in record)
            or len(set(record)) != len(record)):
        raise ValueError("nodes.record must list distinct node kinds: " + ", ".join(KINDS))
    keep = {**NODE_DEFAULTS["keep"], **_keys(raw.get("keep", {}), ("startup", "latest"), "nodes.keep")}
    if type(keep["startup"]) is not bool or type(keep["latest"]) is not int or keep["latest"] < 0:
        raise ValueError("nodes.keep needs a boolean startup and a nonnegative latest count")
    return {"record": list(record), "keep": keep,
            "max_node_bytes": _positive_int(raw.get("max_node_bytes", NODE_DEFAULTS["max_node_bytes"]),
                                            "nodes.max_node_bytes")}


def parse_fork(raw, config_dir: Path) -> dict:
    """``fork``: the run and node this run starts from."""
    raw = _keys(raw, ("source_run", "node", "allow_platform_change"), "fork")
    source = raw.get("source_run")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("fork.source_run is required")
    node = raw.get("node", STARTUP)
    if node not in KINDS:
        raise ValueError("fork.node must name a recorded node kind: " + ", ".join(KINDS))
    allow = raw.get("allow_platform_change", False)
    if type(allow) is not bool:
        raise ValueError("fork.allow_platform_change must be a boolean")
    return {"source_run": str((Path(config_dir) / source).resolve()), "node": node, "allow_platform_change": allow}


def config_identity(raw: Mapping) -> dict:
    """A run config as it bears on what the run does, independent of where it runs.

    Drops the run's own directory, session id and node/fork/storage settings,
    and writes the run directory, platform snapshot and run id (as a whole
    token) inside other values as placeholders, so two launches of one config
    compare equal.
    """
    raw = json.loads(json.dumps(raw))
    run_dir = raw.pop("run_dir")
    for key in ("nodes", "fork", "storage"):
        raw.pop(key, None)
    agent = raw.get("agent") or {}
    agent.pop("session_id", None)
    runtime = (agent.get("worker") or {}).pop("runtime_source_root", None)
    replacements = [(run_dir, "{run_dir}")] + ([(runtime, "{runtime_source_root}")] if runtime else [])
    run_id = re.compile(r"(?<![A-Za-z0-9])" + re.escape(Path(run_dir).name) + r"(?![A-Za-z0-9])")

    def normalize(value):
        if isinstance(value, str):
            for text, placeholder in replacements:
                value = value.replace(text, placeholder)
            return run_id.sub("{run_id}", value)
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [normalize(item) for item in value]
        return value
    return normalize(raw)


def stage_digest(stage: Path) -> str:
    """Digest of the Agent's starting material (paths and contents)."""
    stage = Path(stage)
    files = sorted(path for path in stage.rglob("*") if path.is_file() and not path.is_symlink())
    return _digest([[path.relative_to(stage).as_posix(), _file_sha256(path)] for path in files])


# Recording ---------------------------------------------------------------

def _charge_rows(entries) -> list[dict]:
    rows = []
    for entry in entries:
        if entry.kind.value == "llm_request":
            raise ValueError("token requests are still open")
        if entry.kind.value not in CHARGE_KINDS:
            continue
        if entry.kind.value == "infra_failure" and not entry.charged and not entry.data and not (
                entry.wall_s or entry.gpu_s or entry.tokens):
            continue  # zero-cost diagnostic, never counted
        row = asdict(entry)
        row.pop("ts")
        row["kind"] = entry.kind.value
        rows.append(row)
    return rows


def _skip(host, node_id, reason, **fields):
    host.trajectory_journal().append("run_node_skipped", node_id=node_id, reason=reason, **fields)
    return None


def record_startup(host, config, evidence, *, stage: Path, started_at: float, ledger_mark: int,
                   fork: "Fork | None" = None, active_leases: int = 0, free_bytes: int | None = None,
                   min_free_bytes: int | None = None) -> Path | None:
    """Seal the startup node: completed reference evidence, the usage and wall time it took.

    ``evidence`` maps reference ids to ``{"attempt_id", "candidate_sha256",
    "evaluation_dir"}`` (the task setup's completed references). A node that
    could not be continued from exactly is skipped with a journal event
    instead: no reference, other leases still held, low disk or too large.
    """
    nodes = thaw_json(config.nodes)
    if evidence is None:
        return _skip(host, STARTUP, "evaluation_cannot_adopt")
    if not evidence:
        return _skip(host, STARTUP, "no_completed_reference")
    if active_leases:
        return _skip(host, STARTUP, "leases_held", active_leases=active_leases)
    if min_free_bytes is not None and free_bytes is not None and free_bytes < min_free_bytes:
        return _skip(host, STARTUP, "storage_floor", free_bytes=free_bytes)
    try:
        charges = _charge_rows(list(host.ledger)[ledger_mark:])
    except ValueError:
        return _skip(host, STARTUP, "open_token_requests")
    phase_wall_s = max(0.0, time.time() - started_at)
    if fork is not None:
        # The adopted phase is part of this run's startup as it was of the source's.
        charges = [*fork.node["charges"], *charges]
        phase_wall_s += fork.node["phase_wall_s"]
    files = {}
    for rid, item in sorted(evidence.items()):
        for name in ("backend_state.json", "receipt.json"):
            source = Path(item["evaluation_dir"]) / name
            if source.is_file():
                files["references/" + rid + "/" + name] = source
    size = sum(path.stat().st_size for path in files.values())
    if size > nodes["max_node_bytes"]:
        return _skip(host, STARTUP, "node_bytes_cap", bytes=size)
    root = host.run_dir / NODES_DIR
    final = root / STARTUP
    if final.exists():
        raise ValueError("startup node is already recorded")
    temporary = root / (".tmp-" + STARTUP + "-" + uuid.uuid4().hex)
    temporary.mkdir(parents=True)
    try:
        digests = {}
        for relative, source in files.items():
            destination = temporary / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            digests[relative] = _file_sha256(destination)
        evaluation = host.authority.to_dict().get("run_intent", {}).get("evaluation", {})
        node = {
            "schema_version": NODE_SCHEMA, "node_id": STARTUP, "kind": STARTUP,
            "run_id": host.run_dir.name, "run_dir": str(host.run_dir), "recorded_at": time.time(),
            "identity": {"config_sha256": _digest(config_identity(config.to_dict())),
                         "authority_sha256": host.authority.fingerprint,
                         "evaluator_fingerprint": (evaluation.get("evaluator_runtime") or {}).get("fingerprint"),
                         "stage_sha256": stage_digest(stage),
                         "platform": config.worker.get("runtime_source_root")},
            "references": {rid: {"attempt_id": item["attempt_id"], "candidate_sha256": item["candidate_sha256"]}
                           for rid, item in sorted(evidence.items())},
            "phase_wall_s": phase_wall_s, "charges": charges, "files": digests, "bytes": size,
            "parent": None if fork is None else {"run_dir": str(fork.source_run), "node_id": fork.node_id,
                                                  "sha256": fork.node["sha256"]},
        }
        node["sha256"] = _digest(node)
        (temporary / "node.json").write_text(json.dumps(node, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.rename(temporary, final)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    host.trajectory_journal().append("run_node_recorded", node_id=STARTUP, node_sha256=node["sha256"],
                                     phase_wall_s=phase_wall_s, charges=len(charges), bytes=size)
    prune(host.run_dir, nodes["keep"])
    return final


def load_node(directory: Path) -> dict:
    """Read a sealed node; any change to it or its evidence files is refused."""
    directory = Path(directory)
    try:
        node = json.loads((directory / "node.json").read_text(encoding="utf-8"))
        digest = node.pop("sha256")
        if legacy_identifiers.current(node.get("schema_version")) != NODE_SCHEMA or digest != _digest(node):
            raise ValueError("node seal differs")
        for relative, expected in node["files"].items():
            path = directory / relative
            if path.is_symlink() or not path.is_file() or _file_sha256(path) != expected:
                raise ValueError("node evidence differs from its seal")
        phase = node["phase_wall_s"]
        if type(phase) not in (int, float) or not math.isfinite(phase) or phase < 0:
            raise ValueError("invalid node phase")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("run node is missing or unreadable: " + str(directory)) from error
    node["sha256"] = digest
    return node


def list_nodes(run_dir: Path) -> list[dict]:
    """Recorded nodes of a run, oldest first (unsealed temporaries ignored)."""
    root = Path(run_dir) / NODES_DIR
    found = []
    if root.is_dir():
        for directory in root.iterdir():
            if directory.name.startswith(".") or not (directory / "node.json").is_file():
                continue
            raw = json.loads((directory / "node.json").read_text(encoding="utf-8"))
            found.append({"node_id": directory.name, "kind": raw.get("kind"), "recorded_at": raw.get("recorded_at", 0),
                          "bytes": raw.get("bytes", 0), "pinned": (directory / PIN).exists(), "path": directory})
    return sorted(found, key=lambda item: item["recorded_at"])


def prune(run_dir: Path, keep: Mapping) -> list[str]:
    """Remove nodes beyond the retention policy; pinned nodes and the startup node (if kept) stay."""
    nodes = list_nodes(run_dir)
    others = [item for item in nodes if not item["pinned"] and not (item["kind"] == STARTUP and keep["startup"])]
    excess = others[:max(0, len(others) - keep["latest"])]
    for item in excess:
        shutil.rmtree(item["path"])
    return [item["node_id"] for item in excess]


# Forking -----------------------------------------------------------------

@dataclass(frozen=True)
class Fork:
    source_run: Path
    node_id: str
    node: dict
    directory: Path

    @property
    def references(self) -> dict:
        return {rid: self.directory / "references" / rid for rid in self.node["references"]}

    @property
    def origin(self) -> dict:
        return {"run_id": self.source_run.name, "node_id": self.node_id, "node_sha256": self.node["sha256"]}


def open_fork(config) -> Fork:
    """Check a fork against its source before any Host state exists."""
    source = Path(config.fork["source_run"])
    legacy_identifiers.refuse_run_from_before_rename(source, "start a run from a node of that run")
    if source.resolve() == config.run_dir.resolve():
        raise ValueError("a run cannot start from its own node")
    if config.self_iteration or config.child_control:
        raise ValueError("generation chains and child runs do not start from run nodes")
    directory = source / NODES_DIR / config.fork["node"]
    node = load_node(directory)
    if node["kind"] != config.fork["node"]:
        raise ValueError("run node kind differs")
    retained = json.loads((source / "control/run_config.json").read_text(encoding="utf-8"))
    identity = config_identity(retained)
    if _digest(identity) != node["identity"]["config_sha256"]:
        raise ValueError("the node's run configuration changed after the node was recorded")
    if config_identity(config.to_dict()) != identity:
        raise ValueError("run configuration differs from the node's run; only run_dir, session and node settings may change")
    platform = config.worker.get("runtime_source_root")
    if platform != node["identity"]["platform"] and not config.fork["allow_platform_change"]:
        raise ValueError("platform snapshot differs from the node's run; set fork.allow_platform_change to accept it")
    return Fork(source, config.fork["node"], node, directory)


def begin_fork(host, fork: Fork, config) -> None:
    """Once the Host exists: same task authority, then continue the source's accounting."""
    if host.authority.fingerprint != fork.node["identity"]["authority_sha256"]:
        raise ValueError("task authority differs from the node's run")
    host.budget.inherit(fork.node["charges"], offset_s=fork.node["phase_wall_s"], origin=fork.origin)
    host.trajectory_journal().append(
        "run_forked", source_run_id=fork.source_run.name, node_id=fork.node_id, node_sha256=fork.node["sha256"],
        inherited_wall_s=fork.node["phase_wall_s"], inherited_charges=len(fork.node["charges"]),
        platform_changed=config.worker.get("runtime_source_root") != fork.node["identity"]["platform"])


def check_stage(fork: Fork, stage: Path) -> None:
    if stage_digest(stage) != fork.node["identity"]["stage_sha256"]:
        raise ValueError("the Agent's starting material differs from the node's run")
