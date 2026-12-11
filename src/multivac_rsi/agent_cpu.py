"""Host launches one CPU worker. The container owns the harness turns.

The image is the shared agent-runner. The lease is ``Role.WORKER`` with
``gpu=0``. One ``exec`` runs the container session. Release is
``compute.release``. This module does not tick harness beats on the Host.

A gate address enters the container only as ``tcp://``. A host socket path
and the host home directory are refused.
"""

from __future__ import annotations

import json
import math
import hashlib
import os
import re
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from multivac_rsi.agent_gate import AGENT_GATE_ENV, AGENT_GATE_TOKEN_ENV, parse_gate_endpoint
from multivac_rsi.compute.lease import ExecResult, LeaseSpec, Role
from multivac_rsi.site_profile import AGENT_RUNNER_IMAGE_VALUE

# Deployment images belong to run configuration, never to the shared runtime.
_AGENT_RUNNER_IMAGE_ENV = "RSI_AGENT_RUNNER_IMAGE"
# An unbound {site:NAME} reaching the resolver means the configuration was never
# bound to a site profile; the backend would otherwise take the braces for a
# registry host and the run would fail at lease time, far from the cause.
_UNBOUND_SITE_VALUE = re.compile(r"\{site:[a-z][a-z0-9_]*\}")
# The only two places an image reference may come from, named in full: a
# deployment that configured neither cannot be told which one it meant.
_MISSING_IMAGE_HELP = (
    "agent runner image is required, and the platform has no default registry. "
    f"Either set values.{AGENT_RUNNER_IMAGE_VALUE} in your site profile -- copy "
    "examples/sites/example.json to this machine's profile "
    "($XDG_CONFIG_HOME/multivac-rsi/site.json, by default ~/.config/multivac-rsi/site.json, "
    "which is outside every checkout and not committed), "
    f'and write "image": "{{site:{AGENT_RUNNER_IMAGE_VALUE}}}" in agent.worker.image '
    f"-- or leave agent.worker.image out and export {_AGENT_RUNNER_IMAGE_ENV}. "
    "Either way the reference must be digest-pinned: <repository>@sha256:<digest>."
)

# Non-secret nails promoted into lease policy.env (same Host path as GATE).
# Exec-merge alone is not enough for harness-visible worker os.environ on all
# backends; policy injection is snapshotted at request time (H2 / ENV_NAIL).
WORKER_POLICY_NAIL_KEYS = (
    "RSI_TURN_TIMEOUT_S",
    "RSI_CODEX_COMPUTE_HINT",
)

# Bound or loopback addresses are not a dial target for a remote container.
_NOT_DIALABLE = frozenset({"0.0.0.0", "::", "::0", "localhost", "127.0.0.1"})


_LOCAL_DOCKER_IMAGE_ID_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def is_local_docker_image_id(image: str) -> bool:
    """True when ``image`` is an immutable content-addressed local Docker Image ID."""
    return bool(_LOCAL_DOCKER_IMAGE_ID_RE.fullmatch((image or "").strip()))


def is_digest_pinned_image(image: str, *, allow_local_id: bool = False) -> bool:
    """True for registry digest references (<repo>@sha256:...) and, when allowed, local Docker Image IDs."""
    img = (image or "").strip()
    if not img:
        return False
    if "@sha256:" in img:
        return True
    return bool(allow_local_id and is_local_docker_image_id(img))


def resolve_local_docker_image_digest(image: str, *, docker_bin: Sequence[str] = ("docker",)) -> str:
    """Resolve a local Docker image tag to an immutable RepoDigest or Image ID (sha256:<64hex>).

    Already-pinned references (``<repo>@sha256:...`` or ``sha256:<64hex>``) are returned as-is
    without invoking Docker. Local tags are inspected against the local daemon so single-host
    Docker users do not need a private registry just to obtain an immutable digest.
    """
    img = (image or "").strip()
    if not img or is_digest_pinned_image(img, allow_local_id=True) or _UNBOUND_SITE_VALUE.search(img):
        return img
    cmd = [*docker_bin, "image", "inspect", "--format", "{{json .RepoDigests}}|{{.Id}}", img]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    except OSError as exc:
        raise ValueError(
            f"cannot resolve local Docker image {img!r} via {' '.join(docker_bin)}: {exc}; "
            f"pass a digest-pinned image (<repo>@sha256:<digest> or sha256:<64hex>)"
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(
            f"local Docker image {img!r} was not found by `{' '.join(docker_bin)} image inspect`"
            + (f" ({detail})" if detail else "")
            + "; build/pull the image locally or pin <repo>@sha256:<digest>"
        )
    out = (proc.stdout or "").strip()
    repo_raw, _, image_id = out.partition("|")
    image_id = image_id.strip()
    try:
        repo_digests = json.loads(repo_raw) if repo_raw else []
    except json.JSONDecodeError:
        repo_digests = []
    if isinstance(repo_digests, list):
        for entry in repo_digests:
            if isinstance(entry, str) and "@sha256:" in entry:
                return entry.strip()
    if is_local_docker_image_id(image_id):
        return image_id
    raise ValueError(
        f"local Docker image {img!r} resolved to neither a RepoDigest nor a sha256:<64hex> Image ID (got {out!r})"
    )


def assert_image_digest_pinned(image: str, *, allow_local_id: bool = True) -> str:
    """Fail-closed: refuse floating tags; accept @sha256: and (unless allow_local_id=False) local Docker sha256:<64hex>."""
    img = (image or "").strip()
    if not img:
        raise ValueError(_MISSING_IMAGE_HELP)
    unbound = _UNBOUND_SITE_VALUE.search(img)
    if unbound is not None:
        raise ValueError(
            f"agent runner image {img!r} still carries the unbound site placeholder "
            f"{unbound.group(0)}. A launch fills it from the site profile's values; add "
            f"that name to this machine's site profile, or pass the reference directly."
        )
    if not is_digest_pinned_image(img, allow_local_id=allow_local_id):
        extra = " (or local Docker Image ID sha256:<64hex>)" if allow_local_id else ""
        raise ValueError(
            f"agent runner image must be digest-pinned (@sha256:...){extra}; "
            f"refusing floating tag {img!r}. "
            f"Pin values.{AGENT_RUNNER_IMAGE_VALUE} in your site profile, set "
            f"{_AGENT_RUNNER_IMAGE_ENV}, or pass image=...@sha256:<digest>."
        )
    return img


def resolve_agent_runner_image(
    image: str | None = None,
    *,
    allow_local_id: bool = False,
    docker_bin: Sequence[str] | None = None,
) -> str:
    """Resolve an explicit image, else the operator environment; no deployment fallback.

    An explicit reference keeps precedence, because an example writes it as
    {site:agent_runner_image} and a launch binds that from the site profile:
    the deployment already chose, and a stale environment variable must not
    quietly replace the digest a run records. A configuration that names no
    image is the portable case and falls through to the environment; naming
    neither raises, with both sources spelled out.

    When ``allow_local_id`` is True (local ``docker`` compute backend), a local
    Docker tag is resolved via ``docker image inspect`` to its immutable
    ``RepoDigest`` or ``sha256:<64hex>`` Image ID and pinned before leasing.
    """
    env_img = (os.environ.get(_AGENT_RUNNER_IMAGE_ENV) or "").strip()
    raw = (image or env_img).strip()
    if allow_local_id and raw and not is_digest_pinned_image(raw, allow_local_id=True) and _UNBOUND_SITE_VALUE.search(raw) is None:
        raw = resolve_local_docker_image_digest(raw, docker_bin=tuple(docker_bin) if docker_bin else ("docker",))
    return assert_image_digest_pinned(raw, allow_local_id=allow_local_id)


def exec_inactivity_s(compute, quiet, *, required: bool = True) -> int:
    """The inactivity bound to put on the session's exec.

    A configured bound is always passed, so a backend that cannot apply it
    refuses the session rather than silently not applying it. The platform
    default is passed only to a backend that declares ``exec_inactivity_bound``;
    elsewhere the runner's own turn bound (``RSI_TURN_INACTIVITY_S``, set from
    the same number) is what ends a silent session.
    """
    quiet = max(0, int(quiet or 0))
    if not quiet or required:
        return quiet
    backend = getattr(getattr(compute, "_gw", None), "backend", None)
    try:
        applies = bool(backend.capabilities().exec_inactivity_bound)
    except Exception:
        applies = False
    return quiet if applies else 0


def default_session_grace_s(timeout_s) -> int:
    """Time the lease is kept after the session's limit: the runner reports and exits, the Host collects.

    Added to the session's ``timeout_s``, never taken from it (2026-11-23):
    the runner's deadline is the session's whole limit, its command may run a
    grace past it, and the lease lives for the limit plus the grace. A tenth
    of the limit with no floor was 120 s on a 1200 s session -- shorter than
    the six-minute gateway cut that lost that session's report -- so it is a
    tenth with a 900 s floor and a one-hour ceiling.
    """
    return min(3600, max(900, int(timeout_s) // 10))


def agent_cpu_lease_spec(*, timeout_s: int, image: str | None = None,
                         cpu: float = 2.0, mem_gb: int = 8, disk_gb: int = 20,
                         lease_role: Role = Role.WORKER,
                         allow_local_id: bool = False) -> LeaseSpec:
    lease_role = Role(lease_role)
    if lease_role not in {Role.AGENT, Role.WORKER}:
        raise ValueError("Agent runtime lease role must be agent or worker")
    img = resolve_agent_runner_image(image, allow_local_id=allow_local_id)
    spec = LeaseSpec(
        role=lease_role,
        image=img,
        timeout_s=max(1, int(timeout_s)),
        gpu=0,
        cpu=cpu,
        mem_gb=mem_gb,
        disk_gb=disk_gb,
        label="agent-cpu",
    )
    if spec.gpu != 0:
        raise ValueError("agent CPU worker gpu must be 0")
    return spec


def agent_cpu_argv(
    *,
    prompt: str,
    harness: str,
    workdir: str = "/workspace",
    max_turns: int | None = None,
    python: str = "python3",
    session_id: str | None = None,
    resume_checkpoint: str | None = None,
) -> list[str]:
    # One harness process. The agent continues inside that process.
    argv = [
        python,
        "-m",
        "multivac_rsi.runner.main",
        "--harness",
        harness,
        "--workdir",
        workdir,
        "--prompt",
        prompt,
    ]
    if session_id is not None:
        argv.extend(["--session-id", session_id])
    if resume_checkpoint:
        argv.extend(["--resume-checkpoint", str(resume_checkpoint)])
    return argv


def _resolved_home(host_home: Path | None) -> Path:
    return (Path(host_home) if host_home is not None else Path.home()).resolve()


def _mentions_host_home(value: str, home: Path) -> bool:
    """True when ``value`` hands the host home directory to the container."""
    home_s = str(home)
    if not home_s or home_s == os.sep:
        return False
    text = value
    if value == "~":
        text = home_s
    elif value.startswith("~/") or value.startswith("~" + os.sep):
        text = str(home / value[2:])
    pieces = text.split(os.pathsep) if os.pathsep in text else [text]
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        start = 0
        while True:
            idx = piece.find(home_s, start)
            if idx < 0:
                break
            end = idx + len(home_s)
            before_ok = idx == 0 or piece[idx - 1] in {"/", "\\", "=", " ", ":", '"', "'"}
            after_ok = end == len(piece) or piece[end] in {"/", "\\", ":", " ", '"', "'"}
            if before_ok and after_ok:
                return True
            start = idx + 1
    return False


def _reject_host_home(label: str, value: str, home: Path) -> None:
    if _mentions_host_home(value, home):
        raise ValueError(f"{label} must not hand the host home directory to the agent")



def _reject_unix_gate(value: str) -> None:
    if parse_gate_endpoint(value)[0] != "tcp":
        raise ValueError(
            "container gate address must be tcp://; a host socket path cannot enter the container"
        )


def container_gate_endpoint(endpoint: str, *, advertise_host: str | None = None) -> str:
    """Normalize a gate address the container can dial.

    Unix socket paths stay on the host. ``0.0.0.0`` and loopback are not
    dialable from the worker; pass ``advertise_host`` (hostname or IP, not
    a filesystem path).
    """
    parsed = parse_gate_endpoint(str(endpoint).strip())
    if parsed[0] != "tcp":
        raise ValueError(
            "agent CPU worker needs a tcp:// gate address the container can dial; "
            "a host socket path stays on the host"
        )
    _kind, host, port = parsed
    adv = (advertise_host or "").strip()
    if adv:
        if any(ch in adv for ch in "/\\") or adv.startswith("~") or ":" in adv:
            raise ValueError("advertise host must be a hostname or IP, not a path")
        host = adv
    if host in _NOT_DIALABLE or host.startswith("127."):
        raise ValueError(
            "gate address is not dialable from the container; set advertise_host "
            "to an address the worker can reach"
        )
    return f"tcp://{host}:{int(port)}"


def agent_cpu_container_env(
    *,
    gate_endpoint: str,
    gate_token: str,
    advertise_host: str | None = None,
    host_home: Path | None = None,
) -> dict[str, str]:
    """Env for the one container process. TCP gate only; no host home."""
    home = _resolved_home(host_home)
    endpoint = container_gate_endpoint(gate_endpoint, advertise_host=advertise_host)
    token = (gate_token or "").strip()
    if not token:
        raise ValueError("TCP agent gate requires a token in the container environment")
    env = {
        AGENT_GATE_ENV: endpoint,
        AGENT_GATE_TOKEN_ENV: token,
    }
    for key, value in env.items():
        _reject_host_home(key, value, home)
    return env


def stage_agent_files(
    compute: Any,
    lease: Any,
    src_dir: Path,
    dest_root: str,
    *,
    host_home: Path | None = None,
) -> int:
    """Copy regular files into the container workdir.

    Symlinks are skipped, so a host path is not followed. ``eval_profiles``
    and any file that mentions the host home directory are skipped. The
    destination path is inside the container, not a mount of the host home.
    """
    home = _resolved_home(host_home)
    root = Path(src_dir).resolve()
    dest_base = dest_root.rstrip("/") or "/workspace"
    _reject_host_home("workdir", dest_base, home)
    copied = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(
            part in {".codex", ".git", "__pycache__", "eval_profiles"}
            or (part.startswith(".") and part != ".rsi")
            for part in parts
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = ""
        if text and _mentions_host_home(text, home):
            continue
        dest = f"{dest_base}/{rel}"
        _reject_host_home("stage dest", dest, home)
        compute.put(lease, path, dest)
        copied += 1
    return copied


# Minimal placeholder so Codex workspace-write bwrap can --ro-bind .git without
# mkdir (feeddce-r1: "bwrap: Can't mkdir /workspace/.git: Permission denied").
# Host stage_agent_files deliberately skips real host .git (no history leak).
_GIT_PLACEHOLDER_HEAD = "ref: refs/heads/rsi-agent\n"
_GIT_PLACEHOLDER_REL = ".git/HEAD"
_AGENTS_PLACEHOLDER_CONTENT = "Codex workspace sandbox marker\n"
_AGENTS_PLACEHOLDER_REL = ".agents/.rsi-keep"


def ensure_workspace_git_for_codex_sandbox(
    compute: Any,
    lease: Any,
    dest_root: str,
    *,
    host_home: Path | None = None,
) -> str:
    """Put a minimal ``{workdir}/.git/HEAD`` before harness exec (zero-mount).

    Does **not** copy host ``.git`` history. Codex ``--skip-git-repo-check``
    still profiles ``.git`` as a read mount under workspace-write; missing
    path makes bwrap mkdir fail when the outer FS denies create-at-mount.
    """
    home = _resolved_home(host_home)
    dest_base = dest_root.rstrip("/") or "/workspace"
    _reject_host_home("workdir", dest_base, home)
    dest = f"{dest_base}/{_GIT_PLACEHOLDER_REL}"
    _reject_host_home("git placeholder dest", dest, home)
    with tempfile.TemporaryDirectory(prefix="rsi-git-placeholder-") as td:
        head = Path(td) / "HEAD"
        head.write_bytes(_GIT_PLACEHOLDER_HEAD.encode("utf-8"))
        compute.put(lease, head, dest)
    return dest


def ensure_workspace_agents_for_codex_sandbox(
    compute: Any,
    lease: Any,
    dest_root: str,
    *,
    host_home: Path | None = None,
) -> str:
    """Put a minimal ``{workdir}/.agents`` marker before harness exec.

    Host staging skips dot-directories, including real ``.agents`` contents;
    this marker only creates the bwrap read-mount point and copies no secrets.
    """
    home = _resolved_home(host_home)
    dest_base = dest_root.rstrip("/") or "/workspace"
    _reject_host_home("workdir", dest_base, home)
    dest = f"{dest_base}/{_AGENTS_PLACEHOLDER_REL}"
    _reject_host_home("agents placeholder dest", dest, home)
    with tempfile.TemporaryDirectory(prefix="rsi-agents-placeholder-") as td:
        marker = Path(td) / ".rsi-keep"
        marker.write_bytes(_AGENTS_PLACEHOLDER_CONTENT.encode("utf-8"))
        compute.put(lease, marker, dest)
    return dest


def _reject_resolved_policy(policy: Any, home: Path) -> None:
    env = getattr(policy, "env", {}) or {}
    for key, value in env.items():
        _reject_host_home(str(key), str(value), home)
        if str(key) == AGENT_GATE_ENV:
            _reject_unix_gate(str(value))
    for mount in getattr(policy, "mounts", ()) or ():
        _reject_host_home("mount", str(getattr(mount, "src", "")), home)



_LIVE_ENV_REL = ".rsi/worker_live_env.json"
_LIVE_ENV_ART_REL = "artifacts/worker_live_env.json"

_DIAG_LIVE_ENV_PY = (
    "import json,os,sys;"
    "from multivac_rsi.runner.cli_glue import CliHarnessGlue;"
    "print(json.dumps({"
    "'multivac_rsi_file': __import__('multivac_rsi').__file__,"
    "'turn_timeout_s': CliHarnessGlue().turn_timeout_s(),"
    "'RSI_TURN_TIMEOUT_S': (os.environ.get('RSI_TURN_TIMEOUT_S') or ''),"
    "'RSI_CODEX_COMPUTE_HINT': (os.environ.get('RSI_CODEX_COMPUTE_HINT') or ''),"
    "'RSI_AGENT_GATE_present': bool((os.environ.get('RSI_AGENT_GATE') or '').strip()),"
    "}))"
)


def _worker_live_env_paths(workdir: str) -> tuple[str, str]:
    base = (workdir or "/workspace").rstrip("/") or "/workspace"
    return f"{base}/{_LIVE_ENV_REL}", f"{base}/{_LIVE_ENV_ART_REL}"


def _live_env_from_stdout(stdout: str) -> tuple[str, dict[str, Any] | None]:
    """The runner's live-env line and its payload, scraped from exec stdout.

    ``multivac_rsi.runner.main.live_env_stdout_line`` prints the same payload it
    dumps to ``.rsi/worker_live_env.json``, for the Host to read "even after
    RELEASE" -- which includes a session whose transport died before the file
    could be pulled. The payload carries no secret: it reports ``api_key_set``
    as a bool, never a key.
    """
    for line in (stdout or "").splitlines():
        if line.startswith("WORKER_LIVE_ENV_JSON="):
            try:
                body = json.loads(line.split("=", 1)[1])
            except json.JSONDecodeError:
                return line, None
            return line, body if isinstance(body, dict) else None
    return "", None


def _live_env_nail_error(body: Mapping[str, Any], merged_env: Mapping[str, str],
                         source: str) -> str | None:
    """The ENV_NAIL complaint about this live env, or None when it satisfies them.

    Shared by the pulled file and the stdout line, so one payload cannot pass
    through one of them and fail the other.
    """
    if body.get("agent_command") == "" and body.get("RSI_AGENT_GATE_present"):
        # The runner refuses this itself before the first turn; this is the same
        # verdict on the Host's side, for a payload that got here some other way.
        from multivac_rsi.runner.main import IMAGE_PREDATES_RENAME
        return f"{IMAGE_PREDATES_RENAME} {source}"
    turn = str(body.get("RSI_TURN_TIMEOUT_S") or "").strip()
    hint = str(body.get("RSI_CODEX_COMPUTE_HINT") or "").strip()
    want_turn = str(merged_env.get("RSI_TURN_TIMEOUT_S") or "").strip()
    want_hint = str(merged_env.get("RSI_CODEX_COMPUTE_HINT") or "").strip()
    if want_turn and turn != want_turn:
        return (f"live_env RSI_TURN_TIMEOUT_S={turn!r} != Host nail {want_turn!r} "
                f"(stale wheel or env strip). {source}")
    if want_hint and hint != want_hint:
        return (f"live_env RSI_CODEX_COMPUTE_HINT={hint!r} != Host nail "
                f"{want_hint!r}. {source}")
    if want_turn in {"0", "-1"} and body.get("resolved_turn_timeout_s") not in (None,):
        return (f"live_env resolved_turn_timeout_s={body.get('resolved_turn_timeout_s')!r} "
                f"want null under TIMEOUT={want_turn!r} (stale cli_glue). {source}")
    return None


def _dump_exec_evidence(evidence_dir: Path, result: ExecResult, *, redact_values=()) -> None:
    """Persist exec stdout/stderr (+ WORKER_LIVE_ENV_JSON line) before fail-loud raise."""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    stdout = getattr(result, "stdout", "") or ""
    stderr = getattr(result, "stderr", "") or ""
    for secret in redact_values:
        if secret:
            stdout = stdout.replace(secret, "[REDACTED]")
            stderr = stderr.replace(secret, "[REDACTED]")
    (evidence_dir / "exec_stdout.txt").write_text(stdout, encoding="utf-8", errors="replace")
    (evidence_dir / "exec_stderr.txt").write_text(stderr, encoding="utf-8", errors="replace")
    live_line, body = _live_env_from_stdout(stdout)
    if live_line:
        (evidence_dir / "worker_live_env_stdout_line.txt").write_text(
            live_line + "\n", encoding="utf-8", errors="replace"
        )
    if body is not None:
        (evidence_dir / "worker_live_env_from_stdout.json").write_text(
            json.dumps(body, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _pull_worker_live_env(
    compute: Any,
    lid: Any,
    *,
    workdir: str,
    evidence_dir: Path | None,
    nails_required: bool,
    merged_env: Mapping[str, str],
    timeout_s: int,
    stdout_live_env: Mapping[str, Any] | None = None,
) -> Path | None:
    """Copy worker_live_env.json to Host before RELEASE. Fail loud if nails required."""
    primary, mirror = _worker_live_env_paths(workdir)
    last_err: Exception | None = None
    ref = None
    for src in (primary, mirror):
        try:
            ref = compute.get(lid, src)
            break
        except FileNotFoundError as e:
            last_err = e
        except Exception as e:  # noqa: BLE001 — try mirror / diagnostic
            last_err = e
    host_path: Path | None = None
    if ref is not None:
        gw = getattr(compute, "_gw", None)
        store = getattr(gw, "artifacts", None) if gw is not None else None
        if store is not None:
            host_path = Path(store.resolve(ref))
        if evidence_dir is not None and host_path is not None and host_path.is_file():
            evidence_dir.mkdir(parents=True, exist_ok=True)
            dest = evidence_dir / "worker_live_env.json"
            dest.write_bytes(host_path.read_bytes())
            host_path = dest
        if host_path is not None and nails_required:
            try:
                body = json.loads(host_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                raise RuntimeError(
                    f"worker_live_env pulled but unreadable at {host_path}: {e}"
                ) from e
            complaint = _live_env_nail_error(body, merged_env, f"path={host_path}")
            if complaint is not None:
                raise RuntimeError("ENV_NAIL: " + complaint)
        return host_path

    # The file could not be pulled, and the runner printed the same payload. When
    # that line satisfies the nails there is nothing left to prove: a transport
    # that died after the dump is not a policy breach, and raising here ends a
    # session that had finished -- together with any child run it owns.
    if nails_required and stdout_live_env is not None:
        complaint = _live_env_nail_error(stdout_live_env, merged_env, "source=exec stdout")
        if complaint is not None:
            raise RuntimeError("ENV_NAIL: " + complaint)
        if evidence_dir is None:
            return None
        evidence_dir.mkdir(parents=True, exist_ok=True)
        dest = evidence_dir / "worker_live_env.json"
        dest.write_text(json.dumps(dict(stdout_live_env), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        (evidence_dir / "worker_live_env_source.json").write_text(
            json.dumps({"schema_version": "multivac_rsi.worker_live_env_source.v1",
                        "source": "exec_stdout",
                        "pull_error_type": type(last_err).__name__ if last_err is not None else None},
                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return dest

    # Missing file — diagnostic exec then fail if nails were requested.
    diag_out = ""
    try:
        diag = compute.exec(
            lid,
            ["python3", "-c", _DIAG_LIVE_ENV_PY],
            timeout_s=min(120, max(30, int(timeout_s))),
            env=dict(merged_env) or None,
        )
        diag_out = (getattr(diag, "stdout", "") or "")[:2000]
    except Exception as diag_exc:  # noqa: BLE001
        diag_out = f"diagnostic exec failed: {diag_exc!r}"
    if nails_required:
        raise RuntimeError(
            "ENV_NAIL: worker_live_env.json missing after exec (old runner.main "
            "without dump, wrong workdir, or non-runner.main argv). "
            f"tried={primary!r},{mirror!r}; last_err={last_err!r}; "
            f"diagnostic={diag_out!r}. Rebuild root_v2 with --no-cache tip wheel "
            "and pass pre-launch agent_runner_gate before lease."
        )
    return None


def stage_platform_runtime(compute: Any, lease: Any, source_root: Path, packages=()) -> dict[str, str]:
    """Stage a checksummed platform source snapshot outside the Agent workspace.

    The runner image supplies dependencies; this selects the reviewed platform
    implementation without silently running the image's older installed wheel.

    ``packages`` are further top-level packages the worker imports -- a
    plugin's own, named by the plugin -- staged beside ``multivac_rsi`` under the
    same ``src/`` from wherever they were imported on the Host, and covered by
    the same archive digest (:mod:`multivac_rsi.plugin_trees`).
    """
    from multivac_rsi.plugin_trees import package_dir, runtime_packages
    root = Path(source_root).resolve()
    source = root / "src" / "multivac_rsi"
    if not source.is_dir():
        raise ValueError("runtime source_root must contain src/multivac_rsi")
    sources = [(source, "src/multivac_rsi")]
    sources += [(package_dir(name), "src/" + name) for name in runtime_packages(list(packages))]
    with tempfile.TemporaryDirectory(prefix="rsi-runtime-") as temporary:
        archive = Path(temporary) / "runtime.tar.gz"
        with tarfile.open(archive, "w:gz") as packed:
            for base, prefix in sources:
                for path in sorted(base.rglob("*")):
                    if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts and path.suffix in {".py", ".json", ".md", ".mjs"}:
                        packed.add(path, arcname=prefix + "/" + path.relative_to(base).as_posix(), recursive=False)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        destination = "/opt/multivac-rsi-runtime-" + digest[:16]
        remote_archive = "/tmp/multivac-rsi-runtime-" + digest[:16] + ".tar.gz"
        compute.put(lease, archive, remote_archive)
        code = (
            "import hashlib,pathlib,tarfile; "
            f"p=pathlib.Path({remote_archive!r}); "
            f"assert hashlib.sha256(p.read_bytes()).hexdigest()=={digest!r}; "
            "t=tarfile.open(p); "
            "assert all((m.isfile() or m.isdir()) and not pathlib.PurePosixPath(m.name).is_absolute() "
            "and '..' not in pathlib.PurePosixPath(m.name).parts for m in t.getmembers()); "
            f"t.extractall({destination!r}); t.close(); p.unlink()"
        )
        installer = getattr(compute,'install_platform_runtime',None)
        result = installer(lease,remote_archive,digest,destination) if callable(installer) else None
        if result is None:
            result = compute.exec(lease, ["python3", "-c", code], timeout_s=120)
        if result.exit_code != 0:
            reason = ((getattr(result, "stderr", "") or "").strip().splitlines() or [""])[-1][:300]
            raise RuntimeError("worker could not verify and extract the configured platform runtime"
                               + (": " + reason if reason else ""))
    return {"PYTHONPATH": destination + "/src", "RSI_PLATFORM_SOURCE_SHA256": digest}


class _TraceStreaming:
    """Pulls the worker's newest native-trace snapshot while the session runs.

    The engine writes its trace as append-only JSONL inside the worker, and
    before this the only copy was taken after the session ended -- at the one
    moment a transport is most likely to be gone. In
    ac001-val-ai4ai-double-20261107a the trace was complete in the pod at
    19:05:13 and the session channel was closed by the remote host at 02:31:58,
    so a session that had been fully recorded was lost whole.

    Each pull is its own ssh channel, so this does not disturb the session's
    own long-running one. A pull that raises does not stop the session: it is
    counted (``failed``) and noted in ``record`` and on stderr by the rule all
    best-effort evidence writes share (:mod:`multivac_rsi.evidence_failures`).
    """

    def __init__(self, pull, interval_s: int, *, name: str = "rsi-trace-stream", record: Path | None = None):
        self._pull, self._interval = pull, max(1, int(interval_s))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._name, self._record = name, record
        self.pulled = 0
        self.failed = 0

    def start(self) -> "_TraceStreaming":
        self._thread.start()
        return self

    def _run(self) -> None:
        # Waits before the first pull: the worker has to have written a
        # snapshot before there is anything to take.
        from multivac_rsi.evidence_failures import note
        while not self._stop.wait(self._interval):
            try:
                taken = self._pull()
            except Exception as error:  # noqa: BLE001 - a failed pull never stops the session; it is noted
                self.failed += 1
                note(self._record, self._name, "raised", error, count=False, mode=0o600)
                continue
            if taken is not None:
                self.pulled += 1
            note(self._record, self._name, "pulled", count=False)

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=30)
        return self.pulled


class _Streams:
    """The two pulls a session runs beside it: the between-turn snapshot and the live chunks.

    Each has its own period (``stream_interval_s``, ``live_stream_interval_s``) and its own thread;
    ``pulled`` is the snapshot's count, as it was before the live chunks existed.
    """

    def __init__(self, snapshot: "_TraceStreaming | None", live: "_TraceStreaming | None", live_pull=None):
        self.snapshot, self.live, self.live_pull = snapshot, live, live_pull

    @property
    def pulled(self) -> int:
        return self.snapshot.pulled if self.snapshot is not None else 0

    def stop(self) -> int:
        """Stop both pulls. On the session's end path, so bounded: each thread is waited for at most 30 s and
        the live view's close at most live_pull.CLOSE_WAIT_S, 65 s in all, and that only when a transport
        hangs. A pull thread still running after its wait is left to finish; the live view's close makes
        sure it lands nothing more."""
        if self.live is not None:
            self.live.stop()
        if self.live_pull is not None:
            # The times of the last pulls, which took no chunk and so wrote no manifest (live_pull).
            self.live_pull.close()
        return self.snapshot.stop() if self.snapshot is not None else 0


def _start_trace_streaming(compute, lease, *, workdir, destination, engine, session_id,
                           spec, secrets, resolver):
    """The running pulls of this session (:class:`_Streams`), or None when it streams nothing."""
    if spec is None or destination is None:
        return None
    live_s = int(getattr(spec, "live_stream_interval_s", 0) or 0) if spec.native_trace != "disabled" else 0
    live = live_pull = None
    if live_s > 0:
        from multivac_rsi.live_pull import LivePull
        live_pull = LivePull(compute, lease, workdir=workdir, destination=Path(destination), engine=engine,
                             session_id=session_id, secrets=secrets, resolver=resolver)
        live = _TraceStreaming(live_pull.pull, live_s, name="rsi-live-pull",
                               record=_pull_record(destination)).start()
    snapshot = _start_snapshot_streaming(compute, lease, workdir=workdir, destination=destination, engine=engine,
                                         session_id=session_id, spec=spec, secrets=secrets, resolver=resolver)
    if snapshot is None and live is None:
        return None
    return _Streams(snapshot, live, live_pull)


def _start_snapshot_streaming(compute, lease, *, workdir, destination, engine, session_id,
                              spec, secrets, resolver):
    """A running :class:`_TraceStreaming` of the between-turn snapshots, or None."""
    checkpoint = getattr(spec, "native_checkpoint", "disabled") != "disabled"
    if (spec.native_trace == "disabled" and not checkpoint) or int(getattr(spec, "stream_interval_s", 0) or 0) <= 0:
        return None
    from multivac_rsi.trace_retention import pull_native_checkpoint_snapshot, pull_native_trace_snapshot

    def pull():
        trace = pull_native_trace_snapshot(compute, lease, workdir=workdir, destination=destination,
                                           engine=engine, session_id=session_id, spec=spec,
                                           secrets=secrets, resolver=resolver)
        # The checkpoint snapshot lands beside the end-of-session checkpoint,
        # which is where a lost end falls back to it (C2).
        held = (pull_native_checkpoint_snapshot(compute, lease, workdir=workdir,
                                                destination=Path(destination).parent / "native_checkpoint",
                                                engine=engine, session_id=session_id, spec=spec,
                                                secrets=secrets, resolver=resolver)
                if checkpoint else None)
        return trace if trace is not None else held

    return _TraceStreaming(pull, int(spec.stream_interval_s), record=_pull_record(destination)).start()


def _pull_record(destination) -> Path:
    from multivac_rsi.trace_retention import PULLS_REL
    return Path(destination) / PULLS_REL


def _evidence_marker(result: ExecResult, *, stop: str, harness: str, error: str,
                     session_id: str | None) -> str:
    """An evidence failure as a report line that keeps the session's own stop.

    epfl6-single-20261104j ended with stop "evidence_capture_error" and an
    error_kind of "evidence", so a debugging cycle went to trace retention. The
    real cause was a startup failure -- the worker could not load the configured
    harness, "ValueError: unknown harness 'claude-code'" -- which survived only
    in agent_process/stderr.log, because this marker was the only report line in
    stdout and so became the whole report. An evidence failure is a second fact
    about the session, not a replacement for the first: carry the session's own
    report and stop alongside, as agent_worker does for its own path (see the
    epfl6-layered-20261102b note there). When the worker never reported at all,
    that is itself the fact to keep -- "missing_session_report" points at the
    process, not at evidence retention.
    """
    from multivac_rsi.agent_process import session_report
    agent = session_report(result.stdout, result.exit_code, session_id=session_id or "",
                           timed_out=result.timed_out)
    return json.dumps({"ok": False, "stop": stop, "harness": harness, "error_kind": "evidence",
                       "error": error, "agent_report": agent,
                       "agent_stop": agent.get("agent_stop") or agent.get("stop")})


#: Attribute naming the stage of one worker session an exception escaped from.
FAILURE_STAGE_ATTR = "rsi_failure_stage"

#: The session stop each stage is recorded under. Before this every exception
#: out of a worker session was recorded as "transport_error". Of 27 runs that
#: ended so, 19 ended within an hour: they died acquiring the lease, binding the
#: task or copying files onto the worker -- before a session existed whose
#: transport could be lost. Only an exception out of the session's own exec is
#: a transport failure; the rest are named for where they happened.
SESSION_FAILURE_STOPS = {
    "configuration": "configuration_error",
    "provisioning": "provisioning_error",
    "task_setup": "task_setup_error",
    # The run's declared loop, walked inside the worker's task setup (before
    # the Agent session) once evaluation is bound. Without its own name a lap
    # that failed an hour in read as "task_setup" -- v02cpu-flashrsi-20261114c.
    "configured_loop": "configured_loop_error",
    # Staging the session that follows a loop which already closed: the laps
    # ran, their measurements are on disk, and what failed is the copy that
    # would have started the session that selects among them and scores the
    # best on the held-out split. Under "staging_error" that was
    # indistinguishable from a run that died before anything ran at all.
    "finalize_staging": "finalize_staging_error",
    "staging": "staging_error",
    "session": "transport_error",
    "evidence": "evidence_retrieval_error",
    "release": "release_error",
}


def failure_stage(error: BaseException) -> str | None:
    """The worker-session stage ``error`` escaped from, or None when unknown."""
    stage = getattr(error, FAILURE_STAGE_ATTR, None)
    return stage if stage in SESSION_FAILURE_STOPS else None


def session_failure_stop(error: BaseException) -> str:
    """The stop a worker session that raised ``error`` is recorded under."""
    stage = failure_stage(error)
    return SESSION_FAILURE_STOPS[stage] if stage is not None else "unclassified_error"


class _Stage:
    name = "configuration"


#: Bound on the in-lease export a controller stop runs beside the session.
#: It covers ending the session's execution as well as the export itself.
STOP_EXPORT_TIMEOUT_S = 180
STOP_EXPORT_RECORD = "stop_export.json"
#: Of that bound, the slice spent waiting for a cancelled detached execution to
#: read terminal, and the gap between the observations that wait for it.
STOP_CANCEL_TIMEOUT_S = 60.0
STOP_CANCEL_POLL_S = 2.0


def _end_detached_execution(compute: Any, lease: Any, request_id: str, *, deadline: float,
                            record: dict) -> None:
    """End the session's tracked execution so the lease can accept the export.

    The gateway refuses a second execution on a lease whose tracked execution
    has not been observed terminal ("lease has an active tracked execution;
    observe it instead"), and a detached session is exactly that. So the stop
    export was refused in aisle-pka-smoke-20261117d 0.42 s after it started --
    ``error_type: LeaseRejected``, nothing retained -- while the lease was
    still held and perfectly usable. The session is about to lose that lease
    anyway, so end its execution first and then export. DSH writes its trace
    as the session runs, so what is on disk when the execution ends is what
    the export keeps; waiting for the session instead keeps nothing.

    Bounded by ``deadline`` and :data:`STOP_CANCEL_TIMEOUT_S`, and never
    raises: a cancel that does not settle leaves its state in ``record`` and
    the export below reports its own refusal.
    """
    record["detached_request_id"] = request_id
    try:
        observed = compute.cancel_execution(lease, request_id)
    except Exception as error:
        record["detached_cancel_error"] = type(error).__name__
        return
    record["detached_state"] = getattr(observed, "state", None)
    settle_by = min(deadline, time.monotonic() + STOP_CANCEL_TIMEOUT_S)
    while not getattr(observed, "terminal", False) and time.monotonic() < settle_by:
        time.sleep(max(0.0, min(STOP_CANCEL_POLL_S, settle_by - time.monotonic())))
        try:
            observed = compute.observe_execution(lease, request_id)
        except Exception as error:
            record["detached_observe_error"] = type(error).__name__
            break
        record["detached_state"] = getattr(observed, "state", None)


def retain_native_trace_on_stop(compute: Any, lease: Any, *, harness: str, workdir: str,
                                session_id: str | None, python: str, env: Mapping[str, str] | None,
                                evidence_dir: Path | None, spec: Any, resolver: Any = None,
                                detached_request_id: str | None = None) -> dict | None:
    """Export and retain a running session's native trace when the controller is stopped.

    Without this a stopped run kept nothing: the session's own export runs when
    the session ends, and the stop releases the lease first
    (aisle-pka-smoke-20261117c: one 17-minute first turn, so no snapshot either).
    One bounded ``runner.main --export-native-trace`` beside the session, then
    the retention a finished session gets. Never raises: the stop goes on.

    A detached session holds the lease's one tracked execution, which the
    gateway will not let the export run beside, so ``detached_request_id``
    names it and :func:`_end_detached_execution` ends it first -- inside the
    same :data:`STOP_EXPORT_TIMEOUT_S`, which the export then spends the rest
    of.
    """
    if evidence_dir is None or spec is None or getattr(spec, "native_trace", "disabled") == "disabled" or not session_id:
        return None
    from multivac_rsi.runner.trace_evidence import credential_values
    from multivac_rsi.trace_retention import retain_worker_native_trace
    record: dict = {"schema_version": "multivac_rsi.stop_export.v1", "session_id": session_id, "started_at": time.time()}
    destination = Path(evidence_dir) / "native_trace"
    deadline = time.monotonic() + STOP_EXPORT_TIMEOUT_S
    if detached_request_id:
        _end_detached_execution(compute, lease, detached_request_id, deadline=deadline, record=record)
    try:
        argv = [python, "-m", "multivac_rsi.runner.main", "--harness", harness, "--workdir", workdir,
                "--session-id", session_id, "--export-native-trace"]
        exported = compute.exec(lease, argv, timeout_s=max(1, int(deadline - time.monotonic())),
                                env=dict(env or {}) or None)
        record["export_exit"] = exported.exit_code
        record["export_timed_out"] = bool(exported.timed_out)
        retained = retain_worker_native_trace(compute, lease, workdir=workdir, destination=destination,
                                              engine=harness, session_id=session_id, spec=spec,
                                              secrets=credential_values(dict(env or {})), resolver=resolver)
        record["retained"] = bool((retained or {}).get("retained"))
    except Exception as error:
        record["retained"] = False
        record["error_type"] = type(error).__name__
    record["ended_at"] = time.time()
    try:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / STOP_EXPORT_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass
    return record


#: Fresh leases for a worker lost between the task setup and the session.
#: One. Whatever ``on_ready`` did has already been paid for -- for a configured
#: loop it is every attempt of the run (:mod:`multivac_rsi.run_config`: "the
#: declared laps run now, before the Agent session starts") -- and the only work
#: left is the one session, so a second unit lost minutes later is a systematic
#: failure rather than a unit that happened to go.
#:
#: A lease whose unit is gone is an infrastructure failure, which is the state
#: :meth:`multivac_rsi.compute.gateway.PolicyGateway.request_ready` already
#: replaces -- but only before READY. This covers the one window it does not:
#: READY, then nothing sent to the unit until the session is staged.
#: acc11o-1124a (2026-11-25) is the measured case: sixteen device records, and
#: nothing at all between ``state=running`` and the first staging copy 22.5 h
#: later, by which time the job had been stopped or deleted. Its thirty attempts
#: were complete and were recorded ``ok=False`` / ``candidate=null``.
LOST_WORKER_RELEASE_RETRIES = 1

#: Maximum session replacements allowed within any sliding :data:`SESSION_RECOVERY_WINDOW_S` window.
SESSION_RECOVERY_WINDOW_LIMIT = 2
#: Length of the sliding window (seconds) bounding burst session replacements.
SESSION_RECOVERY_WINDOW_S = 3600.0
#: Total cap on session replacements over a single long-running layer session.
SESSION_RECOVERY_MAX_TOTAL = 20
#: Maximum retries allowed for a single uncommitted activation before failing closed.
SESSION_ACTIVATION_MAX_RETRIES = 2
#: Backwards-compatible alias for :data:`SESSION_RECOVERY_WINDOW_LIMIT`.
SESSION_WORKER_LOST_RETRIES = SESSION_RECOVERY_WINDOW_LIMIT

#: The stage a lost worker was found in, set on the exception (see
#: :func:`_mark_worker_lost`). ``"staging"`` and opted-in ``"session"`` are retried.
WORKER_LOST_ATTR = "rsi_worker_lost_in"


def worker_lost(error: BaseException) -> str | None:
    """The stage in which this error was found to have lost its worker, if any."""
    stage = getattr(error, WORKER_LOST_ATTR, None)
    return str(stage) if stage else None


#: What the session that failed had left to do, set on the exception by
#: :func:`_mark_finalize_staging` out of the caller's own ``finalize_context``.
FINALIZE_CONTEXT_ATTR = "rsi_finalize_context"


def finalize_context_of(error: BaseException) -> dict | None:
    """What this run's laps had already measured when the session could not start."""
    facts = getattr(error, FINALIZE_CONTEXT_ATTR, None)
    return dict(facts) if isinstance(facts, Mapping) else None


def _mark_finalize_staging(error: BaseException, context) -> None:
    """Name a staging failure that came after this run's own laps had closed.

    ``agent_cpu`` sees only that a task setup returned. Whether that setup was a
    loop, and what it measured, is the caller's knowledge, so the caller passes
    a ``finalize_context`` that answers with those facts or with nothing.
    Nothing is the ordinary staging ending, which a run with no loop -- or one
    whose loop itself failed -- must keep: a new word that every staging
    failure took would say no more than the old one did.

    acc11o-1124a is why there are two words: thirty completed attempts, 241
    per-unit results and a whole ``loop/summary.json`` on disk, recorded under
    the same ``staging_error`` as a run that died before anything ran.
    """
    if context is None or failure_stage(error) != "staging":
        return
    try:
        facts = context()
    except Exception:
        # The ending is a record, not a result: a caller that cannot say what
        # its laps measured leaves the ordinary ending rather than none.
        return
    if not facts:
        return
    mark_failure_stage(error, "finalize_staging")
    try:
        setattr(error, FINALIZE_CONTEXT_ATTR, dict(facts))
    except (AttributeError, TypeError):
        pass


def replacement_session_allowance_s(*, remaining_wall_s, reserve_s, grace_s) -> float | None:
    """What the run's wall still allows a replacement session, or None if unknown.

    Three parts, and the middle one is the easy one to forget: the wall left,
    less what the run keeps back for its own finalization (an armed loop
    deadline's reserve, otherwise
    :func:`multivac_rsi.spec.finalization_reserve_s`), less the grace the lease
    lives *past* the session's limit (:func:`default_session_grace_s` is added
    to the limit and never taken from it). At or below zero a fresh lease
    cannot be made to finish: it has to be provisioned first -- a measured p50
    of 41 s on the runs this exists for -- and then run a session whose grace
    alone is longer than the wall it has left.

    Before this the retry consulted the wall nowhere: a run with 10 s left took
    a fresh lease for a session that asked 60 s and ended 1.69 s past its own
    wall (the review of c3dd32e7, 2026-11-26). A caller with no budget to read
    gets ``None`` -- this says only what it can see, and a caller that cannot
    see a wall never had a bound to begin with.
    """
    if remaining_wall_s is None:
        return None
    return float(remaining_wall_s) - float(grace_s or 0.0) - float(reserve_s or 0.0)


def replacement_attempt_cost_s(*, placement_timeout_s, stage_allowance_s=STOP_EXPORT_TIMEOUT_S) -> float:
    """The wall one replacement attempt spends before its session can run.

    Two parts, and where each comes from matters more than its value.

    ``placement_timeout_s`` is the run's own bound on how long a lease request
    may wait for the scheduler before the gateway gives up on it and the run
    ends ``placement_timeout`` (:meth:`PolicyGateway.placement_timeout_s` for
    the worker's role: half an hour at gpu 0, two hours for a role that holds a
    card, with per-unit, per-run and per-site levels over it).
    Deliberately not the measured
    median: the ledger's ``provisioning_s`` is p50 43 s on acc12g-1125a and
    acc14o-1125a but max 488 s, and the gateway's own note records healthy
    placement at 52 to 1309 s -- a request that sits out the bound spends the
    whole bound and then fails. ``0`` disables the bound, which leaves the
    attempt unbounded; a gate still has to compare against something, so the
    platform's default stands in rather than the floor collapsing to the copy
    back alone.

    ``stage_allowance_s`` is the copy back: :func:`stage_agent_files` puts
    every file of the retained workspace into the fresh unit, one ``put`` each.
    Nothing in the platform bounds or records it -- ``put`` takes no timeout
    and no ledger carries a staging span (checked 2026-11-26) -- so this part
    is a declared allowance and not a measurement, taken from the bound the
    platform already sets on the other in-lease transfer of a session's files,
    :data:`STOP_EXPORT_TIMEOUT_S`. Recording the staging span is what would
    replace it with something measured.
    """
    from multivac_rsi.compute.gateway import DEFAULT_PLACEMENT_TIMEOUT_S
    placement = float(placement_timeout_s or 0.0)
    if placement <= 0:
        placement = float(DEFAULT_PLACEMENT_TIMEOUT_S)
    return placement + float(stage_allowance_s or 0.0)


def replacement_is_affordable(*, allowance_s, attempt_cost_s) -> bool:
    """Whether the wall left can pay for a replacement attempt and a session.

    The comparison was against zero, which asks "is any wall left" rather than
    "is enough left for this to be worth a lease". Between the gate's reading
    and the session's lies the attempt itself, so a run with a little more than
    nothing bought a placement and a copy back and then handed its session a
    deadline that had already passed: the review of 7ff28126 measured a 41 s
    wide window -- the cost of one placement -- in which the session got 1 s of
    its limit plus its grace, and runs with 1200 to 1400 s of wall left whose
    session got 6 to 13 s. At or below the cost there is nothing for the
    session to run in, and the honest ending beats a lease that cannot finish.

    ``None`` is a caller with no wall to read, which never had a bound
    (:func:`replacement_session_allowance_s`), so it is not refused on one.
    """
    return allowance_s is None or float(allowance_s) > float(attempt_cost_s)


def _set_worker_lost_attrs(error: BaseException, lease: Any, stage: str) -> None:
    try:
        setattr(error, WORKER_LOST_ATTR, stage)
        setattr(error, "rsi_worker_lost_lease", str(lease))
    except (AttributeError, TypeError):
        pass


def _is_session_lease_loss_error(error: BaseException) -> bool:
    from multivac_rsi.compute.lease import LeaseRejected
    from multivac_rsi.controller_stop import stop_requested
    return (
        isinstance(error, LeaseRejected)
        and getattr(error, "code", None) == "state"
        and not stop_requested()
    )


def _mark_worker_lost(error: BaseException, compute: Any, lease: Any, stage: str) -> None:
    """Mark ``error`` when the lease's own unit is gone, naming the stage.

    Read here, while the lease is still held: the context manager releases it on
    the way out, and a released lease no longer says why it ended. The deciding
    is the gateway's and has already happened -- a unit seen GONE or PREEMPTED
    fails its lease (``_advance_from_backend``, ``_outlive_backend_error``) --
    and FAILED is the one state ``request_ready`` replaces: KILLED, TIMEOUT and
    REJECTED mean somebody ended it on purpose, and replacing one of those would
    undo that rather than recover. An observation that cannot be made is not a
    lost worker. During ``"session"``, only a terminal-state ``LeaseRejected``
    without an operator stop is eligible.
    """
    from multivac_rsi.compute.lease import LeaseState
    if stage == "session" and not _is_session_lease_loss_error(error):
        return
    try:
        observed = compute.state(lease)
    except Exception:
        return
    if observed is LeaseState.FAILED:
        _set_worker_lost_attrs(error, lease, stage)


#: ``infrastructure_failure.kind`` of a session lease that reached its own wall
#: (TIMEOUT) under a running session: the session overran its deadline, which
#: the run reports as the session's clock (``session_time``), not as
#: infrastructure.
SESSION_LEASE_EXPIRED = "session_lease_expired"
#: ``infrastructure_failure.kind`` of a session lease that ended any other way
#: under a running session: failed, killed, or gone for a reason the record
#: does not say.
WORKER_LEASE_LOST = "worker_lease_lost"


def _mark_session_lease_ended(error: BaseException, compute: Any, lease: Any) -> None:
    """Say how the session's own lease ended, when the session failed with it.

    tasr26idlesmoke-20261129n2-continue: the session lease went terminal at
    22:43:45Z under a session already past its deadline, the session's exec
    poll raised ``LeaseRejected('execution lease is terminal')``, and because
    that error carried no ``infrastructure_failure`` the run took
    ``run_config._abort_ending`` -- no hand-over and no final, although the
    gate held a scored attempt.

    Read while the lease is still held (the context manager releases it on
    the way out, and a released lease no longer says why it ended). TIMEOUT is
    the lease's own wall: :data:`SESSION_LEASE_EXPIRED`. Any other terminal
    state, or a ``LeaseRejected`` of code ``state`` on a lease that cannot be
    read, is :data:`WORKER_LEASE_LOST` with that state (``unknown`` for the
    latter). A lease still live is no evidence, and a detail already on the
    error (an evaluator's) is the more exact one.
    """
    from multivac_rsi.compute.lease import LeaseRejected, LeaseState
    from multivac_rsi.controller_stop import stop_requested
    from multivac_rsi.detached_session import UnitUnresponsiveError
    if getattr(error, "infrastructure_failure", None) is not None:
        return
    try:
        observed = compute.state(lease)
    except Exception:
        observed = None
    is_unresponsive = isinstance(error, UnitUnresponsiveError) and not stop_requested()
    if is_unresponsive:
        if observed in (LeaseState.TIMEOUT, LeaseState.KILLED, LeaseState.REJECTED):
            detail = {"kind": SESSION_LEASE_EXPIRED if observed is LeaseState.TIMEOUT else WORKER_LEASE_LOST,
                      "stage": "session", "role": "agent_session", "lease_id": str(lease), "lease_state": observed.value,
                      "retryable": False, "error_type": type(error).__name__}
            try:
                setattr(error, "infrastructure_failure", detail)
            except (AttributeError, TypeError):
                pass
            return
        if observed in (LeaseState.FAILED, LeaseState.RUNNING, LeaseState.READY):
            detail = {"kind": WORKER_LEASE_LOST, "reason": "unit_unresponsive", "stage": "session",
                      "role": "agent_session", "lease_id": str(lease), "lease_state": observed.value,
                      "retryable": False, "error_type": type(error).__name__,
                      "unresponsive": dict(error.evidence)}
            try:
                setattr(error, "infrastructure_failure", detail)
            except (AttributeError, TypeError):
                pass
            _set_worker_lost_attrs(error, lease, "session")
            return
        if observed is None:
            detail = {"kind": WORKER_LEASE_LOST, "reason": "unit_unresponsive", "stage": "session",
                      "role": "agent_session", "lease_id": str(lease), "lease_state": "unknown",
                      "retryable": False, "error_type": type(error).__name__,
                      "unresponsive": dict(error.evidence)}
            try:
                setattr(error, "infrastructure_failure", detail)
            except (AttributeError, TypeError):
                pass
        return
    if observed is not None and not getattr(observed, "terminal", False):
        return
    if observed is None and not (isinstance(error, LeaseRejected) and getattr(error, "code", None) == "state"):
        return
    state = observed.value if isinstance(observed, LeaseState) else "unknown"
    detail = {"kind": SESSION_LEASE_EXPIRED if observed is LeaseState.TIMEOUT else WORKER_LEASE_LOST,
              "stage": "session", "role": "agent_session", "lease_id": str(lease), "lease_state": state,
              "retryable": False, "error_type": type(error).__name__}
    try:
        setattr(error, "infrastructure_failure", detail)
    except (AttributeError, TypeError):
        pass
    if observed is LeaseState.FAILED and _is_session_lease_loss_error(error):
        _set_worker_lost_attrs(error, lease, "session")


class _ReadyOnce:
    """``on_ready`` on the first lease; ``on_reacquired`` on a replacement.

    The task setup runs once per run, on one lease: for a configured loop it is
    the loop itself, and running it again would re-do every attempt the run has
    already paid for. What that setup bound to the lease has to be bound again
    on a replacement -- the submission workspace is a per-lease child of the run
    directory (``PolicyGateway.host_mount_path``: "an exact lease child mount")
    -- and only the caller knows how, so the caller supplies that separately.
    A caller that gives no ``on_reacquired`` gets a replacement lease with
    nothing re-bound, which is correct for a session that bound nothing.

    The startup seconds ``on_ready`` returned are kept and returned again: they
    are what a run node already spent for this run, which a second lease does
    not spend over.
    """

    def __init__(self, on_ready, on_reacquired, on_replacing=None):
        self._on_ready = on_ready
        self._on_reacquired = on_reacquired
        self._on_replacing = on_replacing
        self.calls = 0
        self.inherited = None

    def replacing(self, compute: Any) -> None:
        """Let the caller prepare for a fresh lease, before one is requested.

        ``prepare_workspace_restore`` is the reason this point exists: it binds
        the *next* runtime lease to a retained workspace, and the gateway
        refuses it while a runtime lease is still owned, so it belongs between
        the release of the lost lease and the request for its replacement.
        """
        if self._on_replacing is not None:
            self._on_replacing(compute)

    @property
    def hook(self):
        """``None`` when there is nothing to call, so the session is unchanged."""
        return self if (self._on_ready is not None or self._on_reacquired is not None) else None

    @property
    def replaceable(self) -> bool:
        """Whether a fresh lease can be given this session at all.

        Only when nothing the task setup bound to the lost lease is left
        dangling: either the caller says how to bind it again, or there was no
        setup to bind anything. A configured loop binds its submission
        workspace to the lease it ran on, and that workspace is a per-lease
        child of the run directory, so a replacement without a re-binding would
        start the session on an empty directory and leave every candidate the
        loop produced in the old one. Losing the run is better than finishing
        it against the wrong workspace.
        """
        return self._on_reacquired is not None or self._on_ready is None

    def __call__(self, compute: Any, lease: Any):
        self.calls += 1
        if self.calls == 1:
            if self._on_ready is not None:
                self.inherited = self._on_ready(compute, lease)
        elif self._on_reacquired is not None:
            fresh = self._on_reacquired(compute, lease)
            if fresh is not None:
                # The first lease's startup bound was computed against the wall
                # as it was then. A replacement is handed the wall as it is now,
                # smaller by what the loss and the fresh lease cost, so a caller
                # that recomputes the bound says so by returning the new one.
                self.inherited = fresh
        return self.inherited


def _note_worker_not_replaced(compute: Any, error: BaseException, *,
                              because: BaseException | None = None,
                              extra_data: Mapping[str, Any] | None = None) -> None:
    """Say why a lost worker was *not* replaced, where the replacements are counted.

    A refusal that is not written down is indistinguishable from the defect it
    refuses to paper over.
    """
    gateway = getattr(compute, "_gw", None)
    ledger = getattr(getattr(gateway, "budget", None), "ledger", None)
    if ledger is None:
        return
    from multivac_rsi.budget import LedgerKind
    detail = getattr(error, "infrastructure_failure", None)
    failed = getattr(error, "rsi_worker_lost_lease", None) or (
        detail.get("lease_id") if isinstance(detail, Mapping) else None
    )
    lost_stage = worker_lost(error)
    where = "during the layer session" if lost_stage == "session" or failure_stage(error) == "session" else "before the session was staged"
    why = ("the task setup bound this lease and the caller gave no re-binding"
           if because is None else "the caller refused or could not prepare a fresh lease: "
           + (str(because)[:300] or type(because).__name__))
    data: dict[str, Any] = {
        "operation": "lost_worker_not_replaced", "failed_lease": failed,
        "stage": lost_stage or failure_stage(error), "error_type": type(error).__name__,
        "unprepared_type": None if because is None else type(because).__name__,
        "unprepared_reason": None if because is None else str(because)[:300],
    }
    if extra_data:
        for key, value in extra_data.items():
            if key not in data:
                data[key] = value
    ledger.record(LedgerKind.NOTE, ref=str(failed or ""), charged=False,
                  note=f"worker lost {where} and not replaced: " + why,
                  data=data)


def _note_lost_worker(compute: Any, error: BaseException, *, attempt: int, attempts: int,
                      role: Any, extra_data: Mapping[str, Any] | None = None) -> None:
    """Say in the ledger that this run quietly used more than one worker.

    Where leases are counted, in the shape ``request_ready`` uses for the
    replacement it does before READY (``lease_ready_retry``).
    """
    gateway = getattr(compute, "_gw", None)
    ledger = getattr(getattr(gateway, "budget", None), "ledger", None)
    if ledger is None:
        return
    from multivac_rsi.budget import LedgerKind
    detail = getattr(error, "infrastructure_failure", None)
    failed = getattr(error, "rsi_worker_lost_lease", None) or (
        detail.get("lease_id") if isinstance(detail, Mapping) else None
    )
    lost_stage = worker_lost(error)
    where = "during the layer session" if lost_stage == "session" else "before the session was staged"
    data: dict[str, Any] = {
        "operation": "lost_worker_release_retry", "failed_lease": failed,
        "attempt": attempt, "attempts": attempts,
        "stage": lost_stage,
        "role": getattr(Role(role), "value", str(role)),
        "error_type": type(error).__name__,
    }
    if extra_data:
        for key, value in extra_data.items():
            if key not in data:
                data[key] = value
    ledger.record(LedgerKind.NOTE, ref=str(failed or ""), charged=False,
                  note=f"worker lost {where}; requesting a fresh lease",
                  data=data)


def _resolve_evidence_dir(options: Mapping[str, Any]) -> Path | None:
    evidence_dir = options.get("evidence_dir")
    stage_dir = options.get("stage_dir")
    evid = Path(evidence_dir) if evidence_dir is not None else None
    if evid is None and stage_dir is not None:
        evid = Path(stage_dir) / "artifacts"
    return evid


def _reset_detached_session_record(evid: Path | None, attempt: int) -> None:
    """Archive any prior lease's detached_session.json so the replacement starts fresh."""
    if evid is None:
        return
    from multivac_rsi.detached_session import RECORD_NAME
    path = Path(evid) / RECORD_NAME
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        path.unlink()
        return
    archived = Path(evid) / f"detached_session.attempt-{attempt}.json"
    suffix = 1
    while archived.exists() or archived.is_symlink():
        archived = Path(evid) / f"detached_session.attempt-{attempt}-{suffix}.json"
        suffix += 1
    os.replace(path, archived)


def _apply_session_replacement_patch(
    run_options: dict[str, Any],
    patch: Mapping[str, Any] | None,
    *,
    write_start: bool = True,
) -> tuple[Path, str] | None:
    """Validate and apply a host-validated session recovery patch onto worker options.

    When ``write_start`` is False, validates ``stage_dir``/``.rsi``/``start.json``
    symlink invariants and returns ``(start_path, payload_text)`` without writing
    so the caller can commit ``start.json`` atomically after ``prepare_active_retry``.
    """
    if not isinstance(patch, Mapping):
        raise ValueError("session replacement hook must return a patch mapping")
    if "timeout_s" in patch and patch["timeout_s"] is not None:
        new_timeout = int(patch["timeout_s"])
        orig_timeout = int(run_options.get("timeout_s", 3600))
        if new_timeout < 1 or new_timeout > orig_timeout:
            raise ValueError("session replacement timeout_s must stay within remaining session wall")
        run_options["timeout_s"] = new_timeout
    if "stage_metadata_only" in patch:
        run_options["stage_metadata_only"] = bool(patch["stage_metadata_only"])
    env = dict(run_options.get("env") or {})
    runtime_raw = env.get("RSI_AGENT_RUNTIME_CONFIG")
    runtime = json.loads(runtime_raw) if runtime_raw else {}
    if not isinstance(runtime, dict):
        raise ValueError("RSI_AGENT_RUNTIME_CONFIG must be an object")
    if "opening_sent" in patch:
        runtime["opening_sent"] = bool(patch["opening_sent"])
    if "native_session_restore" in patch:
        if patch["native_session_restore"] is not None:
            runtime["native_session_restore"] = dict(patch["native_session_restore"])
        else:
            runtime.pop("native_session_restore", None)
    if "native_resume_input" in patch:
        if patch["native_resume_input"] is not None:
            runtime["native_resume_input"] = str(patch["native_resume_input"])
        else:
            runtime.pop("native_resume_input", None)
    if "resume_checkpoint" in patch:
        if patch["resume_checkpoint"] is not None:
            runtime["resume_checkpoint"] = str(patch["resume_checkpoint"])
        else:
            runtime.pop("resume_checkpoint", None)
    fresh_session = bool(patch.get("fresh_session", False))
    if fresh_session:
        runtime["fresh_session"] = True
        raw_recovery = patch.get("fresh_session_recovery")
        if raw_recovery is not None:
            if not isinstance(raw_recovery, Mapping):
                raise ValueError("fresh_session_recovery must be a mapping or None")
            runtime["fresh_session_recovery"] = dict(raw_recovery)
        else:
            runtime.pop("fresh_session_recovery", None)
    else:
        runtime.pop("fresh_session", None)
        runtime.pop("fresh_session_recovery", None)
    env["RSI_AGENT_RUNTIME_CONFIG"] = json.dumps(runtime)
    run_options["env"] = env
    stage_dir = run_options.get("stage_dir")
    if stage_dir is not None:
        stage_root = Path(stage_dir)
        if stage_root.is_symlink():
            raise ValueError("stage_dir cannot be a symlink")
        rsi_dir = stage_root / ".rsi"
        if rsi_dir.is_symlink():
            raise ValueError("staged .rsi directory cannot be a symlink")
        if rsi_dir.is_dir():
            start_path = rsi_dir / "start.json"
            if start_path.is_symlink():
                raise ValueError("staged .rsi/start.json cannot be a symlink")
            payload: dict[str, Any] = {
                "opening_sent": bool(runtime.get("opening_sent", False)),
                "native_session_restore": runtime.get("native_session_restore"),
            }
            if runtime.get("resume_checkpoint") is not None:
                payload["resume_checkpoint"] = str(runtime["resume_checkpoint"])
            if runtime.get("fresh_session"):
                payload["fresh_session"] = True
                if runtime.get("fresh_session_recovery") is not None:
                    payload["fresh_session_recovery"] = dict(runtime["fresh_session_recovery"])
            payload_text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if write_start:
                from multivac_rsi.loop_patch import atomic_write
                atomic_write(start_path, payload_text)
            return (start_path, payload_text)
    return None


def _session_loss_eligible(error: BaseException, on_session_replacing: Any) -> bool:
    """True when a layer session died via unit_ended/FAILED or corroborated UnitUnresponsiveError without stop."""
    if on_session_replacing is None or worker_lost(error) != "session":
        return False
    from multivac_rsi.compute.lease import LeaseState
    from multivac_rsi.controller_stop import stop_requested
    from multivac_rsi.detached_session import UnitUnresponsiveError
    detail = getattr(error, "infrastructure_failure", None)
    if not isinstance(detail, Mapping) or detail.get("kind") != WORKER_LEASE_LOST:
        return False
    if (
        isinstance(error, UnitUnresponsiveError)
        and not stop_requested()
        and detail.get("reason") == "unit_unresponsive"
        and detail.get("lease_state") in (LeaseState.FAILED.value, LeaseState.RUNNING.value, LeaseState.READY.value)
    ):
        return True
    if not _is_session_lease_loss_error(error):
        return False
    return detail.get("lease_state") == LeaseState.FAILED.value


def _validate_nonneg_int(name: str, value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _validate_pos_float(name: str, value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _stamp_recovery_metrics(
    error: BaseException,
    metrics: Mapping[str, Any],
    *,
    exhausted_reason: str | None = None,
    activation_key: str | None = None,
) -> None:
    """Attach scheduler-agnostic recovery budget metrics to ``error.infrastructure_failure``."""
    existing = getattr(error, "infrastructure_failure", None)
    if not isinstance(existing, Mapping):
        return
    updated = dict(existing)
    for key in ("replacements_in_window", "window_s", "total_replacements", "max_total_replacements"):
        if key in metrics:
            updated[key] = metrics[key]
    if exhausted_reason is not None:
        updated["exhausted_reason"] = exhausted_reason
    if activation_key is not None:
        updated["activation_key"] = activation_key
    try:
        setattr(error, "infrastructure_failure", updated)
    except (AttributeError, TypeError):
        pass


def run_agent_cpu_worker(compute: Any, **options: Any) -> ExecResult:
    """Run one worker session; an exception leaving it names its stage.

    See :func:`_run_agent_cpu_worker` for the session itself. The stage is set
    on the exception as ``rsi_failure_stage`` (one of
    :data:`SESSION_FAILURE_STOPS`) and the exception is re-raised unchanged.

    A worker lost between the task setup and the session is retried on a fresh
    lease at most :data:`LOST_WORKER_RELEASE_RETRIES` times. An opted-in layer
    session whose worker lease fails mid-session is retried on a fresh lease
    under a sliding-window eviction budget (:data:`SESSION_RECOVERY_WINDOW_LIMIT`
    per :data:`SESSION_RECOVERY_WINDOW_S`, total cap :data:`SESSION_RECOVERY_MAX_TOTAL`,
    and per-activation cap :data:`SESSION_ACTIVATION_MAX_RETRIES`) when
    ``on_session_replacing`` validates recovery invariants fail-closed.
    """
    run_options = dict(options)
    ready = _ReadyOnce(run_options.pop("on_ready", None), run_options.pop("on_reacquired", None),
                       run_options.pop("on_replacing", None))
    on_session_replacing = run_options.pop("on_session_replacing", None)
    if on_session_replacing is not None and not callable(on_session_replacing):
        raise ValueError("on_session_replacing must be callable")
    on_recovery_exhausted = run_options.pop("on_recovery_exhausted", None)
    if on_recovery_exhausted is not None and not callable(on_recovery_exhausted):
        raise ValueError("on_recovery_exhausted must be callable")
    recovery_clock = run_options.pop("recovery_clock", None)
    if recovery_clock is not None and not callable(recovery_clock):
        raise ValueError("recovery_clock must be callable")
    window_limit = _validate_nonneg_int(
        "session_recovery_window_limit",
        run_options.pop("session_recovery_window_limit", SESSION_RECOVERY_WINDOW_LIMIT),
    )
    window_s = _validate_pos_float(
        "session_recovery_window_s",
        run_options.pop("session_recovery_window_s", SESSION_RECOVERY_WINDOW_S),
    )
    max_total = _validate_nonneg_int(
        "session_recovery_max_total",
        run_options.pop("session_recovery_max_total", SESSION_RECOVERY_MAX_TOTAL),
    )
    activation_max_retries = _validate_nonneg_int(
        "session_activation_max_retries",
        run_options.pop("session_activation_max_retries", SESSION_ACTIVATION_MAX_RETRIES),
    )
    finalize = run_options.pop("finalize_context", None)
    clock_fn = recovery_clock if recovery_clock is not None else time.monotonic
    staging_attempts = 1 + LOST_WORKER_RELEASE_RETRIES
    session_attempts = 1 + max_total
    staging_recoveries = 0
    session_recovery_timestamps: list[float] = []
    activation_retries: dict[str, int] = {}

    def _window_snapshot(now_ts: float) -> tuple[list[float], dict[str, Any]]:
        in_window = [ts for ts in session_recovery_timestamps if (now_ts - ts) < window_s]
        total_so_far = len(session_recovery_timestamps)
        return in_window, {
            "replacements_in_window": len(in_window),
            "window_limit": window_limit,
            "window_s": window_s,
            "total_replacements": total_so_far,
            "max_total_replacements": max_total,
        }

    def _handle_exhausted(
        error: BaseException,
        reason: str,
        *,
        metrics: Mapping[str, Any],
        evid: Path | None,
        unprepared: BaseException | None = None,
        note_because: BaseException | None = None,
        activation_key: str | None = None,
    ) -> ExecResult:
        from multivac_rsi.controller_stop import stop_requested
        _stamp_recovery_metrics(error, metrics, exhausted_reason=reason, activation_key=activation_key)
        extra: dict[str, Any] = {**metrics, "exhausted_reason": reason}
        if activation_key is not None:
            extra["activation_key"] = activation_key
        _note_worker_not_replaced(
            compute, error,
            because=unprepared if unprepared is not None else note_because,
            extra_data=extra,
        )
        if on_recovery_exhausted is not None and not stop_requested():
            exhaust_info = {
                "reason": reason,
                "error": error,
                "unprepared": unprepared,
                "activation_key": activation_key,
                **metrics,
                "evidence_dir": evid,
            }
            try:
                outcome = on_recovery_exhausted(compute, exhaust_info)
                if outcome is not None and not isinstance(outcome, ExecResult):
                    raise TypeError("on_recovery_exhausted must return ExecResult or None")
            except Exception as cb_err:
                _note_worker_not_replaced(compute, error, because=cb_err, extra_data=extra)
                raise error from cb_err
            if isinstance(outcome, ExecResult):
                return outcome
        if unprepared is not None:
            raise error from unprepared
        raise error

    while True:
        stage = _Stage()
        try:
            return _run_agent_cpu_worker(compute, stage=stage, on_ready=ready.hook, **run_options)
        except Exception as error:
            if failure_stage(error) is None:
                # A stage the code it escaped from already named (``mark_failure_stage``,
                # e.g. the configured loop inside task setup) is the more exact one.
                mark_failure_stage(error, stage.name)
            # Named here, before every raise below, so each way out of this loop
            # carries the same ending: the refusal, the exhausted bound and the
            # replacement that failed again are one ending, not three.
            _mark_finalize_staging(error, finalize)
            lost_stage = worker_lost(error)
            if lost_stage == "staging":
                if staging_recoveries >= LOST_WORKER_RELEASE_RETRIES:
                    raise
                if not ready.replaceable:
                    _note_worker_not_replaced(compute, error)
                    raise
                try:
                    ready.replacing(compute)
                except Exception as unprepared:
                    _note_worker_not_replaced(compute, error, because=unprepared)
                    raise error from unprepared
                staging_recoveries += 1
                _note_lost_worker(compute, error, attempt=staging_recoveries, attempts=staging_attempts,
                                  role=run_options.get("lease_role", Role.WORKER))
                continue
            evid = _resolve_evidence_dir(run_options)
            if _session_loss_eligible(error, on_session_replacing):
                now_ts = float(clock_fn())
                in_window, current_metrics = _window_snapshot(now_ts)
                total_so_far = current_metrics["total_replacements"]
                if total_so_far >= max_total:
                    return _handle_exhausted(
                        error, "total_budget_exhausted",
                        metrics=current_metrics, evid=evid,
                        note_because=ValueError(f"session recovery total budget exhausted ({total_so_far}/{max_total})"),
                    )
                if len(in_window) >= window_limit:
                    return _handle_exhausted(
                        error, "window_budget_exhausted",
                        metrics=current_metrics, evid=evid,
                        note_because=ValueError(
                            f"session recovery window budget exhausted ({len(in_window)}/{window_limit} within {window_s:g}s)"
                        ),
                    )
                if not ready.replaceable:
                    return _handle_exhausted(
                        error, "not_replaceable",
                        metrics=current_metrics, evid=evid,
                    )
                next_metrics = {
                    **current_metrics,
                    "replacements_in_window": len(in_window) + 1,
                    "total_replacements": total_so_far + 1,
                }
                info = {
                    "attempt": total_so_far + 1,
                    "max_attempts": max_total,
                    "error": error,
                    "evidence_dir": evid,
                    "stage_dir": run_options.get("stage_dir"),
                    "harness": run_options.get("harness"),
                    "session_id": run_options.get("session_id"),
                    "env": dict(run_options.get("env") or {}),
                    "recovery_budget": dict(next_metrics),
                    "activation_retries": dict(activation_retries),
                    "activation_max_retries": activation_max_retries,
                }
                act_key: str | None = None
                exhaust_reason_override: str | None = None
                try:
                    patch = on_session_replacing(compute, info)
                    if not isinstance(patch, Mapping):
                        raise ValueError("session replacement hook must return a patch mapping")
                    patch_copy = dict(patch)
                    raw_act_key = patch_copy.pop("activation_key", None)
                    prepare_cb = patch_copy.pop("prepare_active_retry", None)
                    if raw_act_key is not None:
                        if not isinstance(raw_act_key, str) or not raw_act_key.strip():
                            raise ValueError("activation_key must be a non-empty string when provided")
                        act_key = raw_act_key.strip()
                        if activation_retries.get(act_key, 0) >= activation_max_retries:
                            exhaust_reason_override = "activation_retry_exhausted"
                            raise ValueError(
                                f"per-activation retry cap ({activation_max_retries}) exhausted for {act_key}"
                            )
                    if prepare_cb is not None and not callable(prepare_cb):
                        raise ValueError("prepare_active_retry must be callable")
                    candidate_options = dict(run_options)
                    pending_start = _apply_session_replacement_patch(candidate_options, patch_copy, write_start=False)
                    if prepare_cb is not None:
                        prepare_cb()
                    if pending_start is not None:
                        from multivac_rsi.loop_patch import atomic_write
                        atomic_write(pending_start[0], pending_start[1])
                    run_options = candidate_options
                except Exception as unprepared:
                    reason = (
                        exhaust_reason_override
                        or getattr(unprepared, "recovery_reason", None)
                        or "non_recoverable"
                    )
                    err_act_key = getattr(unprepared, "activation_key", None) or act_key
                    return _handle_exhausted(
                        error, str(reason),
                        metrics=current_metrics, evid=evid,
                        unprepared=unprepared, activation_key=err_act_key,
                    )
                session_recovery_timestamps.append(now_ts)
                session_recoveries = len(session_recovery_timestamps)
                extra_retry: dict[str, Any] = dict(next_metrics)
                if act_key is not None:
                    activation_retries[act_key] = activation_retries.get(act_key, 0) + 1
                    extra_retry["activation_key"] = act_key
                    extra_retry["activation_retry"] = activation_retries[act_key]
                _reset_detached_session_record(evid, session_recoveries)
                _note_lost_worker(compute, error, attempt=session_recoveries, attempts=session_attempts,
                                  role=run_options.get("lease_role", Role.WORKER), extra_data=extra_retry)
                continue
            detail = getattr(error, "infrastructure_failure", None)
            from multivac_rsi.controller_stop import stop_requested
            if (
                on_recovery_exhausted is not None
                and not stop_requested()
                and failure_stage(error) == "session"
                and isinstance(detail, Mapping)
                and detail.get("kind") in (WORKER_LEASE_LOST, SESSION_LEASE_EXPIRED)
            ):
                now_ts = float(clock_fn())
                _, current_metrics = _window_snapshot(now_ts)
                return _handle_exhausted(
                    error, "non_recoverable",
                    metrics=current_metrics, evid=evid,
                )
            raise


def mark_failure_stage(error: BaseException, stage: str) -> BaseException:
    """Name the stage ``error`` escaped from (one of :data:`SESSION_FAILURE_STOPS`)."""
    if stage not in SESSION_FAILURE_STOPS:
        raise ValueError("unknown worker session stage: " + str(stage))
    try:
        setattr(error, FAILURE_STAGE_ATTR, stage)
    except (AttributeError, TypeError):
        pass
    return error


def _run_agent_cpu_worker(
    compute: Any,
    *,
    stage: _Stage,
    prompt: str,
    timeout_s: int = 3600,
    harness: str,
    workdir: str = "/workspace",
    image: str | None = None,
    env: Mapping[str, str] | None = None,
    gate_endpoint: str | None = None,
    gate_token: str | None = None,
    advertise_host: str | None = None,
    max_turns: int | None = None,
    host_home: Path | None = None,
    stage_dir: Path | None = None,
    stage_metadata_only: bool = False,
    evidence_dir: Path | None = None,
    require_live_env: bool | None = None,
    runtime_source_root: Path | None = None,
    on_ready: Callable[[Any, Any], float | None] | None = None,
    cpu: float = 2.0,
    mem_gb: int = 8,
    disk_gb: int = 20,
    python: str = "python3",
    session_id: str | None = None,
    native_evidence: Any = None,
    artifacts_resolve: Callable | None = None,
    lease_role: Role = Role.WORKER,
    session_grace_s: int | None = None,
    session_inactivity_timeout_s: int = 0,
    inactivity_required: bool = True,
    on_session_deadline: Callable[[float], None] | None = None,
    unresponsive_timeout_s: Any = None,
    is_worker_live: Any = None,
    fast_fail_probe: Any = None,
    resume_checkpoint: str | Path | None = None,
) -> ExecResult:
    """One Host lease, one container process. The process decides the next turn.

    ``gate_endpoint`` is copied into the container environment as ``tcp://``.
    Policy env is snapshotted when the lease is requested, so a host socket
    path already advertised by the gate is replaced for this lease only and
    then restored. Runtime settings ``RSI_TURN_TIMEOUT_S`` / ``RSI_CODEX_COMPUTE_HINT``
    are promoted via the same ``set_extra_policy_env`` path as GATE (H2) so the
    worker process ``os.environ`` sees them for CodexHarness / cli_glue — not
    only as ``compute.exec(..., env=)`` merge. The host home directory is not
    passed through. Live evidence: worker writes
    ``.rsi/worker_live_env.json`` at ``multivac_rsi.runner.main`` start; Host
    ``compute.get`` pulls it **before RELEASE**. Optional ``evidence_dir``
    keeps a Host-side copy. When nails are in ``env``, missing/wrong live_env
    fails loud (db8fd42-r1: tip LABEL + stale wheel left no evidence).
    Before harness exec, Host seeds ``{workdir}/.git/HEAD`` (feeddce-r1) so
    Codex workspace-write bwrap can ro-bind without mkdir; host ``.git`` is
    still never staged.
    """
    if compute is None:
        raise RuntimeError("agent CPU worker requires a Host compute client")
    home = _resolved_home(host_home)
    work = workdir or "/workspace"
    _reject_host_home("workdir", work, home)
    merged: dict[str, str] = {str(k): str(v) for k, v in (env or {}).items()}
    if native_evidence is not None:
        from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
        if not isinstance(native_evidence, AgentEvidenceSpec):
            raise ValueError("native_evidence must be an AgentEvidenceSpec")
        if native_evidence.native_trace != "disabled" and not session_id:
            raise ValueError("native evidence requires an explicit session_id")
        merged.update(native_evidence.worker_env())
    if gate_endpoint is not None or advertise_host:
        if not gate_endpoint:
            raise ValueError("agent CPU worker needs a tcp:// gate address")
        merged.update(
            agent_cpu_container_env(
                gate_endpoint=gate_endpoint,
                gate_token=gate_token or "",
                advertise_host=advertise_host,
                host_home=home,
            )
        )
    for key, value in merged.items():
        _reject_host_home(key, value, home)
        if key == AGENT_GATE_ENV:
            _reject_unix_gate(value)
    gw = getattr(compute, "_gw", None)
    extra = getattr(gw, "_extra_policy_env", {}) if gw is not None else {}
    for key, value in extra.items():
        if key == AGENT_GATE_ENV and AGENT_GATE_ENV in merged:
            continue
        text = str(value)
        if key == AGENT_GATE_ENV:
            _reject_unix_gate(text)
        _reject_host_home(str(key), text, home)
    # The lease outlives the session by its grace, so the report and the
    # evidence are collected even when the end of the session meets a cut.
    grace = session_grace_s if session_grace_s is not None else default_session_grace_s(timeout_s)
    _backend = getattr(gw, "backend", None)
    _allow_local_id = (
        str(getattr(_backend, "name", "") or "").strip().lower() == "docker"
        or type(_backend).__name__ == "DockerSiblingBackend"
    )
    spec = agent_cpu_lease_spec(
        timeout_s=timeout_s + grace,
        image=image,
        cpu=cpu,
        mem_gb=mem_gb,
        disk_gb=disk_gb,
        lease_role=lease_role,
        allow_local_id=_allow_local_id,
    )
    # Keys we temporarily push into policy env; restore previous or clear.
    pushed_keys: list[str] = []
    previous_extra: dict[str, str | None] = {}
    try:
        # Snapshot happens at request. Swap before lease, restore after.
        if gw is not None:
            promote: dict[str, str] = {}
            if AGENT_GATE_ENV in merged:
                promote[AGENT_GATE_ENV] = merged[AGENT_GATE_ENV]
            for nail in WORKER_POLICY_NAIL_KEYS:
                if nail in merged and merged[nail] is not None:
                    promote[nail] = str(merged[nail])
            if promote:
                for k, v in promote.items():
                    previous_extra[k] = extra.get(k) if k in extra else None
                    pushed_keys.append(k)
                gw.set_extra_policy_env(**promote)
        stage.name = "provisioning"
        with compute.lease(spec, wait_timeout_s=float(timeout_s)) as lid:
            ready_at = time.monotonic()
            inherited = None
            if gw is not None:
                live = getattr(gw, "_live", {}).get(lid)
                if live is not None:
                    _reject_resolved_policy(live.resolved.policy, home)
            stage.name = "task_setup"
            if on_ready is not None:
                # Host can bind a task's sealed evaluation to the freshly
                # allocated per-run mount before the agent process starts.
                # It may return startup seconds a run node already spent.
                inherited = on_ready(compute, lid)
            stage.name = "staging"
            try:
                worker_resume_ckpt: str | None = None
                if resume_checkpoint is not None:
                    rc_src = Path(resume_checkpoint)
                    if rc_src.is_symlink() or not rc_src.is_file():
                        raise ValueError("resume_checkpoint must be an existing regular file")
                    worker_resume_ckpt = f"{work}/.rsi/resume_checkpoint.tar.gz"
                    if stage_dir is not None:
                        staged_rsi = Path(stage_dir) / ".rsi"
                        staged_rsi.mkdir(parents=True, exist_ok=True)
                        staged_rc = staged_rsi / "resume_checkpoint.tar.gz"
                        if staged_rc.is_symlink():
                            raise ValueError("staged resume_checkpoint cannot be a symlink")
                        if rc_src.resolve() != staged_rc.resolve():
                            import shutil
                            shutil.copy2(rc_src, staged_rc)
                            os.chmod(staged_rc, 0o600)
                    elif callable(getattr(compute, "put", None)):
                        compute.put(lid, str(rc_src), worker_resume_ckpt)
                    else:
                        worker_resume_ckpt = str(rc_src)
                    merged["RSI_RESUME_CHECKPOINT"] = worker_resume_ckpt
                elif stage_dir is not None:
                    staged_rc = Path(stage_dir) / ".rsi" / "resume_checkpoint.tar.gz"
                    if staged_rc.is_file() and not staged_rc.is_symlink():
                        worker_resume_ckpt = f"{work}/.rsi/resume_checkpoint.tar.gz"
                        merged["RSI_RESUME_CHECKPOINT"] = worker_resume_ckpt
                if stage_dir is not None:
                    stage_agent_files(
                        compute, lid, stage_dir/'.rsi' if stage_metadata_only else stage_dir,
                        work+'/.rsi' if stage_metadata_only else work, host_home=home
                    )
                if runtime_source_root is not None:
                    runtime_env = stage_platform_runtime(compute, lid, runtime_source_root)
                    if merged.get("PYTHONPATH"):
                        runtime_env["PYTHONPATH"] += ":" + merged["PYTHONPATH"]
                    merged.update(runtime_env)
                # Always seed .git before harness: stage skips host .git; Codex
                # bwrap still needs the path for workspace-write read-mount.
                ensure_workspace_git_for_codex_sandbox(
                    compute, lid, work, host_home=home
                )
                # stage_agent_files skips host dot-directories; Codex bwrap still
                # needs .agents to exist as a read-mount point.
                ensure_workspace_agents_for_codex_sandbox(
                    compute, lid, work, host_home=home
                )
            except Exception as error:
                # The first thing this session sends to its unit. Until now the
                # lease has been held without being used -- through the whole
                # configured loop, where there is one -- so this is where a unit
                # that went away in the meantime is found. Read it while the
                # lease is still held: ``run_agent_cpu_worker`` decides from the
                # mark whether a fresh lease is worth asking for.
                _mark_worker_lost(error, compute, lid, stage.name)
                raise
            # The runner stops between turns at the session's limit; its command
            # may run the grace past it, so its report, trace and checkpoint are
            # still written, and the lease (limit + grace) outlives both.
            # The lease's wall started at READY: startup on it (and startup a
            # run node spent for this run) is not the session's to use again.
            used = time.monotonic() - ready_at
            if type(inherited) in (int, float) and inherited > 0:
                used += inherited
            session_s = max(1, int(timeout_s - used)) + grace
            deadline_at = time.time() + session_s - grace
            merged["RSI_SESSION_DEADLINE_AT"] = repr(deadline_at)
            if on_session_deadline is not None:
                # The same value, stored by the Gate: past it the Agent's
                # eval and layer calls are answered ``session_over`` (Q8 C).
                on_session_deadline(deadline_at)
            # Resolved before the session, because the snapshots are pulled
            # while it runs and they land beside the end-of-session copy.
            evid = Path(evidence_dir) if evidence_dir is not None else None
            if evid is None and stage_dir is not None:
                # Sensible default when Host staged files but forgot evidence_dir
                # (launch wrappers often have a RUN dir separately — prefer explicit).
                evid = Path(stage_dir) / "artifacts"
            from multivac_rsi.runner.trace_evidence import credential_values as _credential_values
            streaming = _start_trace_streaming(
                compute, lid, workdir=work,
                destination=(evid / "native_trace") if evid is not None else None,
                engine=harness, session_id=session_id, spec=native_evidence,
                secrets=_credential_values(merged), resolver=artifacts_resolve)
            stage.name = "session"
            detached: dict = {}
            try:
                # The progress deadline goes on this one execution and on no
                # other: the staging copies above and anything the Host runs on
                # the same lease are not sessions and do not heartbeat.
                session_argv = agent_cpu_argv(
                    prompt=prompt,
                    harness=harness,
                    workdir=work,
                    max_turns=max_turns,
                    python=python,
                    session_id=session_id,
                    resume_checkpoint=worker_resume_ckpt,
                )
                # The configured bound always; the platform default only where the
                # backend can apply it (exec_inactivity_s), on either path.
                quiet = exec_inactivity_s(
                    compute, session_inactivity_timeout_s, required=inactivity_required)
                from multivac_rsi.detached_session import detached_supported, run_detached_session
                if detached_supported(compute):
                    # Started detached and polled: a cut connection costs one
                    # observation, not the session's report. ``detached`` carries
                    # the request id out, so a stop can end that execution before
                    # it exports the trace (the lease takes only one).
                    result = run_detached_session(
                        compute, lid, session_argv, timeout_s=session_s, env=merged or None,
                        inactivity_timeout_s=quiet, session_id=session_id, evidence_dir=evid,
                        active=detached, unresponsive_timeout_s=unresponsive_timeout_s,
                        is_worker_live=is_worker_live, fast_fail_probe=fast_fail_probe)
                else:
                    result = compute.exec(lid, session_argv, timeout_s=session_s, env=merged or None,
                                          inactivity_timeout_s=quiet)
            except BaseException as interrupted:
                from multivac_rsi.controller_stop import stop_requested
                if streaming is not None:
                    # Stop background pulls before observing lease state so they cannot
                    # hold live.lock or write snapshots concurrently with recovery.
                    streaming.stop()
                    streaming = None
                if isinstance(interrupted, Exception):
                    _mark_session_lease_ended(interrupted, compute, lid)
                if not isinstance(interrupted, Exception) and stop_requested():
                    # An operator stop: the session is still running and the
                    # lease is about to go. Keep what its trace says so far.
                    retain_native_trace_on_stop(
                        compute, lid, harness=harness, workdir=work, session_id=session_id, python=python,
                        env=merged, evidence_dir=evid, spec=native_evidence, resolver=artifacts_resolve,
                        detached_request_id=detached.get("request_id"))
                raise
            finally:
                if streaming is not None:
                    streaming.stop()
            stage.name = "evidence"
            # Pull live_env BEFORE lease RELEASE (replica gone afterward).
            nails_requested = any(
                k in merged and str(merged[k]).strip() != ""
                for k in WORKER_POLICY_NAIL_KEYS
            )
            must_live = (
                bool(require_live_env)
                if require_live_env is not None
                else nails_requested
            )
            if native_evidence is not None and native_evidence.native_trace != "disabled":
                from multivac_rsi.trace_retention import retain_worker_native_trace
                from multivac_rsi.runner.trace_evidence import credential_values, TraceEvidenceError
                if evid is None:
                    raise TraceEvidenceError("native evidence requires a Host evidence directory")
                try:
                    retain_worker_native_trace(compute, lid, workdir=work, destination=evid / "native_trace",
                        engine=harness, session_id=session_id, spec=native_evidence,
                        secrets=credential_values(merged), resolver=artifacts_resolve)
                except TraceEvidenceError:
                    # A snapshot pulled while the session ran is a complete,
                    # validated archive of a prefix of the session, so losing
                    # the transport at the end costs the tail rather than all of
                    # it. Accepting one is why the session is not failed here.
                    from multivac_rsi.trace_retention import accepted_native_trace_snapshot
                    snapshot = accepted_native_trace_snapshot(evid / "native_trace")
                    if snapshot is None:
                        marker = _evidence_marker(result, stop="evidence_capture_error", harness=harness,
                            error="required native trace was not retained", session_id=session_id)
                        result = ExecResult(result.exit_code or 1, result.stdout + "\n" + marker + "\n",
                            result.stderr, result.duration_s, timed_out=result.timed_out)
            if native_evidence is not None and native_evidence.native_checkpoint != "disabled":
                from multivac_rsi.trace_retention import retain_worker_native_checkpoint
                from multivac_rsi.runner.trace_evidence import credential_values, TraceEvidenceError
                if evid is None:
                    raise TraceEvidenceError("native checkpoint requires a Host evidence directory")
                from multivac_rsi.trace_retention import accept_native_checkpoint_snapshot
                try:
                    kept = retain_worker_native_checkpoint(compute, lid, workdir=work, destination=evid / "native_checkpoint",
                        engine=harness, session_id=session_id, spec=native_evidence,
                        secrets=credential_values(merged), resolver=artifacts_resolve)
                    if kept.get("retained") is not True:
                        # Optional mode does not raise; it still prefers the
                        # newest whole-turn snapshot to having none.
                        accept_native_checkpoint_snapshot(evid / "native_checkpoint", session_id=session_id,
                            spec=native_evidence, secrets=credential_values(merged), engine=harness)
                except TraceEvidenceError:
                    # As for the trace: a checkpoint pulled at a turn boundary
                    # while the session ran is a valid checkpoint of a prefix of
                    # it, so a lost end costs the tail rather than all of it.
                    if accept_native_checkpoint_snapshot(evid / "native_checkpoint", session_id=session_id,
                            spec=native_evidence, secrets=credential_values(merged), engine=harness) is None:
                        marker = _evidence_marker(result, stop="checkpoint_capture_error", harness=harness,
                            error="required native checkpoint was not retained", session_id=session_id)
                        result = ExecResult(result.exit_code or 1, result.stdout + "\n" + marker + "\n",
                            result.stderr, result.duration_s, timed_out=result.timed_out)
            try:
                _pull_worker_live_env(
                    compute,
                    lid,
                    workdir=work,
                    evidence_dir=evid,
                    # A killed runner never dumped its live env; the
                    # timed-out session is reported, not a policy breach.
                    nails_required=must_live and not getattr(result, "timed_out", False),
                    merged_env=merged,
                    timeout_s=timeout_s,
                    # The runner prints the payload it dumps, so a session whose
                    # transport died after printing it still proves its env.
                    stdout_live_env=_live_env_from_stdout(
                        getattr(result, "stdout", "") or "")[1],
                )
            except Exception:
                # 7a38b08-r1: pull raise happened before wrapper could scrape stdout;
                # dump exec tails so Codex/1s / WORKER_LIVE_ENV_JSON evidence is not lost.
                if evid is not None:
                    try:
                        selected_key = merged.get("RSI_AGENT_API_KEY_ENV", "")
                        sensitive = [value for key, value in merged.items()
                                     if key.endswith(("_API_KEY", "_TOKEN")) or key == selected_key]
                        _dump_exec_evidence(evid, result, redact_values=sensitive)
                    except OSError:
                        pass
                raise
            stage.name = "release"
            return result
    finally:
        if gw is not None and pushed_keys:
            restore = {k: previous_extra[k] for k in pushed_keys if previous_extra.get(k) is not None}
            clear = [k for k in pushed_keys if previous_extra.get(k) is None]
            if restore:
                gw.set_extra_policy_env(**{k: str(v) for k, v in restore.items()})
            if clear:
                gw.clear_extra_policy_env(*clear)
