"""Host-side model copy + vLLM serve helpers for RSI deploy/handover.

Platform owns copy and health-gated ``mark_served``. Agents never see the
parent model-asset tree — only the allocated ``self/<generation>/`` copy
inside the RSI mount. This module does not submit rjobs or touch Kernel /
RecursiveSubject.
"""

from __future__ import annotations

import os
import errno
import shutil
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.error import URLError
from urllib.request import urlopen as _stdlib_urlopen

# Host.copy_base_model_into requires ``source=`` or env ``RSI_BASE_MODEL_SOURCE``;
# Host.request_deploy requires ``image=`` or env ``RSI_DEPLOY_IMAGE``.
# Legacy names: no longer hold production paths. Prefer resolve_* helpers.
DEFAULT_BASE_MODEL_SOURCE = None
DEFAULT_DEPLOY_IMAGE = None


def resolve_base_model_source(source: str | Path | None = None) -> Path:
    """Resolve base weights path: explicit ``source`` or ``RSI_BASE_MODEL_SOURCE``.

    Raises ``ValueError`` when neither is set; there is no default model.
    """
    if source is not None:
        return Path(source)
    env = (os.environ.get("RSI_BASE_MODEL_SOURCE") or "").strip()
    if env:
        return Path(env)
    raise ValueError(
        "base model source required: pass source= to copy_base_model_into "
        "or set RSI_BASE_MODEL_SOURCE; there is no platform MiniCPM default"
    )


def resolve_deploy_image(image: str | None = None) -> str:
    """Resolve DEPLOY image: explicit ``image`` or ``RSI_DEPLOY_IMAGE``.

    Raises ``ValueError`` when neither is set; there is no default image.
    """
    resolved = (image or os.environ.get("RSI_DEPLOY_IMAGE") or "").strip()
    if not resolved:
        raise ValueError(
            "deploy image required: pass image= to request_deploy "
            "or set RSI_DEPLOY_IMAGE; there is no welded production image default"
        )
    return resolved

DEFAULT_VLLM_PORT = 8000
DEFAULT_VLLM_BIND_HOST = "0.0.0.0"
# Configurable shape; images may expose ``vllm serve`` instead — callers may override.
DEFAULT_VLLM_MODULE = "vllm.entrypoints.openai.api_server"


UrlOpener = Callable[..., object]


def copy_model_tree(source: Path | str, dest: Path | str) -> Path:
    """Host-side recursive copy into an allocated weight dir (dirs_exist_ok).

    ``source`` is the configured model asset (or a test tmp_path). ``dest`` is
    typically ``allocate_weight_dir`` output under ``<mount>/self/<gen>/``.
    Does not mount the parent model asset tree into the agent view.
    """
    src = Path(source)
    dst = Path(dest)
    if not src.is_dir():
        raise FileNotFoundError(f"model source is not a directory: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst


def link_model_tree(source: Path | str, dest: Path | str) -> Path:
    """Materialize a weight tree as hard links instead of a second copy.

    Everything on this path reads a base model and nothing writes it, so its
    bytes need not exist twice: the chain example seeds 5 GB per generation
    into the Agent workspace, and the same seed on a 27B base is about 52 GB
    per generation.

    But a hard link is the *same inode*, and a write through it reaches every
    other reference to those bytes -- in this deployment one base blob in the
    artifact store carries 55 links, across runs. So this refuses to link a
    tree that anything can write: with every file read-only, an Agent that
    tries to scribble on its own base gets EACCES instead of corrupting what
    other runs read. Making the asset read-only is the deployment's action, so
    the refusal names the first file that is not.

    Selected by ``materialize: "link"`` on a ``workspace.seed``; the default
    stays a copy, which is safe whatever the asset's modes are.
    """
    src = Path(source)
    dst = Path(dest)
    if not src.is_dir():
        raise FileNotFoundError(f"model source is not a directory: {src}")
    files = []
    for path in sorted(src.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"a linked model tree cannot hold links: {path}")
        if path.is_dir():
            continue
        if path.stat().st_mode & 0o222:
            raise ValueError(
                "a linked model tree must be read-only for everyone, because its inode is "
                f"shared with every other reference to those bytes; this file is writable: {path}"
            )
        files.append(path)
    dst.mkdir(parents=True, exist_ok=True)
    for path in files:
        target = dst / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError as error:
            if error.errno == errno.EXDEV:
                raise ValueError(
                    "a linked model tree must share a filesystem with the workspace; "
                    f"{src} and {dst} do not"
                ) from error
            raise
    return dst


def build_vllm_serve_argv(
    weight_dir: Path | str,
    *,
    host: str = DEFAULT_VLLM_BIND_HOST,
    port: int = DEFAULT_VLLM_PORT,
    module: str = DEFAULT_VLLM_MODULE,
    extra: Sequence[str] = (),
    adapter: Path | str | None = None,
    adapter_name: str | None = None,
    max_lora_rank: int | None = None,
) -> list[str]:
    """Build a configurable vLLM OpenAI-API server argv.

    Default shape::

        python -m vllm.entrypoints.openai.api_server --model <dir> --host 0.0.0.0 --port <port>

    Override ``module`` / ``extra`` (or pass a full argv to Host.launch_vllm_serve)
    when the image uses ``vllm serve`` instead.

    With ``adapter``, the server serves ``weight_dir`` *with* that LoRA applied
    and answers for it under ``adapter_name``, at the rank vLLM must allocate
    its slots for. The weights stay the base model's: this is how a run scores
    an adapter candidate without ever merging or copying a base model.
    """
    if (adapter is None) != (adapter_name is None) or (adapter is None) != (max_lora_rank is None):
        raise ValueError("serving an adapter needs the adapter, the name it answers under and its rank")
    lora = [] if adapter is None else [
        "--enable-lora",
        "--lora-modules",
        f"{adapter_name}={adapter}",
        "--max-lora-rank",
        str(int(max_lora_rank)),
    ]
    return [
        "python",
        "-m",
        module,
        "--model",
        str(weight_dir),
        "--host",
        host,
        "--port",
        str(int(port)),
        *lora,
        *[str(x) for x in extra],
    ]


def serve_url_for(host: str, port: int, *, scheme: str = "http") -> str:
    """Compose the OpenAI-compatible base URL recorded on the generation."""
    h = (host or "").strip() or "127.0.0.1"
    return f"{scheme}://{h}:{int(port)}"


def health_check_serve(
    url: str,
    *,
    opener: UrlOpener | None = None,
    timeout_s: float = 5.0,
    paths: Sequence[str] = ("/v1/models", "/health"),
) -> str:
    """GET health endpoints until one succeeds; return the winning URL path.

    ``opener`` is injectable (tests pass a fake); production uses urllib.
    Raises ``RuntimeError`` if none of the paths respond successfully.
    """
    open_fn: UrlOpener = opener or _stdlib_urlopen
    base = url.rstrip("/")
    errors: list[str] = []
    for path in paths:
        target = base + path
        try:
            with open_fn(target, timeout=timeout_s) as resp:  # type: ignore[call-arg]
                status = getattr(resp, "status", None)
                if status is None:
                    # file-like without status (test doubles) → treat as ok
                    return path
                if int(status) < 400:
                    return path
                errors.append(f"{path}: HTTP {status}")
        except (URLError, OSError, TimeoutError, ValueError) as e:
            errors.append(f"{path}: {e}")
    raise RuntimeError(
        f"serve health check failed for {base!r}: " + "; ".join(errors)
    )


def wait_serve_healthy(
    url: str,
    *,
    opener: UrlOpener | None = None,
    attempts: int = 30,
    interval_s: float = 1.0,
    timeout_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    deadline_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    is_alive: Callable[[], bool] | None = None,
) -> str:
    """Wait within an explicit deadline, or retain legacy attempt semantics.

    A deadline replaces the attempt limit rather than silently preserving the
    short default limit. A trusted process probe can fail fast on actual exit.
    """
    if deadline_s is not None and deadline_s <= 0:
        raise ValueError("serve readiness deadline_s must be positive")
    deadline = clock() + deadline_s if deadline_s is not None else None
    last: Exception | None = None
    index = 0
    while deadline is not None or index < max(1, int(attempts)):
        remaining = deadline - clock() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise RuntimeError(f"serve readiness timed out after {deadline_s}s: {last}")
        try:
            return health_check_serve(url, opener=opener, timeout_s=min(timeout_s, remaining) if remaining is not None else timeout_s)
        except RuntimeError as e:
            last = e
            if is_alive is not None:
                try:
                    alive = is_alive()
                except (OSError, RuntimeError, ValueError) as observation_error:
                    # An unavailable observation is not verified process exit.
                    # Keep the same service and deadline; do not restart it.
                    alive = None
                    last = RuntimeError("serve process observation unavailable: " + str(observation_error))
                if alive is False:
                    raise RuntimeError("serve process exited before becoming healthy") from e
            index += 1
            if deadline is not None:
                remaining = deadline - clock()
                if remaining > 0:
                    sleep(min(interval_s, remaining))
            elif index < attempts:
                sleep(interval_s)
    raise RuntimeError(f"serve not healthy after {attempts} attempts: {last}")



def serve_pid_path(port: int) -> str:
    """Where ``Host.launch_model_service`` records the server's PID.

    The filename keeps its historical ``vllm-serve-`` prefix: three callers and
    the deployments they have already started read this exact path, so renaming
    it would change observable behaviour for nothing. The *name* of this
    function is neutral because the convention is the Host's, not any serving
    library's -- a managed service implementation asks for the path instead of
    writing the literal, which is how the model service contract stopped
    spelling vLLM.
    """
    return f"/tmp/vllm-serve-{int(port)}.pid"


def worker_local_health_argv(port: int = DEFAULT_VLLM_PORT) -> list[str]:
    """Argv for worker-local health probe via python3+urllib (no curl/wget).

    Worker denylist blocks ``^curl\b``. Returns argv suitable for
    ``connect_exec`` — never wrap in ``bash -lc``. Probes
    ``/v1/models`` then ``/health`` on ``127.0.0.1:<port>``.
    """
    port_i = int(port)
    code = (
        "import urllib.request,sys;"
        f"b='http://127.0.0.1:{port_i}';ok=0;err='';"
        "\nfor p in ('/v1/models','/health'):"
        "\n try:"
        "\n  r=urllib.request.urlopen(b+p,timeout=5);"
        " print(p+':'+r.read(400).decode('utf-8','replace')[:600]); ok=1; break"
        "\n except Exception as e:"
        "\n  err=repr(e)"
        "\nif not ok:"
        "\n print(err,file=sys.stderr); sys.exit(1)"
    )
    return ["python3", "-c", code]


__all__ = [
    "DEFAULT_BASE_MODEL_SOURCE",
    "DEFAULT_DEPLOY_IMAGE",
    "resolve_base_model_source",
    "resolve_deploy_image",
    "DEFAULT_VLLM_BIND_HOST",
    "DEFAULT_VLLM_MODULE",
    "DEFAULT_VLLM_PORT",
    "UrlOpener",
    "build_vllm_serve_argv",
    "copy_model_tree",
    "health_check_serve",
    "link_model_tree",
    "serve_pid_path",
    "serve_url_for",
    "wait_serve_healthy",
    "worker_local_health_argv",
]
