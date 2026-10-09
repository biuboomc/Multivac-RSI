"""Host-side model copy + vLLM serve helpers for RSI deploy/handover.

Platform owns copy and health-gated ``mark_served``. Agents never see the
parent model-asset tree — only the allocated ``self/<generation>/`` copy
inside the RSI mount. This module does not submit rjobs or touch Kernel /
RecursiveSubject.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Callable, Mapping, Sequence
from urllib.error import URLError
from urllib.request import urlopen as _stdlib_urlopen

# Example MiniCPM path for smokes/docs only — NOT a Host / platform default.
# Host.copy_base_model_into requires ``source=`` or env ``RSI_BASE_MODEL_SOURCE``.
EXAMPLE_BASE_MODEL_SOURCE = Path(
    "/mnt/shared-storage-user/account/rsi/source/assets/models/models--openbmb--MiniCPM5-2B"
)

# Example DEPLOY image for smokes/docs only — NOT welded as a platform default.
# Host.request_deploy requires ``image=`` or env ``RSI_DEPLOY_IMAGE``.
EXAMPLE_DEPLOY_IMAGE = (
    "registry.example/project-gpu/account_image:ROLL_0722"
)

# Legacy names: no longer hold production paths. Prefer resolve_* helpers.
DEFAULT_BASE_MODEL_SOURCE = None
DEFAULT_DEPLOY_IMAGE = None


def resolve_base_model_source(source: str | Path | None = None) -> Path:
    """Resolve base weights path: explicit ``source`` or ``RSI_BASE_MODEL_SOURCE``.

    Raises ``ValueError`` when neither is set. MiniCPM EXAMPLE path is not used.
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

    Raises ``ValueError`` when neither is set. EXAMPLE_DEPLOY_IMAGE is not used.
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


def build_vllm_serve_argv(
    weight_dir: Path | str,
    *,
    host: str = DEFAULT_VLLM_BIND_HOST,
    port: int = DEFAULT_VLLM_PORT,
    module: str = DEFAULT_VLLM_MODULE,
    extra: Sequence[str] = (),
) -> list[str]:
    """Build a configurable vLLM OpenAI-API server argv.

    Default shape::

        python -m vllm.entrypoints.openai.api_server --model <dir> --host 0.0.0.0 --port <port>

    Override ``module`` / ``extra`` (or pass a full argv to Host.launch_vllm_serve)
    when the image uses ``vllm serve`` instead.
    """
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


def harness_serve_config(
    serve_url: str | None,
    *,
    generation_id: str | None = None,
    harness_attached: bool = False,
) -> dict[str, object]:
    """Small harness ``start(config=…)`` fragment for the attached generation.

    Engines that speak NewAPI/Codex still use their own base-URL env today;
    this field is the Host→harness plumbing so a future engine (or wrapper)
    can prefer the local vLLM endpoint without rewriting every engine.

    When ``generation_id`` / ``harness_attached`` are set (Host.attach_harness),
    adapters persist them under ``.rsi/`` so Review can verify attach is not
    URL-only.
    """
    out: dict[str, object] = {}
    if serve_url:
        out["serve_url"] = str(serve_url)
    if generation_id:
        out["generation_id"] = str(generation_id)
        out["harness_generation"] = str(generation_id)
    if harness_attached:
        out["harness_attached"] = True
    return out


__all__ = [
    "DEFAULT_BASE_MODEL_SOURCE",
    "DEFAULT_DEPLOY_IMAGE",
    "EXAMPLE_BASE_MODEL_SOURCE",
    "EXAMPLE_DEPLOY_IMAGE",
    "resolve_base_model_source",
    "resolve_deploy_image",
    "DEFAULT_VLLM_BIND_HOST",
    "DEFAULT_VLLM_MODULE",
    "DEFAULT_VLLM_PORT",
    "UrlOpener",
    "build_vllm_serve_argv",
    "copy_model_tree",
    "harness_serve_config",
    "health_check_serve",
    "serve_url_for",
    "wait_serve_healthy",
    "worker_local_health_argv",
]
