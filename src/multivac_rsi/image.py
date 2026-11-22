"""Optional image-build and child-container capability.

This is an agent-facing convenience wrapper, not a requirement of the RSI
kernel.  A compatibility layer may expose it only when an isolated builder or
runtime is available.  It never mounts the host Docker socket.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from multivac_rsi.compute.lease import ExecResult
from multivac_rsi.workcontainer import WorkContainer


@dataclass(frozen=True)
class ImageRef:
    uri: str
    digest: str | None = None

    @property
    def immutable_uri(self) -> str:
        return self.digest or self.uri


@dataclass(frozen=True)
class ImageBuildRequest:
    context: str = "/workspace/image"
    dockerfile: str = "Dockerfile"
    tag: str = "rsi-local:latest"
    push: bool = False


class DockerRuntime:
    """Run Docker CLI inside an isolated work container.

    The image used for the work container must provide a daemon or a
    rootless builder.  The wrapper deliberately supplies no host paths or
    credentials; registry authentication is an adapter-side concern.
    """

    def __init__(self, work: WorkContainer):
        self._work = work

    def build(self, request: ImageBuildRequest) -> ImageRef:
        argv = ["docker", "build", "-f", request.dockerfile, "-t", request.tag, request.context]
        result = self._work.exec(argv)
        if not result.ok:
            raise RuntimeError(result.stderr or f"docker build failed: {result.exit_code}")
        inspect = self._work.exec(["docker", "image", "inspect", request.tag, "--format", "{{index .RepoDigests 0}}"])
        digest = inspect.stdout.strip() if inspect.ok and inspect.stdout.strip() else None
        if request.push:
            pushed = self._work.exec(["docker", "push", request.tag])
            if not pushed.ok:
                raise RuntimeError(pushed.stderr or f"docker push failed: {pushed.exit_code}")
        return ImageRef(request.tag, digest)

    def run(self, image: ImageRef | str, argv: Sequence[str], *, timeout_s: int = 3600) -> ExecResult:
        uri = image.immutable_uri if isinstance(image, ImageRef) else image
        # No host bind mounts.  Network is disabled by default; an adapter may
        # expose a separate, policy-checked runtime for a different mode.
        return self._work.exec(["docker", "run", "--rm", "--network=none", uri, *argv], timeout_s=timeout_s)


__all__ = ["DockerRuntime", "ImageBuildRequest", "ImageRef"]
