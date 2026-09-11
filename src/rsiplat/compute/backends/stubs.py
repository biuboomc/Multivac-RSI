"""Adapter stubs: one per scheduler family from the compat-layer design.

Each class already declares realistic ``Capabilities`` (so gateway rejection
logic can be exercised without the real infrastructure) and documents, per
method, what the real implementation must do. Fill in the bodies; the
conformance suite in ``tests/conformance`` is the acceptance test.
"""

from __future__ import annotations

from typing import Iterator, Mapping

from rsiplat.compute.backend import (
    BackendState,
    Capabilities,
    DestroyReport,
    Handle,
    NetworkMode,
    ResolvedLease,
    SessionChannel,
)
from rsiplat.compute.lease import ExecResult, Usage


class _Stub:
    """Shared NotImplemented plumbing. Subclasses override ``capabilities`` and ``MAPPING``."""

    MAPPING: dict[str, str] = {}

    def _todo(self, method: str):
        hint = self.MAPPING.get(method, "")
        raise NotImplementedError(f"{type(self).__name__}.{method}: {hint}")

    def provision(self, req: ResolvedLease) -> Handle: self._todo("provision")
    def status(self, h: Handle) -> BackendState: self._todo("status")
    def exec(self, h: Handle, argv: list[str], env: Mapping[str, str], timeout_s: int) -> ExecResult: self._todo("exec")
    def copy_in(self, h: Handle, src: str, dst: str) -> None: self._todo("copy_in")
    def copy_out(self, h: Handle, src: str, dst: str) -> None: self._todo("copy_out")
    def logs(self, h: Handle, since: float | None = None) -> Iterator[str]: self._todo("logs")
    def usage(self, h: Handle) -> Usage: self._todo("usage")
    def destroy(self, h: Handle) -> DestroyReport: self._todo("destroy")
    def open_channel(self, h: Handle) -> SessionChannel: self._todo("open_channel")


class DockerSiblingBackend(_Stub):
    """Docker socket mounted into the orchestrator; one container per lease."""

    MAPPING = {
        "provision": "docker run -d --gpus '\"device=...\"' --network <none|rsi-egress> --cap-drop ALL "
                     "--security-opt no-new-privileges --read-only (+tmpfs /tmp) -v <ro mounts>:ro -e <policy.env> "
                     "--memory <mem_gb>g --cpus <cpu> <image> sleep infinity; whitelist via a proxy sidecar on rsi-egress",
        "status": "docker inspect -f '{{.State.Status}}' -> created/running/exited/removing -> BackendState",
        "exec": "docker exec -e ... <cid> argv  with timeout; kill exec pid on timeout",
        "copy_in": "docker cp src <cid>:dst",
        "copy_out": "docker cp <cid>:src dst",
        "logs": "docker logs --since <ts> <cid>",
        "usage": "docker stats --no-stream + nvidia-smi --query-compute-apps inside; gpu_idle from utilisation samples",
        "destroy": "docker rm -f <cid>; return usage snapshot",
        "open_channel": "persistent `docker exec -i <cid> sh` pipe, or one docker exec per run()",
    }

    def __init__(self, gpu_types: frozenset[str] = frozenset({"A100-80G"}), max_gpu: int = 8):
        self._gpu_types = gpu_types
        self._max_gpu = max_gpu

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="docker-sibling", max_gpu_per_lease=self._max_gpu, gpu_types=self._gpu_types,
            network_modes=frozenset({NetworkMode.NONE, NetworkMode.WHITELIST, NetworkMode.OPEN}),
            read_only_mounts=True, read_write_mounts=True, env_injection=True, sessions=True, exclusive=True,
            measures_gpu_time=True, measures_gpu_idle=True, may_queue=False, may_preempt=False, supports_pools=True,
        )


class ApptainerSlurmBackend(_Stub):
    """Apptainer/Singularity image launched through sbatch/srun on a Slurm cluster."""

    MAPPING = {
        "provision": "sbatch --gres=gpu:<type>:<n> --cpus-per-task --mem --time=<timeout> --partition=<pool> "
                     "wrapper.sh that runs `apptainer instance start --cleanenv --contain --no-home --net --network none "
                     "-B <ro>:ro <image> <inst>` and then `sleep`; return job id",
        "status": "squeue/sacct: PENDING -> PENDING, RUNNING -> RUNNING, COMPLETED/CANCELLED -> EXITED, PREEMPTED -> PREEMPTED",
        "exec": "srun --jobid=<id> --overlap apptainer exec instance://<inst> argv (env via --env-file from policy.env)",
        "copy_in": "shared FS: cp into the job's scratch dir bound at /job; else sbcast",
        "copy_out": "shared FS: cp from the job's scratch dir",
        "logs": "tail the sbatch --output file",
        "usage": "sacct -j <id> --format=Elapsed,AllocTRES,MaxRSS; gpu_idle_s: None unless DCGM exporter is available",
        "destroy": "scancel <id>; read final sacct",
        "open_channel": "srun --pty is NOT used; one `srun --overlap apptainer exec` per run() keeps every command in the ledger",
    }

    def __init__(self, gpu_types: frozenset[str] = frozenset({"A800-80G"}), max_gpu: int = 8):
        self._gpu_types = gpu_types
        self._max_gpu = max_gpu

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="apptainer-slurm", max_gpu_per_lease=self._max_gpu, gpu_types=self._gpu_types,
            network_modes=frozenset({NetworkMode.NONE, NetworkMode.OPEN}),   # whitelist requires cluster-side proxy
            read_only_mounts=True, read_write_mounts=True, env_injection=True, sessions=True, exclusive=True,
            measures_gpu_time=True, measures_gpu_idle=False, may_queue=True, may_preempt=True, supports_pools=True,
            notes="queue time can be long; the gateway does not bill it",
        )


class RjobRlaunchBackend(_Stub):
    """PJLab-style rjob / rlaunch pods."""

    MAPPING = {
        "provision": "rjob submit --gpu <n> --cpu --memory --image <registry image> --mount <ro> -- sleep infinity; "
                     "or rlaunch for interactive workers; return job/replica name",
        "status": "rjob get <name> -> Pending/Running/Succeeded/Failed",
        "exec": "rjob exec <replica> -- argv  (or ssh to replica via adapter-held ephemeral key; never exposed)",
        "copy_in": "GPFS staging dir mounted rw into the pod at /job",
        "copy_out": "read from the same GPFS staging dir",
        "logs": "rjob logs <name>",
        "usage": "pod metrics API; gpu_idle_s via nvidia-smi sampling inside the pod",
        "destroy": "rjob delete <name>",
        "open_channel": "ssh via bastion with per-lease key generated in provision(); channel.run == one ssh command",
    }

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="rjob-rlaunch", max_gpu_per_lease=8, gpu_types=frozenset({"A100-80G", "H800"}),
            network_modes=frozenset({NetworkMode.WHITELIST, NetworkMode.OPEN}),  # no true 'none' at pod level
            read_only_mounts=True, read_write_mounts=True, env_injection=True, sessions=True, exclusive=True,
            measures_gpu_time=True, measures_gpu_idle=True, may_queue=True, may_preempt=True, supports_pools=True,
        )


class KubernetesBackend(_Stub):
    """Plain k8s Pods with NetworkPolicy for egress control."""

    MAPPING = {
        "provision": "create Pod (resources.limits nvidia.com/gpu=n, runtimeClassName=gvisor optional) + NetworkPolicy "
                     "(deny-all or egress-to-proxy) + ConfigMap/Secret for policy.env; return namespace/pod",
        "status": "pod.status.phase Pending/Running/Succeeded/Failed; Evicted -> PREEMPTED",
        "exec": "kubectl exec / stream API with timeout",
        "copy_in": "kubectl cp or tar over exec stream",
        "copy_out": "kubectl cp",
        "logs": "pod logs --since-time",
        "usage": "metrics-server / DCGM",
        "destroy": "delete pod + policy; keep events for the ledger",
        "open_channel": "exec stream; one exec per run()",
    }

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="k8s", max_gpu_per_lease=8, gpu_types=frozenset(),
            network_modes=frozenset({NetworkMode.NONE, NetworkMode.WHITELIST, NetworkMode.OPEN}),
            read_only_mounts=True, read_write_mounts=True, env_injection=True, sessions=True, exclusive=True,
            measures_gpu_time=True, measures_gpu_idle=True, may_queue=True, may_preempt=True, supports_pools=True,
        )


class HarborSandboxBackend(_Stub):
    """Cloud sandboxes (E2B / Modal / Daytona) via the Harbor environment abstraction."""

    MAPPING = {
        "provision": "harbor env start --image ... ; GPU availability provider-specific",
        "status": "provider sandbox status",
        "exec": "sandbox.commands.run(argv, timeout)",
        "copy_in": "sandbox.files.write / upload",
        "copy_out": "sandbox.files.read (upload-only providers must be declared: read_write_mounts=False)",
        "logs": "provider log stream",
        "usage": "provider billing API (often only wall time) -> gpu_s None",
        "destroy": "sandbox.kill()",
        "open_channel": "sandbox.commands.run per call",
    }

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="harbor-cloud", max_gpu_per_lease=1, gpu_types=frozenset({"A10G", "A100-40G"}),
            network_modes=frozenset({NetworkMode.OPEN, NetworkMode.WHITELIST}),
            read_only_mounts=False, read_write_mounts=False, env_injection=True, sessions=True,
            exclusive=False,  # cannot guarantee no co-tenancy -> exclusive=True leases are rejected
            measures_gpu_time=False, measures_gpu_idle=False, may_queue=True, may_preempt=True,
        )


class TrainingApiBackend(_Stub):
    """Tinker-like remote training API: no container at all; TRAIN role only.

    ``provision`` creates a training client bound to ``spec.image`` (= base model
    id). ``exec`` accepts a small verb set (``["train", recipe.json]``,
    ``["sample", prompts.jsonl]``) instead of a shell. ``copy_in`` uploads data;
    ``copy_out`` downloads sampler outputs / LoRA weights. Sessions are not
    offered, GPUs are not counted (``gpu_s`` None), so the ledger records
    ``held_s`` and the API's own cost field in ``Usage`` extension.
    """

    MAPPING = {
        "provision": "client = ServiceClient().create_lora_training_client(base_model=spec.image, rank=...)",
        "status": "always RUNNING once created; EXITED after final save",
        "exec": "dispatch on argv[0]: train | sample | save; anything else -> exit 126",
        "copy_in": "upload dataset to API-side storage",
        "copy_out": "download checkpoint / samples",
        "logs": "training job event stream",
        "usage": "API-reported tokens / cost; gpu_s None",
        "destroy": "delete remote resources",
    }

    def capabilities(self) -> Capabilities:
        return Capabilities(
            name="training-api", max_gpu_per_lease=0, gpu_types=frozenset(),
            network_modes=frozenset({NetworkMode.NONE}),  # nothing the agent runs has network; the API is host-side
            read_only_mounts=False, read_write_mounts=False, env_injection=False, sessions=False, exclusive=True,
            measures_gpu_time=False, measures_gpu_idle=False, may_queue=True, may_preempt=False,
            notes="TRAIN/INFER roles only; ask for gpu=0 and let the API pick",
        )
