"""ComputeClient: the *only* compute interface the agent sees.

Uniform across every backend. There is intentionally nothing here about
containers, nodes, queues, ssh, or credentials. The agent asks for a
``LeaseSpec`` and gets back an opaque ``LeaseId``.

    lease = compute.request(LeaseSpec(role=Role.TRAIN, gpu=1, image=..., timeout_s=3600))
    compute.wait(lease)
    compute.put(lease, data_ref, "/job/data.jsonl")
    res = compute.exec(lease, ["python", "train.py"], timeout_s=3000)
    ckpt = compute.get(lease, "/job/ckpt")
    receipt = compute.release(lease)

For WORKER leases (when the Task Spec allows ``compute_mode=interactive_worker``):

    with compute.session(lease) as sh:
        sh.run("pip install -e .")
        sh.run("python train.py --epochs 1")
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping

from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.compute.gateway import PolicyGateway, _validated_env_names
from multivac_rsi.compute.lease import (
    ExecResult,
    LeaseId,
    LeaseReceipt,
    LeaseSpec,
    LeaseState,
    MachineEntry,
    Requester,
)
from multivac_rsi.compute.session import Session


class ComputeClient:
    def __init__(self, gateway: PolicyGateway, requester: Requester = Requester.AGENT):
        self._gw = gateway
        self._requester = requester

    # ---- lifecycle -------------------------------------------------------
    def request(self, spec: LeaseSpec) -> LeaseId:
        """Ask for compute. Raises ``LeaseRejected`` (policy/capability/budget/quota) or
        ``BackendError`` (infra). Never blocks on provisioning; call ``wait``."""
        return self._gw.request(spec, self._requester)

    def request_observed(self,spec,observer):
        """Trusted service evidence hook; never serialized as an Agent RPC."""
        return self._gw.request(spec,self._requester,admission_observer=observer)

    def for_operation(self,kind,identifier,manifest_sha256,authority_sha256):
        """Trusted Host evidence binding; does not mint Agent service access.

        Host resources already use Host authorization. Their operation owner
        is recorded by the admission/execution observer in the shared ledger.
        Agent service clients delegate their opaque scope in ServiceComputeClient.
        """
        from multivac_rsi.compute.lease import LeaseRejected
        if self._requester is not Requester.HOST:
            raise LeaseRejected('Host operation evidence binding is Host-only','authz')
        return self

    def begin_observed_execution(self,lease,request_id,argv,timeout_s,env,observer):
        return self._gw.begin_execution(lease,request_id,argv,timeout_s,env,requester=self._requester,execution_observer=observer)

    def prepare_workspace_restore(self,workspace: Path,role: Role) -> None:
        """Host-only, one-shot retained workspace binding for the next runtime lease."""
        self._gw.prepare_workspace_restore(workspace,role,requester=self._requester)

    def wait(self, lease: LeaseId, until: str = "READY", timeout_s: float = 3600) -> LeaseState:
        """``until`` is ``"READY"`` (usable) or ``"DONE"`` (unit exited on its own)."""
        return self._gw.wait(lease, until, timeout_s, requester=self._requester)

    def lease_readiness_timeout_s(self, lease: LeaseId) -> float:
        """Configured readiness window (placement + provisioning) for ``lease``."""
        return self._gw.lease_readiness_timeout_s(lease, requester=self._requester)

    def release(self, lease: LeaseId) -> LeaseReceipt:
        return self._gw.release(lease, requester=self._requester)

    def request_ready(self, spec: LeaseSpec, timeout_s: float = 3600, *, retries: int | None = None) -> LeaseId:
        """``request`` + ``wait(READY)``; a lease that fails before READY is replaced.

        See :meth:`multivac_rsi.compute.gateway.PolicyGateway.request_ready`. Raises
        ``LeaseNotReady`` once the configured fresh leases have failed too.
        """
        return self._gw.request_ready(spec, self._requester, timeout_s=timeout_s, retries=retries)

    def state(self, lease: LeaseId) -> LeaseState:
        """Refresh status; an observation error retains the original lease."""
        return self._gw.state(lease, requester=self._requester)

    def peek_backend(self, lease: LeaseId):
        """The backend's own reading of the lease's unit; changes nothing (E.2)."""
        return self._gw.peek_backend(lease, requester=self._requester)

    # ---- I/O ---------------------------------------------------------------
    def put(self, lease: LeaseId, src: ArtifactRef | str | Path, dst: str) -> None:
        """Copy an artifact (or a file from the agent workspace) into the unit."""
        self._gw.put(lease, src, dst, requester=self._requester)

    def exec(self, lease: LeaseId, argv: list[str], timeout_s: int, env: Mapping[str, str] | None = None,
             *, inactivity_timeout_s: int = 0) -> ExecResult:
        """Run one command. Agent-supplied ``env`` cannot override policy-injected keys.

        ``inactivity_timeout_s`` is the per-execution progress deadline; see
        :meth:`multivac_rsi.compute.backend.ComputeBackend.exec`. It is 0 for every
        caller that does not ask, and the gateway refuses it on a backend that
        does not declare ``exec_inactivity_bound``.
        """
        return self._gw.exec(lease, list(argv), timeout_s, env, requester=self._requester,
                             inactivity_timeout_s=inactivity_timeout_s)

    def require_tracked_execution(self):
        return self._gw.require_tracked_execution()

    def execution_poll_delay(self,lease,requested):
        return self._gw.execution_poll_delay(lease,requested,requester=self._requester)

    def begin_execution(self,lease,request_id,argv,timeout_s,env=None):
        return self._gw.begin_execution(lease,request_id,list(argv),timeout_s,env,requester=self._requester)

    def observe_execution(self,lease,request_id):
        return self._gw.observe_execution(lease,request_id,requester=self._requester)

    def cancel_execution(self,lease,request_id):
        return self._gw.cancel_execution(lease,request_id,requester=self._requester)

    def execution_checkpoint(self,lease):
        """Trusted Host retention; never exposed through AgentGate."""
        return self._gw.execution_checkpoint(lease,requester=self._requester)

    def retained_lease_checkpoint(self,lease):
        return self._gw.retained_lease_checkpoint(lease,requester=self._requester)

    def restore_retained_lease(self,snapshot):
        return self._gw.restore_retained_lease(snapshot,requester=self._requester)

    def retained_lease_ids(self):
        return self._gw.retained_lease_ids(requester=self._requester)

    def restore_persisted_lease(self,lease):
        return self._gw.restore_persisted_lease(lease,requester=self._requester)

    def logs(self, lease: LeaseId, since: float | None = None) -> Iterator[str]:
        return self._gw.logs(lease, since, requester=self._requester)

    def get(self, lease: LeaseId, src: str, *, share: bool = True, seal: bool = False) -> ArtifactRef:
        """Pull a file/dir out of the unit into the artifact store; returns a hashed ref."""
        if not share or seal:
            return self._gw.get(lease, src, requester=self._requester, share=share, seal=seal)
        return self._gw.get(lease, src, requester=self._requester)

    # ---- interactive worker -----------------------------------------------
    def machine_entry(self, lease: LeaseId) -> MachineEntry:
        """Public machine entry (host/port/user/protocol). Never includes keys."""
        return self._gw.machine_entry(lease, requester=self._requester)

    def host_mount_path(self, lease: LeaseId) -> Path:
        """Trusted evaluator IPC mount; never available to an Agent client."""
        return self._gw.host_mount_path(lease, requester=self._requester)

    def agent_mount_path(self, lease: LeaseId) -> str:
        """Host setup's public side of the backend-owned workspace mapping."""
        return self._gw.agent_mount_path(lease, requester=self._requester)

    def device_capabilities(self) -> frozenset[str]:
        """Backend-declared capabilities of this compute device (see ``scp_profile.declared_capability``)."""
        return self._gw.device_capabilities()

    def credential_env_names(self) -> tuple[str, ...]:
        """Return deployment-specific credential env var names declared by the compute backend."""
        hook = getattr(self._gw, "credential_env_names", None)
        if hook is None:
            return ()
        if not callable(hook):
            raise TypeError("gateway credential_env_names must be callable")
        return _validated_env_names(hook())

    def env_out_of_band(self) -> bool:
        """Whether this backend's ``exec`` keeps its environment out of the unit's command line."""
        return self._gw.backend_env_out_of_band()

    def call_device_capability(self, lease: LeaseId, capability_id: str, **arguments) -> dict:
        """Host-only: one backend-declared capability on this lease's unit."""
        return self._gw.call_device_capability(lease, capability_id, arguments, requester=self._requester)

    def connect_exec(self, lease: LeaseId, argv: list[str], timeout_s: int = 60) -> ExecResult:
        """One-shot command through the Host connect proxy (no SSH keys)."""
        return self._gw.connect_exec(lease, argv, timeout_s, requester=self._requester)

    def sandbox_host_path(self, path: str | Path, *, op: str = "path") -> Path:
        """Resolve a host path; agent callers must stay under the gateway sandbox."""
        return self._gw._ensure_sandboxed_host_path(path, self._requester, op=op)

    def install_platform_runtime(self, lease: LeaseId, archive: str, digest: str, destination: str) -> ExecResult | None:
        """Host initialization only; never exposed by AgentGate."""
        return self._gw.install_platform_runtime(lease,archive,digest,destination,requester=self._requester)

    def ssh_grant(self, lease: LeaseId, public_key: str) -> dict:
        """Authorize the caller's own public key for direct ssh (``Policy.direct_ssh``)."""
        return self._gw.ssh_grant(lease, public_key, requester=self._requester)

    def ssh_revoke(self, lease: LeaseId, grant_id: str) -> None:
        self._gw.ssh_revoke(lease, grant_id, requester=self._requester)

    def open_session(self, lease: LeaseId, default_timeout_s: int = 3600) -> Session:
        return self._gw.open_session(lease, default_timeout_s, requester=self._requester)

    @contextmanager
    def session(self, lease: LeaseId, default_timeout_s: int = 3600) -> Iterator[Session]:
        s = self.open_session(lease, default_timeout_s)
        try:
            yield s
        finally:
            s.close()

    @contextmanager
    def lease(self, spec: LeaseSpec, wait_timeout_s: float = 3600) -> Iterator[LeaseId]:
        """request + wait(READY) + release, as a context manager."""
        lid = self.request(spec)
        try:
            st = self.wait(lid, "READY", wait_timeout_s)
            if st not in (LeaseState.READY, LeaseState.RUNNING):
                raise RuntimeError(f"lease {lid} did not become READY: {st.value}")
            yield lid
        finally:
            self.release(lid)
