"""Host assembly: wire Task Spec + backend into a run and hand the agent its context.

``Host`` owns every host-side object (gateway, ledger, budget, archive,
feedback channel, artifact store). The outer loop (hidden eval, judge,
regression monitor, supervisor) operates on ``Host``; the improver only ever
receives ``host.agent_context()``.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from rsiplat.agent import AgentContext, LLMClient
from rsiplat.archive import Archive, ArchiveClient
from rsiplat.artifacts import ArtifactStore
from rsiplat.budget import Budget, Ledger
from rsiplat.compute.backend import ComputeBackend
from rsiplat.compute.client import ComputeClient
from rsiplat.compute.gateway import PolicyGateway, SecretStore
from rsiplat.compute.lease import Requester
from rsiplat.feedback import FeedbackChannel
from rsiplat.services import ArtifactClient, EnvService, InferService, TrainService
from rsiplat.spec import TaskSpec
from rsiplat.verify import VerifyService


@dataclass
class Host:
    task: TaskSpec
    backend: ComputeBackend
    run_dir: Path
    ledger: Ledger
    budget: Budget
    artifacts: ArtifactStore
    gateway: PolicyGateway
    archive: Archive
    feedback: FeedbackChannel
    workspace: Path
    llm: LLMClient | None = None
    _ctx: AgentContext | None = field(default=None, repr=False)

    @classmethod
    def create(cls, task: TaskSpec, backend: ComputeBackend, run_dir: str | Path,
               secrets: Mapping[str, str] | None = None, llm: LLMClient | None = None) -> "Host":
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        task.save(run_dir / "task_spec.json")
        ledger = Ledger(run_dir / "ledger.jsonl")
        budget = Budget(task.budget, ledger)
        artifacts = ArtifactStore(run_dir / "artifacts")
        gateway = PolicyGateway(task, backend, budget, artifacts, SecretStore(secrets), run_dir / "scratch")
        archive = Archive(ledger, run_dir / "archive.jsonl")
        feedback = FeedbackChannel(task.feedback)
        workspace = run_dir / "workspace"
        workspace.mkdir(exist_ok=True)
        return cls(task=task, backend=backend, run_dir=run_dir, ledger=ledger, budget=budget, artifacts=artifacts,
                   gateway=gateway, archive=archive, feedback=feedback, workspace=workspace, llm=llm)

    # ---- agent side ---------------------------------------------------------
    def agent_context(self) -> AgentContext:
        if self._ctx is None:
            compute = ComputeClient(self.gateway, Requester.AGENT)
            self._ctx = AgentContext(
                task=self.task.agent_view(),
                compute=compute,
                artifacts=ArtifactClient(self.artifacts, self.workspace),
                archive=ArchiveClient(self.archive, self.task.feedback),
                verify=VerifyService(compute, self.artifacts, self.task, self.ledger),
                train=TrainService(compute, self.artifacts, self.task),
                infer=InferService(compute, self.task),
                env=EnvService(compute, self.artifacts, self.task),
                feedback=self.feedback.view(),
                budget=self.budget.view(),
                workspace=self.workspace,
                llm=AgentContext.wrap_llm(self.llm, self.budget),
                _budget_host=self.budget,
            )
        return self._ctx

    # ---- host side helpers --------------------------------------------------
    def host_compute(self) -> ComputeClient:
        """Ungated client for outer-loop components (heval, judge)."""
        return ComputeClient(self.gateway, Requester.HOST)

    def close(self) -> None:
        self.gateway.shutdown()

    def wipe(self) -> None:
        self.close()
        shutil.rmtree(self.run_dir, ignore_errors=True)
