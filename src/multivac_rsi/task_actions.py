"""Run-scoped, explicitly bound task actions; no benchmark or compute vendor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol
import re

from multivac_rsi import gate_ops

API_VERSION = "multivac_rsi.task_action.v1"
OPERATIONS = frozenset(gate_ops.ACTION)


class TaskActionError(RuntimeError):
    """A safe public error, without arbitrary backend exception text."""


@dataclass(frozen=True)
class TaskActionFailure:
    kind: str
    code: str
    retryable: bool = False

    def __post_init__(self):
        codes={'resource':'resource_unavailable','permission':'permission_denied','budget':'budget_exhausted',
            'infrastructure':'capability_unsupported','execution':'execution_failed','output':'invalid_output',
            'unknown':'unknown_failure'}
        if self.kind not in codes:
            raise ValueError('unsupported task action failure kind')
        if self.code not in {'resource_unavailable','permission_denied','budget_exhausted',
            'capability_unsupported','execution_failed','invalid_output','unknown_failure'}:
            raise ValueError('unsupported task action failure code')
        if codes[self.kind]!=self.code:
            raise ValueError('task action failure kind and code differ')
        if type(self.retryable) is not bool or self.retryable and self.code!='resource_unavailable':
            raise ValueError('only pre-execution resource unavailability can be retried')

    def agent_projection(self):
        return {'kind':self.kind,'code':self.code,'retryable':self.retryable}


class TaskActionPreExecutionError(TaskActionError):
    """Trusted executor certifies rejection before any execution side effect."""
    def __init__(self,failure:TaskActionFailure):
        if not isinstance(failure,TaskActionFailure):
            raise TypeError('pre-execution error requires a typed failure')
        self.failure=failure
        super().__init__(failure.code)


class TaskActionExecutionError(TaskActionError):
    """Trusted executor reports a typed failure after execution has started."""
    def __init__(self, failure: TaskActionFailure):
        if not isinstance(failure, TaskActionFailure) or failure.retryable:
            raise ValueError('execution failure requires a nonretryable typed failure')
        self.failure = failure
        super().__init__(failure.code)


@dataclass(frozen=True)
class TaskActionCapabilities:
    name: str
    operations: frozenset[str] = OPERATIONS
    api_version: str = API_VERSION
    resume_terminal: bool = False
    resume_running: bool = False
    cancel_running: bool = False
    retry_preexecution: bool = False

    def __post_init__(self):
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", self.name):
            raise ValueError("task action name must be a safe identifier")
        if self.api_version != API_VERSION or not self.operations or not self.operations <= OPERATIONS:
            raise ValueError("task action capabilities are unsupported")
        if any(type(getattr(self,name)) is not bool for name in
            ('resume_terminal','resume_running','cancel_running','retry_preexecution')):
            raise ValueError('task action capability flags must be boolean')

    def agent_projection(self):
        return {"name": self.name, "api_version": self.api_version,
                "operations": sorted(self.operations), "resume_terminal": self.resume_terminal,
                "resume_running": self.resume_running, "cancel_running": self.cancel_running,
                "retry_preexecution":self.retry_preexecution}


class TaskAction(Protocol):
    def capabilities(self) -> TaskActionCapabilities: ...
    def call(self, operation: str, payload: Mapping[str, object]) -> Mapping[str, object]: ...
    def close(self) -> None: ...


class TaskActionRegistry:
    """Selected handlers are private Host objects, never registered globally."""
    def __init__(self, actions: Mapping[str, TaskAction]):
        selected = dict(actions)
        for name, action in selected.items():
            caps = action.capabilities()
            if not isinstance(caps, TaskActionCapabilities) or caps.name != name:
                raise ValueError("task action binding differs from declared capability")
            if not callable(getattr(action, "call", None)) or not callable(getattr(action, "close", None)):
                raise TypeError("task action must implement call and close")
        self._actions = selected
        self._closed = False

    def describe(self):
        return {"api_version": API_VERSION,
                "actions": [action.capabilities().agent_projection() for _, action in sorted(self._actions.items())]}

    def call(self, name: str, operation: str, payload: Mapping[str, object]):
        if self._closed:
            raise TaskActionError("task action registry is closed")
        action = self._actions.get(name)
        if action is None:
            raise TaskActionError("task action is not configured")
        if operation not in action.capabilities().operations:
            raise TaskActionError("task action operation is unsupported")
        return action.call(operation, payload)

    def close(self):
        if self._closed:
            return
        self._closed = True
        failures = []
        for action in self._actions.values():
            try:
                action.close()
            except Exception as error:
                failures.append(error)
        if failures:
            raise TaskActionError("task action cleanup failed") from failures[0]
