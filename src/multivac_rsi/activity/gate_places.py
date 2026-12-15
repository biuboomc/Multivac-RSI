"""Which of the three blocks a gate operation is, by definition -- for every operation the gate answers.

A gate row records an operation the Agent asked the platform for (``gate_audit.jsonl``). Which block of the
loop that operation belongs to is not a guess about a command line: it follows from what the operation is.
So a gate row's place is ``how_known: "defined"`` -- drawn solid, because the call itself was recorded; only
its block is assigned by the definition here. It is not ``recorded``: a run with no configured loop has no
recorded place.

Two sources, never both for one operation:

* :data:`COPIED` -- the operation is a platform command the frozen rule table
  :data:`multivac_rsi.activity.block_rules.PLATFORM` already places. The block is read from that table at
  run time, never written down again here. ``tests/test_gate_places.py`` checks each pairing by running the
  command through the platform CLI's own parser and catching the operation it would send.
* :data:`DEFINED` -- the operations that table does not name, each with its block and the reason.

Every operation in :mod:`multivac_rsi.gate_ops` is in exactly one of :data:`COPIED`, :data:`DEFINED` or
:data:`NO_PLACE` (the test enumerates the operations from :mod:`multivac_rsi.gate_ops`, never from this file).
When unsure, an operation has no place: this table does not say more than is known.
"""
from __future__ import annotations

from multivac_rsi.activity.block_rules import CHANGE, EXPERIMENT, OBSERVE, PLATFORM, SKIP

#: Answered by the rules on the Agent's own tool call, not here (``lease exec``: by its inner command).
BY_COMMAND = "by_command"
#: Refused to the Agent by the gate (Host-only); a refused call did nothing, so it has no block.
REFUSED = "refused"

#: Gate operation -> the platform command (CLI words) in ``block_rules.PLATFORM`` that it is.
COPIED: dict[str, tuple[str, str]] = {
    "eval.submit_attempt": ("eval", "submit-attempt"),
    "eval.submit_reference": ("eval", "submit-reference"),
    "eval.request_final": ("eval", "request-final"),
    "train.evaluate": ("train", "evaluate"),
    "lease.request": ("lease", "request"),
    "eval.wait": ("eval", "wait"),
    "eval.last_result": ("eval", "last-result"),
    "eval.candidates": ("eval", "candidates"),
    "eval.checkout": ("eval", "checkout"),
    "eval.replicate": ("eval", "replicate"),
    "eval.status": ("eval", "status"),
    "eval.attempt_status": ("eval", "attempt-status"),
    "eval.task_view": ("eval", "task-view"),
    "train.wait": ("train", "wait"),
    "train.status": ("train", "status"),
    "train.describe": ("train", "describe"),
    "infer.wait": ("infer", "wait"),
    "lease.wait": ("lease", "wait"),
    "layer.read": ("layer", "read"),
    "layer.trajectory": ("layer", "trajectory"),
    "layer.status": ("layer", "status"),
    "layer.files": ("layer", "files"),
    "layer.trace": ("layer", "trace"),
    "layer.history": ("layer", "history"),
    "action.list": ("action", "list"),
    "layer.commit": ("layer", "commit"),
    "layer.commit_loop": ("layer", "commit-loop"),
    "lease.release": ("lease", "release"),
}

#: Gate operation -> (block, why), for operations ``block_rules.PLATFORM`` does not name.
DEFINED: dict[str, tuple[str, str]] = {
    "train.submit": (EXPERIMENT, "starts a training run, as PLATFORM's train start (a command the CLI no longer has)"),
    "infer.submit": (EXPERIMENT, "starts an inference run, as PLATFORM's infer start (a command the CLI no longer has)"),
    "action.submit": (EXPERIMENT, "starts a run of the task's bound action"),
    "action.execute": (EXPERIMENT, "runs the task's bound action"),
    "infer.status": (OBSERVE, "reads the state of a run already started, as train status"),
    "infer.describe": (OBSERVE, "reads what inference offers, as train describe"),
    "action.status": (OBSERVE, "reads the state of an action already started"),
    "action.wait": (OBSERVE, "waits for an action already started, as eval wait"),
    "observation.status": (OBSERVE, "reads the run's observation channels"),
    "lease.logs": (OBSERVE, "reads a lease's output, as the frozen TOOLS['job_output']"),
    "lease.state": (OBSERVE, "reads a lease's state; PLATFORM names it lease status, a command the CLI does not have"),
    "layer.diff": (OBSERVE, "reads a diff between two completed rounds of the layer below, as layer files"),
    "layer.upper": (OBSERVE, "reads a projection of the layer above this one, as layer status reads the "
                             "run below; see_upper decides whether there is one to read"),
    "layer.propose": (CHANGE, "offers the layer above an edit of its own activation; it changes "
                              "nothing by itself -- that layer commits or refuses it -- but it is "
                              "placed by what it asks for, as a commit is"),
    "layer.answer_proposal": (CHANGE, "accepts or refuses an edit the layer below proposed of this "
                                      "layer's own activation; an acceptance changes what this run "
                                      "walks at its next boundary"),
    "layer.commit_patch": (CHANGE, "changes what the layer below runs, as layer commit"),
    "layer.revert": (CHANGE, "changes what the layer below runs back, as layer commit"),
    "lease.exec": (BY_COMMAND, "by its inner command, as PLATFORM's own note says; the rules place the Agent's call"),
    "eval.observe": (REFUSED, "Host-only: the gate refuses it to the Agent"),
    "eval.score": (REFUSED, "Host-only: the gate refuses it to the Agent"),
    "eval.final_submit": (REFUSED, "Host-only: the gate refuses it to the Agent"),
    "heval": (REFUSED, "Host-only: the gate refuses it to the Agent"),
    "heval.*": (REFUSED, "Host-only: the gate refuses every heval. operation to the Agent"),
    "verify.register": (CHANGE, "registers an agent-defined proxy verifier with Host"),
    "verify.run": (EXPERIMENT, "runs an agent-defined proxy verifier inside a Host-isolated lease"),
    "verify.list": (OBSERVE, "lists registered agent-defined proxy verifiers"),
    "mem.list": (OBSERVE, "lists active persistent memory entries within byte cap"),
    "mem.read": (OBSERVE, "reads a persistent memory entry within byte cap"),
    "mem.core": (OBSERVE, "reads the compact core memory index for restart/compaction recovery"),
    "mem.upsert": (CHANGE, "creates or updates an atomic persistent memory entry"),
    "mem.supersede": (CHANGE, "marks an obsolete memory entry superseded out of active view"),
    "mem.promote": (CHANGE, "promotes an evidence-backed memory entry to a broader scope"),
    "device.list": (OBSERVE, "lists logical devices visible to the caller"),
    "device.describe": (OBSERVE, "reads the authorized capability view of a bound logical device"),
    "device.state": (OBSERVE, "reads restricted status of a bound logical device or operation"),
}

#: Gate operations with no block, and why.
NO_PLACE: dict[str, str] = {
    "ping": "a liveness check",
    "describe": "reads the gate's own description",
    "generation.status": "reads which generation this is",
    "lease.put": "moves a file", "lease.get": "moves a file",
    "lease.entry": "opens a way in", "lease.connect": "opens a connection",
    "lease.ssh_grant": "opens a connection", "lease.ssh_revoke": "closes a connection",
    "lease.ssh_tunnel": "a connection", "lease.handover_stop": "a hand-over",
    "eval.cancel": "PLATFORM's own note: unknown",
    "loop.describe": "reads the loop's description", "loop.await": "waits for an activation",
    "loop.turn_end": "a hand-over at the end of a turn",
    "layer.describe": "reads the layer's description", "layer.pass": "a hand-off; PLATFORM's own note: unknown",
    "layer.continue": "an answer to an idle report: a message for the lower Agent that changes nothing, as layer pass",
    "layer.ssh_grant": "opens a connection; PLATFORM's own note: layer ssh unknown",
    "layer.ssh_revoke": "closes a connection", "layer.ssh_tunnel": "a connection",
    "layer.await": "waits for an activation", "layer.turn_end": "a hand-over at the end of a turn",
    "layer.resume": "a hand-over to the next round",
    "observation.patch": ("changes what this run records, not what the Agent improves; "
                          "the ring's change block means the latter"),
    "train.cancel": "cancels a queued or provisioning training job before execution begins",
    "train.abandon": "releases a retained training candidate slot when no longer pursued",
    "device.call": "executes a bound logical device capability whose block depends on the capability family",
}

#: The label a view shows beside a defined place.
LABEL = "platform operation · by definition"


def key(op: str) -> str:
    """The entry ``op`` is filed under: ``heval.<x>`` under ``heval.*``."""
    return "heval.*" if op.startswith("heval.") else op


def block(op: str) -> str | None:
    """The block of gate operation ``op`` by definition: observe, change or experiment, else None.

    None for an operation with no place, one whose place the rules give (``lease.exec``), one the gate
    refuses, a ``skip`` in the frozen table, and a name this table does not know.
    """
    op = key(op)
    if op in COPIED:
        found = PLATFORM.get(COPIED[op])
    elif op in DEFINED:
        found = DEFINED[op][0]
    else:
        return None
    return found if found in (OBSERVE, CHANGE, EXPERIMENT) else None


def refused(op: str) -> bool:
    """Whether the gate refuses ``op`` to the Agent, so its row is a refusal, not a failure."""
    entry = DEFINED.get(key(op))
    return entry is not None and entry[0] == REFUSED


__all__ = ["BY_COMMAND", "COPIED", "DEFINED", "LABEL", "NO_PLACE", "REFUSED", "SKIP", "block", "key", "refused"]
