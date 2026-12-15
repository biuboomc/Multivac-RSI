"""Every operation the Agent gate answers, named in one place.

The gate used to name its operations in two kinds of place: an ``if`` chain in
:mod:`multivac_rsi.agent_gate` for the ones it serves itself, and, for each family it
forwards by prefix (``loop.``, ``train.``, ``infer.``, ``layer.``, ``observation.``,
``action.``), a table in the module it forwards to. Nothing listed all of them, so
nothing could say whether a reader of the gate's records had a meaning for each.

Here they are listed once. The gate's dispatch and every forwarding module take
their names from this module, so an operation added anywhere has to be added here
first, and ``tests/test_gate_ops.py`` checks that each operation listed here has a
place on the ring or says it has none (:mod:`multivac_rsi.activity.gate_places`).

``gate.activity`` (the runner asking the gate how busy the Agent is) is not an
operation of the Agent and is not listed. A name the gate does not know is answered
with ``unknown op`` and needs no entry.

This module imports nothing from the platform, so any module may import it.
"""
from __future__ import annotations

#: Answered by the gate itself.
TOP = ("ping", "describe", "generation.status")
LEASE = ("lease.request", "lease.wait", "lease.state", "lease.exec", "lease.put", "lease.get", "lease.logs",
         "lease.release", "lease.entry", "lease.connect", "lease.ssh_grant", "lease.ssh_revoke",
         "lease.handover_stop")
#: The evaluation operations the gate serves (``_op_eval``).
EVAL = ("eval.task_view", "eval.submit_attempt", "eval.submit_reference", "eval.last_result", "eval.request_final",
        "eval.candidates", "eval.checkout", "eval.replicate",
        "eval.status", "eval.attempt_status", "eval.wait", "eval.cancel")
#: Served on the connection, before a request is dispatched: they hold the socket open as a tunnel.
CONNECTION = ("lease.ssh_tunnel", "layer.ssh_tunnel")
#: Refused to the Agent: the sealed evaluation is the Host's. ``heval.<anything>`` is refused too.
SEALED = ("heval", "eval.observe", "eval.score", "eval.final_submit")
SEALED_PREFIX = "heval."

#: Forwarded by prefix: the family, then the operation names the forwarded-to module answers.
LOOP = ("describe", "await", "turn_end")
TRAIN = ("describe", "evaluate", "submit", "status", "wait", "cancel", "abandon")
INFER = ("describe", "submit", "status", "wait")
#: A layer above the base run, and the base run (L0) of a stack; the gate forwards both under ``layer.``.
LAYER_UPPER = ("describe", "status", "history", "trajectory", "trace", "files", "read", "diff", "commit", "commit_loop",
               "commit_patch", "pass", "continue", "revert", "ssh_grant", "ssh_revoke", "await", "turn_end",
               # The one operation that reads **upward**: the projection of the
               # layer above this one (``see_upper``). Every other name here
               # acts on the run below.
               "upper",
               # The one operation that writes **upward**, and it does not
               # write: it offers the layer above an edit of its own activation,
               # which that layer commits or refuses (``configure_upper``).
               "propose",
               # And the answer to one, which the layer above gives: a proposal
               # from below is applied only when this operation accepts it.
               "answer_proposal")
LAYER_BASE = ("describe", "status", "turn_end", "resume")
OBSERVATION = ("status", "patch")
#: ``action.list`` is answered by the gate; the others go to the bound task action.
ACTION = ("submit", "execute", "status", "wait")
ACTION_GATE = ("action.list",)
#: Host-executed agent-defined proxy verification protocol (#7a).
VERIFY = ("register", "run", "list")
#: Host-managed persistent memory protocol (#9).
MEM = ("list", "read", "upsert", "supersede", "promote", "core")
#: Logical device discovery, inspection, managed dispatch, and state (docs/RFC_LOGICAL_DEVICES.md).
DEVICE = ("list", "describe", "call", "state")

FORWARDED = {
    "loop": LOOP,
    "train": TRAIN,
    "infer": INFER,
    "layer": tuple(dict.fromkeys(LAYER_UPPER + LAYER_BASE)),
    "observation": OBSERVATION,
    "action": ACTION,
    "verify": VERIFY,
    "mem": MEM,
    "device": DEVICE,
}


def is_sealed(op: str) -> bool:
    """Whether the gate refuses ``op`` to the Agent as a Host-only evaluation operation."""
    return op in SEALED or op.startswith(SEALED_PREFIX)


def every() -> tuple[str, ...]:
    """Every operation name, ``heval.*`` standing for the family the gate refuses by prefix."""
    names = list(TOP) + list(LEASE) + list(EVAL) + list(CONNECTION) + list(SEALED) + [SEALED_PREFIX + "*"]
    names += list(ACTION_GATE)
    for family, operations in FORWARDED.items():
        names += [family + "." + name for name in operations]
    return tuple(dict.fromkeys(names))


__all__ = ["ACTION", "ACTION_GATE", "CONNECTION", "DEVICE", "EVAL", "FORWARDED", "INFER", "LAYER_BASE", "LAYER_UPPER",
           "LEASE", "LOOP", "OBSERVATION", "SEALED", "SEALED_PREFIX", "TOP", "MEM", "TRAIN", "VERIFY", "every", "is_sealed"]
