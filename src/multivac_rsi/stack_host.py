"""Growing and shrinking a running stack: ``insert_layer`` / ``remove_layer`` (design §3.4).

A stack's root is the process every edit runs in. In ``legacy`` mode
(root-is-top, the default and what every configuration before this one
selects) the root is the top layer, with an Agent; in ``platform`` mode it
is the **stack host**: a root without an Agent above the top layer, so the
stack can grow at its top. Either way an edit changes the root's own lower
run -- the one run whose boundary the root holds -- and :class:`StackTree`
(``multivac_rsi.loop_operations.stack``) has already checked it.

Ownership is flat: the root starts every layer it inserts, from the run
configuration's declared ``stack.layer_template`` and nothing else, and
:class:`FlatOwnership` routes a child id to the service that started it.
Driving moves by the step-4 lease:

* **insert** -- the new layer is started with ``adopt_lower`` naming the
  root's current lower run and a driver token the root drew for it; the root
  hands that run's lease to the token while its boundary is still held, and
  from then on the root drives the new layer instead. The run below sees one
  longer hold and no restart. Until the new layer is up, the root keeps the
  lent lease alive with the token it drew (``_Bridge``), because a layer
  whose Agent worker is still provisioning cannot heartbeat yet.
* **remove** -- the removed layer's lower run is one the root started, so the
  root reclaims its lease as owner (``layer_reclaim``, refused unless that run
  holds at a boundary), stops the removed layer through its owner -- itself --
  and drives the run below again.

The root's own cycle is recompiled from the new tree, versioned in its
``loop/structures`` chain as a ``stack_edit``, and levels and origin are
recomputed and journalled, so ``accepted: top`` reads the new top.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.child_runs import ChildControlClient, ChildRunError

#: What a ``stack.layer_template`` declares. The Agent never supplies any of it.
TEMPLATE_KEYS = frozenset({"config", "patch", "harness", "budget"})
STACK_KEYS = frozenset({"host", "layer_template", "max_height"})


def check_stack(raw: Mapping[str, Any] | None) -> dict | None:
    """``stack``: ``{host, layer_template, max_height}``, checked at load."""
    if raw is None:
        return None
    from multivac_rsi.loop_operations.stack import HOST_MODES
    if not isinstance(raw, Mapping) or set(raw) - STACK_KEYS:
        raise ValueError("stack takes " + ", ".join(sorted(STACK_KEYS)))
    host = raw.get("host", "legacy")
    if host not in HOST_MODES:
        raise ValueError("stack.host is " + " or ".join(HOST_MODES))
    height = raw.get("max_height")
    if height is not None and (type(height) is not int or height < 1):
        raise ValueError("stack.max_height is a positive integer")
    template = raw.get("layer_template")
    if template is not None:
        if not isinstance(template, Mapping) or set(template) - TEMPLATE_KEYS or "harness" not in template:
            raise ValueError("stack.layer_template takes " + ", ".join(sorted(TEMPLATE_KEYS))
                             + " and names the harness of each new layer's Agent")
        for key in ("config", "harness"):
            value = template.get(key)
            if value is not None and (not isinstance(value, str) or not Path(value).is_absolute()):
                raise ValueError(f"stack.layer_template.{key} is an absolute path (use {{config_dir}})")
    if host == "platform" and template is None:
        raise ValueError("a stack host starts every layer from stack.layer_template, so it declares one")
    return {"host": host, "max_height": height,
            "layer_template": dict(template) if template is not None else None}


class FlatOwnership:
    """One service face over the services a root started children with.

    The root's coordinator asks its ``service`` for a child by id; this
    answers from whichever service started (or adopted) it, so the root can
    drive, reclaim and stop every layer it owns without knowing which
    configuration it came from.
    """

    def __init__(self, primary, *others):
        self.primary = primary
        self.services = [primary, *others]
        self.label = getattr(primary, "label", "owner")

    def owner_of(self, child_id: str):
        for service in self.services:
            try:
                service.get(child_id)
            except (ChildRunError, KeyError):
                continue
            return service
        raise ChildRunError("unknown child of this run", "policy")

    def start(self, **kwargs) -> str:
        return self.primary.start(**kwargs)

    def adopt(self, ref, **kwargs) -> str:
        return self.primary.adopt(ref, **kwargs)

    def close(self) -> None:
        for service in reversed(self.services):
            service.close()

    def __getattr__(self, name):
        if name in ("get", "control", "claim", "handoff", "reclaim", "token_of", "child_ref", "stop",
                    "wait", "public"):
            def routed(child_id, *args, **kwargs):
                target = child_id.id if name == "public" else child_id
                return getattr(self.owner_of(target), name)(child_id, *args, **kwargs)
            return routed
        raise AttributeError(name)


class _Bridge:
    """The root keeps a lent lease alive until the layer it lent it to drives."""

    def __init__(self, socket: str, token: str, every_s: float):
        self.client = ChildControlClient(socket, timeout_s=30.0, token=token)
        self._stop = threading.Event()
        self.every_s = every_s
        threading.Thread(target=self._beat, daemon=True, name="stack-bridge").start()

    def _beat(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.client.call("layer_heartbeat")
            except Exception:  # noqa: BLE001 - a missed beat is what expiry is for
                pass

    def close(self) -> None:
        self._stop.set()


class StackEditor:
    """Executes checked stack edits on the root's coordinator (module docstring)."""

    def __init__(self, tree, *, template_service=None, template: Mapping[str, Any] | None = None,
                 heartbeat_s: float = 20.0):
        self.tree = tree
        self.template_service = template_service
        self.template = dict(template or {})
        self.heartbeat_s = float(heartbeat_s)
        self._bridges: dict[str, _Bridge] = {}

    def close(self) -> None:
        for bridge in self._bridges.values():
            bridge.close()

    # ---- the edits
    def apply(self, coordinator, round_: int, ops, *, author: str) -> list[dict]:
        """Check every op against the tree as it stands, then execute each in order."""
        done = []
        for op in ops:
            edit = self.tree.check(op, author=author)
            if edit["op"] == "insert_layer":
                done.append(self._insert(coordinator, round_, op, edit, author))
            else:
                done.append(self._remove(coordinator, round_, op, edit, author))
        return done

    def _insert(self, coordinator, round_: int, op, edit, author: str) -> dict:
        from multivac_rsi.loop_patch import LoopPatchError
        if self.template_service is None:
            raise LoopPatchError("this run declares no stack.layer_template, so it has nothing to start "
                                 "a new layer from", code="not_allowed")
        below = coordinator.lower_id
        ref = coordinator.service.child_ref(below)
        token = secrets.token_hex(16)
        grown = self.tree.inserted(edit["position"], "new", edit["settings"])
        label = grown.name(edit["position"])
        adopt_dir = Path(coordinator.host.run_dir) / "control/layer/adopt"
        adopt_dir.mkdir(parents=True, exist_ok=True)
        ref_file = adopt_dir / f"{below}-r{round_}.json"
        # The token is a capability on the run below: readable by this user only.
        fd = os.open(ref_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"ref": ref, "token": token, "label": label,
                       # What is actually below the new layer, from the live
                       # stack: its brief and inventory are derived from this,
                       # never from the template's text.
                       "stack": {"self": label, "height": grown.height, "paths": grown.paths(),
                                 "below": {"label": grown.name(edit["position"] + 1), "child_id": below,
                                           "kind": "layer" if len(grown.rows) > edit["position"] + 2
                                           else "base"}}}, stream)
        overlay = {"task_setup": {"options": {"evaluation": {"options": {
            "layers": grown.settings_below_root(),
            "layer_harness": str(Path(str(ref["root"])) / "harness"),
            "adopt_lower": {"ref_file": str(ref_file)},
            "stack": None, "driver_relay": None}}}}}
        try:
            new_id = self.template_service.start(purpose="layer", harness=Path(self.template["harness"]),
                                                 extra_patch=[overlay])
        except ChildRunError as error:
            raise LoopPatchError(f"the new layer was not started: {error}",
                                 code="budget" if error.code in ("budget", "busy") else "invalid") from None
        try:
            coordinator.service.handoff(below, to_token=token, to=label)
        except ChildRunError as error:
            self.template_service.stop(new_id, reason="layer_insert_failed")
            raise LoopPatchError(f"{coordinator.driver_label} could not lend {below} to the new layer: "
                                 f"{error}", code="conflict") from None
        socket = getattr(coordinator.service.get(below), "socket", None)
        if socket:
            self._bridges[below] = _Bridge(socket, token, self.heartbeat_s)
        self.tree = self.tree.inserted(edit["position"], new_id, edit["settings"])
        coordinator.retarget(new_id, round_, claimed=False, harness=Path(self.template["harness"]))
        return {"event": "layer_added", "round": round_, "child_id": new_id, "label": label,
                "above": op.get("above"), "adopted": below, "author": author}

    def _remove(self, coordinator, round_: int, op, edit, author: str) -> dict:
        from multivac_rsi.loop_patch import LoopPatchError
        removed = coordinator.lower_id
        below = self.tree.rows[edit["position"] + 1][0]
        label = self.tree.name(edit["position"])
        try:
            coordinator.service.reclaim(below)
        except ChildRunError as error:
            raise LoopPatchError(f"{coordinator.driver_label} could not take {below} back: {error}",
                                 code="conflict") from None
        bridge = self._bridges.pop(below, None)
        if bridge is not None:
            bridge.close()
        coordinator.service.stop(removed, reason="layer_removed")
        self.tree = self.tree.removed(edit["position"])
        coordinator.retarget(below, round_, claimed=True)
        return {"event": "layer_removed", "round": round_, "child_id": removed, "label": label,
                "at": op.get("at"), "lower": below, "adopted_by": coordinator.driver_label,
                "author": author}


__all__ = ["FlatOwnership", "STACK_KEYS", "StackEditor", "TEMPLATE_KEYS", "check_stack"]
