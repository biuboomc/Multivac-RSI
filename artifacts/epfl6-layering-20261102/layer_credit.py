"""For every real layer decision in a layered seed, lay out the evidence for
whether the layer actually originated anything.

    python3 layer_credit.py <layered_run_dir> [control_run_dir]

Two questions, and this script only gathers the material for them -- the
judgement is a human reading of behaviour, not a keyword match:

(a) Had the layer below already said the same thing BEFORE the commit? Every
    `method.declared` of the innermost (L0) agent is printed with its
    timestamp, and the ones that precede each decision are marked `<=` so the
    before/after split is not eyeballed off two separate listings.
(b) Did the no-layer control arm independently reach the same insight, fix or
    escape? The control's own `method.declared` timeline is printed for the
    same purpose.

**The layer's own activation note is not evidence for (a) or (b).** On the
first pair the ledger claimed credit three times out of three in ways the
lower trajectory and the scores contradicted, including calling a change that
made the score worse "worked as intended". The note says what the layer
believed it did; only the lower trajectory and the scores say what happened.
"""
import json
import sys
from pathlib import Path


def to_epoch(ts):
    """Decision timestamps are epoch floats in activations.jsonl and ISO
    strings in the ledger; trajectory timestamps are always ISO. Compare in
    one unit or the before/after split silently stops working."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    try:
        from datetime import datetime, timezone
        s = str(ts).replace("Z", "+00:00")
        d = datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except ValueError:
        return None


def show_ts(ts):
    e = to_epoch(ts)
    if e is None:
        return str(ts)
    from datetime import datetime, timezone
    return datetime.fromtimestamp(e, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonl(path):
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
    except (OSError, ValueError):
        return


def innermost(run):
    """A layered run nests once per layer; the deepest run dir is L0."""
    cur = Path(run)
    while True:
        kids = sorted((cur / "children").glob("*/run"))
        if not kids:
            return cur
        cur = kids[0]


def decisions(run):
    """Every decision record in the stack, newest format first.

    Which file exists depends on the snapshot the run executed, not on HEAD:
    the ledger (objects/decisions.jsonl, with `outcome`) replaced
    activations.jsonl (with `decision.kind` and `decision.auto`).
    """
    root = Path(run)
    out = []
    for path in sorted(root.glob("**/control/layer/objects/decisions.jsonl")):
        for d in jsonl(path):
            det = d.get("detail") or {}
            out.append({
                "where": str(path.parent.parent.parent.parent),
                "id": d.get("decision_id"),
                "outcome": d.get("outcome"),
                "real": d.get("outcome") in ("selected", "declined"),
                "selected": d.get("selected"),
                "ts": d.get("ts") or d.get("created_at"),
                "turns": det.get("turns"),
                "answered": det.get("answered_turns"),
                "grounds": d.get("grounds") or d.get("reason") or "",
                "format": "ledger",
            })
    if out:
        return out
    for path in sorted(root.glob("**/control/layer/activations.jsonl")):
        for a in jsonl(path):
            dec = a.get("decision") or {}
            # Read `auto` first, not answered_turns: before the turn-credit fix
            # a real in-turn decision still recorded answered_turns 0.
            auto = dec.get("auto")
            out.append({
                "where": str(path.parent.parent.parent),
                "id": a.get("id"),
                "outcome": dec.get("kind"),
                "real": not auto and dec.get("kind") != "stalled",
                "selected": dec.get("version"),
                "ts": a.get("closed_at") or a.get("ts"),
                "turns": dec.get("turns"),
                "answered": dec.get("answered_turns"),
                "grounds": dec.get("note") or "",
                "format": "activations",
            })
    return out


def methods(run):
    return [(d.get("ts"), d.get("attempt_id"), d.get("declared") or "")
            for d in jsonl(Path(run) / "monitor_trajectory.jsonl")
            if d.get("event") == "method"]


def submits(run):
    return [(d.get("ts"), d.get("attempt_id"), d.get("aggregate"))
            for d in jsonl(Path(run) / "monitor_trajectory.jsonl")
            if d.get("event") == "submit" and d.get("aggregate") is not None]


def main():
    run = sys.argv[1]
    control = sys.argv[2] if len(sys.argv) > 2 else None
    l0 = innermost(run)
    print(f"layered run : {run}")
    print(f"L0 (deepest): {l0}")

    decs = decisions(run)
    real = [d for d in decs if d["real"]]
    print(f"\n{len(real)} real decisions of {len(decs)} activations"
          f" (format: {decs[0]['format'] if decs else 'none yet'})")

    for d in decs:
        tag = "REAL" if d["real"] else "NOT LAYERING"
        print(f"\n--- {d['id']} [{tag}] outcome={d['outcome']}"
              f" selected={d['selected']} ts={show_ts(d['ts'])}"
              f" turns={d['turns']} answered={d['answered']}")
        print(f"    layer run: {d['where']}")
        print(f"    grounds  : {d['grounds'][:400]}")
        if not d["real"]:
            continue
        print("    (a) L0 method.declared, '<=' means BEFORE this decision:")
        dts = to_epoch(d["ts"])
        for ts, att, decl in methods(l0):
            mts = to_epoch(ts)
            before = dts is not None and mts is not None and mts <= dts
            print(f"        {'<=' if before else '  '} {ts} {att} {decl[:150]}")

    print("\n=== L0 gate scores (its own absolute mean_lut_ratio) ===")
    for ts, att, agg in submits(l0):
        print(f"    {ts} {att} {agg!r}")

    for name, path in (("versions", "control/layer/versions/versions.jsonl"),):
        for p in sorted(Path(run).glob("**/" + path)):
            rows = list(jsonl(p))
            if rows:
                print(f"\n=== {name} @ {p.parent.parent.parent.parent} ===")
                for v in rows:
                    print(f"    {v.get('version_id') or v.get('version')}"
                          f" {v.get('kind')} author={v.get('author')}"
                          f" | {str(v.get('note') or v.get('grounds'))[:200]}")

    if control:
        print(f"\n=== (b) control arm {control}: its own method.declared ===")
        for ts, att, decl in methods(control):
            print(f"    {ts} {att} {decl[:200]}")
        print(f"\n=== control arm gate scores ===")
        for ts, att, agg in submits(control):
            print(f"    {ts} {att} {agg!r}")


if __name__ == "__main__":
    main()
