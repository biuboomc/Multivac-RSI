"""One line per seed, for checking several in flight together.

    python3 status.py <site_profile.json> [run_id ...]      # default: every epfl6-{single,layered}-*

Columns, and why each is here rather than something easier to read:

* `phase`/`ok`/`stop` from `control/monitor_runtime.json`. A present
  `agent_session_end` means "it stopped", not "it worked", so the stop reason
  is printed and never collapsed into a tick.
* `infra` counts `infra_failure` in `ledger.jsonl`. A run can look clean in
  the trajectory and have spent fourteen hours in provisioning; that only
  shows up here.
* `gates` is every `submit` aggregate of the INNERMOST agent, in order, with
  the best. These are the run's own absolute mean_lut_ratio values on the
  five validation instances. They are not comparable to the sealed number and
  not comparable to the sealed baseline.
* `sealed` is `final_evaluation/selected/receipt.json`, and `ref` the sibling
  `baseline-solver` re-measured inside that same run. The reference has come
  back 1.9255725086499347 every time; any other value means something is
  wrong with that run's measurement, not that the baseline moved.
* `decisions` counts only real layer decisions, never the activation total.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_credit import decisions, innermost, jsonl, submits  # noqa: E402

REF_SEALED = 1.9255725086499347


def sealed(run):
    out = []
    for r in sorted(Path(run).rglob("final_evaluation/*/receipt.json")):
        try:
            d = json.loads(r.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        m = (d.get("metrics") or {}).get("mean_lut_ratio")
        if m is not None:
            out.append((r.parent.name, (d.get("metadata") or {}).get("split"), m))
    return out


def one(run):
    run = Path(run)
    rt = run / "control" / "monitor_runtime.json"
    phase = ok = stop = "-"
    if rt.exists():
        d = json.loads(rt.read_text(encoding="utf-8"))
        phase, ok, stop = d.get("phase"), d.get("ok"), d.get("stop")
        states = ",".join(f"{r.get('role')}={r.get('state')}" for r in (d.get("resources") or []))
    else:
        states = "no runtime record yet"
    infra = sum(1 for x in jsonl(run / "ledger.jsonl") if x.get("kind") == "infra_failure")
    l0 = innermost(run)
    subs = submits(l0)
    decs = decisions(run)
    real = [x for x in decs if x["real"]]

    print(f"\n{run.name}")
    print(f"  phase={phase} ok={ok} stop={stop} infra_failure={infra}  [{states}]")
    if l0 != run:
        print(f"  L0: {l0.relative_to(run)}")
    if subs:
        print(f"  gates ({len(subs)}), own absolute mean_lut_ratio on 5 validation instances:")
        for ts, att, agg in subs:
            print(f"      {ts} {att} {agg!r}")
        best = min(subs, key=lambda s: s[2])
        print(f"  best gate: {best[2]!r} ({best[1]} at {best[0]})")
    else:
        print("  gates: none yet")
    for name, split, m in sealed(run):
        note = ""
        if name == "baseline-solver" and m != REF_SEALED:
            note = f"  <-- NOT the {REF_SEALED} the reference returns; distrust this run's measurement"
        print(f"  sealed {name} split={split} mean_lut_ratio={m!r}{note}")
    if decs:
        print(f"  layer decisions: {len(real)} real of {len(decs)} activations")


if __name__ == "__main__":
    site = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    root = Path(site["runs_root"])
    ids = sys.argv[2:]
    if ids:
        runs = [root / i for i in ids]
    else:
        runs = sorted([p for p in root.glob("epfl6-single-*") if p.is_dir()]
                      + [p for p in root.glob("epfl6-layered-*") if p.is_dir()])
    for r in runs:
        one(r)
