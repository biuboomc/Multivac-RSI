"""Every level of a run really resolved to claude-opus-5-5 through claude-code.

    python3 check_models.py <run_dir> [<run_dir> ...]      # exits 1 if any level is wrong

Why this exists as a per-seed gate rather than a one-off config review: the
layered run config's defaults are `dsh` + `deepseek-v4.1-flash` at *both*
levels. The top-level layer agent is moved to claude-code/claude-opus-5-5 only
by `epfl6_layer_opus55`, and the lower agent only by `base_patch[0]` of
`epfl6_layered_l0` -- whose list replaces the run config's own `base_patch`
list wholesale under RFC 7396. A seed that loses either patch still launches,
still binds, still scores, and silently compares a deepseek lower agent
against an opus single arm. That is a broken matched design that looks like a
result, so it is checked from the run's own resolved `control/run_config.json`
at every level, not from the fragments.

Images are checked too, because a layer agent on an image with no `claude`
binary produced a whole invalid seed once already
(`epfl6-layered-20261102b`): the harness said claude-code and the engine was
not there.
"""
import json
import sys
from pathlib import Path

WANT_MODEL = "claude-opus-5-5"
WANT_HARNESS = "claude-code"
LAYER_IMAGE = "5e94acc836c0456755b190b38d53084f863417d9874a96a374ef673dd3023339"
L0_IMAGE = "85a8832f11766df3cf68b87b95b3f2e45ea50155d176314ade1a53d4687a24f7"


def levels(run):
    """Each run_config.json from the outermost layer down to L0."""
    out = []
    cur = Path(run)
    while True:
        out.append(cur)
        kids = sorted((cur / "children").glob("*/run"))
        if not kids:
            return out
        cur = kids[0]


def check(run):
    found = levels(run)
    print(f"\n=== {Path(run).name}: {len(found)} level(s) ===")
    bad = []
    for i, path in enumerate(found):
        is_l0 = i == len(found) - 1
        label = "L0 (solver)" if is_l0 else f"layer L{len(found) - 1 - i}"
        cfg_path = path / "control" / "run_config.json"
        if not cfg_path.exists():
            print(f"  {label:12s} NO run_config.json yet at {cfg_path}")
            bad.append(f"{label}: no run_config.json")
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        ag = cfg.get("agent") or {}
        harness = ag.get("harness")
        model = ((ag.get("driver") or {}).get("model"))
        image = ((ag.get("worker") or {}).get("image")) or ""
        want_image = L0_IMAGE if is_l0 else LAYER_IMAGE
        ok_h = harness == WANT_HARNESS
        ok_m = model == WANT_MODEL
        ok_i = want_image in image
        flag = "ok " if (ok_h and ok_m and ok_i) else "BAD"
        print(f"  {flag} {label:12s} harness={harness} model={model}")
        print(f"      image={image[-24:]} (want ...{want_image[-12:]})")
        if not ok_h:
            bad.append(f"{label}: harness is {harness!r}, want {WANT_HARNESS!r}")
        if not ok_m:
            bad.append(f"{label}: model is {model!r}, want {WANT_MODEL!r}")
        if not ok_i:
            bad.append(f"{label}: image is not the expected pin")
    if bad:
        print("  INVALID SEED -- do not count it:")
        for b in bad:
            print(f"    - {b}")
    else:
        print("  every level is claude-opus-5-5 through claude-code on the pinned image")
    return not bad


if __name__ == "__main__":
    ok = all(check(r) for r in sys.argv[1:])
    sys.exit(0 if ok else 1)
