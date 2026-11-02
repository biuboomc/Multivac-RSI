"""Compare the single-layer arm's L0 with the layered arm's L0.

The single arm's L0 is its own top-level agent/compute. The layered arm's L0 is
``base_config`` merged with ``base_patch``. If the two differ in anything but
run_dir, job names and session ids, the arms differ in more than layering and
the comparison is not a comparison.

Usage:
    python3 cmp_arms.py <site_profile.json> [single_run_id] [layered_run_id]

Reads the two launch.json files the launcher wrote under the site's
``records_root``, so no deployment path is baked into this file.
"""
import json
import sys
from pathlib import Path

site_path = sys.argv[1] if len(sys.argv) > 1 else "examples/sites/pjlab_h_cluster.json"
single_id = sys.argv[2] if len(sys.argv) > 2 else "chk-single-01"
layered_id = sys.argv[3] if len(sys.argv) > 3 else "chk-layered-01"

site = json.loads(Path(site_path).read_text(encoding="utf-8"))
records = Path(site["records_root"])
single = json.loads((records / single_id / "launch.json").read_text(encoding="utf-8"))
lay = json.loads((records / layered_id / "launch.json").read_text(encoding="utf-8"))


def merge(base, ov):
    """RFC 7396 merge patch, the same rule run_config applies to base_patch."""
    if not isinstance(ov, dict):
        return json.loads(json.dumps(ov))
    out = dict(base) if isinstance(base, dict) else {}
    for key, value in ov.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge(out.get(key), value)
    return out


lay_eval = lay["task_setup"]["options"]["evaluation"]
assert lay_eval["plugin"] == "layer", lay_eval["plugin"]
base_raw = lay_eval["options"]["base_config"]
if isinstance(base_raw, str):
    print("layered base_config: a path")
    base = json.loads(Path(base_raw).read_text(encoding="utf-8"))
else:
    print("layered base_config: inlined by the launcher")
    base = base_raw
patches = lay_eval["options"]["base_patch"]
print("layered base_patch entries:", len(patches))
for patch in patches:
    base = merge(base, patch)

# Per-run by construction: a run cannot share these with another run.
VOLATILE = {"run_dir", "rsi_host_root", "transfer_temp_root", "job_prefix",
            "session_id", "advertise_host", "artifact_object_store"}


def snapshot_root(cfg):
    """The code snapshot a config was resolved against, if it names one.

    Seeds get launched over days, so two arms are normally resolved at
    different commits and every path into the snapshot differs by that commit
    alone. Replacing the root with a token compares the configuration rather
    than which commit it happened to be bound at. Whether the *code* in the
    two snapshots agrees is a separate question, and a git diff answers it --
    this script says nothing about it.
    """
    root = ((cfg.get("agent") or {}).get("worker") or {}).get("runtime_source_root")
    return root if isinstance(root, str) and root else None


def norm(obj, root=None):
    if isinstance(obj, dict):
        return {k: norm(v, root) for k, v in sorted(obj.items()) if k not in VOLATILE}
    if isinstance(obj, list):
        return [norm(v, root) for v in obj]
    if isinstance(obj, str) and root:
        return obj.replace(root, "<snapshot>")
    return obj


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append(f"  only-in-layered {path}{key} = {json.dumps(b[key])[:120]}")
            elif key not in b:
                out.append(f"  only-in-single  {path}{key} = {json.dumps(a[key])[:120]}")
            else:
                out += diff(a[key], b[key], path + key + ".")
    elif a != b:
        out.append(f"  DIFFERS {path}\n      single : {json.dumps(a)[:160]}"
                   f"\n      layered: {json.dumps(b)[:160]}")
    return out


s_root, b_root = snapshot_root(single), snapshot_root(base)
if s_root != b_root:
    print(f"\nresolved at different snapshots, normalising both to <snapshot>:"
          f"\n  single : {s_root}\n  layered: {b_root}"
          "\n  (git diff the two commits over src/, examples/multilayer and"
          "\n   examples/task_packages to see whether the code itself agrees)")

status = 0
for section in ("agent", "compute"):
    print(f"\n=== {section}: single-arm L0 vs layered-arm L0 ===")
    found = diff(norm(single.get(section), s_root), norm(base.get(section), b_root))
    print("\n".join(found) if found else "  identical")
    status |= bool(found)

print("\n=== task_setup.options.evaluation (the solver evaluation) ===")
found = diff(norm(single["task_setup"]["options"]["evaluation"], s_root),
             norm(base["task_setup"]["options"]["evaluation"], b_root))
print("\n".join(found) if found else "  identical")
status |= bool(found)
sys.exit(status)
