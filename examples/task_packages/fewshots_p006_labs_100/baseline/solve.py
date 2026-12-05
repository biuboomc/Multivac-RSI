"""Few Shots baseline: emit the best available starting certificate.

argv: solve.py <instance_dir> <output_file> <time_limit_s>

Starting certificate priority:
  1. `certificates/<problem id>.json` next to this file (Agent's staged certificate)
  2. `<instance_dir>/current_record/certificate.json` (verified live board record)
  3. `<instance_dir>/baseline/certificate.json` (shipped baseline)

Search refinement:
  * `search/<problem id>.py` is imported if it exists and must define
    `improve(problem_id, instance_dir, start, time_limit_s)` returning a
    certificate object, or None to keep `start`.
"""
import json
from pathlib import Path
import sys
import time


def load_meta(instance):
    return json.loads((instance / "record.json").read_text(encoding="utf-8"))


def best_start(here, instance, problem_id):
    """Select the highest-priority valid JSON starting certificate."""
    candidates = (
        here / "certificates" / (problem_id + ".json"),
        instance / "current_record" / "certificate.json",
        instance / "baseline" / "certificate.json",
    )
    for path in candidates:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                pass
    raise FileNotFoundError(f"no valid certificate found for {problem_id} under {instance}")


def search(here, problem_id, instance, start, budget_s):
    module_path = here / "search" / (problem_id + ".py")
    if not module_path.is_file() or budget_s <= 0:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("fewshots_search_" + problem_id, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.improve(problem_id, instance, start, budget_s)


def main(argv):
    if len(argv) != 4:
        print("usage: solve.py <instance_dir> <output_file> <time_limit_s>", file=sys.stderr)
        return 2
    started = time.monotonic()
    instance, output, limit = Path(argv[1]), Path(argv[2]), float(argv[3])
    here = Path(__file__).resolve().parent
    problem_id = load_meta(instance)["id"]
    certificate = best_start(here, instance, problem_id)
    # Write the starting certificate first, so a search that crashes or overruns still scores.
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(certificate), encoding="utf-8")
    try:
        # Leave a margin so the certificate is on disk before the hard limit.
        found = search(here, problem_id, instance, certificate, limit - (time.monotonic() - started) - 15)
    except Exception as error:
        print("search failed: " + type(error).__name__ + ": " + str(error), file=sys.stderr)
        found = None
    if found is not None:
        output.write_text(json.dumps(found), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
