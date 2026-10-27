"""Few Shots baseline: emit the certificate the problem ships with.

argv: solve.py <instance_dir> <output_file> <time_limit_s>

This scores exactly the published value, so its gap against the record is zero
wherever the shipped baseline still is the record. It is the starting point a
Few Shots participant has, and the surface to replace.

Two ways to do better, both allowed and both verified the same way:

  * put a better certificate in `certificates/<problem id>.json` next to this
    file and it is served instead of the shipped one. A certificate found by a
    long search during development belongs here: what counts is the data, not
    how it was produced, and the Host re-verifies it with the official
    verifier either way.
  * search here, within the time limit, starting from whichever certificate is
    better. `search/<problem id>.py` is imported if it exists and must define
    `improve(problem_id, instance_dir, start, time_limit_s)` returning a
    certificate object, or None to keep `start`.

The problem id comes from `record.json`, which also carries the record, the
direction and the minimum margin epsilon.
"""
import json
from pathlib import Path
import sys
import time


def load_meta(instance):
    return json.loads((instance / "record.json").read_text(encoding="utf-8"))


def best_start(here, instance, problem_id):
    """The better of a certificate kept beside this program and the shipped one."""
    mine = here / "certificates" / (problem_id + ".json")
    if mine.is_file():
        try:
            return json.loads(mine.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return json.loads((instance / "baseline" / "certificate.json").read_text(encoding="utf-8"))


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
