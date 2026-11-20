"""Build the closed-loop source of AISLE color_4targets from the open-loop source and a clone.

The closed loop plays upstream's task as upstream plays it: one session per
plate layout talks to a simulator service over ``COLOR_SIM_URL`` with
upstream's own ``color_tool.py``, and upstream's own ``tests/score.py`` grades
the sealed ledger. The plate layouts are the open-loop source's, unchanged
(same secret draw, same dev / practice / validation / test splits), so the open
and closed loops answer the same questions. Nothing is downloaded and the
open-loop source is only read::

    python3 -I prepare_source.py --from <open-loop source with practice> --repo <clone> \\
        --equivalence equivalence.json --out <new, empty source folder>

``equivalence.json`` comes first from ``equivalence.py`` in a venv with
upstream's simulator pins; it must bind the very dump and tree walk copied here.

What the source holds:

* ``instances/<id>/input.json`` -- the layout in upstream's ``input.json``
  schema and formatting. The service (``--input``), the session
  (``/app/input.json``) and the verifier (``tests/input.json``) all read this one
  file. For upstream's published layout it is upstream's file byte for byte;
  for a drawn layout only ``targets`` differs.
* ``instances/<id>/instance.json`` -- the platform's record of the layout:
  split, origin, digests. No recipe and no model.
* ``service/model_trees.json`` and ``service/checker_score.py`` -- the dump and
  the walk the service runs, byte for byte the open-loop source's.
* ``upstream/`` -- upstream files byte for byte from ``git show <commit>``:
  the service, client, instruction, verifier, BO baseline and reference
  solution. ``upstream_files.json`` lists their sha256.
* ``equivalence.json``, ``splits.json``, ``SOURCE.md`` and ``SHA256SUMS``.

Before anything is written: the open-loop source's ``SHA256SUMS`` must hold,
the walk must be the open-loop package's checker byte for byte, the dump must
carry its own digest and the clone's asset digest, ``equivalence.json`` must
name exactly this asset, dump and walk and declare them equivalent, and the
formatter must reproduce upstream's ``input.json`` bytes.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

# Helpers are loaded from the package and the open-loop package; never leave a __pycache__ behind.
sys.dont_write_bytecode = True

PACKAGE = Path(__file__).resolve().parent
OPEN_LOOP = PACKAGE.parent / "aisle_color_4targets_openloop"
COMMIT = "ff377f3b92966383d262c957740f797bec5a6add"
UPSTREAM = "tasks/chemistry/color_4targets"
#: Upstream files the closed loop runs or reads, copied byte for byte.
UPSTREAM_FILES = (
    "environment/server.py", "environment/color_tool.py", "environment/input.json",
    "environment/docker-compose.yaml", "instruction.md", "task.toml",
    "tests/score.py", "tests/rubric.json", "tests/test.sh", "tests/input.json",
    "baselines/bo.py", "solution/reference.py", "solution/reference_plates.json",
    "solution/solution_explanation.md",
)
SPLITS = ("dev", "practice", "validation", "test")
EQUIVALENCE_SCHEMA = "aisle.color_4targets.closedloop.equivalence.v1"
MAX_TOLERANCE = 1e-9
#: Least coverage an equivalence proof must show.
MAX_GRID_STEP = 10
MIN_UNIFORM = 10000
MIN_PUBLISHED = 50
#: An instance folder carries the layout and its record, never a recipe or a model.
FORBIDDEN = re.compile(r'"(recipe|recipes|Red|Green|Blue|water|boosters|tree_info|plates)"\s*:')


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def git_show(repo, commit, path):
    return subprocess.run(["git", "-C", str(repo), "show", commit + ":" + path], check=True,
                          capture_output=True).stdout


def upstream_json(value):
    """Upstream's formatting: two-space indent, insertion order, one trailing newline."""
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def canonical_digest(model):
    canonical = json.dumps({k: v for k, v in model.items() if k != "dump_sha256"},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256_bytes(canonical.encode("utf-8"))


#: The folders the open-loop ``SHA256SUMS`` covers in full (``write_checksums``).
#: ``sealed/`` is deliberately outside it -- it holds the secret selection and
#: the witnesses, and is never read, staged or frozen -- and so are the source's
#: own notes, so this does not ask for the whole tree.
SUMMED_FOLDERS = ("instances", "checker")


def check_sums(source):
    """Every file the open-loop ``SHA256SUMS`` lists still has its digest, and lists every file it covers.

    Checking only the listed files left the other direction open: a file in
    ``checker/`` or ``instances/`` that nobody listed would be read by the
    simulator and the walk with nothing pinning it. Bytecode Python cached
    beside a module is not source and is never copied, so a ``__pycache__``
    directory is passed over -- and this script asks for none of its own
    (``sys.dont_write_bytecode``).
    """
    sums = source / "SHA256SUMS"
    if not sums.is_file():
        raise SystemExit("--from has no SHA256SUMS; finalize it first")
    listed = set()
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition("  ")
        path = source / name
        if not path.is_file() or sha256_file(path) != digest:
            raise SystemExit("--from no longer matches its SHA256SUMS at " + name)
        listed.add(name)
    found = {path.relative_to(source).as_posix()
             for folder in SUMMED_FOLDERS for path in (source / folder).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    unlisted = sorted(found - listed)
    if unlisted:
        raise SystemExit("--from carries files its SHA256SUMS does not list: " + ", ".join(unlisted[:10]))
    return {"files": len(listed), "sha256sums_sha256": sha256_file(sums)}


def drawn_input(template, instance):
    """Upstream's ``input.json`` with this layout's targets, every other key and its order kept."""
    targets = []
    for target in instance["targets"]:
        targets.append({"id": target["id"], "lab": list(target["lab"]), "colour_space": target["colour_space"],
                        "illuminant": target["illuminant"], "observer": target["observer"],
                        "success_threshold": target["success_threshold"]})
    return {key: (targets if key == "targets" else value) for key, value in template.items()}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_equivalence(path, asset_sha256, dump_sha256, dump_file_sha256, walker_sha256, commit,
                      published_recipes=None):
    """``equivalence.json`` names this asset, dump, walk and commit, and covers the whole simplex.

    Coverage is recomputed, not read: the lattice and the seeded uniform draw
    are deterministic, so their recipe-table digests are rebuilt here; the
    published set's digest is rebuilt from the clone when ``published_recipes``
    is given. Every set must be within tolerance and the overall figures must
    be the sets' own.

    The error figures themselves -- each set's ``max_abs_diff`` -- are declared
    by the proof run that compared the bundle with the walk, and nothing here
    recomputes them; doing so would mean importing upstream's bundle, which is
    what ``equivalence.py`` is for and what the trusted phase runs. So this
    checks that the declared numbers are internally consistent and within
    tolerance, and the proof script, run on a clean clone at the pinned commit,
    is what makes them true.
    """
    proof = equivalence_module()
    body = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {"schema": EQUIVALENCE_SCHEMA, "asset_sha256": asset_sha256, "dump_sha256": dump_sha256,
                "dump_file_sha256": dump_file_sha256, "walker_sha256": walker_sha256}
    wrong = sorted(key for key, value in expected.items() if body.get(key) != value)
    if (body.get("upstream") or {}).get("commit") != commit:
        wrong.append("upstream.commit")
    if wrong:
        raise SystemExit("equivalence.json does not bind this source: " + ", ".join(wrong))
    tolerance = body.get("tolerance")
    if (body.get("equivalent") is not True or not _number(tolerance) or tolerance > MAX_TOLERANCE
            or not _number(body.get("max_abs_diff")) or body["max_abs_diff"] > tolerance):
        raise SystemExit("equivalence.json does not show the walk equal to the bundle within %g" % MAX_TOLERANCE)
    sets = body.get("sets") or {}
    grids = [name for name in sets if re.fullmatch(r"grid_step_\d+", name)]
    uniforms = [name for name in sets if re.fullmatch(r"uniform_seed_\d+", name)]
    if "published_observations" not in sets or len(grids) != 1 or len(uniforms) != 1 or len(sets) != 3:
        raise SystemExit("equivalence.json must cover exactly the published, lattice and uniform recipe sets")
    for name, row in sets.items():
        if (not isinstance(row, dict) or type(row.get("recipes")) is not int or row["recipes"] < 1
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("recipes_sha256")))
                or not _number(row.get("max_abs_diff")) or row["max_abs_diff"] > tolerance):
            raise SystemExit("equivalence.json set %s is incomplete or outside tolerance" % name)
    step = int(grids[0][len("grid_step_"):])
    if step < 1 or step > MAX_GRID_STEP or proof.TOTAL % step:
        raise SystemExit("the lattice step must divide %d and be at most %d uL" % (proof.TOTAL, MAX_GRID_STEP))
    lattice = proof.grid(step)
    if sets[grids[0]]["recipes"] != len(lattice) or sets[grids[0]]["recipes_sha256"] != proof.table_digest(lattice):
        raise SystemExit("the lattice set is not the whole %d uL lattice" % step)
    count, seed = sets[uniforms[0]]["recipes"], int(uniforms[0][len("uniform_seed_"):])
    if count < MIN_UNIFORM or sets[uniforms[0]]["recipes_sha256"] != proof.table_digest(proof.uniform(count, seed)):
        raise SystemExit("the uniform set is not %d or more seeded draws" % MIN_UNIFORM)
    published = sets["published_observations"]
    if published["recipes"] < MIN_PUBLISHED:
        raise SystemExit("the published set holds fewer than %d recipes" % MIN_PUBLISHED)
    if published_recipes is not None and (published["recipes"] != len(published_recipes) or
                                          published["recipes_sha256"] != proof.table_digest(published_recipes)):
        raise SystemExit("the published set is not every recipe the clone publishes an observation for")
    tables = sha256_bytes(json.dumps({name: row["recipes_sha256"] for name, row in sets.items()},
                                     sort_keys=True).encode("utf-8"))
    if body.get("recipe_tables_sha256") != tables:
        raise SystemExit("equivalence.json's recipe_tables_sha256 is not its sets' digest")
    if body["max_abs_diff"] != max(row["max_abs_diff"] for row in sets.values()):
        raise SystemExit("equivalence.json's max_abs_diff is not its sets' largest")
    return body


def equivalence_module():
    spec = importlib.util.spec_from_file_location("aisle_4t_closed_equivalence", PACKAGE / "equivalence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def published_recipes(repo):
    """Every recipe the clone publishes an observation for, as ``equivalence.py`` orders them."""
    spec = importlib.util.spec_from_file_location("aisle_4t_openloop_prepare", OPEN_LOOP / "prepare_source.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sorted(module.published_observations(Path(repo)))


def build(source, repo, commit, equivalence, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    equivalence_module().check_clone(repo, commit)
    sums = check_sums(source)
    splits = json.loads((source / "splits.json").read_text(encoding="utf-8"))
    if set(splits) != set(SPLITS):
        raise SystemExit("--from must carry dev, practice, validation and test splits; it has " + ", ".join(sorted(splits)))
    walker = source / "checker" / "score.py"
    if walker.read_bytes() != (OPEN_LOOP / "checker" / "score.py").read_bytes():
        raise SystemExit("--from's checker is not the open-loop package's checker")
    trees = source / "checker" / "model_trees.json"
    model = json.loads(trees.read_text(encoding="utf-8"))
    files = {name: git_show(repo, commit, UPSTREAM + "/" + name) for name in UPSTREAM_FILES}
    template = json.loads(files["environment/input.json"])
    if upstream_json(template) != files["environment/input.json"]:
        raise SystemExit("the formatter does not reproduce upstream's input.json")
    if files["tests/input.json"] != files["environment/input.json"]:
        raise SystemExit("upstream's verifier and service read different input.json files at this commit")
    asset_sha256 = template["sim"]["asset_sha256"]
    if model.get("asset_sha256") != asset_sha256 or model.get("dump_sha256") != canonical_digest(model):
        raise SystemExit("the open-loop dump does not carry the clone's asset digest and its own digest")
    proof = check_equivalence(equivalence, asset_sha256, model["dump_sha256"], sha256_file(trees),
                              sha256_file(walker), commit, published_recipes(repo))

    staged = {}
    for split in SPLITS:
        for name in splits[split]:
            instance = json.loads((source / "instances" / name / "instance.json").read_text(encoding="utf-8"))
            if instance.get("instance_id") != name or instance.get("split_role") != split:
                raise SystemExit("instance %s is not where splits.json puts it" % name)
            if instance["sim"]["asset_sha256"] != asset_sha256 or instance["sim"]["dump_sha256"] != model["dump_sha256"]:
                raise SystemExit("instance %s names another simulator" % name)
            labs = [list(target["lab"]) for target in instance["targets"]]
            if instance.get("target_origin") == "upstream_published":
                if labs != [list(target["lab"]) for target in template["targets"]]:
                    raise SystemExit("the published layout's targets differ from upstream's input.json")
                payload = files["environment/input.json"]
            else:
                payload = upstream_json(drawn_input(template, instance))
            staged[name] = (split, instance, payload)

    out.mkdir(parents=True, exist_ok=True)
    (out / "service").mkdir()
    shutil.copyfile(trees, out / "service" / "model_trees.json")
    shutil.copyfile(walker, out / "service" / "checker_score.py")
    for name, data in files.items():
        target = out / "upstream" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (out / "upstream_files.json").write_text(json.dumps({
        "repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam", "license": "Apache-2.0",
        "commit": commit, "task_path": UPSTREAM,
        "files": {name: sha256_bytes(data) for name, data in sorted(files.items())}}, indent=2) + "\n",
        encoding="utf-8")
    for name, (split, instance, payload) in staged.items():
        folder = out / "instances" / name
        folder.mkdir(parents=True)
        (folder / "input.json").write_bytes(payload)
        record = {"instance_id": name, "split_role": split, "protocol": "closed_loop",
                  "target_origin": instance.get("target_origin"), "wells": len(instance["targets"]),
                  "input_sha256": sha256_bytes(payload),
                  "sim": {"asset_sha256": asset_sha256, "dump_sha256": model["dump_sha256"]},
                  "open_loop_instance_sha256": sha256_file(source / "instances" / name / "instance.json"),
                  "upstream": instance.get("upstream")}
        (folder / "instance.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copyfile(source / "splits.json", out / "splits.json")
    shutil.copyfile(equivalence, out / "equivalence.json")
    audit = audit_source(out)
    (out / "SOURCE.md").write_text(source_note(sums, proof, splits, commit), encoding="utf-8")
    write_sums(out)
    return {"instances": len(staged), "splits": {split: len(splits[split]) for split in SPLITS},
            "from": sums, "equivalence_max_abs_diff": proof["max_abs_diff"], **audit,
            "sha256sums_sha256": sha256_file(out / "SHA256SUMS")}


def audit_source(out):
    for folder in sorted((out / "instances").iterdir()):
        names = sorted(item.name for item in folder.iterdir())
        if names != ["input.json", "instance.json"]:
            raise SystemExit("instance %s carries more than its input.json and instance.json: %s" % (folder.name, names))
        for item in ("input.json", "instance.json"):
            if FORBIDDEN.search((folder / item).read_text(encoding="utf-8")):
                raise SystemExit("instance %s carries a recipe, a plate or a model" % folder.name)
    return {"instances_audited": len(list((out / "instances").iterdir()))}


def write_sums(out):
    paths = sorted(item for item in out.rglob("*") if item.is_file() and item.name != "SHA256SUMS")
    lines = [sha256_file(item) + "  " + item.relative_to(out).as_posix() for item in paths]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def source_note(sums, proof, splits, commit):
    sets = ", ".join("%s %d" % (name, row["recipes"]) for name, row in sorted(proof["sets"].items()))
    return ("# AISLE color_4targets, closed loop, multi-layout source\n\n"
            "Built by examples/task_packages/aisle_color_4targets_closedloop/prepare_source.py from the open-loop\n"
            "source (its SHA256SUMS held for %d files, digest %s) and a clone of\n"
            "MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) at %s, task %s.\n\n"
            "Plate layouts and splits are the open-loop source's: %s.\n"
            "Each instance holds the layout as upstream's input.json and the platform's instance.json.\n\n"
            "service/ holds the tree dump (dump sha256 %s) and the standard-library walk the service runs.\n"
            "equivalence.json binds them to the LightGBM bundle (asset sha256 %s): largest Lab difference\n"
            "%r over %s recipes, tolerance %r.\n\n"
            "upstream/ holds upstream's files byte for byte (upstream_files.json). solution/ there is the\n"
            "answer for the published layout: only the plugin's references step reads it, never a session.\n"
            % (sums["files"], sums["sha256sums_sha256"], commit, UPSTREAM,
               ", ".join("%s %d" % (split, len(splits[split])) for split in SPLITS),
               proof["dump_sha256"], proof["asset_sha256"], proof["max_abs_diff"], sets, proof["tolerance"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", required=True, type=Path,
                        help="finalized open-loop source with a practice split")
    parser.add_argument("--repo", required=True, type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--commit", default=COMMIT)
    parser.add_argument("--equivalence", required=True, type=Path, help="equivalence.json from equivalence.py")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source, args.repo, args.commit, args.equivalence, args.out), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
