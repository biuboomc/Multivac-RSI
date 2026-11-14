"""Build the solver-checker source of the static pKa task from a clone of AISLE.

Nothing is downloaded and nothing from the clone is executed: the lab
configuration is read as JSON, the reference value and threshold are read out of
the verifier's *text* with a regular expression, and the spectra are copied as
bytes after their PNG signature is checked. Clone
https://github.com/MasterAI-EAM/ai-scientists-last-exam (Apache-2.0) first, then:

    python3 -I prepare_source.py --repo <clone> --out <new empty folder>

Reference objectives come afterwards from
``python -m rsiplat.task_evaluations.solver_checker references`` with
``baseline/``, and ``finalize`` then pins the source, as for every
solver-checker task.

WHAT THE SOURCE IS. Upstream measured **one** unknown indicator in nine buffers
at five indicator volumes (1-5 uL): 45 PNG spectra. One instance here is one
volume: the nine spectra at that volume plus the buffer pH table. The splits
are disjoint *as images* -- no spectrum appears in two splits -- but they are
the same indicator and therefore the same pKa:

    dev        1 uL, 2 uL   staged for the Agent; carries no reference
    validation 4 uL, 5 uL   the billed gate
    test       3 uL         the final

so a held-out number measures whether a method reads a spectrum it has not
seen at another signal level, never whether it generalises to another
indicator. ``development_records/01_SPLITS.md`` says what a real split needs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

PACKAGE = Path(__file__).resolve().parent
UPSTREAM = "tasks/chemistry/pka-estimation"
SPLITS = {"dev": (1, 2), "validation": (4, 5), "test": (3,)}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXPECTED_SPECTRA = 45


def instance_id(volume):
    return "aisle-pka-%dul" % volume


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_reference(verifier_text):
    """REFERENCE_PKA and THRESHOLD from the verifier source, read as text and never imported."""
    pka = re.search(r"^REFERENCE_PKA\s*=\s*\[([^\]]*)\]\s*$", verifier_text, re.M)
    threshold = re.search(r"^THRESHOLD\s*=\s*([0-9.]+)\s*$", verifier_text, re.M)
    if pka is None or threshold is None:
        raise SystemExit("the clone's verifier does not declare REFERENCE_PKA and THRESHOLD as literals")
    values = [float(item) for item in pka.group(1).split(",") if item.strip()]
    if not values:
        raise SystemExit("REFERENCE_PKA is empty")
    return values, float(threshold.group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, type=Path, help="clone of MasterAI-EAM/ai-scientists-last-exam")
    parser.add_argument("--out", required=True, type=Path, help="new, empty source folder")
    args = parser.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    task = repo / UPSTREAM
    lab = json.loads((task / "environment/lab/config.json").read_text(encoding="utf-8"))
    reference, threshold = read_reference((task / "tests/test_outputs.py").read_text(encoding="utf-8"))
    spectra = task / "environment/lab/spectra"
    files = sorted(spectra.glob("*.png"))
    if len(files) != EXPECTED_SPECTRA:
        raise SystemExit("expected %d spectra, found %d" % (EXPECTED_SPECTRA, len(files)))
    digests = {}
    for path in files:
        if path.is_symlink() or path.read_bytes()[:8] != PNG_SIGNATURE:
            raise SystemExit("not a regular PNG: " + path.name)
        digests.setdefault(sha256_file(path), []).append(path.name)
    duplicated = [names for names in digests.values() if len(names) > 1]
    if duplicated:
        # Sealing is by content: two splits sharing bytes would not be disjoint.
        raise SystemExit("identical spectra under different names: %s" % duplicated)
    low, high = lab["indicator_volume_range_ul"]
    if sorted(v for volumes in SPLITS.values() for v in volumes) != list(range(low, high + 1)):
        raise SystemExit("the split table does not cover the lab's indicator volumes exactly once")

    splits = {}
    for split, volumes in SPLITS.items():
        splits[split] = []
        for volume in volumes:
            name = instance_id(volume)
            folder = out / "instances" / name
            (folder / "spectra").mkdir(parents=True)
            buffers = []
            for row in lab["buffers"]:
                source = spectra / ("%s_%duL.png" % (row["buffer_id"], volume))
                shutil.copyfile(source, folder / "spectra" / (row["buffer_id"] + ".png"))
                buffers.append({"buffer_id": row["buffer_id"], "pH": row["actual_pH"],
                                "spectrum": "spectra/%s.png" % row["buffer_id"]})
            instance = {
                "instance_id": name, "split_role": split,
                "indicator_volume_ul": volume, "total_volume_ul": lab["total_volume_ul"],
                "wavelength_range_nm": [380, 780], "pka_range": lab["pka_range"],
                "buffers": buffers,
                "image_notes": "Each spectrum is a rendered plot of absorbance against wavelength; the y axis "
                               "autoscales per image, so absolute absorbances are not comparable across images "
                               "by reading the axis alone.",
                "upstream": {"repository": "https://github.com/MasterAI-EAM/ai-scientists-last-exam",
                             "task_path": UPSTREAM, "license": "Apache-2.0", "protocol": "static_all_spectra"},
            }
            (folder / "instance.json").write_text(json.dumps(instance, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8")
            if split != "dev":
                (folder / "reference.json").write_text(
                    json.dumps({"pka": reference, "threshold": threshold}, sort_keys=True) + "\n", encoding="utf-8")
            splits[split].append(name)
    (out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copytree(PACKAGE / "checker", out / "checker", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "SOURCE.md").write_text(
        "# AISLE pka-estimation, static source\n\n"
        "Built by prepare_source.py from a clone of MasterAI-EAM/ai-scientists-last-exam (Apache-2.0),\n"
        "task " + UPSTREAM + ". The 45 upstream spectra are copied byte for byte (all distinct by sha256);\n"
        "one instance is one indicator volume. The reference and threshold were read from the upstream\n"
        "verifier's text and are written only into the validation and test instances.\n\n"
        "One unknown indicator: the splits are disjoint as images and identical as chemistry. See the\n"
        "package's development_records/01_SPLITS.md.\n", encoding="utf-8")
    print(json.dumps({"instances": sorted(n for ids in splits.values() for n in ids), "splits": splits,
                      "spectra": len(files), "reference_count": len(reference)}, indent=2))


if __name__ == "__main__":
    main()
