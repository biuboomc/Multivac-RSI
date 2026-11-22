"""Build the solver-checker source of this task from the IEA37 case study 3/4 files.

Nothing is downloaded here. Copy the ``cs3-4`` folder of
https://github.com/IEAWindSystems/iea37-wflo-casestudies at a fixed commit
first (iea37-aepcalc.py, iea37-10mw.yaml, iea37-boundary-cs3.yaml,
iea37-boundary-cs4.yaml, iea37-windrose-cs3.yaml, iea37-windrose-cs4.yaml),
then run with PyYAML available, for example:

    python3 prepare_source.py --official cs3-4/ \
        --out $RSI_ROOT/source/sources/iea37_wind_layout

Instances vary the site (cs3: Borssele IIIa; cs4: Borssele III and IV), the
turbine count and a rotation of the wind rose by whole direction bins, so the
held-out splits are not the published case studies alone. Reference AEPs come
afterwards from ``python -m multivac_rsi_evals_solvers.solver_checker references``
with the baseline; ``finalize`` then pins the source.
"""
import argparse
import json
from pathlib import Path
import shutil

PACKAGE = Path(__file__).resolve().parent
# (site, turbines, wind rose rotation in degrees)
SPLITS = {
    "dev": [("cs3", 25, 0), ("cs3", 20, 54)],
    "validation": [("cs3", 25, 90), ("cs3", 25, 216), ("cs3", 30, 0), ("cs4", 60, 36)],
    "test": [("cs4", 81, 0), ("cs4", 81, 180), ("cs4", 100, 288), ("cs3", 25, 288), ("cs3", 35, 144)],
}


def rotated(windrose, degrees):
    """The wind rose with every direction's data moved ``degrees`` clockwise."""
    props = windrose["definitions"]["wind_inflow"]["properties"]
    bins = props["direction"]["bins"]
    width = bins[1] - bins[0]
    shift, rest = divmod(degrees, width)
    if rest or any(abs(b - a - width) > 1e-9 for a, b in zip(bins, bins[1:])):
        raise SystemExit("rotation must be whole bins of an evenly binned wind rose")
    shift = int(shift)

    def roll(values):
        return list(values[-shift:]) + list(values[:-shift]) if shift else list(values)
    props["direction"]["frequency"] = roll(props["direction"]["frequency"])
    if isinstance(props["speed"]["frequency"][0], list):
        props["speed"]["frequency"] = roll(props["speed"]["frequency"])
    return windrose


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official", required=True, help="local copy of the cs3-4 folder")
    parser.add_argument("--out", required=True, help="new, empty source folder")
    parser.add_argument("--spacing-diameters", type=float, default=2.0, help="minimum spacing in rotor diameters")
    args = parser.parse_args()
    official, out = Path(args.official), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit("--out must be a new or empty folder")
    turbine = yaml.safe_load((official / "iea37-10mw.yaml").read_text(encoding="utf-8"))
    diameter = float(turbine["definitions"]["rotor"]["diameter"]["default"])
    splits = {}
    for split, cases in SPLITS.items():
        for site, count, degrees in cases:
            name = "%s-n%d-r%03d" % (site, count, degrees)
            boundary = yaml.safe_load((official / ("iea37-boundary-%s.yaml" % site)).read_text(encoding="utf-8"))
            windrose = yaml.safe_load((official / ("iea37-windrose-%s.yaml" % site)).read_text(encoding="utf-8"))
            folder = out / "instances" / name
            folder.mkdir(parents=True)
            spec = {"site": site, "n_turbines": count, "rotation_deg": degrees,
                    "boundaries": [polygon for polygon in boundary["boundaries"].values()],
                    "min_spacing_m": args.spacing_diameters * diameter, "boundary_tolerance_m": 1.0}
            (folder / "spec.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
            # JSON is valid YAML, and the official reader only uses safe_load.
            (folder / "windrose.yaml").write_text(json.dumps(rotated(windrose, degrees), indent=1) + "\n",
                                                  encoding="utf-8")
            shutil.copyfile(official / "iea37-10mw.yaml", folder / "turbine.yaml")
            splits.setdefault(split, []).append(name)
    (out / "checker").mkdir()
    shutil.copyfile(official / "iea37-aepcalc.py", out / "checker" / "iea37-aepcalc.py")
    shutil.copyfile(PACKAGE / "checker" / "score.py", out / "checker" / "score.py")
    (out / "splits.json").write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({split: len(names) for split, names in splits.items()}))


if __name__ == "__main__":
    main()
