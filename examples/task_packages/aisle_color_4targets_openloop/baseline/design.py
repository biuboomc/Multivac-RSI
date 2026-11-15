"""Reference open-loop plan for color_4targets: the colour package's design, once per well.

Usage: design.py <instance_dir> <plan.json> <time_limit_s> [--seed S --jitter J]

Each of the four wells is aimed at its own target for the whole run, so this
reference plans each well on its own with the reference design of the
colour package (aisle_color_001_openloop/baseline/design.py, copied here because
a solver directory is staged alone): a linear-mixing prior in CIELAB by volume
fraction (reagent Lab table from the instance, water taken as [100, 0, 0], as
the upstream report's Bayesian-optimisation prior assumed), its optimum on a
5 microlitre grid first, then the prior's next-best recipes kept at least
``--spread`` microlitres (L1) apart. Plate ``k`` holds the ``k``-th recipe of
every well. It reads no observation: an open-loop plan has none. Every plate
it writes is valid, so it spends the full plate budget.

What it ignores, on purpose, is the one thing upstream's instruction points at:
"every well's observation is also information about the other targets". With
no observation inside a trial that information cannot be used here, but a plan
can still share exploration across wells. That is left to the candidates.
Standard library only.
"""
import argparse
import json
import math
import os
import random

COMPONENTS = ("Red", "Green", "Blue", "water")
#: The prior's assumption for water, as the upstream report states it.
WATER_LAB = (100.0, 0.0, 0.0)


def ciede2000(lab1, lab2):
    """CIEDE2000, a copy: a solver directory is staged on its own, without the checker.

    ``tests/test_aisle_color_4targets_openloop.py`` holds it to the checker's copy.
    """
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    c_mean = (c1 + c2) / 2
    g = (1 - math.sqrt(c_mean ** 7 / (c_mean ** 7 + 25 ** 7))) / 2
    ap1, ap2 = (1 + g) * a1, (1 + g) * a2
    cp1, cp2 = math.hypot(ap1, b1), math.hypot(ap2, b2)
    h1 = math.atan2(b1, ap1) % math.tau if cp1 else 0
    h2 = math.atan2(b2, ap2) % math.tau if cp2 else 0
    dl, dc = l2 - l1, cp2 - cp1
    dh = h2 - h1
    if cp1 * cp2 == 0:
        dh = 0
    elif dh > math.pi:
        dh -= math.tau
    elif dh < -math.pi:
        dh += math.tau
    d_h = 2 * math.sqrt(cp1 * cp2) * math.sin(dh / 2)
    lm, cm = (l1 + l2) / 2, (cp1 + cp2) / 2
    if cp1 * cp2 == 0:
        hm = h1 + h2
    elif abs(h1 - h2) <= math.pi:
        hm = (h1 + h2) / 2
    elif h1 + h2 < math.tau:
        hm = (h1 + h2 + math.tau) / 2
    else:
        hm = (h1 + h2 - math.tau) / 2
    t = (1
         - 0.17 * math.cos(hm - math.radians(30))
         + 0.24 * math.cos(2 * hm)
         + 0.32 * math.cos(3 * hm + math.radians(6))
         - 0.20 * math.cos(4 * hm - math.radians(63)))
    sl = 1 + 0.015 * (lm - 50) ** 2 / math.sqrt(20 + (lm - 50) ** 2)
    sc, sh = 1 + 0.045 * cm, 1 + 0.015 * cm * t
    theta = math.radians(30) * math.exp(-(((math.degrees(hm) - 275) / 25) ** 2))
    rc = 2 * math.sqrt(cm ** 7 / (cm ** 7 + 25 ** 7))
    rt = -rc * math.sin(2 * theta)
    x, y, z = dl / sl, dc / sc, d_h / sh
    return math.sqrt(max(0.0, x * x + y * y + z * z + rt * y * z))


def prior_labs(instance):
    """Each component's assumed Lab, in COMPONENTS order."""
    published = {entry["name"]: [float(v) for v in entry["lab"]] for entry in instance["base_colors"]}
    missing = [name for name in COMPONENTS[:3] if name not in published]
    if missing:
        raise SystemExit("instance publishes no Lab for " + ", ".join(missing))
    return [published[name] for name in COMPONENTS[:3]] + [list(WATER_LAB)]


def candidates(total, step):
    """Every recipe on the ``step`` grid of the ``total`` microlitre simplex."""
    for red in range(0, total + 1, step):
        for green in range(0, total - red + 1, step):
            for blue in range(0, total - red - green + 1, step):
                yield (red, green, blue, total - red - green - blue)


def design(instance, target, step, spread, plan_size):
    target = [float(v) for v in target]
    total = int(instance["budget"]["total_volume_ul"])
    labs = prior_labs(instance)
    scored = []
    for recipe in candidates(total, step):
        mix = [sum(volume * labs[i][axis] for i, volume in enumerate(recipe)) / total for axis in range(3)]
        scored.append((ciede2000(mix, target), recipe))
    scored.sort(key=lambda item: (item[0], item[1]))
    chosen = [scored[0]]
    for value, recipe in scored[1:]:
        if len(chosen) >= plan_size:
            break
        if all(sum(abs(a - b) for a, b in zip(recipe, other)) >= spread for _, other in chosen):
            chosen.append((value, recipe))
    # A spread that no longer admits enough recipes still has to fill the plan.
    for value, recipe in scored:
        if len(chosen) >= plan_size:
            break
        if all(recipe != other for _, other in chosen):
            chosen.append((value, recipe))
    return chosen


def jitter(recipe, moves, rng):
    """Move ``moves`` single microlitres between random components, keeping the total.

    Only used with ``--seed``: it turns this deterministic design into a draw
    from a distribution of designs around it, so repeated seeds measure the
    spread of best-of-twelve (development_records/04_BEST_OF_12_VARIANCE.md).
    """
    volumes = list(recipe)
    for _ in range(moves):
        sources = [i for i, v in enumerate(volumes) if v > 0]
        source = rng.choice(sources)
        target = rng.choice([i for i in range(len(volumes)) if i != source])
        volumes[source] -= 1
        volumes[target] += 1
    return tuple(volumes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance")
    parser.add_argument("output")
    parser.add_argument("time_limit_s", nargs="?", default=None)
    parser.add_argument("--step", type=int, default=5, help="grid step in microlitres")
    parser.add_argument("--spread", type=int, default=40, help="minimum L1 separation in microlitres")
    parser.add_argument("--seed", type=int, default=None,
                        help="perturb each chosen recipe with this seed (default: none, deterministic)")
    parser.add_argument("--jitter", type=int, default=10,
                        help="with --seed, microlitres moved at random per recipe")
    args = parser.parse_args()
    with open(os.path.join(args.instance, "instance.json"), encoding="utf-8") as handle:
        instance = json.load(handle)
    plates_budget = int(instance["budget"]["max_attempts"])
    rng = random.Random(args.seed) if args.seed is not None else None
    columns = []
    for target in instance["targets"]:
        chosen = design(instance, target["lab"], args.step, args.spread, plates_budget)
        if rng is not None:
            chosen = [(value, jitter(recipe, args.jitter, rng)) for value, recipe in chosen]
        columns.append(chosen)
    plates = [{"recipes": [dict(zip(COMPONENTS, column[k][1])) for column in columns],
               "reasoning": "plate %d: each well's %d-th linear-mixing-prior recipe for its own target, kept "
                            "at least %d microlitres L1 from that well's earlier recipes" % (k + 1, k + 1, args.spread)}
              for k in range(plates_budget)]
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"method": "per-well linear-mixing prior with spread hedge", "plates": plates}, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
