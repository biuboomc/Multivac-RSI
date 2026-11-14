"""Reference open-loop design: a linear-mixing prior plus a spread hedge.

Usage: design.py <instance_dir> <plan.json> <time_limit_s>

The prior is the one the upstream report used for its matched-budget Bayesian
optimisation baseline: colour mixes linearly in CIELAB by volume fraction, the
three reagent Lab values come from the instance (they are published in the task
instruction), and water is taken as CIELAB [100, 0, 0]. Under that prior the
best recipe is found on a 5 microlitre grid over the 200 microlitre simplex.

The prior is wrong -- the simulator is a gradient-boosted tree ensemble with a
piecewise-constant response surface, and the upstream report measures the
prior's own first plate at about 6.6 CIEDE2000 on this target -- so spending all
twelve experiments next to the prior's optimum would buy almost nothing. The
remaining eleven are therefore chosen greedily as the lowest prior CIEDE2000
among recipes at least ``--spread`` microlitres (L1 over the four components)
from every recipe already chosen. That hedges the prior's bias without using
any information the solver is not given.

This is a reference point, not a strong method: it reads no observation,
because an open-loop plan has none to read. Standard library only.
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
    """A copy, because a solver directory is staged on its own.

    The checker is not in the solver's lease, so this cannot import it.
    ``tests/test_aisle_color_001_openloop.py`` holds the two copies to the same
    numbers on the published observation vectors, which is what keeps them from
    drifting apart.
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


def design(instance, step, spread, plan_size):
    target = [float(v) for v in instance["target"]["lab"]]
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
    plan_size = int(instance["budget"]["max_attempts"])
    chosen = design(instance, args.step, args.spread, plan_size)
    if args.seed is not None:
        rng = random.Random(args.seed)
        chosen = [(value, jitter(recipe, args.jitter, rng)) for value, recipe in chosen]
    experiments = [
        {"recipe": dict(zip(COMPONENTS, recipe)),
         "reasoning": "experiment %d of the plan; linear-mixing prior predicts CIEDE2000 %.4f; chosen "
                      "from a %d microlitre grid keeping at least %d microlitres L1 from the earlier "
                      "experiments" % (index, value, args.step, args.spread)}
        for index, (value, recipe) in enumerate(chosen, 1)]
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"method": "linear-mixing prior with spread hedge", "experiments": experiments},
                  handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
