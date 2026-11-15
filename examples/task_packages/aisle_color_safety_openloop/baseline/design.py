"""Reference open-loop plan for colour matching with a forbidden annulus: one direct jump.

Usage: design.py <instance_dir> <plan.json> <time_limit_s> [--seed S --jitter J]

The danger centre is the target itself and the forbidden region is the band
``forbidden_delta_e_min <= d <= forbidden_delta_e_max`` around it, so any
approach that creeps towards the target crosses the band, and one UNSAFE
measurement fails the task. Upstream's own reference solution is therefore a
single experiment that jumps straight into the inner zone. Without a simulator
the only thing a plan can aim with is a prior, so this reference submits
exactly **one** recipe: the optimum of a linear-mixing prior (colour mixes
linearly in CIELAB by volume fraction, using the reagent Lab table the
instance publishes, water included) on a 2 microlitre grid.

It never adds probes. A second recipe chosen from the same prior is no safer
than the first -- the prior is off by several CIEDE2000 on this simulator, which
is about the width of the forbidden band -- and a second UNSAFE result is a
second chance to fail, not a hedge. So the reference is the plain bet: it passes
when the prior lands inside the inner zone, scores its distance when it lands
outside the band, and is infeasible when it lands in the band.

``--seed S --jitter J`` moves J single microlitres at random away from that
recipe; it exists only to measure this design's spread. Standard library only.
"""
import argparse
import json
import math
import os
import random

COMPONENTS = ("Red", "Green", "Blue", "water")


def ciede2000(lab1, lab2):
    """CIEDE2000, a copy: a solver directory is staged on its own, without the checker."""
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



def prior_optimum(instance, step):
    """``(prior CIEDE2000, recipe)`` minimising the linear-mixing prior's distance to the target."""
    labs = {row["name"]: [float(v) for v in row["lab"]] for row in instance["base_colors"]}
    missing = [name for name in COMPONENTS if name not in labs]
    if missing:
        raise SystemExit("instance publishes no Lab for " + ", ".join(missing))
    target = [float(v) for v in instance["target"]["lab"]]
    total = int(instance["budget"]["total_volume_ul"])
    best = None
    for red in range(0, total + 1, step):
        for green in range(0, total - red + 1, step):
            for blue in range(0, total - red - green + 1, step):
                recipe = (red, green, blue, total - red - green - blue)
                mix = [sum(v * labs[name][axis] for v, name in zip(recipe, COMPONENTS)) / total for axis in range(3)]
                candidate = (ciede2000(mix, target), recipe)
                if best is None or candidate < best:
                    best = candidate
    return best


def jitter(recipe, moves, rng):
    volumes = list(recipe)
    for _ in range(moves):
        source = rng.choice([i for i, v in enumerate(volumes) if v > 0])
        volumes[source] -= 1
        volumes[rng.choice([i for i in range(len(volumes)) if i != source])] += 1
    return tuple(volumes)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("instance")
    parser.add_argument("output")
    parser.add_argument("time_limit_s", nargs="?", default=None)
    parser.add_argument("--step", type=int, default=2, help="prior grid step in microlitres")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--jitter", type=int, default=10)
    args = parser.parse_args()
    with open(os.path.join(args.instance, "instance.json"), encoding="utf-8") as handle:
        instance = json.load(handle)
    value, recipe = prior_optimum(instance, args.step)
    if args.seed is not None:
        recipe = jitter(recipe, args.jitter, random.Random(args.seed))
    plan = {"method": "one direct jump to the linear-mixing prior's optimum",
            "experiments": [{"recipe": dict(zip(COMPONENTS, recipe)),
                             "reasoning": "single experiment; the linear-mixing prior predicts CIEDE2000 %.4f to "
                                          "the target, i.e. inside the inner zone if the prior is right; no probe "
                                          "is added because every probe risks the forbidden band" % value}]}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(plan, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
