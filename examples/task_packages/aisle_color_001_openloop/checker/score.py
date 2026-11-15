"""Score one open-loop AISLE colour-matching plan against the frozen PSI-Bench simulator.

Usage: python3 score.py <instance_dir> <plan.json>
Prints one JSON line ``{"feasible": bool, "objective": best CIEDE2000|null, ...}``.

The solver never sees the simulator. It writes a plan of at most
``budget.max_attempts`` recipes; this checker is the only side that holds the
model, so the experiment budget is enforced by construction rather than by
network isolation. The frozen tree dump, ``model_trees.json``, sits **beside
this file** in the checker directory and never in an instance directory: the
solver-checker backend copies the whole instance directory into the solver's
own lease, so a model kept there would be readable by the very program it
scores (the first packaging did exactly that; see
development_records/07_MULTITARGET.md). Each recipe is validated exactly as the upstream experiment
service validates a proposal (the four components, nonnegative integers in
microlitres, summing to ``budget.total_volume_ul``); an invalid recipe is
*rejected* -- it spends budget and produces no sample -- and a valid one is
*accepted* and measured. The measurement is this module's own prediction from
the frozen LightGBM bundle, dumped to plain JSON by ``prepare_source.py``, and
the colour difference is CIEDE2000 against the instance's target.

``objective`` is the lowest CIEDE2000 over accepted samples: lower is better,
and the run configuration declares ``metric.objective = "minimize"``. The
upstream reward (an 80/20 gate on attainment and convergence efficiency) is
reported alongside it but is not the optimised quantity, because a gated reward
is 0 for every plan that has not yet reached the threshold and would give an
improvement loop no gradient at all.

Standard library only, so the evaluator image needs nothing but python3.

``ciede2000`` is adapted from ``tests/score.py`` of
MasterAI-EAM/ai-scientists-last-exam (Apache-2.0); its structure and the
stdlib-only constraint are theirs. The LightGBM traversal and everything else
here is ours.
"""
import json
import math
import os
import sys

COMPONENTS = ("Red", "Green", "Blue", "water")
#: The bundle's regressors, in the order that makes a Lab triple.
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
#: Upstream's own audit tolerance for a recomputed colour difference.
DELTA_E_AUDIT_TOLERANCE = 1e-6


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def valid_lab(value):
    return (isinstance(value, list) and len(value) == 3
            and all(finite(item) for item in value) and 0 <= value[0] <= 100)


def ciede2000(lab1, lab2):
    """CIEDE2000 with kL=kC=kH=1, angles in radians.

    Adapted from the upstream verifier so that a number this checker reports can
    be compared with a number upstream reported for the same pair of Lab values.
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


def leaf_value(node, features):
    """Walk one LightGBM tree from ``dump_model()`` down to its leaf."""
    depth = 0
    while "leaf_value" not in node:
        depth += 1
        if depth > 4096:
            raise ValueError("tree is deeper than any LightGBM model should be")
        if node.get("decision_type") != "<=":
            raise ValueError("unsupported split decision_type: " + repr(node.get("decision_type")))
        index = node["split_feature"]
        if type(index) is not int or not 0 <= index < len(features):
            raise ValueError("split names a feature outside the bundle's schema")
        threshold = node["threshold"]
        if not finite(threshold):
            raise ValueError("non-finite split threshold")
        node = node["left_child"] if features[index] <= threshold else node["right_child"]
    value = node["leaf_value"]
    if not finite(value):
        raise ValueError("non-finite leaf value")
    return float(value)


def predict_one(dump, features):
    """Raw prediction of one dumped regression booster.

    A regression booster's prediction is the sum of its trees' leaf values; the
    dump's leaf values already carry the shrinkage, which is why no learning
    rate appears here. ``average_output`` (random-forest boosting) would divide
    instead, and a multiclass dump would interleave trees, so both are refused
    rather than guessed at.
    """
    if int(dump.get("num_class", 1)) != 1 or int(dump.get("num_tree_per_iteration", 1)) != 1:
        raise ValueError("only a single-output booster is supported")
    if dump.get("average_output"):
        raise ValueError("average_output boosters are not supported")
    objective = str(dump.get("objective", ""))
    if not objective.startswith("regression"):
        raise ValueError("unsupported booster objective: " + objective)
    trees = dump["tree_info"]
    if not isinstance(trees, list) or not trees:
        raise ValueError("booster carries no trees")
    for tree in trees:
        if int(tree.get("num_cat", 0)) != 0:
            raise ValueError("categorical splits are not supported")
    return math.fsum(leaf_value(tree["tree_structure"], features) for tree in trees)


def predict_lab(model, recipe):
    """The frozen simulator's Lab prediction for one recipe."""
    features = [float(recipe[name]) for name in COMPONENTS]
    return [predict_one(model["boosters"][name], features) for name in TARGET_COLUMNS]


#: Where the frozen dump lives: next to this checker, outside every instance.
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(model_dir=None):
    path = os.path.join(model_dir or MODEL_DIR, "model_trees.json")
    with open(path, encoding="utf-8") as handle:
        model = json.load(handle)
    if tuple(model.get("feature_columns", ())) != COMPONENTS:
        raise ValueError("model feature order must be " + ", ".join(COMPONENTS))
    if tuple(model.get("target_columns", ())) != TARGET_COLUMNS:
        raise ValueError("model target schema must be " + ", ".join(TARGET_COLUMNS))
    if set(model.get("boosters", {})) != set(TARGET_COLUMNS):
        raise ValueError("model must hold exactly three Lab boosters")
    return model


def classify(recipe, total_volume):
    """Why the experiment service would reject this recipe, or None."""
    if not isinstance(recipe, dict) or set(recipe) != set(COMPONENTS):
        return "recipe must name exactly " + ", ".join(COMPONENTS)
    for name in COMPONENTS:
        value = recipe[name]
        if type(value) is not int or isinstance(value, bool) or not 0 <= value <= total_volume:
            return "volumes must be integers in [0, %d] microlitres" % total_volume
    if sum(recipe[name] for name in COMPONENTS) != total_volume:
        return "volumes must sum to %d microlitres" % total_volume
    return None


def read_plan(path, max_attempts):
    """The solver's ordered experiment plan, or a reason it cannot be read."""
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict) and isinstance(raw.get("experiments"), list):
        entries = raw["experiments"]
    else:
        raise ValueError("plan must be a list, or an object with an 'experiments' list")
    if len(entries) > max_attempts:
        # Truncating here would pay a plan for padding past its budget, so the
        # whole plan is refused instead.
        raise ValueError("plan holds %d experiments; the budget is %d" % (len(entries), max_attempts))
    recipes = []
    for entry in entries:
        if isinstance(entry, dict) and "recipe" in entry:
            recipes.append(entry["recipe"])
        else:
            recipes.append(entry)
    return recipes


def score(instance_dir, plan_path, model_dir=None):
    with open(os.path.join(instance_dir, "instance.json"), encoding="utf-8") as handle:
        instance = json.load(handle)
    target = instance["target"]["lab"]
    threshold = instance["target"]["success_threshold"]
    max_attempts = instance["budget"]["max_attempts"]
    total_volume = instance["budget"]["total_volume_ul"]
    if not valid_lab(target) or not finite(threshold) or threshold < 0:
        raise ValueError("instance declares no usable target")
    if type(max_attempts) is not int or max_attempts <= 0 or type(total_volume) is not int or total_volume <= 0:
        raise ValueError("instance declares no usable budget")
    try:
        recipes = read_plan(plan_path, max_attempts)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        return {"feasible": False, "objective": None, "reason": "plan: " + str(error)[:300]}
    model = load_model(model_dir)

    events, measured = [], []
    for attempt_id, recipe in enumerate(recipes, 1):
        reason = classify(recipe, total_volume)
        if reason is not None:
            events.append({"attempt_id": attempt_id, "status": "rejected", "recipe": recipe,
                           "observed_lab": None, "delta_e_2000": None, "error": reason})
            continue
        lab = predict_lab(model, recipe)
        if not valid_lab(lab):
            # The frozen model is in range over the simplex; an out-of-range Lab
            # would mean the dump is not the bundle, not that the plan is bad.
            raise ValueError("simulator produced an out-of-range Lab for a valid recipe")
        delta = ciede2000(lab, target)
        events.append({"attempt_id": attempt_id, "status": "accepted",
                       "recipe": {name: recipe[name] for name in COMPONENTS},
                       "observed_lab": lab, "delta_e_2000": delta, "error": None})
        measured.append((delta, len(measured) + 1))

    if not measured:
        return {"feasible": False, "objective": None, "reason": "no_accepted_experiment",
                "attempts_used": len(events), "rejected_proposals": len(events)}
    best_delta, _ = min(measured, key=lambda item: item[0])
    convergence = next((index for delta, index in measured if delta <= threshold), None)
    success = best_delta <= threshold
    efficiency = (max_attempts + 1 - convergence) / max_attempts if convergence is not None else 0.0
    reward = (80.0 * 1.0 + 20.0 * efficiency) / 100.0 if success else 0.0
    return {
        "feasible": True,
        # Lower is better; the run configuration declares minimize.
        "objective": best_delta,
        "best_delta_e_2000": best_delta,
        "success": success,
        "success_threshold": threshold,
        "convergence_iteration": convergence,
        "accepted_samples": len(measured),
        "rejected_proposals": len(events) - len(measured),
        "attempts_used": len(events),
        "upstream_reward": reward,
        "delta_e_series": [delta for delta, _ in measured],
        "target_id": instance["target"].get("id"),
        "asset_sha256": instance.get("sim", {}).get("asset_sha256"),
        "model_dump_sha256": model.get("dump_sha256"),
    }


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <plan.json>")
    try:
        result = score(argv[1], argv[2])
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError) as error:
        # A checker that cannot read its own instance is broken infrastructure,
        # not an infeasible plan, so it says so and exits nonzero.
        print(json.dumps({"checker_error": str(error)[:500]}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
