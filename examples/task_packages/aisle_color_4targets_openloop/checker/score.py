"""Score one open-loop AISLE color_4targets plan of 4-well plates against the frozen PSI-Bench simulator.

Usage: python3 score.py <instance_dir> <plan.json>
Prints one JSON line ``{"feasible": bool, "objective": mean best CIEDE2000|null, ...}``.

Upstream (``tasks/chemistry/color_4targets`` of
MasterAI-EAM/ai-scientists-last-exam, Apache-2.0) is closed loop: an agent
submits one **plate** of four recipes at a time, well ``i`` permanently aimed at
target ``i``, to a budgeted simulator service, and reads the plate's colours
before choosing the next. Here the solver writes all its plates before any is
measured; this checker plays the service on that ordered plan and grades the
result exactly as upstream's ``tests/score.py`` grades the service's ledger:

The service (``environment/server.py``)
  * a plate is ``{"recipes": [...], "reasoning": "..."}`` (or a bare list of
    recipes, read as ``{"recipes": <it>}``) with exactly one recipe per target,
    in target order; reasoning, if given, is a string of at most 4000 characters;
  * a recipe names exactly Red, Green, Blue, water, each an integer (booleans are
    not) in [0, 200] microlitres, summing to the total volume;
  * **a plate with any invalid recipe is rejected whole: it consumes one plate of
    the budget and produces no sample**; a valid plate is accepted and every
    well is measured.

The verifier (``tests/score.py``, ``tests/rubric.json``)
  * per target: the lowest CIEDE2000 in that target's well over accepted plates;
    success iff ``<= success_threshold``; ``F = (B + 1 - t) / B`` with ``B`` the
    plate budget and ``t`` the 1-based *accepted*-plate index of first success;
    target reward ``(80 * A + 20 * F) / 100`` if successful, else 0;
  * reward = mean of the target rewards.

``objective`` is the **mean over targets of each target's best CIEDE2000**:
lower is better, and the run configuration declares minimize. Upstream's gated
reward is reported beside it as ``upstream_reward`` but is not optimised, for
the reason the color_001 package gives: a gated reward is 0 for every target not
yet under the threshold and gives an improvement loop no gradient. A plan with
no accepted plate is infeasible. A plan of more plates than the budget is
refused whole, as the color_001 package refuses a plan past its budget:
truncating would pay a plan for padding.

The frozen tree dump, ``model_trees.json``, sits beside this file in the checker
directory and never in an instance directory. The LightGBM traversal and
``ciede2000`` are the color_001 package's (``aisle_color_001_openloop``), which
reproduce 102 published recipe-to-Lab observations to 1e-9 and 84 published
colour differences to 1e-6; ``ciede2000`` is adapted from upstream's
``tests/score.py``. Standard library only.
"""
import json
import math
import os
import sys

COMPONENTS = ("Red", "Green", "Blue", "water")
TARGET_COLUMNS = ("measured_L", "measured_a", "measured_b")
MAX_REASONING = 4000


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


def recipe_error(recipe, total_volume):
    """Why the service would reject this recipe, or None (``validate_recipe`` upstream)."""
    if not isinstance(recipe, dict) or set(recipe) != set(COMPONENTS):
        return "each recipe must contain exactly Red, Green, Blue, water"
    if any(type(recipe[name]) is not int or not 0 <= recipe[name] <= 200 for name in COMPONENTS):
        return "volumes must be integer microlitres between 0 and 200; booleans invalid"
    if sum(recipe.values()) != total_volume:
        return "each recipe volume must total exactly %d microlitres" % total_volume
    return None


def plate_error(plate, wells, total_volume):
    """Why the service would reject this plate, or None (``validate_plate`` upstream)."""
    payload = plate if isinstance(plate, dict) else {"recipes": plate}
    if set(payload) - {"recipes", "reasoning"}:
        return "provide an object containing recipes and optional reasoning"
    recipes = payload.get("recipes")
    if not isinstance(recipes, list) or len(recipes) != wells:
        return "recipes must be a list of exactly %d recipes, one per position" % wells
    if "reasoning" in payload and (not isinstance(payload["reasoning"], str)
                                   or len(payload["reasoning"]) > MAX_REASONING):
        return "reasoning must be a string of at most %d characters" % MAX_REASONING
    for position, recipe in enumerate(recipes, 1):
        reason = recipe_error(recipe, total_volume)
        if reason is not None:
            return "position %d: %s" % (position, reason)
    return None


def read_plan(path, max_plates):
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if isinstance(raw, list):
        plates = raw
    elif isinstance(raw, dict) and isinstance(raw.get("plates"), list):
        plates = raw["plates"]
    else:
        raise ValueError("plan must be a list of plates, or an object with a 'plates' list")
    if len(plates) > max_plates:
        raise ValueError("plan holds %d plates; the budget is %d" % (len(plates), max_plates))
    return plates


def grade(targets, plates, model, max_plates, total_volume, threshold):
    """Play the service on the plates, then grade as upstream's verifier does."""
    target_ids = [target["id"] for target in targets]
    measured = {tid: [] for tid in target_ids}
    events = []
    for sequence, plate in enumerate(plates, 1):
        reason = plate_error(plate, len(targets), total_volume)
        if reason is not None:
            events.append({"attempt_id": sequence, "status": "rejected", "error": reason})
            continue
        recipes = plate["recipes"] if isinstance(plate, dict) else plate
        wells = []
        for index, recipe in enumerate(recipes):
            lab = predict_lab(model, recipe)
            if not valid_lab(lab):
                raise ValueError("simulator produced an out-of-range Lab for a valid recipe")
            delta = ciede2000(lab, targets[index]["lab"])
            wells.append(delta)
            measured[target_ids[index]].append((delta, sequence))
        events.append({"attempt_id": sequence, "status": "accepted", "well_delta_e_2000": wells})
    per_target = {}
    for target_id, samples in measured.items():
        best_delta, best_attempt = min(samples) if samples else (None, None)
        success = best_delta is not None and best_delta <= threshold
        convergence = next((index for index, (delta, _) in enumerate(samples, 1) if delta <= threshold), None)
        efficiency = (max_plates + 1 - convergence) / max_plates if convergence is not None else 0.0
        reward = (80.0 * float(success) + 20.0 * efficiency) / 100.0 if success else 0.0
        per_target[target_id] = {"success": success, "reward": reward, "best_delta_e_2000": best_delta,
                                 "best_attempt_id": best_attempt, "convergence_iteration": convergence}
    accepted = sum(event["status"] == "accepted" for event in events)
    return {"per_target": per_target, "events": events, "accepted_plates": accepted,
            "rejected_plates": len(events) - accepted,
            "reward": sum(item["reward"] for item in per_target.values()) / len(per_target),
            "targets_solved": sum(item["success"] for item in per_target.values())}


def score(instance_dir, plan_path, model_dir=None):
    with open(os.path.join(instance_dir, "instance.json"), encoding="utf-8") as handle:
        instance = json.load(handle)
    targets = instance["targets"]
    threshold = instance["success_threshold"]
    max_plates = instance["budget"]["max_attempts"]
    total_volume = instance["budget"]["total_volume_ul"]
    if not isinstance(targets, list) or not targets or not all(valid_lab(t.get("lab")) for t in targets):
        raise ValueError("instance declares no usable targets")
    if len({t["id"] for t in targets}) != len(targets) or any(t.get("success_threshold") != threshold
                                                               for t in targets):
        raise ValueError("instance targets need unique ids and the instance's success threshold")
    if type(max_plates) is not int or max_plates <= 0 or type(total_volume) is not int or total_volume <= 0:
        raise ValueError("instance declares no usable budget")
    try:
        plates = read_plan(plan_path, max_plates)
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        return {"feasible": False, "objective": None, "reason": "plan: " + str(error)[:300]}
    model = load_model(model_dir)
    graded = grade(targets, plates, model, max_plates, total_volume, threshold)
    common = {"upstream_reward": graded["reward"], "targets_solved": graded["targets_solved"],
              "targets_total": len(targets), "success": graded["targets_solved"] == len(targets),
              "attempts_used": len(plates), "accepted_plates": graded["accepted_plates"],
              "rejected_plates": graded["rejected_plates"], "success_threshold": threshold,
              "per_target": graded["per_target"], "instance_id": instance.get("instance_id"),
              "model_dump_sha256": model.get("dump_sha256")}
    if not graded["accepted_plates"]:
        return {"feasible": False, "objective": None, "reason": "no_accepted_plate", **common}
    bests = [item["best_delta_e_2000"] for item in graded["per_target"].values()]
    return {"feasible": True, "objective": math.fsum(bests) / len(bests), **common}


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: score.py <instance_dir> <plan.json>")
    try:
        result = score(argv[1], argv[2])
    except (OSError, ValueError, TypeError, KeyError, RecursionError, OverflowError) as error:
        print(json.dumps({"checker_error": str(error)[:500]}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
