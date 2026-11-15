# Four target colours on one plate, one open-loop plan

You plan plates for four target colours at once. The instance below lists the
four targets as CIELAB (`targets`, in well order), each reagent's CIELAB colour
(`base_colors`), the budget and the success threshold. A plate is four recipes:
recipe `i` goes to well `i` and is aimed at `targets[i]`. A recipe is integer
microlitres of `Red`, `Green`, `Blue` and `water`, each from 0 to 200, summing
to exactly 200, and no other field.

The plan is open loop: all plates are fixed before any is run, and you see no
measurement. The lab runs them on a fixed simulator. For each target, the best
CIEDE2000 distance over every plate counts; the instance's score is the mean of
those four best distances (lower is better), and a target is solved when its
best distance is at most the threshold. At most `budget.max_attempts` plates;
one more fails the whole plan. A plate with any invalid recipe is rejected.

Plan format:

```json
{"plates": [{"recipes": [{"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50},
                         {"Red": 50, "Green": 50, "Blue": 50, "water": 50}], "reasoning": "short reason"}]}
```

The equal splits above show the format only; they are not an answer to any target.
