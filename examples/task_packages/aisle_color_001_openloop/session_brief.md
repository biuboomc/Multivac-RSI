# One target colour, one open-loop plan

You plan liquid-handling experiments for one target colour. The instance below
gives the target as CIELAB (`target.lab`, D65, 2 degree observer), the CIELAB
colour of each reagent (`base_colors`), and the budget. Every experiment is one
recipe: integer microlitres of `Red`, `Green`, `Blue` and `water`, each from 0
to 200, summing to exactly 200, and no other field.

The plan is open loop: all experiments are fixed before any is run, and you see
no measurement. The lab runs them in order on a fixed simulator and measures
each sample's Lab colour. Your score for the instance is the smallest CIEDE2000
distance between any measured sample and the target (lower is better); a plan
with no valid recipe is infeasible. At most `budget.max_attempts` experiments;
one more fails the whole plan.

Plan format:

```json
{"experiments": [{"recipe": {"Red": 50, "Green": 50, "Blue": 50, "water": 50}, "reasoning": "short reason"}]}
```

The equal split above shows the format only; it is not an answer to any target.
