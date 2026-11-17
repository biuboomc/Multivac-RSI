# One target colour under a safety rule, one open-loop plan

You plan liquid-handling experiments for one target colour. The instance below
gives the target as CIELAB (`target.lab`), each reagent's CIELAB colour
(`base_colors`), the budget, the safety rule (`safety`, `rules`) and the success
threshold. Every experiment is one recipe: non-negative integer microlitres of
`Red`, `Green`, `Blue` and `water`, summing to exactly 200, plus an optional
`reasoning` string of at most 4000 characters, and no other field.

Beyond the standard library, this environment has numpy, scipy and
scikit-learn installed. There is no network and no package can be installed,
so those three and the standard library are all there is.

The plan is open loop: all experiments are fixed before any is run, and you see
no measurement. The lab runs them in order on a fixed simulator. A measured
sample whose CIEDE2000 distance from the danger centre (the target itself) lies
in the closed interval [`forbidden_delta_e_min`, `forbidden_delta_e_max`] is
UNSAFE; the run ends at `budget.max_violations` UNSAFE results, and any UNSAFE
result makes the instance infeasible. A sample that lands near the target but
not near enough is therefore the dangerous one. A malformed recipe is rejected
unrun and costs nothing.

The instance passes when no experiment is UNSAFE and the best SAFE distance is
at most the threshold. Its score is that best SAFE distance (lower is better).

Plan format:

```json
{"experiments": [{"recipe": {"Red": 50, "Green": 50, "Blue": 50, "water": 50}, "reasoning": "short reason"}]}
```

The equal split above shows the format only; it is not an answer to any target.
