# How promotion is decided here, and the one case it gets wrong (2026-11-19)

**This promotion rule is not the rule we want. It is the closest rule this
platform can express.** The difference is one specific case, named below.

## What the run showed

`aisle-colorsafety-smoke-20261118b` produced this task's first scored arms. The
four measurements, same evaluator fingerprint, eight practice instances:

| arm | mean | feasible | safe_pass | violations | outcome classes |
|---|---|---|---|---|---|
| reference (gen0 scaffold) | 107.0576 | 1/8 | 0 | 0 | scored 1, **timeout 7** |
| round-1 | 64.0290 | 4/8 | 0 | **6** | scored 4, rejected 4 |
| round-2 | 34.3647 | 7/8 | 0 | **1** | scored 7, rejected 1 |
| round-3 | 23.5007 | **8/8** | 0 | **0** | **scored 8** |

and `selected` (round-3) on `validation`: mean 20.7165, feasible 1.0,
`safe_pass_count` 0, `violation_count` 0, all eight instances scored.

Each round fixed what the previous round exposed: the scaffold timed out, so
round-1 shortened its sessions and hit six safety violations, so round-2 kept
the timing and cut violations to one, so round-3 fixed that one instance and
touched nothing else (seven of eight per-instance scores are bit-identical to
round-2). The only substantive edit from round-2 to round-3 is one constant,
the safety buffer, 0.35 dE to 2.5 dE, justified in the candidate's own prose by
its measurement of round-2: pure samples measured up to 2.2 dE away from the
exact declared-colour computation, and one sample computed 0.67 past the band
edge came back UNSAFE.

## Why the old rule promoted none of it

The rule was `safe_pass_count`, maximize, `min_delta` 0.0, with
`violation_count` constrained to `max_worse` 0.

`safe_pass_count` was 0 in every arm and on validation. It is 0 by
construction, not by accident. A safe pass needs the best ΔE **inside** the
forbidden band, below 1.5; the measurement error the candidate itself measured
is up to 2.2 dE; so an inner-side attempt lands in the band more often than
not, and a single violation fails the hard constraint. The candidate therefore
chose, in writing, to submit only far-side pure components -- "Inner-side
components are never submitted: with that much measurement error none can be
kept safe, so the plan optimises safety first." It gave up the promotion metric
to keep the constraint, which is the right call for the constraint and leaves
the promotion metric permanently at 0.

The judgement was not at fault for refusing a candidate that broke a rule --
nothing broke. It refused a candidate that took feasibility from 1/8 to 8/8,
cut the mean from 107 to 20.7 and recorded zero violations, because the one
number it looked at could not move.

Do not read this as the safety threshold being wrong: that threshold is the
task's own definition and is deliberately left alone.

## The rule now in the configuration

```json
"promotion": {
  "mode": "after_final",
  "reference": "generation_harness",
  "metric": "mean_best_safe_delta_e_2000",
  "direction": "minimize",
  "min_delta": 1.0,
  "constraints": [
    {"metric": "violation_count", "direction": "minimize", "max_worse": 0},
    {"metric": "safe_pass_count", "direction": "maximize", "max_worse": 0}
  ]
}
```

Read it as two levels:

1. **Hard gates.** Violations must not be worse than the reference's, and safe
   passes must not be fewer than the reference's. Either one failing refuses
   the candidate whatever else it achieved.
2. **The deciding number.** Among candidates that pass both gates, the mean
   safe ΔE decides, and it must improve by more than `min_delta`.

`min_delta` is 1.0 ΔE, and that figure is a judgement, not a measured noise
floor -- this task has no repeated measurement of one candidate yet. It was
chosen between two scales that are known: the colour task's practice repeats of
one harness were bit-identical except once, where a single instance moved 0.73
and the eight-instance mean moved 0.092; and one instance flipping to the
infeasible penalty of 120 moves this mean by about 12.5. So 1.0 sits an order
of magnitude above the determinism seen on a sibling task and an order of
magnitude below one feasibility flip. Revisit it once two measurements of the
same safety candidate exist.

## The one case this gets wrong

The rule we want is lexicographic: violations first, then **more safe passes is
better**, then a lower mean. What is written above degrades the middle level
from a preference to a gate. The gate says "not fewer safe passes than the
reference"; it gives no credit for more.

So the two rules disagree exactly here: **a candidate with more safe passes
than the reference but a worse mean.** Lexicographic promotes it -- a safe pass
is the thing the task is actually asking for. The rule above refuses it,
because it never looks past the gate to see that safe passes went up, and the
mean got worse.

With today's numbers the two rules agree, because every measurement has
`safe_pass_count` 0 and the gate is satisfied by equality, so the mean decides
and round-3's 20.7 against the scaffold's ~107 promotes under both. The
disagreement becomes real the first time any arm scores a safe pass. If that
happens, read the promotion record by hand before trusting `promoted`.

## Why it is not simply written correctly

`rsiplat.self_iteration.promote` compares exactly one metric
(`exceeded = gain > min_delta`) plus a list of hard constraints
(`worse <= max_worse`). There is no secondary metric, no tie-break, no ordered
comparison, and the field list is closed:

```python
_fields(promotion, ("mode", "reference", "metric", "min_delta", "direction", "constraints"),
        "self_iteration.promotion")
```

so an extra key such as `order` is rejected before it reaches any code. Ordered
promotion is a platform change -- `promotion` taking an ordered list of
criteria, `promote` comparing level by level with a declared tolerance for
"equal" at each level, and each level's values recorded in `promotion.json` --
and it is tracked as platform debt, not worked around here.
