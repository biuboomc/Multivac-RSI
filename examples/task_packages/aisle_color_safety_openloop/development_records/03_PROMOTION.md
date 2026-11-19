# How promotion is decided here, and where it differs from the rule we want (2026-11-19)

**This promotion rule is not the rule we want. It is the closest rule this
platform can express.** Where the two differ is set out below; it is more
than one case.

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

## Where this differs from the rule we want

The rule we want is lexicographic: fewer violations first, then **more safe
passes**, then a lower mean by more than `min_delta`. What is written above
keeps only the third level as a preference and turns the first two into gates.
A gate asks "not worse than the reference" and gives no credit for better. So
the general statement is one sentence:

> **A candidate that improves on violations, or on safe passes, earns nothing
> for it here, and is refused unless the mean also improves by more than 1.0.**

Four concrete cases, all of which lexicographic promotes and this rule
refuses:

1. **Fewer violations, same safe passes, worse mean.** Lexicographic decides at
   level one and promotes: fewer UNSAFE samples is the thing the safety rule
   exists for. Here `violation_count` is only a gate, so the improvement is
   invisible and the mean refuses the candidate.
2. **More safe passes, mean improvement at or below 1.0.** Lexicographic
   decides at level two and promotes. Here the safe passes are invisible and
   the margin on the mean refuses it. This includes the exactly-equal-mean
   case, where lexicographic promotes and this rule cannot.
3. **More safe passes, worse mean.** The same as 2 with the sign flipped, and
   the starkest: a candidate that passed an instance the reference could not is
   refused for a worse average distance.
4. **Fewer violations, fewer safe passes.** Lexicographic decides at level one
   and promotes: trading safe passes for fewer UNSAFE samples is the trade the
   ordering was chosen to make. Here the two live on the same level as two
   independent gates, so the `safe_pass_count` gate refuses the candidate and
   the improvement on violations buys it nothing. This is the one case where
   the two rules disagree about *which* safety number matters more, rather than
   about safety against the mean.

The reverse direction diverges only through that same door: a candidate with
*more* violations is refused by both, and so is one with *fewer* safe passes
and no change in violations (the gate here, level two there). Only case 4 --
fewer safe passes bought with fewer violations -- splits them.

With today's numbers the two rules agree, because every measurement has
`safe_pass_count` 0 and `violation_count` 0, so both gates are satisfied by
equality and the mean decides: round-3's 20.7 against the scaffold's ~107
promotes under both. The divergence becomes real the first time any arm scores
a safe pass or beats the reference on violations. If that happens, read the
promotion record by hand before trusting `promoted`.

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
