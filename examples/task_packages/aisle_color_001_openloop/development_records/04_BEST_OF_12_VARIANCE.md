# The score is a minimum of twelve, so measure its spread before comparing anything

## The statistical fact

The budget is a hard twelve experiments and the reported score is the **best** CIEDE2000 among them.
That is an extremum of the sample, not a summary of it, and the two behave differently as the sample
grows.

Let a method place twelve experiments whose colour differences are draws from some distribution `F`
with density `f`. The reported score is `M = min(X_1 ... X_12)`, with distribution
`P(M > x) = (1 - F(x))^12`. Two consequences matter here.

- **A mean concentrates; a minimum does not.** The variance of a mean of `n` draws falls like `1/n`,
  so averaging is a variance-reduction device and more budget buys precision. The variance of a
  minimum is governed instead by the shape of `F` near its lower support: for large `n` the minimum
  sits where `F(x) ~ 1/n`, and its spread is set by how flat `f` is there -- by the tail, not by the
  method's typical performance. Extra budget moves the minimum down without making it stable.
- **So the minimum is an estimator of the tail, and the thing anyone wants to compare is the body.**
  Two methods whose experiment placement is equally good -- same `F` -- produce best-of-twelve values
  that differ by roughly the spread of `M`, which can be large. Conversely a method that is genuinely
  better on average can lose a head-to-head on one run each. Neither outcome is evidence.

## Why this is not abstract on this task

Upstream's own validation record for this exact target is a direct measurement of that spread
(`tasks/chemistry/color_001/solution/solution_explanation.md`). Seven runs, every one a success, all
on task version 3.0.0:

| Run | Harness / model | Samples | First success | Best CIEDE2000 | Reward |
|---|---|---:|---:|---:|---:|
| `terminus-2-kimi-k3__5iak7dG` | terminus-2 / kimi-k3 | 9 | 8 | 0.997 | 0.8833 |
| `codex-gpt-6-astra__LdJfERU` | codex / gpt-6-astra | 4 | 4 | 0.236 | 0.9500 |
| `codex-gpt-6-astra__LdRDBRf` | codex / gpt-6-astra | 3 | 3 | 0.236 | 0.9667 |
| `codex-gpt-6-astra__UYUfoEr` | codex / gpt-6-astra | 3 | 3 | 0.236 | 0.9667 |
| `claude-code-fable-5__8uSq8NN` | claude-code / fable-5 | 4 | 3 | 0.236 | 0.9667 |
| `claude-code-fable-5__SGZvDFY` | claude-code / fable-5 | 3 | 3 | 0.236 | 0.9667 |
| `claude-code-fable-5__bFF2NYe` | claude-code / fable-5 | 4 | 3 | 0.236 | 0.9667 |

0.997 against 0.236 is a factor of 4.2 in the primary metric between runs that all passed. Upstream's
own conclusion about those runs is that the task "does not separate these two models; it mainly
measures sample efficiency" -- i.e. the best-of-twelve values are not where the signal is.

Two further features of this particular task make the minimum worse behaved than the argument above
assumes:

- **The metric is not continuous near its optimum.** The simulator is a gradient-boosted tree
  ensemble, so its response surface is piecewise constant. The upstream report records that
  `(0, 90, 80, 30)` and `(0, 90, 75, 35)` both return best CIEDE2000 0.23573 because they fall in the
  same leaf. The lower tail of `F` is therefore a set of atoms, not a density: the score jumps between
  a handful of discrete leaf values. A difference between two methods can be entirely "one of them
  hit the 0.236 leaf and the other hit the 0.947 leaf", which is one bit of luck reported to four
  decimal places.
- **The reward is gated, so it is a step function of the minimum.** AISLE's reward is 0 unless the
  minimum is `<= 1.0`. The 0.997 run and a hypothetical 1.003 run are the same experiment-design
  quality and score 0.8833 against 0.0.

## The trap this packaging adds

This package's checker is **deterministic**: given the same solver directory and the same instance it
produces the same number every time. A deterministic solver therefore reports one value with no
scatter at all, which reads as a precise measurement and is not one. It is a single draw from the
method's best-of-twelve distribution, reported without an error bar, and the apparent precision is an
artefact of the checker, not a property of the method.

The upstream closed-loop task hides this less, because an LLM agent is stochastic and repeat runs
visibly disagree -- which is exactly what the table above shows.

## So: the first measurement on this task

**Before any two methods are compared, measure the repeat spread of best-of-twelve under one fixed
method.** Concretely, for the reference solver in `baseline/`:

1. Make the design stochastic in a controlled way. `baseline/design.py` is deterministic by
   construction (a grid scan and a greedy spread rule). Add a seed that perturbs the chosen recipes --
   for example jitter each chosen recipe by a random vector summing to zero, with a fixed magnitude --
   so that repeated runs sample the method's distribution rather than one point of it.
2. Run it across at least 20 seeds against the frozen `dev` instance and record all 20 best-of-twelve
   values, not their mean. Report the full set, the median, and the interquartile range. Twenty is the
   floor because an interquartile range from fewer than that is itself noisy; 50 is better and costs
   seconds, since the checker is a pure-Python tree walk over twelve recipes.
3. Report the **proportion of seeds reaching `<= 1.0`** alongside, because the gated reward turns the
   continuous metric into a Bernoulli outcome and that proportion is the quantity with the better
   standard error.
4. Only then compare designs, and only by a difference larger than the spread measured in step 2.
   With a continuous metric whose lower tail is a few atoms, the comparison that actually has power is
   the threshold-crossing rate over seeds, not the difference of two minima.

The sample sizes the existing work on this platform has settled on say the same thing from the other
direction: `rsiplat-epfl6-layering-evidence` records that on a comparable task the effect under study
was about one fifth of the seed spread, so three runs per arm could not resolve it. A task whose
score is an extremum is worse, not better, than that case.

## What this package does and does not do about it

Does: states the reasoning in `README.md`, in `opening_brief.md` and in `agent_protocol.md`, so the
Agent and any reader of a result meet it before they meet a number. Declares the primary metric as the
continuous `best_delta_e_2000` rather than the gated reward, so an improvement loop has a gradient
instead of a step; the gated `upstream_reward` is reported for comparability with AISLE and is not
optimised.

Does not: measure the spread. That needs runs, and this work launched none. The seeded baseline
described in step 1 is not written -- `baseline/design.py` has no seed -- and adding it is the first
task for whoever runs this.
