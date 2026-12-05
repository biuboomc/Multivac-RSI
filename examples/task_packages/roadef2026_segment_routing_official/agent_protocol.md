# T-ASR segment routing, scored the way the challenge scores it

You are improving a solver program for the EURO/ROADEF 2026 challenge
(Orange T-Adaptive Segment Routing). Each attempt is a solver directory; the
Host runs it on every instance of a split, one instance at a time, then runs
the official challenge checker on the outputs and scores what it reports.

## What a solution is compared by

The challenge does **not** rank solutions by a single number. For each instance
the checker prints the load of every (arc, time slot) pair, sorted from largest
to smallest. Two solutions of the same instance are compared by that whole
vector, lexicographically: the first position where they differ decides, and
smaller is better.

The vector is dense and fixed-length — every arc in every slot, the zero loads
included — so two solutions of one instance always carry vectors of the same
length, and the comparison never needs a convention for a missing tail.

The first entry of the vector is the largest load anywhere, which is the
quantity usually called MLU. **It is a weak summary of the comparison.** Two
solutions can tie on MLU and still be ranked decisively by lower positions in
the sorted load vector. If you are choosing between two of your own solutions,
compare their vectors, not their MLU alone.

The comparison is made at six decimal places, which is the precision the rules
name. You do not have to arrange this: the Host asks the checker for it. Do not
round or re-derive values at another precision and compare those — six-place
values cannot be recovered from a longer printout, which has been measured on
this suite.

## What your score is, and what it is not

Your at-submit `official_points` on an instance is **the share of the pool at submit time your solution strictly beats**:

    beaten = how many solutions in the pool are strictly worse than yours
             (by the vector comparison above)
    score  = beaten / (size of the pool)        between 0 and 1
    0                                           if your solution is infeasible or missing

Your `official_points` for the attempt is the sum over the instances: between 0 and the
number of instances.

The pool is the reference baseline plus **every attempt of this run that has
already been evaluated**. That mapping — one attempt standing where the
challenge puts one competing team — is ours, not the rules'. The baseline,
ranked against itself, scores 0; a solution that beats it on an instance scores
on that instance. The pool grows as the run proceeds, and that has one
consequence you must hold on to:

> **Raw `official_points` alone is diluted by pool growth: a score lower than
> last round does not mean this round's solution is worse.**

Each completed attempt joins the pool, so by the time you submit your next
attempt the pool contains all of your previous ones. Resubmitting the same
solution scores less, because it now ties one more member; a genuinely better
solution can score less too. The reverse is also true: one bad attempt entering
the pool makes every later attempt look better.

So **cross-round comparison of raw at-submit `official_points` is invalid**. Instead,
each result gives you **same-pool comparable** and **non-diluting head-to-head** fields:

- `pool_size`: how many opponents (`baseline` + prior attempts) this attempt's at-submit score was measured against;
- `designated_attempt_id`: the attempt the whole pool ranks first **now**, by
  the challenge's own points over every attempt (below);
- `designated_current_score`: `designated_attempt_id`'s pool share recomputed over the **exact same current pool**;
- `candidate_current_score`: this attempt's pool share recomputed over the **exact same current pool**;
- `score_gap_to_designated`: `candidate_current_score - designated_current_score` on the same current pool (positive when ahead, negative when behind);
- `candidate_rank`: 1-based rank across the current pool (`1` iff ahead of every prior attempt and the baseline);
- `improved`: true when this attempt, at its completion, became that
  designation and is also ahead of the baseline;
- `vs_designated_wins`, `vs_designated_ties`, `vs_designated_losses`: fixed-denominator head-to-head instance counts (`wins + ties + losses == N`, never diluted by pool growth) comparing this attempt against `designated_attempt_id` (or against the entering champion / baseline when this attempt wins or on round 1);
- `vs_reference_win_rate`: fraction of instances (`wins / N`, in `[0.0, 1.0]`) where this attempt strictly beats the baseline — strictly fixed denominator `N`, never diluted by pool growth.

### Per-instance sanitized feedback (`per_item`)

For each feedback instance, `per_item[instance_id]` provides:

- `feasible`, `measured_value` (this instance's own objective / MLU), `seconds`, `note`;
- `reference_value` (the baseline's objective on this instance) and `record_value` (kept equal to `reference_value` for compatibility);
- `best_seen_value` (the best finite objective observed across the baseline and evaluated candidates so far);
- `vs_designated` (`"better" | "tied" | "worse"`): exact lexicographic comparison on this instance against the same comparison champion counted in `vs_designated_wins/ties/losses`;
- `first_diff_bucket` (`"head" | "mid" | "tail" | "equal"`): fixed rank-cutoff bucket where the descending load vectors first differ (`idx < 10 -> "head"`, `10 <= idx < 100 -> "mid"`, `idx >= 100 -> "tail"`, equal/both-infeasible -> `"equal"`, one-infeasible -> `"head"`), revealing whether gains/losses are in the peak links (`head`) or tail loads (`mid`/`tail`) without exposing vector length or topology;
- `top10_mean`, `top100_mean`, `p95`: summary statistics computed purely from your candidate's own descending load vector when feasible.

The designation — now and at the end of the run — does not use stale at-submit scores.
Every retained attempt is re-ranked against the same pool, all at once, by the
challenge's own points (`max(0, R - nb)`, `nb` = solutions strictly better, `R` a
constant), so the comparison that picks the run's answer is made on one
consistent field.

## Solver container environment and limits

The Host runs your frozen solver directory (`solver/run.sh`) inside an offline
container (`tasr26.Dockerfile`, network disabled) one instance at a time:

- **Installed toolchain & packages**: `python3`, `numpy==2.2.6`, `networkx==3.4.2`, `g++`, and `make`.
- **Per-instance time limit**: `300s` (`time_limit_s: 300`, `grace_s: 60`), `4` CPU / `4` threads, `16 GiB` memory. Any process still running when `run.sh` exits or exceeds the limit is terminated.

## Finishing, and being stopped

**NEVER stop iterating and NEVER ask an operator to finish while run budget
remains.** Your goal is continuous improvement against the current
`designated_attempt_id` across the full budget. Beating the baseline or leading
the current pool (`candidate_rank == 1` or a positive `score_gap_to_designated`)
is only a checkpoint, never a stopping condition.

- **Attack `designated_attempt_id` from diverse, complementary angles.** Whenever
  gains slow, pivot and combine distinct directions: algorithmic architecture,
  multi-demand joint neighborhoods / LNS / ruin-and-recreate, lexicographic
  head/mid/tail peeling, relaxation/MCF guidance, compiled hot-path throughput,
  adaptive time-budget allocation across slots/instances, and portfolio/anytime
  polishing. Analyze `per_item` (`vs_designated`, `first_diff_bucket`,
  `top10_mean`, `top100_mean`, `p95`) and keep submitting stronger candidates.
- **No attempt or round cap.** There is no attempt cap and no round cap in this
  configuration, and the per-attempt token limit is not a signal to hurry — it
  bounds one reply, not the run.
- **Only conclude when the run budget or the layer above ends the run.** If a
  clean handover finish runs, it re-ranks retained attempts, designates one, and
  measures it on the held-out split; an operator stop skips final designation
  and held-out measurement.

## What you are not shown

Held-out reference values, the identities that fingerprint an instance, topology/graph
dimensions, and other attempts' raw per-instance results are never disclosed to you,
whatever the feedback granularity says. You see your own measurements, sanitized
per-instance summaries, and the aggregates the configuration declares.
