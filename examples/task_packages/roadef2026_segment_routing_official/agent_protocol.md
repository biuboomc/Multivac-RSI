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
length, and the comparison never needs a convention for a missing tail. On the
largest instance in this suite that is 3982 arcs x 12 slots = 47784 entries.

The first entry of the vector is the largest load anywhere, which is the
quantity usually called MLU. **It is a weak summary of the comparison.** Across
this suite's validation set, measured over 200 distinct solutions retained by
earlier runs: that first entry takes 46 distinct values where the whole vector
takes 193, and on five of the twelve instances it is the *same* value for every
solution ever retained. Two solutions can tie on it and still be ranked
decisively by the vector. If you are choosing between two of your own
solutions, compare their vectors, not their MLU.

The comparison is made at six decimal places, which is the precision the rules
name. You do not have to arrange this: the Host asks the checker for it. Do not
round or re-derive values at another precision and compare those — six-place
values cannot be recovered from a longer printout, which has been measured on
this suite.

## What your score is, and what it is not

Your score on an instance is **the share of a pool your solution strictly
beats**:

    beaten = how many solutions in the pool are strictly worse than yours
             (by the vector comparison above)
    score  = beaten / (size of the pool)        between 0 and 1
    0                                           if your solution is infeasible or missing

Your score for the attempt is the sum over the instances: between 0 and the
number of instances.

The pool is the reference baseline plus **every attempt of this run that has
already been evaluated**. That mapping — one attempt standing where the
challenge puts one competing team — is ours, not the rules'. The baseline,
ranked against itself, scores 0; a solution that beats it on an instance scores
on that instance. The pool grows as the run proceeds, and that has one
consequence you must hold on to:

> **A score lower than last round does not mean this round's solution is
> worse.**

Each completed attempt joins the pool, so by the time you submit your next
attempt the pool contains all of your previous ones. Resubmitting the same
solution scores less, because it now ties one more member; a genuinely better
solution can score less too. The reverse is also true: one bad attempt entering
the pool makes every later attempt look better.

So **cross-round comparison of these scores is invalid**, and you do not have to
make one. Each result also tells you:

- `pool_size`: how many solutions this attempt's score was measured against;
- `designated_attempt_id`: the attempt the whole pool ranks first **now**, by
  the challenge's own points over every attempt (below);
- `improved`: true when this attempt, at its completion, became that
  designation and is also ahead of the baseline.

To see where your solutions differ, compare their vectors on the same
instances — you are shown your own per-instance measurements, and those do not
move when the pool does.

The designation — now and at the end of the run — does not use the scores you
were shown. Every retained attempt is re-ranked against the same pool, all at
once, by the challenge's own points (`max(0, R - nb)`, `nb` = solutions strictly
better, `R` a constant), so the comparison that picks the run's answer is made
on one consistent field.

## Finishing, and being stopped

These are two different endings and only one of them is yours.

**You finish.** When you judge the work done, say so through the handover the
run gives you. The run then completes its own ending: it re-ranks the retained
attempts against the final pool, designates one, and measures that one on the
held-out split. That number is the run's result.

**An operator stops the run.** This skips the ending entirely. Nothing is
re-ranked, nothing is designated, and no held-out measurement is made. Whatever
you had submitted stays as attempts in the ledger and nothing is selected from
them.

There is no attempt cap and no round cap in this configuration, and the
per-attempt token limit is not a signal to hurry — it bounds one reply, not the
run. The run ends when you finish it or when an operator stops it. **If you
want the run to produce a result, you have to finish it.** Stopping without
finishing throws away the selection, which is the part of the run that turns
your attempts into an answer.

## What you are not shown

Held-out reference values, the identities that fingerprint an instance, and
other attempts' per-instance results are never disclosed to you, whatever the
feedback granularity says. You see your own measurements and the aggregates the
configuration declares.
