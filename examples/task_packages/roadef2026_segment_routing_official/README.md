# ROADEF/EURO 2026 Orange: T-Adaptive Segment Routing, scored as the challenge scores it

Status: package and run configs written; the frozen source is prepared and pinned
(`SHA256SUMS = 32ea186b…`, 137 files, 71.3 MiB); task image not rebuilt for this package, no run
launched.

This is the sibling of `roadef2026_segment_routing`, and the difference is the whole point of it:
that package scores a **scalar projection** of the challenge's comparison, this one scores the
comparison. Both are kept, because the older one's numbers are already measured and re-freezing its
source would move its evaluator fingerprint.

Evaluation plugin: `solver-checker` (`multivac_rsi_evals_solvers.solver_checker`). The candidate is the
directory `solver/` with entrypoint `run.sh`; the Host runs a frozen copy in fresh offline `heval`
leases, one instance at a time (a run past the time limit is a timeout; processes left when
`run.sh` exits are killed), then a separate lease runs the fixed checker. Feedback (validation) and
final (test) instances stay Host-private.

- Baseline: `baseline/igp.py`: no segment-routing path, so every demand follows IGP shortest paths.
- Checker: `checker/score.py` runs the official checker **at `--max-decimal-places 6`** and reports
  the objective, the whole load vector run-length encoded, and the precision it was printed at.
- Splits: dev = setA (20), validation = setB (12), test = setX (12)
- Source: `$RSI_ROOT/source/sources/roadef2026_segment_routing_official`

## How a solution is scored

The challenge compares two solutions of one instance by the **whole sorted load vector**,
lexicographically (rules 2.5.1, Subject 3.3): every (arc, slot) load, descending, first difference
decides, smaller is better. The vector is dense and fixed-length — every arc in every slot, zeros
included, 47784 entries on setB-08 — so two solutions of one instance always carry vectors of the
same length and the comparison needs no convention for a missing tail.

**What an attempt records at submit is not the rules' points** (changed 2026-11-28). Scored at
submit, `max(0, R - nb)` was flat at the top: the baseline, ranked against its own vector, got `R`,
and so did every candidate nothing in the pool beat — smoke `tasr26offsmoke-20261128i` recorded 60
for the baseline and for two candidates strictly better on 9 of 12 instances. An attempt now records,
per instance, the **share of the pool it strictly beats** (`beaten / |pool|`, the form decided on
2026-11-26), so the baseline records 0. Those numbers are measured against different pools and are
not an order: the best attempt and `improved` come from the designation below, recomputed over one
pool, and the final protocol's arms are ranked against each other (`rescore_arms_symmetrically`).
The rules' points are what the **designation** applies:

The score of one instance is points against a pool, as the rules score a phase:

```
nb  = how many solutions in the pool are strictly better (by the vector comparison)
pts = max(0, R - nb)            0 if the solution is infeasible or missing
```

and an attempt's score is the sum over the instances. The pool is the reference baseline plus every
attempt of the run already evaluated. **That mapping — one attempt where the challenge puts one
competing team — is ours, not the rules'.**

### Why six decimal places are asked of the checker, not computed here

Six places cannot be recovered from the checker's default twelve. Measured on setB-08: of the three
rounding rules tried, the closest is truncation and it still disagrees with the checker on 3 entries
of 47784, in both directions, while rounding half up disagrees on 18385. The twelve-place print is
itself a lossy rendering of a double.

### R, and what it costs

`R` is a **declared constant** in the run config, not the pool size. The rules set it per phase from
the number of participants (their example: n = 7, R = 5), so `max(0, ·)` genuinely binds there.

`R` is 200 in the formal config. The reason is not resolution — it is that this run has **no attempt
cap**, so the pool keeps growing and any fixed `R` eventually clips. What clipping does is
directional:

> A solution scores 0 on an instance when **at least `R` solutions are strictly better** than it
> (ties do not count toward `nb`). So the clip only flattens solutions already worse than `R`
> others; it cannot touch the ranking near the top, which is where selection happens.

Measured on run #1's retained solutions — 12 instances × 31 solutions = 372 (solution, instance)
pairs, at six places (`measured-R-resolution-20261126.md`):

```
R        pairs the clip touches    distinct per-instance point values (sum over 12)
R=5           245 / 372                        43
R=10          208                              58
R=20          125                             116
R=30           11                             193
R=50            0                             193
no clip         0                             193
```

Two things to read off it. While `R >= max(nb)` the clip never fires, so an attempt's total is
`12R - Σ nb` — every non-clipping `R` is the same measurement up to an additive constant, giving
the identical ranking and the identical number of distinct totals. And `R = 30` already costs
nothing on that data even though it touches 11 pairs, because all 11 have `nb = 30` and nothing else
maps to 0 points. `R` below 20 collapses the field.

With `R = 200` the clip cannot fire until the pool holds 200 solutions, because `nb` counts pool
members and so can never exceed the pool's size. Until then every total is exactly `12 × 200 − Σ nb`:
a constant we chose, minus the number of (solution, instance) dominations. The constant is the same
for every attempt in the run, so **`R` has no bearing on which attempt is chosen** — it sets the
units of the reported number and nothing else.

That is also why these totals are **not on the challenge's scale and must not be compared with its
published results**. Those were scored at that phase's own `R`, over one solution per team, against
the other teams; a number here is scored at our `R`, over attempts of a single run treated as teams,
against that run's own earlier attempts. Same formula, different constant and a different field. A
total of, say, 2100 out of 2400 says how this run's attempts rank against each other and says
nothing about how they would place.

The smoke config uses a small `R` on purpose — see the note beside it for why the two differ.

## What is reported beside the score

`worst_instance_mlu` and `mean_instance_mlu` are reported in `objective` mode, which consults no
reference and no pool. They are the numbers that **mean the same thing in two different rounds**: a
pool score does not, because every completed attempt joins the pool, so a sequence of improving
solutions can score flat or falling against a strictly stronger field each time. `agent_protocol.md`
tells the Agent this and tells it to compare vectors, not pool scores, when judging its own work.

The final designation does not use the stale at-submit scores: every retained attempt is
re-ranked against the final pool at once, so the comparison that picks the run's answer is made on
one consistent field. Alongside the official designation, each evaluation result and `best_scored_attempt()`
also report same-pool recomputed and non-diluting metrics so monitoring and agents never compare
stale at-submit scores across different pool sizes:

- **Same-pool comparable fields**: `designated_current_score`, `candidate_current_score`,
  `score_gap_to_designated`, `candidate_rank`, and `pool_size` (and `best_scored_attempt()` reports
  the current `pool_share` as `score` alongside `score_at_submit`).
- **Fixed-denominator head-to-head fields** (invariant to pool growth): `vs_designated_wins`,
  `vs_designated_ties`, `vs_designated_losses` (against the current designated attempt, or against
  the entering champion / baseline when the candidate wins or on round 1), and `vs_reference_win_rate`.
- **Sanitized `per_item` enrichment** (zero topology leakage): `vs_designated` (`"better"|"tied"|"worse"`),
  `first_diff_bucket` (`"head"|"mid"|"tail"|"equal"` with fixed cutoffs `<10`, `10..99`, `>=100`),
  self-vector quantiles (`top10_mean`, `top100_mean`, `p95`), `reference_value`, `best_seen_value`,
  and `record_value` (kept for compatibility).

So two different numbers are both correct and they are not the same number. The `official_points`
figure recorded at submit time reflects the pool as it stood when that attempt was scored, while
`candidate_current_score` / `designated_current_score` and the designation reflect the recomputed
current/final pool. Read `score_at_submit` as historical context, and the same-pool / head-to-head
metrics and designation as the consistent comparison.

## Prepare the source (once, outside any run)

Official files: [Orange-OpenSource/.../challenge-roadef-2026](https://gitlab.com/Orange-OpenSource/network-optimization-tools/challenge-roadef-2026) (MIT, head `533033d6`): repository with `instances/setA` (20), `setB` (12), `setX` (12); checker release `checker-v1.2.4-x86-64_linux` (2,599,952 B, statically linked). Download them only after review; nothing in this package downloads.

```
SRC=$RSI_ROOT/source/sources/roadef2026_segment_routing_official
python3 prepare_source.py --official challenge-roadef-2026/ --checker-binary checker-v1.2.4-x86-64_linux --out $SRC
# references from the baseline (run inside the task image; only for trusted solvers).
# --detail is required here: without it the references are bare numbers and the pool
# score has no baseline vector to compare against.
python -m multivac_rsi_evals_solvers.solver_checker references --detail \
  --config examples/run_configs/roadef2026_segment_routing_official_configured.json --source $SRC \
  --solver examples/task_packages/roadef2026_segment_routing_official/baseline \
  --work /tmp/tasr26-official-refs --jobs 8 > refs.json
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references refs.json
```

`finalize` writes `references.json` and `SHA256SUMS` and prints the digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. The plugin verifies every
listed file before the run starts.

The source prepared on 2026-11-26 carries the instances of the older source **byte for byte**,
checked against that source's own `SHA256SUMS` rather than against its files, so the two packages
are measured on the same instances. Its references were recomputed at six places and therefore
differ from the old ones by up to one unit in the sixth decimal (largest: setB-09, 1.0e-06; 19 of 44
identical) — that difference is expected, and these references can only be compared with the old
ones for closeness, never for equality.

## Image and launch

Solver container environment (`docker/cpu_tasks/tasr26.Dockerfile`, offline `network: none`): `python3`,
`numpy==2.2.6`, `networkx==3.4.2`, `g++`, and `make`, with a `300s` per-instance solver time limit (`4` threads / `4` CPU / `16 GiB` memory in the official config).

Build `docker/cpu_tasks/tasr26.Dockerfile` from the pinned agent runner, push it, and replace
`REPLACE_WITH_TASR26_DIGEST` in the run config (Agent worker, worker leases and evaluator share it). Then:

```
python scripts/launch_example.py --site examples/sites/SITE.json roadef2026_segment_routing_official_configured <run_id>
```

## Open items

- The checker reports `saturations_length` and the Host checks the expanded vector against it, but
  the **references** do not carry that field. That is deliberate: a reference is pinned inside the
  source's `SHA256SUMS`, so a corrupted `references.json` is caught before any scoring, while a
  candidate's result has no manifest and so has to declare its own length.
- Whether the Agent's own split should receive the baseline's load vector beside its objective is
  not settled. Today it does, because dev references have always been staged whole; the per-task
  rows disclose the number alone either way. See
  `design-tasr26-official-metric-20261126.md` §15.2 for the three options.
- `minimum_delta` on `official_points` is 0.0 and per-round "improved" on a pool score conflates
  "my solution got better" with "the pool got stronger". The final selection does not depend on it
  (it re-ranks over the final pool), but promotion feedback within a round does.
