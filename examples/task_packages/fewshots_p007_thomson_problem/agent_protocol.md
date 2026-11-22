# Few Shots p007 (Thomson problem for 960 points): working protocol

One open problem. Metric: Coulomb energy, smaller is better. Record: **444368.4373479895**. Minimum margin for a submittable breakthrough: 0.000001 (absolute).

## The surface

`solver/run.sh <instance_dir> <output_file> <time_limit_s>` must write a `certificate.json` at
`<output_file>`. The shipped program hands back the certificate the problem ships with, which scores
exactly the published value. Three things you can change:

- `solver/certificates/p007.json` — a certificate kept beside the program, served instead of the
  shipped one. **This is the main path.** A Few Shots submission is data, not the program that found it,
  so a certificate found by a long search during development belongs here; the Host re-verifies it with
  the official verifier either way.
- `solver/search/p007.py` — optional, imported if present, must define
  `improve(problem_id, instance_dir, start, time_limit_s)` returning a certificate object or `None`.
  The evaluation gives it 1800 s on 2 CPUs.
- `solver/solve.py` and `solver/run.sh` themselves.

The starting certificate is written to the output before any search runs, so a search that crashes or
overruns still scores the starting value rather than nothing.

## What you have

The instance directory holds exactly what a Few Shots participant has:

```
problem.toml                 official metadata (direction, epsilon, limits)
PROBLEM.md                   the rule, the certificate format, the baseline, the sources
verify/verify.py             the official verifier, unmodified
baseline/certificate.json    the published starting certificate
record.json                  the record on packaging day; not your score, and possibly stale
```

Run the verifier yourself — it is the ground truth and it is fast:

```
python3 -I <instance_dir>/verify/verify.py <directory holding your certificate.json>
```

It prints one JSON line: `{"valid": ..., "score": "<exact rational>", ...}`. Anything that is not
`"valid": true` scores as infeasible. Read `PROBLEM.md` completely first: the format is strict and
most invalid results are format mistakes. The certificate must be at most 256 KiB.

## How you are scored

On the number the official verifier printed, in the problem's own unit:

```
coulomb_energy = your Coulomb energy        (smaller is better)
```

That is the whole score: no gap, and no record to measure it against. An invalid, missing or
timed-out certificate scores 10000000, which no valid certificate reaches. `feasible_rate` is 1.0 when your
certificate is valid — keep it there.

## Submitting

```
multivac-rsi eval submit-attempt --kind solver_program --path solver --async
```

Every attempt needs `rationale` and `changed_surface`. You get back `coulomb_energy` and `feasible_rate`
on a feedback copy of the problem; keep your own note of what the verifier printed. The directory must
be at most 64 MB and must not contain links.

## Two things to know

- **The instance data is all public and all fixed.** The verifier and the baseline are the same ones
  anyone has, so there is nothing to infer about the evaluation: just make a better certificate.
- **`PROBLEM.md` cites published work, and you can reach the rest.** You have network access through
  the proxy in your environment, so look up where this problem actually stands rather than trusting
  the `record.json` in the instance. The solver the Host runs is offline, so whatever you learn has to
  end up in the program or in its certificate.
