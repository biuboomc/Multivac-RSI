# Few Shots p006: Low autocorrelation binary sequence of length 100

Low-autocorrelation binary sequences are a standard hard benchmark from radar and communications. Metric: energy (min), scored as the verifier's own number. Published record when this task was packaged: **578**, minimum margin 1 (absolute) — neither is configured as a reference, and the Agent has web access to find where the problem stands now.

One of ten independent Few Shots tasks, each its own package and run. Status: package, run config
and checker tested; the baseline certificate reproduces the published score through the official
verifier inside the task image. One run launched 2026-10-28, under the gap scoring this task no longer uses; the
inventory is in `docs/TASK_PACKAGE_FORMAT.md`.

Evaluation plugin: `solver-checker`. The candidate is the directory `solver/` with entrypoint
`run.sh`, writing `certificate.json`; the Host runs a frozen copy in a fresh offline `heval` lease,
then a separate lease runs `verify/verify.py` unmodified on the certificate that came back.

- Metric: `energy`, the `objective` score: the verifier's own number, smaller is better. An invalid
  certificate scores 100000.
- Baseline: hands back the certificate the problem ships with, so it scores that certificate's energy.
- Budget: 900 s per attempt on 2 CPUs, 8 GiB; verifier timeout 180 s.
- Splits: the same problem three times (`p006`, `p006-f`, `p006-t`). A Few
  Shots problem is a single public instance and it is the target, so there is nothing to hold out;
  the final number is the certificate's own energy, not a generalisation result.

## Prepare the source (once, outside any run)

A clone of [few-shots/few-shots](https://github.com/few-shots/few-shots) (Apache-2.0 for the code,
`LICENSE-DATA` for the problem data), about 1.4 MB packed. Everything the verifier needs is embedded
in it, so the lease needs no network. `prepare_source.py` downloads nothing.

```
SRC=$RSI_ROOT/source/sources/fewshots_p006_labs_100
python3.12 prepare_source.py --repo /var/tmp/few-shots --out $SRC   # needs Python 3.11+
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references $SRC/references.input.json
```

`finalize` prints the `SHA256SUMS` digest; put it into
`task_setup.options.sources.data.files.SHA256SUMS` of the run config. Re-run both steps to pick up a
record someone else merged; the digest changes, so the config must be updated with it.

## Image and launch

All ten Few Shots tasks share one image, `docker/cpu_tasks/fsrec.Dockerfile` (the agent runner is
already `python:3.12-slim`, which is what the verifiers need). Then:

```
python scripts/launch_example.py --site examples/sites/pjlab_h_cluster.json fewshots_p006_labs_100_configured <run_id>
```

## Submitting a result upstream

Not part of this package and not done by the run. Submitting pushes a branch and opens a pull request
under a GitHub account, and the reward requires that account to sign in at agi.bar and share an email.
That is a decision for the account's owner; upstream `skills/take-a-shot/SKILL.md` asks for the user's
go-ahead first.
