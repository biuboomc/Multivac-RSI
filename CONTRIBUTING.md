# Contributing


1. Branch from `main`, and run `python -m pytest` before committing (do not add `-q` again: the
   `addopts` in the configuration no longer carries it, and adding one yourself makes it `-qq`, at which
   point pytest does not even print that final `N passed in Xs` line). In a new worktree, generate
   `src/multivac_rsi.egg-info` first; see
   [the section below](#the-first-failure-in-a-fresh-checkout-no-srcmultivac_rsiegg-info).
2. When you change code in `src/multivac_rsi` that the worker uses, rebuild the wheels under `docker/agent-runner/wheels/`
   in step, as a separate commit. The rebuild has to build from a clean `git archive` export directory, not in place: an
   in-place build gets polluted by the gitignored `build/lib/`, which has already put a deleted module back into a wheel.
3. Open a pull request, stating the behaviour change and how it was verified.

Development conventions:

- **Write no task-specific code.** Task differences go into the task package and the run configuration; a new kind of
  evaluation is written as a reusable registered plugin.
- **There are only three kinds of registration.** Device, library, algorithm. Do not call a new configuration choice
  point a registration, and do not add a fourth kind.
- **Site values stay out of the repository.** The storage root, gateway addresses, image registry and project name are
  written only in the `values` of the local site configuration, and configurations and fragments refer to them with
  `{site:NAME}`; `test_committed_examples_carry_no_site_values` checks this, and you can run
  `python scripts/site_leak_check.py` before committing.
- **A generated page gets nothing that was read off the machine.** Some committed pages are a script's
  output (`docs/HARNESS_AVAILABILITY.md` from `scripts/harness_availability_probe.py`). Writing one is
  publishing it, and it is rewritten unattended, which makes it the worst place to decide what may be
  published. So text that came from the machine rather than from the repository — an exception's message, a
  tool's output, a resolved absolute path, the entries of the deployment's run root — stays out: the page
  gets the exception's type, a count, or a file's name, and the full text goes to the generator's untracked
  payload beside it. When you regenerate such a page, **read the whole page before committing it, not the
  diff**: a regeneration rewrites every line, so a name carried over from an earlier run is not an added
  line and a diff-based scan cannot see it. Check it against the producer's own listing — the run root's
  real entries — rather than against a guess at what such a name looks like.
- **Credentials stay out of the repository, out of argv and out of the logs.** They are read into the controller's
  environment only through the site configuration's `credential_files`.
- **Configured model calls recognize exactly one credential setting: `RSI_DRIVER_KEY`.** Which endpoint and which file it
  resolves to is the site configuration's business. `tests/test_one_credential_setting.py` refuses to let any other
  setting shaped like `RSI_*{DRIVER,SOLVER,LLM,API}*KEY` appear in the configurations shipped with the distribution, and
  it first asserts that it really did find configurations to check (a pass must not come from having found nothing). What
  it governs is **model calls**, not every single `RSI_*KEY` in the repository — compute-side credentials
  (`RSI_BRAINBOX_KEY`, for example) are not covered by this rule.
- **A backend declares its capabilities truthfully.** If it cannot do something it refuses; it does not silently degrade.
- **The research belongs to the Agent.** The Host does not pick candidates and does not orchestrate the next round.
- **A result that has not been repeated is called a result that has not been repeated.** One run is n=1, and the
  difference between two runs is not evidence of effect.

## Working in a checkout

What a fresh checkout trips over, and why the package is never installed. This was the README's quick start
until 2026-11-21; the short version is still there.

### Installation and local checks

```bash
pip install 'pytest>=8'          # test dependencies only; do not install multivac-rsi into site-packages
python -m pytest                 # pyproject sets pythonpath = ["src"], so import works without installing
python -m multivac_rsi.run_config examples/run_configs/library_arc_cpu.json --check
```

**Do not run `pip install -e .` or `pip install .`**, not even just to get commands like `multivac-rsi-run`.
The reason is in the next section: a copy of multivac_rsi installed into `site-packages` shadows the checkout at `import` time.
The tests do not need it — `pythonpath = ["src"]` under `[tool.pytest.ini_options]` in `pyproject.toml` makes
pytest put the checkout's `src/` at the front of `sys.path`. When running scripts directly inside the checkout, use
`PYTHONPATH=src python3 scripts/...`; on that path there is no pytest doing it for you.
The `console_scripts` entry points can be replaced by `python -m`: `multivac-rsi-run` is
`python -m multivac_rsi.run_config`, and `multivac-rsi-monitor` is `python -m multivac_rsi.monitoring.server`.

`--check` only checks the configuration, the task package and plugin names; it requests no compute and calls no model.
`--check-plugins` additionally imports the selected plugins and checks their parameters. When running `pytest`, **do not
add `-q`**: `addopts = ""`, so the one `-q` you add yourself is just
`-q` (not `-qq`); the final `N passed in Xs` line is still there, but progress and failure detail get suppressed.
What really swallows the summary line whole is `-qq`, and the comment in `pyproject.toml` records where that came from.

### The first failure in a fresh checkout: no `src/multivac_rsi.egg-info`

**A workspace that has just been cloned or just created with `git worktree add` has no `src/multivac_rsi.egg-info`, and then
the whole test suite breaks off during collection and not one test runs** — and the break looks as if the code were
broken. It is a by-product of building a
wheel, and it is in `.gitignore`, so it does not come along with the repository; without it, the platform resolves not a
single one of the entry points it reads by group name. This has already sent three independent investigations in the wrong direction.

Measured on this release line (commit `c00377ea`, a workspace with no egg-info):

- `python -m pytest` → `Interrupted: 1 error during collection`,
  `2 skipped, 1 error in 18.95s`, **0 tests executed**. The break happens in
  `tests/test_model_service_contract.py`: at import time it already asserts that
  `multivac_rsi.driver_services` must have something registered.
- Adding `--ignore=tests/test_model_service_contract.py` to let it run on →
  **107 failed, 3971 passed, 23 skipped**.
- On a workspace that has egg-info, the measurement at release-line tip `a4d591de` is
  **4097 passed, 22 skipped**, with no failures. That total depends on the machine, so do not take it across machines:
  see the last paragraph of entry 3 in [known issues](docs/KNOWN_ISSUES.md).

Generate it once and it is there — it reads only `pyproject.toml` and does not go through setuptools:

```bash
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata          # generate
PYTHONPATH=src python3 -m multivac_rsi.snapshot_metadata --check   # report differences only, write nothing
ls src/multivac_rsi.egg-info      # entry_points.txt should appear
```

Two things not to get wrong:

- **Do not use `pip install -e .` to generate it**, and do not `pip install .` either. The exact reason is not that
  "the editable installation shadows the checkout" — an editable install produces a forwarder pointing back at `src/`,
  and what it points at is this very checkout. What really does shadow it is **the non-editable one**: a
  `pip install .` (or installing a wheel) copies the source into `site-packages`, that copy belongs to
  whichever checkout it came from, and from then on `import multivac_rsi` in **any** directory hits it first. As this was
  written, `~/.local/lib/python3.10/site-packages/rsiplat/` on this control machine held exactly such a copy,
  dated 2026-09-18; `python -m pytest` is unaffected (`pythonpath = ["src"]`), while
  `python3 -c "import rsiplat"` hits that September copy. So: generate the egg-info with
  `python -m multivac_rsi.snapshot_metadata`, and install not one copy of multivac_rsi itself.
- **Do not generate egg-info with `pip wheel` any more** (which is what used to be written here). Adding
  `--no-build-isolation` fails **silently**: this machine's system `setuptools` is 59.6.0, which
  cannot read the `[project]` section of `pyproject.toml`, so it builds an `UNKNOWN-0.0.0`
  wheel, **generates no egg-info**, and still exits 0. **Without** that flag it does work — measured on 2026-11-05
  it produced `multivac_rsi-0.1.0`, because the internal index offers a newer setuptools — but that needs the network, takes
  minutes, and leaves a `build/` behind, whereas what `verify_snapshot` needs is the same bytes recomputed on a read-only
  snapshot without the network, and one build cannot give that. Rebuilding the wheels under
  `docker/agent-runner/wheels/` still uses `pip wheel`, and still has to build from a clean `git archive` export directory.

It is in `.gitignore`, so never commit it. **The controller's snapshot needs the same metadata**, and there it is
generated at startup from the snapshot's own `pyproject.toml` and recomputed and compared by `verify_snapshot` —
before that existed, only one of 130 snapshots carried it by hand, and every recent successful run has run on that one
tree. See [three kinds of registration](docs/REGISTRATIONS.md#distribution-metadata-in-a-snapshot-is-generated-not-committed).

### Launching an example on your own site

One site configuration per machine, outside every checkout:

```bash
mkdir -p ~/.config/multivac-rsi
cp examples/sites/example.json ~/.config/multivac-rsi/site.json   # fill in this site's values
chmod 600 ~/.config/multivac-rsi/site.json
```

The launcher uses the local one by default and does not need `--site` (use it only to point at another one):

```bash
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run --check-only
python scripts/launch_example.py epfl_lut6_synthesis_configured my-first-run
```

If this machine really has no site values (an external user who has just cloned it to run the tests, say), say so
outright with `touch ~/.config/multivac-rsi/no-site-profile` — the leak check fails closed, and it needs the machine to say
"there are none" rather than inferring it itself.

Switching Agents or adding layers is only a matter of stacking configuration fragments:

```bash
python scripts/launch_example.py layered_epfl_lut6_synthesis my-stack-run \
    --patch agent_claude_code --patch agent_driver_claude_opus --patch layered_epfl_lut6_synthesis_opus55
```

### Watching a run

```bash
multivac-rsi-monitor --config examples/monitor_config.json --runs-root RUNS_ROOT --port 8766   # listens on 127.0.0.1 only
ssh -L 8766:127.0.0.1:8766 CONTROL_HOST                                                 # on your own computer
python -m multivac_rsi.runs                                                                   # the run console in the terminal
python scripts/attempt_curves.py RUNS_ROOT/my-stack-run --csv curve.csv                   # attempt-score and token-score curves
```

The complete deployment steps (private environments, a new compute interface, registering and interacting with other
devices) are in
**[the deployment guide](docs/DEPLOYMENT_GUIDE.md)**.

## The Agent runner image


```bash
pip wheel --no-deps . -w docker/agent-runner/wheels
docker build -f docker/agent-runner/Dockerfile --target full -t REGISTRY/multivac-rsi-agent-runner:TAG .
```

**One agent-runner image, named once by the site configuration.** Example configurations write
`{site:agent_runner_image}` without exception, and not one example configuration carries a digest of its own; an external
deployment builds an image itself, writes that image's digest once in `values.agent_runner_image`, and then every
configuration points at it. Run configurations reference an image by digest, never by a mutable tag. That one image
carries the binaries of all five engines (Claude Code included), so choosing a harness is no longer also choosing an
image; `Dockerfile.claude-code` is left for **a task's own** image — those bases are not built by this
Dockerfile, and some of them do not contain Claude Code.
See the [Agent Runner image](docs/AGENT_RUNNER_IMAGE.md).

This repository **publishes no pre-built image**, and the digests in the example configurations point at this
deployment's private registry. All build inputs are public; for the item-by-item list and the path by which external
users obtain it, see
[the "external acquisition path" section of the same document](docs/AGENT_RUNNER_IMAGE.md#external-acquisition-path-this-repository-publishes-no-images).
