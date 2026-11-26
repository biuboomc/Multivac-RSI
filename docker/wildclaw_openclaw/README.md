# The WildClawBench OpenClaw task image

The image the WildClaw evaluator runs each task and each grading pass in, with
every grader dependency carried so that grading reaches no package index. Why
that is necessary, and what it is instead of, is in
`examples/task_packages/wildclawbench_openclaw/development_records/01_OFFLINE_GRADING.md`.

Three steps, in order, on a host that can reach a package index:

```bash
docker/wildclaw_openclaw/prepare_offline_context.sh
docker/wildclaw_openclaw/build_and_push.sh <wildclawbench-checkout> <tag-suffix>
```

`prepare_offline_context.sh` stages `wheels/` and `ms-playwright/` in this
directory with the host's own pip; both are gitignored, because they are one
machine's binaries rather than the recipe. `build_and_push.sh` then runs
`docker build --network none`, so what the image gets is only what was staged.

What it refuses, before it builds: a `requirements.txt` that has drifted from
the pinned task statements (`warmup_requirements.py --check`), an unstaged
context, and -- after the build -- an image whose `Config.Env` differs from
the one it replaces, a `docker history` holding this deployment's proxy, a
lost tool, or any upstream warmup line that does not exit 0 with
`--network none`. It records the replaced digest and the new one in its output
directory; the new tag is new, so nothing is overwritten.

| file | what it is |
| --- | --- |
| `Dockerfile` | the derived image: one layer for the requirements, one for the Playwright browsers |
| `requirements.txt` | the twelve distributions the pinned task statements ask pip for, floors included |
| `warmup_requirements.py` | derives that list from a checkout; `--check` compares, `--lines` prints the warmup lines verbatim |
| `prepare_offline_context.sh` | stages the wheels and the browsers so the build needs no network |
| `build_and_push.sh` | builds, diffs against the replaced image, checks every warmup line offline, pushes, records the digests |
| `built_images.md` | one entry per build: the digest pushed, the digest it replaced, and the versions it installed |
