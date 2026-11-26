# Images built from this directory

One row per build, newest first. The reference a run reads is the site
profile's `values.wildclawbench_openclaw_image`; this file is the record of
what was built and what it replaced, so a digest in a run's evidence can be
traced back to a recipe without a site profile in hand.

The repository part is a placeholder for the same reason it is everywhere else:
a deployment's registry is a site value. The digest is not.

## `multivac-rsi-wildclaw-graderdeps-20261126`

- image: `{site:user_images}@sha256:f4b6c4ef4761d8984b886f27104882894d91c0550d9176d20206037bd5116917`
- replaced: `{site:user_images}@sha256:2caa05606ee2a8396e049241e8fe393b143c52e9b829377c56008f75e15770f7`
- tag note: this digest was first pushed under a tag carrying the previous
  product name, before the script above moved to the prefix in this heading.
  That earlier tag still resolves to the same digest in the registry, and
  neither tag is read by anything: the site value pins the digest.
- built by: `docker/wildclaw_openclaw/build_and_push.sh`, `--network none`,
  from the context `prepare_offline_context.sh` staged
- upstream task statements it satisfies: commit
  `8e1fde746584ae1a9c49b70526d49a7a572625cd`
- `Config.Env` identical to the replaced image (the build refuses otherwise:
  the inherited proxy in it is what keeps grading hermetic -- see
  `examples/task_packages/wildclawbench_openclaw/development_records/01_OFFLINE_GRADING.md`)
- checked before the push: every one of the 15 foreground `pip install` warmup
  lines, and `playwright install chromium`, exit 0 under
  `docker run --network none`
- 33 distributions added or moved against the replaced image

| requirement | version installed |
| --- | --- |
| `beautifulsoup4` | 4.14.3 |
| `fastapi` | 0.162.5 |
| `numpy` | 2.2.6 |
| `openai` | 2.29.0 |
| `ortools>=9.0` | 9.15.6755 |
| `Pillow` | 12.3.0 |
| `playwright` | 1.65.2 |
| `pymupdf` | 1.28.2 |
| `PyYAML>=6.0` | 6.0.3 |
| `requests` | 2.32.5 |
| `uvicorn` | 0.54.0 |
| `weasyprint` | 70.0 |
