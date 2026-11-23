# Task-package validation — 2026-11-24

Base platform commit: `9f3f8bdc309d6662ede7d5f5a92affedcafbb7f7`.
Benchmark commit: `920cb49d016aca727f4c6fe24fe17f82a8bcdf99`.

Scope: four two-layer free-Agent configurations; MiniCPM-o 4.5 weights produced
through the training service; native Tool-Free audio and the explicitly adapted
`minicpmo-native-text-tool-v1` Tool-Augmented interface. The cyber task port is
deferred at the user's request pending source access.

## Checks performed

* Local portable checks: **74 passed**, including the four configurations through
  the real site loader and RunConfig plugin checks, all 800 canonical case hashes,
  application/compilation of the transport overlay against the pinned upstream
  files, incremental tool frames, checkpoint/code separation, held-out records,
  trained-artifact authorization, scoped credentials and failed-attempt usage.
* Linux related regressions: **1,305 passed, 8 skipped**. This covers task packages,
  registered plugins, evaluation compute, configured lifecycle, layers, all four
  harness selections, site/launch configuration, image assembly and credentials.
* Final incremental Linux checks: **32 passed, 2 skipped**, covering the final task
  code plus all layer declarations and the repository's code-statistics tables.
  The two optional upstream-source checks passed locally with the pinned checkout.

The initial complete suite recorded **10,583 passed, 69 failed, 35 skipped**.
After fixes and moving test temporary files to a filesystem with enough free
space, **67 of those 69 failures passed** on recheck. The remaining two were the
new layer-declaration snapshots and code-statistics totals; both passed in the
final incremental checks. There was no additional complete-suite run after those
last changes. Windows-only failures in existing shell/curses/path tests are not
treated as Linux runtime results.

These checks use protocol fixtures and mock compute. **No GPU lease, training,
real model API request, TTS/ASR experiment or mu-Bench performance measurement was
launched.** Actual images, checkpoint compatibility, full voice assets, model
routes and native tool behavior still require deployment validation. The initial
training method is text-dialogue LoRA of the LLM backbone, not joint audio training.
