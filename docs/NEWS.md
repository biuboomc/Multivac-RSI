# News

Newest first. Moved here from the README on 2026-11-21.


- **[2026/12/25]** **Multivac-RSI is open-sourced**: we publicly release **Multivac-RSI**, aiming to build a general-purpose recursive self-improvement platform for general tasks across general scenarios through an algorithmic **Unified Loop** and an environmental **Unified Gate** ([Paper PDF](https://arxiv.org/pdf/2612.39353) · [Project Page](https://biuboomc.github.io/multivac-rsi-site/)).

- **[2026/11/20]** **AC002 is released**: the v0.2 development line — a little over nine hundred commits on top of
  AC001 — was consolidated and merged into `main`. `main` is fast-forwarded, no force push; the one commit `main` had
  that this line did not, AC001's release merge, is recorded as merged without changing the tree, because its tree is
  identical to a commit this line already descends from. The full-suite result for the release tree is in that merge
  commit's message. What ships: evaluation plugins outside the core distribution, weights generations that keep one
  LoRA adapter each, a training-length gate on the `trl` path, a launch check that says what it did and did not verify,
  the inbound entry, the observation module, and task packages for AISLE chemistry, OSWorld, WildClaw, RoboCasa365 and
  the AIME 2026 harness variant. **Read the eight AC002 disclosures in the [release notes](RELEASE_NOTES.md)
  first**: one held-out improvement in the whole matrix and it is a single run; a drop-and-count rule that is one
  adapter's property and not the platform's; a written "must not start" that the platform does not enforce; and a
  self-distillation run whose training data taught the model to claim a program's result as its own derivation, which
  no check in the platform can see.

- **[2026/11/08]** **AC001 is released**: the release line was merged into `main` (merge commit `adb99171`, a
  fast-forward for `main`, no force push, `main`'s existing history preserved), and the release line itself also stays on
  the remote as `release/r1-unified-20261103`. The full suite on that tree is
  **5119 passed / 22 skipped / 0 failed**. Shipping along with it are the **9 disclosures** in the
  [release notes](RELEASE_NOTES.md) and the **12 entries** in
  [known issues](KNOWN_ISSUES.md) — both pages should be read before use.
  This release also split one outcome word in two: a session that kept writing heartbeats while the transport was cut by
  the far end is now recorded as **`transport_lost`**, carrying the clock and turn count of the last heartbeat, while
  `missing_session_report` is kept only for a session that really never said anything; **the reason for the cut itself is
  still unknown**, see known issues entry 12. New [usage documentation](USAGE.md): installing, self-checks, launching,
  watching a run, reading scores, reclaiming space, and the few things you will run into.

- **[2026/11/05]** **A configured loop can get through a round on its own**: a `loop` can now declare its own model
  (`loop.driver`, the same shape as `monitor_driver` / `judge_provider`, with the handle wrapped by the run's budget),
  the framework runs the reference evaluation declared by the task to completion by itself before gating
  (`loop.reference_timeout_s`, one hour by default),
  a candidate states for itself which surface it changed (`changed_surface`) and whether it is repeating itself
  (`repeats_earlier`), and step rows start recording what an operation **says itself** rather than only its name
  (`stated`, recorded as `{truncated_chars, head}` when over the limit). All configured model calls converge on
  **one** credential setting, `RSI_DRIVER_KEY`. Two further adapted competitor algorithms (RSIHub's nine stages,
  FlashRSI's single `evolve`) landed in `src/multivac_rsi/loop_operations/`, **deliberately not registered** as entry points.
  What these runs do and do not show is in entry 6 of the [AC001 release notes](RELEASE_NOTES.md).
- **[2026/11/03]** **The AC001 release line**: the documentation was rewritten around "three kinds of registration +
  everything else is configuration"; layering went from a platform component to a **registered algorithm object** in
  `multivac_rsi.loop_operations`, and `layers.py` was retired; evaluation became fully configurable (zero, one or several
  profiles, and one run may mix permissions); the contract for a managed model service became independent of the serving
  library; the site configuration became one file per machine, kept outside every checkout. The real state of each of
  these, and the parts that are not proven, are written in the [AC001 release notes](RELEASE_NOTES.md).
- **[2026/10/27]** The Monitor gained an **improvement step chart**: the x axis is the tokens the whole layer stack has
  consumed so far, the y axis is the best score up to that moment, each step is labelled with the Agent's own description
  of the change, and the decisions of the upper-layer Agents are drawn in the layered swimlanes below.
  See the [Monitor console](MONITOR_CONSOLE.md).
- **[2026/10/27]** Codex is wired in as a budgeted Responses harness (its own profile, resuming after a stream break,
  hosted web search turned off), and a worker reading evaluation state now retries automatically when the Gate connection drops.
- **[2026/10/26]** Five new **CPU solver tasks** (ROADEF 2020 RTE, EPFL LUT-6, ROADEF 2026 segment routing,
  MIPLIB 2017 primal, IEA37 wind farm layout), all carried by the same `solver-checker` evaluation plugin;
  new **stop on score** (stop as soon as a candidate reaches the target score), a per-lease CPU ceiling, a Claude Code
  harness profile, and a **local site configuration** that moves every site-dependent value out of the repository.
- **[2026/10/26]** One EPFL LUT-6 three-layer stack run (Claude Code + claude-opus-5-5) brought the held-out
  mean LUT ratio down from 1.9256 to 1.4008. **This is n=1 with no control arm, and it cannot be read as evidence that
  layering works**; for the paired comparison done later, and what it fails to show, see entry 1 of the
  [AC001 release notes](RELEASE_NOTES.md).
- **[2026/10/23]** **Run nodes**: a run can record a startup node (workers ready, reference evaluation finished, Agent not
  yet started), later runs fork from that node, and the results match running directly; new **storage ceilings and
  reclamation tools** for runs and for the site.
- **[2026/10/18]** **Multi-layer RSI**: L persistent Agents stacked on one and the same L0 trajectory, only L0 is evaluated,
  and the upper layers improve the next layer's harness top-down at L0's round boundaries.
- **[2026/10/17]** Every compute backend is an **SCP-Lab device** (one device description, state machine, execution record
  and set of error codes); the read-only **Monitor console** went live.
- **[2026/10/16]** The five reproduction tasks were unified onto the same `configured` Task Setup, and all task-specific startup code was retired.
