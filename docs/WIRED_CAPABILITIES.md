# Wiring Four New Capabilities into Runtime Paths — Current Status and Remaining Gaps

This note records a wiring pass conducted on 2026-11-02: four capabilities whose contracts, ledgers, refusals, and full test suites had already been written—yet were invoked by almost no runtime execution path—were wired into live runs. **What is genuinely invoked at runtime and what remains definition-only** is itemized below. Explicitly calling out a function that is "defined, tested, and uncalled" as uncalled matters more than the wiring itself.

Measured baseline prior to wiring (after grepping production callers one by one): among the newly added functions, **only** `widen_boundary_view` was ever touched during a run (from the layer coordinator). Every other entry—`commit_boundary`, `undeclared_changes`, all eleven functions in `eval_levels.py`, `review_behavior`, `layered_monitor_rules`, and `LoopStructure.steps()`—was called solely inside its own module.

---

## 1. Improvement Objects: Harness, Data, and "Decision"

### Now Invoked on Real Runtime Paths

- `examples/task_packages/epfl_lut6_synthesis/improvement_objects.json` declares two objects: `epfl6-solver-harness` (whose sole mutable part is `solver`) and `epfl6-benchmark-data` (`instances`, `splits.json`, `references.json`, and `SHA256SUMS`, **all immutable**). `improvement_objects` in `manifest.json` points to this file, and `task_package.load_task_package` reads it via `load_declarations(..., declared_by="task")`. `declared_by` is always **an argument supplied by the loader**; writing `declared_by` inside the file itself is rejected—because a file allowed to claim its own authorship could claim to be `platform`.
- `task_setup.options.improvement_objects` in the run configuration `examples/run_configs/epfl_lut6_synthesis_configured.json` binds each object to its root directory (`workspace:` and `source:data`). The task package states what an object is; only the run knows where it lands on disk.
- `ConfiguredTaskSetup.build()` constructs `VersionLedger(run_dir/control/objects)` whenever declarations or bindings are present, and passes `roots` into `EvalBroker.open_from_package`.
- `EvalBroker._bind_objects()` **unconditionally rejects** any mismatch between declarations and bindings (declaration without root, root without declaration, or objects without a ledger), rather than leaving behind an unversioned declaration.
- `EvalBroker._commit_object_baseline()` invokes **`commit_boundary()`** when the session opens, recording a round-0 baseline version for every object. Without a round-0 version, the first submission has no comparison baseline, and any part mutated beforehand would never be detected.
- `EvalBroker._scan_objects()` invokes **`undeclared_changes()`** inside `_submit_attempt` **before an evaluation is accepted**; if a candidate modifies a part that its declaration forbids mutating (such as benchmark instances), it is rejected right there without being scored. Scan results are retained until the round closes, ensuring that the committed version reflects the exact evaluated state rather than whatever appears in the workspace afterward.
- `EvalBroker._commit_objects()` records a version for each object inside `_complete_record()` and uses `record_result()` to bind the round's score to those versions, where `detail.versions` holds the version IDs of **all** objects in that round and `detail.attempt_id` identifies the submission.

The acceptance question "which harness version and which dataset produced this score?" can now be answered directly from the ledger: `ledger.trace(version_id)` returns `produced_by` (the step, e.g., `round/1/experiment->observe/0`), `lineage`, and `results`; `results[].detail.versions` pins the harness and data versions from the same round together, so asking the same question from the data side yields the exact same answer.

### Remaining Gap: No "Decision" Object

**`improvement_object.ObjectKind` has no `decision` variant.**
Location: `src/multivac_rsi/improvement_object.py:78-90`, where the enum values are `HARNESS / DATA / WEIGHTS / OPERATOR / LOOP`.
`ObjectVersion` (around `:600` in the same file) carries `produced_by`, `parent`, `author`, `note`, and `reverts`, while `VersionResult` carries `metric`, `value`, `step`, and `detail`—all of which express "what score a given version of an artifact achieved." Not a single field can represent "which candidate was chosen out of which candidate set, and on what basis."

Accordingly, **no workaround was invented in this pass**: the ledger can version artifacts, but it cannot record what was selected from among them. In practice, "decisions" currently live in two places across the platform, neither of them inside the ledger:

1. Layer-algorithm activations: `act["decision"]` = `{"kind": ..., "version": ...}`, written to `control/layer/activations.jsonl` (`LayerCoordinator._close` in `src/multivac_rsi/loop_operations/layer.py`). This records how an upper layer disposes of a lower-layer harness at a round boundary.
2. `request_final` / `_keep_reference` in `eval_broker.py`, which writes `<broker root>/candidate_selection.json` (`{attempt_id, kind, selected}`). It records which attempt was chosen, **without recording the basis** or which versions comprised the candidate set.

For a decision to enter the ledger cleanly, it requires at least:
- `ObjectKind.DECISION` (or a peer `Decision` record alongside `ObjectVersion`),
- Candidate set: the list of compared `version_id`s (not merely the winning one),
- Selected `version_id`,
- Basis: metric, numeric value, optimization direction, and **who or what made the decision** (`Performer` / `declared_by`),
- `produced_by`: the same `Step.id` coordinate used by versions, placing the decision and the versions it relied on at the same step.

Without these fields, the ledger can answer "which version produced this score," but cannot answer "what was selected next and why," leaving end-to-end traceability incomplete.

Another agent working externally (registering three external algorithms on epfl6) independently reached the exact same conclusion: because `VersionResult` has signature `(version_id, metric, value: float, ...)`, a selection verdict has nowhere to go short of inventing a dummy metric name and stuffing metadata into `detail`. Both sides read the source independently and arrived at the same finding.

### Fixed: `undeclared_changes` Could Not See Paths Declared by No Part

This was a more urgent defect uncovered by the same external agent, and **it has been fixed in this pass**.

`undeclared_changes` iterates over `changed_parts`, which in turn iterates over the parts present in the two manifests—meaning **only declared parts**. A file written to a path not covered by any declared part appeared in neither manifest and was therefore completely invisible to `undeclared_changes`—even though catching precisely that case is the entire reason the function exists. That external agent consequently had to implement a path-based whole-tree diff inside its own harness because the platform could not detect it.

The fix stays faithful to the module's own design rationale (the docstring on `scan` states explicitly that "undeclared files are never read, which is why identity is not a whole-tree hash"): **never read the contents of undeclared files, but make their existence visible**.
- `ObjectDeclaration.closed_root: bool = False` — asserts that "every path under this object's root directory belongs to some declared part."
- When `closed_root` is `True`, `scan()` records an additional reserved part `UNDECLARED_PART = "(undeclared)"` whose digest hashes the **sorted list of relative path names** not covered by any declared part. **Names only, zero file bytes**, so object identity remains defined over declared parts rather than becoming a whole-tree content hash. This reserved part always has `mutable=False`, ensuring `undeclared_changes` unconditionally flags it and no declaration can whitelist it.
- `ObjectDeclaration.undeclared_paths(root)` exposes that exact path list so refusal messages read `"paths no part declares: hint.json"` rather than `"(undeclared) changed"`.
- No declared part may be named `(undeclared)`, preventing a declaration from shadowing the sole immutable sentinel entry.
- On epfl6, the **data object sets `closed_root: true`** (an extra file dropped into a pinned benchmark source directory changes what a score means). **The harness object cannot be closed**: its root is the research workspace, which legitimately contains `scratch/` and `.rsi/`. That is not an omission—it is an accurate statement by the declaration about its own surface. Because `closed_root` defaults to `False`, every declaration written prior to this pass preserves its exact existing behavior.

### Remaining Gaps: Three Expressiveness Gaps (Externally Confirmed, Untouched in This Pass)

- **`ObjectPart` only carries `mutable: bool`, with no observation scope.** FlashRSI's distinction between `evolve_scope` and `observation_scope` cannot yet be expressed. The role axis itself is no longer missing—`PartRole` now defines our nine native roles (see [Improvement Objects](IMPROVEMENT_OBJECT.md)), and `flashrsi_role()` maps them onto FlashRSI's five—what is missing is the observation-scope axis.
- **`ObjectKind` has no `program` or `solver` variant**, so epfl6's `solver_program` has to be declared as `harness`. That is why Section 1 refers to the versioned solver artifact as a "harness."
- **`fanout` has no step coordinate**, so `fanout: 8` causes all eight candidate versions to share a single `produced_by`. This is also why multi-candidate-per-round algorithms handle batching internally rather than going through `LoopStructure`—and ties directly into the `candidate_batch_refusal` wiring in Section 2: the broker side can now reject oversized batches, while `LoopStructure` still cannot assign each candidate in a batch its own distinct step coordinate.

---

## 2. Unbilled Probe Levels

As documented in the module docstring of `src/multivac_rsi/eval_levels.py`: in `EvalBroker`, whether an evaluation is billed **is literally** whether it enters `self._history` (whose sole `append` lives in `_complete_record`), because both `completed_attempts` and `_stop_holds_research_open` read `len(self._history)`. Three restore invariants pin down exactly where evaluation state may be written on disk: the reference handle must live under `<broker root>/evaluation_runs`, each candidate handle must equal `<broker root>/evaluation_runs/<aid>`, and **every** directory under `evaluation_runs` must correspond to an archived attempt identity. Because an unbilled call has no archived attempt identity, it must write under its own separate receipt tree—**opening a separate tree means none of the three restore invariants ever has to be relaxed**.

### Now Invoked on Real Runtime Paths

- `EvalBroker.levels`: specifies which invocation levels this session executes in addition to the billed `gate` level. An empty tuple reproduces every pre-wiring run (`gate` only), so default behavior is unchanged down to the byte. `_validated_levels()` accepts **unbilled** levels exclusively: because billing in this broker means appending to `_history`—and only the `gate` path ever appends—a second billed level would silently fail to be billed by anything, recreating in silent form the exact bug this feature exists to prevent.
- `ConfiguredTaskSetup(invocation_levels=[...])` -> `load_invocation_level` -> `EvalBroker.open_from_package(levels=...)`. The epfl6 run configuration now declares a `probe` level with `purpose: gate` (it evaluates the exact same validation split used for round scoring, except unbilled—this is the explicit openness widening that the `eval_levels` docstring requires someone to state overtly, and the run configuration is where it is stated), `granularity: aggregate`, `max_candidates: 4`, `max_calls: 120`, and `receipt_root: probe_evaluation`.
- The return value of `_resolve_invocation_level()` inside `_submit_attempt` **is now consumed**. Omitted or explicit `null` still resolves to `gate`; an empty string is still treated as a supplied name and rejected; any level name not active in the current session is rejected rather than ignored.
- `_probe_attempt()`: does not append to `_history`, does not call `_persist_state`, and writes nothing under `<broker root>/evaluation_runs`. Receipts are written under `<broker root>/probe_evaluation/evaluation_runs/<call>/<i>`. `test_a_resume_after_an_unbilled_call_still_restores` directly verifies that none of the three restore invariants was relaxed.
- `_offered_candidates()` -> **`candidate_batch_refusal()`**: rejects calls offering more candidates than the level permits, and rejects passing a `candidates` list on a billed level outright rather than silently ignoring it (an unread key is an unenforced rule).
- **`granularity_refusal()`**: rejects any level promising per-task scores when paired with a `feedback: aggregate` target, explicitly stating in the refusal message that per-task scoring requires migrating the task package rather than flipping a platform switch.
- **`call_budget_refusal()`**: unbilled does not mean unlimited. Call counts are read from the level's own `calls.jsonl` on disk—resume deliberately avoids restoring the probe tree into `_history`, so keeping call counts only in memory would let every resume reset the probe call budget.
- **`billed_attempts()`**: populates `billed_calls` in `iteration_status()`. `completed_attempts` is completely untouched and remains `len(self._history)`.
- `Openness.visible_metrics()` filters the metric dictionary returned to the caller.
- `resolve_probe_profile()`, `sealed_by_position()`, `purposes()`, and `profile_purpose()` are invoked inside `_bind_levels()`. **Only task packages that declare `eval_profiles` reach this branch**: because such packages explicitly assign each profile to a split, an unbilled level may only open the training profile; since a single broker session evaluates only one target and cannot route calls to a second profile, `_bind_levels()` **refuses the binding** rather than silently probing the gate split. Because epfl6 does not use `eval_profiles` (it uses `evaluation_config` + targets), this check does not fire on epfl6—a fact that must be stated plainly.

### Still Defined Only or Uncalled

- **`certify()`** (wired, but reached only on runs with a score stopping threshold): `_complete_record` was already comparing each round's aggregate score against the stopping threshold (`iteration_stop.reached`), yet that check produced no readable verdict—only the side effect of setting `_target_attempt_id`. `_certify_round()` now calls `certify(GATE_LEVEL, ...)` to produce a `CertifiedVerdict` and writes a `certified_verdict` event to the journal. **How the verdict is used has not changed**—stopping is still decided by the same threshold check; this simply records the certified outcome. **When a stopping policy declares no score threshold, there is nothing to certify**, so no event is emitted; most runs today behave this way, including epfl6 (which stops by attempt count). Score-stopped runs such as AIME26 do hit this path. Refusals raised by `certify` itself (for non-certifying levels or non-finite scores) are journaled rather than raised: once an evaluation has finished and been billed, discarding the round just to write a certification entry is unwarranted.
- **`overlap_screen()`** and `OverlapReport`: enabled exclusively on `SEALED_LEVEL`, and requires two explicit ID lists—"declared training item IDs" and "evaluation item IDs." Getting the former requires training data to be modeled as a declared improvement object (Section 1), whereas epfl6's data object declares files rather than item ID manifests. It currently has zero callers and is not a one-line hookup.
- **`cross_mode_refusal()`**: `GATE_LEVEL.products.refuse_cross_mode` is `True`, and the broker really does perform cross-result comparisons (candidate vs. `baseline.comparison: matched_reference_solver` inside `_project_result`). That comparison is the natural hookup point, but both sides must first carry `profile_id`, `level`, and `isolation`, which current reference records lack. Not yet done.
- **`targets_needing_per_task()`**: a migration inventory helper reporting which targets still emit only a single scalar metric. No runtime path calls it.

### A Design Detail That Must Be Stated Explicitly

The `probe_evaluation` directory tree lives **under the broker's own `run_dir`**—specifically `<host run_dir>/heval/probe_evaluation/`—because the broker only knows `_state_path.parent`. `_reject_official_root` rejects `receipt_root` names whose first path segment is in `("heval", "formal_evaluation", "final_evaluation")`; `"probe_evaluation"` is not among them, so it is permitted. Meanwhile, the three restore invariants scan `<broker root>/evaluation_runs/`, and `<broker root>/probe_evaluation/evaluation_runs/` does not sit inside it, so not a single invariant needs relaxing. If you decide that unbilled receipts should not live anywhere inside `heval/` at all, the right change is to pass the host's `run_dir` to the broker—never to relax any of those three invariants. **If you ever catch yourself relaxing any of the three restore invariants, the design has gone wrong somewhere.**

---

## 3. Multi-Party Monitor Rules and a Judge

Prior to this wiring pass, the `multivac_rsi.monitor_reviews` entry-point group was **empty**: an unresolvable judge triggers a `deny` (in `Monitor.review_behavior`, a host-side review rule that fails to execute counts as `deny`, which is the right fail-closed direction), but an empty group meant no review judge could run at all.

### Now Invoked on Real Runtime Paths

- `EvalBroker._layered_monitor_rules()` replaces passing `package.host.monitor_rules` directly; internally it calls **`layered_monitor_rules()`** with sources `[(TASK, package rules), *other parties declared by the run]`. Because all five monitor subjects use `TIGHTEN_ONLY`, **having `TASK` as the sole source yields a byte-for-byte identical result to pre-wiring behavior**—intentionally so, ensuring layering only takes effect when a second party actually supplies rules.
- `ConfiguredTaskSetup(monitor_rules={...})`: a run configuration may declare rules **only on behalf of `user` or `algorithm`**. Task rules come from the task package itself, and platform rules come from the platform; allowing a run configuration to impersonate either would reintroduce the "file claiming its own author" vulnerability one layer higher (and would alter `ReviewRule.host_side`: failed `platform`/`task` reviews fail closed with `deny`, whereas failed `algorithm` reviews only `flag`).
- `load_task_package` now loads the package's own `monitor_rules.json` with `declared_by="task"`. **Previously it stamped `platform`**—another instance of the same authorship bug. Because `host_side` evaluates to `True` for both `platform` and `task`, runtime enforcement semantics did not change, but the declarer recorded in the ledger had previously been wrong.
- `EvalBroker._submit_attempt` now calls **`Monitor.review_behavior()`** immediately after `approve_method` and prior to object scanning and evaluation. The review request carries the current attempt's `rationale` and `changed_surface`, the trajectory of prior submissions (`attempt_id`, `kind`, `rationale`, `changed_surface`), and the previous round's aggregate score—no gold labels and no per-item scores. **When no review rules are declared, it returns `allow` without writing to the journal**, preserving pre-wiring behavior down to the byte.
- `src/multivac_rsi/monitor_judges.py:declared_change_substance` is now registered under `multivac_rsi.monitor_reviews` (a new entry-point group added in `pyproject.toml`). **Before this change, that group was empty**: any review rule failing to resolve a judge raised an exception, and host-side exceptions become `deny`—the right fail-closed direction, except it meant declaring any review rule rejected every submission, making the entire review axis unreachable. This judge inspects the submission trajectory: it rejects submissions lacking `changed_surface`, rationales shorter than `min_chars`, and rationales **identical verbatim** to the immediately preceding submission. That final check is why this belongs in behavioral review rather than static field validation: `audit_evidence` only checks whether `rationale` is non-empty, and anti-cheat fingerprint auditing only checks whether the **payload** was duplicated; no prior check could spot the same story told twice across two distinct candidates.
- The epfl6 run configuration enables this judge under `user` authority with `severity: flag`—flagging without denying is the honest default for the first judge put into service.

### Still Defined Only and Uncalled

- `MonitorRuleSet.merged_with()`: `layered_monitor_rules` merges rules through `DeclarationLedger` rather than calling `merged_with()`. Both enforce identical tighten-only semantics, leaving two parallel implementations.
- `MonitorRuleSet.review_rules(host_side_only=True)`: currently has zero callers.

### A Known Expressiveness Gap (Externally Confirmed by Another Agent)

`eval_levels.Openness` is `(purpose, granularity, public_metrics)`—**it cannot name a specific split, much less a subset of a split**. Consequently, an openness policy such as "expose a specific subset of the training split" can currently only be approximated at whole-target `split` granularity.

---

## 4. Routing the Runner Through `steps()` — **Not Done in This Pass; Completed on 2026-11-03**

> Postscript (2026-11-03): This item has since been implemented in `src/multivac_rsi/loop_runner.py`, outside the 2026-11-02 pass. It resolves every operation in `OPERATION_GROUP` (`multivac_rsi.loop_operations`), orders steps by `CYCLE_ORDER`, passes **only** declared `inputs` by name to each step, rejects any step that fails to return its declared `outputs`, records a `PositionCredit` for every cycle position covered by `Operation.covers`, and executes `newloop` as an outer cycle. `run_config` now accepts a `loop` field. Three CPU jobs (2026-11-03; see `artifacts/loop-runner/HANDOFF.md`) exercised the fine-grained, coarse-grained, and layered paths on epfl6. The paragraphs below preserve the original 2026-11-02 record verbatim.
>
> Three re-anchoring items noted below remain undone: `schedule` and `stalled` still read only `int(view["round"])`, `control/layer/history.json` still uses `rounds[].score`, and round boundaries remain a single held/released pair. Step coordinates for `fanout` are also still absent—the loop runner now **explicitly rejects** `fanout > 1` rather than silently running once.

This item was explicitly left undone in the 2026-11-02 pass rather than left half-finished. At the end of that pass, `LoopStructure.steps()` (`src/multivac_rsi/loop_structure.py:354`) **was still called solely within its own module**: its only production caller was `step_ids()` at `:566` in the same file, which itself had zero callers (`store.steps(key)` in `monitoring/server.py:111` is a same-named method on an unrelated object). `human_step.py` and `instruction_breakdown.py`, added by another agent during the same pass, imported `loop_structure`—the closest external usage—while `loop_structure.py` remained under their ownership.

The integration surface to re-anchor when wiring it is: `schedule` and `stalled` read `int(view["round"])`, `control/layer/history.json` stores `rounds[].score`, and a round boundary is a held/released pair. In addition (per the externally confirmed gap at the end of Section 1), **`fanout` has no step coordinate**, so prior to wiring the runner to `steps()` and adding fanout indexing, multi-candidate-per-round algorithms still cannot assign each candidate in a batch its own step. Today `schedule` and `stalled` read `int(view["round"])`, `control/layer/history.json` stores `rounds[].score`, and a round boundary is a held/released pair.

One finding from the previous pass worth knowing up front rather than rediscovering: `loop_structure.Performer` is a **closed** enum (`AGENT` / `PLUGIN` / `HUMAN`). The `Performer(...)` coercions at `:178` and `:274` reject unknown strings, `from_dict` at `:229` rejects unknown config values, and there is no `multivac_rsi.performers` entry-point group. External execution, however, is **not** a fourth performer kind: it is `HUMAN`—the platform neither controls when it returns nor guarantees the truthfulness of its reports, and its cost is real money rather than GPU-seconds. The real gap is that **`HUMAN` had no execution path**: `human_operation()` was exported with zero callers outside `loop_structure.py`. That execution path belongs to another agent's scope; do not duplicate it, and do not design around an extensible `Performer` enum.

---

## Operational Gotchas (Things That Bite)

- Always set `PYTHONPATH=src`. A 2026-09-18 installation of Python package `multivac_rsi` in `~/.local/lib/python3.10/site-packages/` will otherwise shadow your checkout.
- **pytest wipes `--basetemp` clean at startup.** Never write test logs inside `basetemp` (our first full-suite run ended with nothing left except `EXIT=1` because pytest deleted the log directory, wasting thirty minutes). Put logs outside `basetemp`, e.g., `/var/tmp/wire4-suite.log`. **The exact same rule applies to `TMPDIR`**—never point `TMPDIR` inside `basetemp`; point it at a **sibling directory** instead. That trap cost another agent two full suite runs.
- `pgrep -f '<pattern>'` matches its own shell command line, so a wait loop built on it never terminates and continues reporting "still running" long after the test suite has exited.
- **"You cannot get an all-green full test suite" holds only on a shared development worktree, NOT on a release checkout.** `tests/test_configured_compute_evaluation.py::test_changed_fixed_asset_refused_before_lease` fails on a shared worktree because `runtime_source_identity()` hashes every file under `src/multivac_rsi/` while several agents simultaneously hold uncommitted edits. Commit as promptly as you can—during your dirty window, everyone else's full suite turns red because of you. On the dedicated release checkout (`code/platform-release-r1-20261103`), where only one operator edits at a time, the suite ran **5001 passed / 22 skipped / 0 failed** on 2026-11-06; a red test there is a real regression, never to be brushed off with this note.
- The control host's root filesystem can fill up, and `/tmp` exhausts **inodes before bytes**. Those earlier numbers (~800M free space, ~1.5M free inodes) came from a single point-in-time check on `/` on 2026-11-02 rather than steady state; on 2026-11-07, `/tmp` had 6.2G free with 148,309 of 254,962 inodes used. **Measure it yourself every time** (`df -i` and `df -h`, explicitly noting which mount point you checked) rather than quoting numbers from this file. **Allocate only one `basetemp` and delete it as soon as you finish.**
- Whenever `src/` changes, rebuild the wheel—**but never run `pip wheel .` directly inside the working tree**. Doing so reuses setuptools' `build/lib`, which retains **deleted** modules and packs stale files that no longer exist in source into the wheel (verified firsthand: commit `779c167a` on 2026-11-04 deleted `src/multivac_rsi/layers.py`, yet `build/lib/multivac_rsi/layers.py` lingered and got packaged into the wheel). Always build from a clean export containing tracked files only:

  ```bash
  export=$(mktemp -d) && git archive HEAD | tar -x -C "$export"
  (cd "$export" && pip wheel . --no-deps -w docker/agent-runner/wheels)
  cp "$export"/docker/agent-runner/wheels/multivac_rsi-*.whl docker/agent-runner/wheels/
  ```

  Keep `TMPDIR` on **tmpfs** (for example, your own subdirectory under `/tmp`). Never point `TMPDIR` at a shared filesystem mount: `pip`'s isolated build environment fails on FUSE/virtiofs with `OSError(19, 'No such device')`. For the complete build procedure and the container image side, see [AGENT_RUNNER_IMAGE.md](AGENT_RUNNER_IMAGE.md), which is the single source of truth.
- `tests/test_agent_runner_wheel_contract.py` enforces **two** checks, both comparing the packaged wheel against **tracked** git sources rather than the dirty working tree: one verifies byte-for-byte equality of packaged modules against current source, and the other verifies exact set equality between packaged modules and tracked files. Consequently, "the test still passes with uncommitted changes in the working tree" is **false**—uncommitted edits under `src/` turn these checks red. **Every commit modifying `src/multivac_rsi` must rebuild the wheel in the same round.**
- `src/multivac_rsi.egg-info/` is gitignored, yet tests rely on it to resolve entry points. Whenever you add a new entry-point group, regenerate `egg-info` (`pip wheel` generates it as a side effect); otherwise `plugin_reference.resolve` cannot find the group. **Harness engines are the deliberate exception**: built-in platform engines are declared in code via `BUILTIN_ENGINES` (`src/multivac_rsi/harness_engine.py`), and the `multivac_rsi.harness_engines` entry-point group can only **add** external engines not bundled with the platform—never override built-in ones. Built-in engines do not depend on `egg-info` precisely because editable-install metadata does not travel unconditionally: when the metadata for Python package `multivac_rsi` inside a worker image lacked that group, `load_harness_engine` previously registered zero engines and runs failed immediately at startup with `ValueError: unknown harness`.
- Run `PYTHONPATH=src python scripts/site_leak_check.py` before committing.
- `.pytest_cache` is shared across every agent working in the same worktree, so `pytest --lf` cannot be trusted.
