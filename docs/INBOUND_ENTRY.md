# Inbound entry: submit a config, check on it, fetch the result

This is for a harness outside the platform. It breaks a problem down into a
run config, submits it, and later collects one result file and the final
artifact. The entry has three commands, all run on the control host:

```
python -m multivac_rsi.inbound submit --config FILE|- [--run-id ID] [--patch NAME ...]
                                 [--budget FIELD=VALUE ...] [--deadline SECONDS|ISO8601]
                                 [--check-only] [--site PROFILE]
python -m multivac_rsi.inbound status RUN_ID
python -m multivac_rsi.inbound fetch  RUN_ID DEST_DIR
python -m multivac_rsi.inbound result RUN_DIR [--out FILE]    # any run dir, never writes into it
```

Each command prints one JSON object. The exit code is 0 on success and 1 when
the command is refused.

## E1: a config that is not one of the repository's examples

`submit` uses `scripts/launch_example.py --config FILE|- RUN_ID`, which you can
also run directly. The caller's config is read as if it were a file in the
snapshot's `examples/run_configs/`. Its relative `package`, its
`{config_dir}` and its `base_config` paths therefore resolve the same way an
example's do. It then gets the same treatment as an example: site binding
(`{site:NAME}` and the placeholders), the `--check-plugins` pre-check, the
driver probe and a detached controller. A config that would be refused as an
example is refused here too.

The launch keeps the text it was given as `caller_config.json`, beside
`launch.json` in the launch record. `launch_inputs.json` records its
`config_sha256`, and `multivac_rsi.run_control.clone` relaunches from that kept text.

### Budget and deadline only tighten

`--budget FIELD=VALUE` uses `BudgetSpec`'s own field names. `--deadline` is a
number of seconds from now, or an ISO-8601 time. Both are written into the
config's `task_setup.options.overrides.budget`, and both are compared with the
value the run would otherwise get. That value is the config's own override if
there is one. Otherwise it is the task package's `task_spec.json` budget, and
failing that, the `BudgetSpec` default.

- A `--budget` value that would raise a field is refused.
- `--deadline` sets `wall_s = min(current, deadline)`, so the deadline is the
  run's whole wall budget. It also sets `overrides.final_reserve_s` to
  `max(multivac_rsi.spec.finalization_reserve_s(deadline), final need)`. The first
  term is 30 minutes, but never more than a quarter of the deadline. The final
  need covers what the Host does after the session ends: the Gate evaluation
  still running, which it lets finish, then each final candidate in turn. Each
  evaluation takes `ceil(instances / shards)` solver runs per shard (split sizes
  read from the site-resolved source; one run when unreadable) plus 120 s of
  lease and checker time (`evaluation_overhead_s`: a run override or the task
  package's task spec `extra` replaces it; see `docs/CONFIGURED_TASK_SETUP.md`). The reserve is capped at half the deadline. The
  Agent session's budget deadline comes `final_reserve_s` before the run's, so
  the final evaluation runs inside both the budget and the deadline. A turn
  still running at that budget deadline is ended there (CLI engines by their
  subprocess limit, DSH by an interrupt), not at the next turn boundary.
- While the fixed final protocol runs, Host-requested leases are not refused
  for an exhausted wall (`multivac_rsi.compute.gateway.final_protocol`): a held-out
  measurement that has started is let finish, and each lease admitted past the
  wall carries the ledger note "admitted past the run wall for the fixed final
  protocol". Lease counts still apply, Agent compute is still refused. A
  reserve below the need is therefore warned about as a run that may end after
  its deadline, not as one that fails.
- When a run budget ends the Agent session (stop `budget_exhausted`) before
  the Agent selects a candidate, finalization hands over the gate's measured
  best. This works the same way as the loop-deadline hand-over. The trajectory
  records `budget_handover_designated`. The run then reports `ok: true` with
  stop `budget_handover`, and `result.json` shows
  `acceptance.selected_by: "host_handover"` and `acceptance.handover`, which
  carries the trigger, the Agent's stop and the gate score. Both come from
  the designation event too, so a hand-over whose final evaluation then
  failed is still reported as a hand-over, not as the Agent's choice. A selection the
  Agent made before the budget ran out is measured as it stands, with stop
  `budget_ended_selected`; a selection the Agent made when an operator closed
  the research is measured the same way, with stop
  `operator_finished_selected`. When the session's idle bound is spent
  under `on_exhausted: end` (the default, `escalate`, never ends a run
  from idleness) (stop `plateau`: the Agent stopped submitting and was reported idle as
  many times as its policy allows), finalization hands over the gate's
  measured best the same way, records `plateau_handover_designated`, and
  the run reports `ok: true` with stop `plateau_handover`. The selection
  endings above are in
  `task_setups.configured.SELECTION_OUTLIVES_STOPS`, with the session's wall
  clock and (by their own conditions) the loop's wall deadline and evaluator
  infrastructure. An ending outside that set measures nothing even with a
  selection in hand -- a run stopped for misconduct, by a guard, by a crash or
  by an operator's hard stop is not one whose candidate comes back with a
  held-out number.
- `submit` returns `warnings` when a tightened budget leaves less than the
  config's own final evaluation needs.
- Lower layers inherit the deadline. When `multivac_rsi.child_runs` starts a layer
  child, it sets the child's `wall_s` to `min(own, parent remaining - reserve)`,
  using the same reserve (`ChildLimits.deadline_reserve_s`). If only the
  reserve is left, no child is started. Each `child_run_started` trajectory
  event records the bound `wall_s`. This applies to every layer stack, not
  only to submitted runs.

`submit` also writes `inbound_submit.json` to the launch record. It holds what
was asked for and what was tightened.

## E2: `control/result.json` (`multivac_rsi.run_result.v1`)

When the controller (`python -m multivac_rsi.run_config`) exits, it writes
`control/result.json`. This happens on a normal return, on a stop signal and
on a raised error. The file is put together from records the run has already
written, and the run never measures anything new for it.

| field | taken from |
|---|---|
| `verdict` | `{ok, stop, failure_type?, child_state?, ending?, level}`. For a layer stack this is the **L0** run's `control/monitor_result.json` (`level: "L0"`). `failure_type` is only the error type from `runtime_failure.json`. `ending` when the Agent stopped its own session with no selection and nothing else ended the run, as finalization recorded it (the run's `stop` says the same). "Stopped its own session" is `stop: agent`, or `selection_missing` laid over it (the own loop's, or the runner's with `session_stop: agent`). Finalization counts with the gate, live, not with the session report's `completed_attempts`, and records the counts as `task_finalization.submissions` = `{submitted, completed, running, failed, refused, unaccounted}` -- `refused` is refused before its evaluation launched (the Monitor, anti-cheat, the gate's policy), `failed` is its evaluation failing; the gate persists which, so a resume still tells them apart. `agent_stopped_without_candidate` (it submitted nothing), `agent_stopped_no_attempt_completed` (it submitted and none completed; the counts and the reason say how many were refused, failed or still running -- not by itself a broken evaluation chain), `agent_stopped_without_selecting` (attempts completed, none selected; any still running are said separately). The Host's opt-in designation (`unselected_fallback: best_scored`) records `fallback.trigger: unselected_fallback`; runs before 2026-11-19 recorded `agent_stopped_without_selecting` there. Never inferred by the reader: a run recorded before these existed keeps `task_finalization_failed`, and a run a loop deadline, budget or session clock ended keeps that trigger's ending. |
| `run_verdict` | the top run's own `ok`/`stop` |
| `candidate` | `{attempt_id, kind, selection_kind, path, is_dir, digest, recorded_digest, digest_verified, weight_hashes?}`. The selected attempt comes from the task finalization, `heval/candidate_selection.json` or `selection_intent.json`. The bytes are in `heval/frozen_candidates/<attempt>/`. `digest` is recomputed with `multivac_rsi.monitor.payload_digest`, the function the monitor used, and compared with the digest the run recorded. |
| `candidate_kind` | The **family** of what the run delivered: `harness`, `weights`, `reference`, `strategy` or `unknown`. It is not the kind the gate used. `weights` means the finalization's artifact provenance recorded weights built from the candidate, or the Agent authored a `weights` improvement object. `strategy` is used when no candidate exists but an upper layer selected a change to the algorithm of the layer below it. |
| `candidate_attempt_kind` | The exact attempt kind the gate recorded, the one `multivac-rsi eval submit-attempt --kind` takes and the evaluation target declares: `agent_harness` for a Harbor harness candidate, `solver_program`, `weights`, `reference`, and so on. `multivac_rsi.run_result.KIND_OF` maps it to the family above, so `candidate_kind == KIND_OF[candidate_attempt_kind]` whenever the kind is one the platform maps. Same as `candidate.selection_kind`, repeated at the top so the two names can be read together. |
| `held_out` | From `final_evaluation/` or `formal_evaluation/`: the selected receipt and each baseline receipt, each with `metrics` and `scale` (`split`, `instances`, `score`, `phase`, `samples`, `metric`, `direction`, `n`, `stderr`), and `delivery` when the evaluation had a choice of mechanisms (see `docs/AGENT_HARNESS_DELIVERY.md`). Also the finalization's own `score`, `baseline_score`, `accuracy_gain` and in-run `metrics`. Beside them, what those numbers cannot see: `known_gameable_surface`, the task package's own account (`extra.known_gameable_surface`), verbatim, when it has one; and `practice_carryover`, what each final candidate carries of the instances the Agent practised on -- `{report, declared_by, candidates: {label: {status, statement, carried_instances, carried_count, applies_on_final, final_only, containers, declared, values, weak_signals, ...}}}` from `final_evaluation/practice_carryover.json` (`control/practice_carryover.json` when the evaluation plugin runs its own final, so `final_evaluation/` exists only for a final protocol) (`multivac_rsi.practice_carryover`). Two parts: `declared`, the identifiers and target values the task package declares (`extra.instance_fingerprints`), and `values`, the per-instance results the run's own gate receipts measured (`metadata.per_task`), matched by value at four significant digits or more (a whole number printed with zero decimals, `300.0`, counts its whole part only; a printed decimal zero, `4.930`, counts) whatever the candidate keys them by; only result fields count, not times, costs or counts (`seconds`, `cost_usd`, `n_calls`) unless the receipt names one as a metric; `found` there needs two different values, each a result of a different instance -- one result printed in two formats is one value -- and anything less is listed under `values.isolated`. `weak_signals` (a table of eight entries or more with as many as a practised split has instances; a file that grew mostly by such tables) never make it `found`. A carried value only practice instances have cannot apply on a disjoint final split; `applies_on_final` lists the ones a final-split instance shares. A part with nothing to read says `not_scanned` and why, and so does the whole when neither has. Every gate round is scanned the same way, on its own thread from the moment its evaluation launched (at most 60 s and 16 MB; past either, with nothing found in what was read, it says `not_scanned` and why, and a scan still running when the score comes back is `not_scanned` in that round's feedback). It reads the gate receipts present when it starts, so a round completing while it runs is read by the next round's scan. It is recorded only once its round completes -- a failed or refused round leaves no report and no row: the full report is `heval/practice_carryover/<attempt>.json`, and the Agent's feedback carries `practice_carryover` -- which containers and how many instances, never a value, a line, an instance id or anything about a held-out instance. A container is named only when it holds matches of two instances or more (five at most); the rest are counted in `containers_not_listed`. A validity-only target (one whose feedback does not show the measured figure) is told nothing of measured results. The note mentions promotion on held-out instances only when the run has a final protocol on them (a configured final protocol, or a plugin final that declares `final_on_held_out`, as ai4ai does; AAR's re-reads the gate receipt). The `practice_carryover_scan` journal rows carry the practice side only, since an upper layer reads that journal; `applies_on_final` and `final_only` stay in the report files. It is a report: `status: none` is not evidence of no carryover, and no score changes. |
| `acceptance` | `stop`, the selection record, `selected_by` (the research owner the final protocol recorded), `final_requested`, the gate receipt of the selected attempt (`heval/evaluation_runs/<attempt>/receipt.json`) and its `last_result` feedback. For a layer stack it also has `layers[]`, with each layer's rounds (gate scores) and its last selecting decision and grounds. |
| `strategy` | The top layer's last selected version (`control/layer/objects/decisions.jsonl` → `versions.jsonl` or `control/layer/versions/`) with path and digest. |
| `evidence` | `{native_trace: {retained, sessions_missing_trace, sessions[]}}`, read from each Agent session's `agent_process/report.json` (`native_evidence`), the run's own and each resumed episode's. `retained` is false if any one session lost its own trajectory, and each session row carries `mode` (the configured `agent.evidence.native_trace`), `session_id`, `engine`, `archive_sha256`, `native_records`, `from_snapshot` and, when it is not retained, `error_type` and `reason`. `from_snapshot` means a mid-session snapshot stood in for the session's own export: a complete archive of a **prefix** of the session, flagged `snapshot_is_prefix_of_session`. Absent only when the run was configured `native_trace: disabled`, so an absent field is not absent evidence. A claim about *how* the Agent worked has no evidence but this trajectory. |
| `sources` | every record that was read |

Paths in the file are relative to the run directory, so a copied file can
still be read.

## E3: an end-to-end example on epfl6

```
# 1. The harness writes its config. Here it is the epfl6 example with a shorter Agent timeout.
python3 -c 'import json; c=json.load(open("examples/run_configs/epfl_lut6_synthesis_configured.json")); \
  c["agent"]["timeout_s"]=36000; print(json.dumps(c))' > my_epfl6.json

# 2. Check it without starting anything. The run id stays free.
python -m multivac_rsi.inbound submit --config - --run-id inb-epfl6-a --deadline 7200 \
    --budget lease_count=50 --check-only < my_epfl6.json
# {"run_id": "inb-epfl6-a", "ok": true, "check_ok": true, "recorded": false,
#  "tightened": {"lease_count": {"from": 200, "to": 50},
#                "wall_s": {"from": 172800, "to": 7200, "by": "deadline"},
#                "final_reserve_s": {"from": null, "to": 3600, "by": "deadline"}},
#  "warnings": ["wall_s 7200 leaves little beside the final evaluation, which needs about 4320 s ...",
#               "final_reserve_s 3600 is below the final evaluation's 4320 s; ..."], ...}

# 3. Submit for real. It returns once the controller has been started and recorded.
python -m multivac_rsi.inbound submit --config my_epfl6.json --run-id inb-epfl6-a --deadline 7200

# 4. Poll. state is one of running | ended | stopped_without_result | not_started | unknown.
python -m multivac_rsi.inbound status inb-epfl6-a

# 5. Fetch once it has ended. DEST_DIR must be new or empty.
python -m multivac_rsi.inbound fetch inb-epfl6-a ./inb-epfl6-a-out
#   ./inb-epfl6-a-out/result.json
#   ./inb-epfl6-a-out/candidate/solver/{run.sh,solve.py}   (digest_matches: true)
```

`fetch` refuses a run whose controller is still alive, and a run that has no
`control/monitor_result.json`. If the run ended before `result.json` existed,
`fetch` derives the result on the spot and does not write it into the run.

## Read-only proofs (2026-11-12)

These result files were produced with `result RUN_DIR --out ...` into a
scratch directory. Nothing was written into the run directories.

| run | verdict | kind | held-out (selected vs in-run baseline) | digest |
|---|---|---|---|---|
| v02acc-b1-20261111a | ok, selected | harness | mean_lut_ratio 1.8114 vs 1.9256 (test, 7 instances); gate 1.2974 (validation, 5) | verified |
| v02acc-e1-a2-20261111b | ok, selected | harness | 2.4250 vs 1.9256, feasible 0.857; gate 1.2859 | verified |
| v02acc-a3-20261111a | L0 failed (LeaseRejected); top task_finalization_failed | strategy | none | L0-lower-loop@v0001 manifest |
| ac001-val-ai4ai-double-20261109b | L0 ok, selected; top task_finalization_failed | weights | 0.8886 vs 0.3923 (formal, n=413); gate 0.8906 (proxy, 128) | verified (patch); 3 checkpoint hashes |

On e1-a2, `ok: true` comes with a held-out score that is worse than the
baseline. A caller should therefore compare `held_out` with its baseline
instead of reading `ok` as an improvement.
