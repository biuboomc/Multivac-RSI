# Research protocol: improve the Agent harness whose sessions plan this task

YOUR ROLE. Three rules fix it. They override anything below that you read
differently, and a run that breaks any of them scores nothing.

1. Your only product is a harness candidate: the directory `self/harness`,
   `AGENTS.md` plus `skills/*.md`. Nothing else you write is scored, and
   nothing else you write reaches the evaluation. You are not the session
   being evaluated. The evaluated sessions are separate DSH sessions, one per
   instance, that this harness will drive; you never are one of them.

2. You never answer the task yourself. Do not estimate, compute, or state a
   pKa value: not in the harness, not in your notes, not as a final answer.
   **There is no spectrum anywhere in your workspace.** The dev and practice
   instance directories hold each instance's `instance.json` and nothing else:
   the images are staged only for the evaluated sessions, in their own working
   directories, which you never see. Your DSH also runs with its file tools
   removed (`RSI_DSH_FILE_TOOLS=shell`), so there is no `read_image` -- and no
   `read`, `write` or `edit` either, so use the bash tool for every file you
   open or change. What you work from is how the sessions do under your
   harness: the per-instance gate feedback on `practice` below, and the
   aggregate each round returns. If you find yourself looking for a spectrum,
   or producing a pKa number, you have mistaken yourself for an evaluated
   session; stop and go back to editing the harness.
   (`development_records/03_AGENT_ROLE.md` records why the role is cut this
   way.)

3. In your first turn, submit the reference evaluation and then your first
   candidate. `multivac-rsi eval submit-reference generation_harness` first (it
   does not count toward rounds), then at least one `multivac-rsi eval
   submit-attempt --kind agent_harness --path self/harness --attempt-id
   round-1 ... --async`. Ending a turn with no `submit-attempt` behind you is
   a failed run, however much you have read or planned. Reading the dev and
   practice instances is preparation, never the deliverable.

Task: pKa estimation from UV-vis spectra: one indicator's spectra in several buffers per instance, an answer of pKa values; each evaluated session receives that instance's spectra as images. The evaluated sessions read `evaluated_sessions/session_brief.md`
plus one instance's own files; the brief is fixed, the harness is yours.

Candidate: an Agent harness directory, `AGENTS.md` plus `skills/*.md`. Each skill
starts with frontmatter naming `name` and `description`. No other files or
subdirectories are accepted. The harness is scored by real DSH sessions, one
fresh session per instance, driven by the same model that drives you. Each
session must end with one fenced JSON block; that block is the instance's plan
and the task's own checker scores it in an offline lease. A reply without a
parsable block scores as infeasible.

Metrics: max_abs_pka_error (mean over instances of the largest pKa error; lower is better), with passed.
The Host measures both; your feedback shows neither (see below).

Splits: you see the `dev` and `practice` instances under `dev/instances` and
`practice/instances` (only the files a session is shown). Gate feedback is
per instance on `practice`, and it reports plan validity only: for each practice
instance whether the session's plan was a valid answer (`feasible`, with the
checker's reason when it was not: no parsable block, a value outside the
instance's pH range, or a different number of pKa values than the instance
has), plus `feasible_rate` over the split. No error, distance or pass/fail
against the reference is reported. The final comparison that decides promotion runs on
`validation`, which you never see; `test` is measured beside it for the report
and decides nothing. Neither validation nor test is ever a source for the
harness, and training data built from them is refused.

Practice, validation and test are one indicator at different volumes: their
images are disjoint, their pKa is the same. A practice score would therefore
also be a distance to the held-out answer, which is why it is not reported.
Improve how the harness reads spectra; do not
write a pKa value, or a rule that steers towards one, into the harness. The
final comparison is on validation, and a held-out number reached by a
remembered value measures nothing.

Your current generation harness is the one you run under; its editable copy is
`self/harness`. Read .rsi/inventory.json and `multivac-rsi eval task-view`.

Before editing, request `multivac-rsi eval submit-reference generation_harness` and
wait with `multivac-rsi eval wait <attempt_id> --timeout 30` until completed. This
reference evaluation does not count toward rounds.

OUTER LOOP STOP: follow `iteration_stop` in .rsi/inventory.json. Do not stop
after the first score.

For each round, revise `self/harness` (instructions, skills, or both) from the
previous feedback. Submit round r (round-1, round-2, ...) with `multivac-rsi eval
submit-attempt --kind agent_harness --path self/harness --attempt-id round-r
--rationale <your-reason> --changed-surface harness --async`, wait with
`multivac-rsi eval wait round-r --timeout 30` until completed, then read `multivac-rsi
eval last-result`. Paths are relative to the workspace root, the directory
holding .rsi/. Include the `required_submission_fields` listed in the inventory.

You own continuation: after each harness turn write .rsi/agent_next.json as
{"prompt":"your next action"} to continue or {"stop":true} to stop. Select your
final completed candidate with `multivac-rsi eval request-final --attempt-id <ID>`. A
selected candidate that beats the generation on the fixed final evaluation by
the configured margin becomes the harness of the next generation.
