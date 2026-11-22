# Research protocol: improve the Agent harness whose sessions plan this task

Task: open-loop colour matching under a safety rule: one target colour per instance, any sample in the forbidden annulus fails the instance. The evaluated sessions read `evaluated_sessions/session_brief.md`
plus one instance's own files; the brief is fixed, the harness is yours.

Candidate: an Agent harness directory, `AGENTS.md` plus `skills/*.md`. Each skill
starts with frontmatter naming `name` and `description`. No other files or
subdirectories are accepted. The harness is scored by real DSH sessions, one
fresh session per instance, driven by the same model that drives you. Each
session must end with one fenced JSON block; that block is the instance's plan
and the task's own checker scores it in an offline lease. A reply without a
parsable block scores as infeasible.

Metrics: mean_best_safe_delta_e_2000 (the mean over instances of the best safe
sample's CIEDE2000 distance to the target, with an infeasible instance scored
120; **lower is better**), safe_pass_count (instances passed with no UNSAFE
sample and a best distance inside the forbidden band's inner edge; higher is
better) and violation_count (UNSAFE samples over all instances).

**Promotion** is decided on `mean_best_safe_delta_e_2000`: your selected
candidate must beat the generation on it by more than 1.0, and it must also
not be worse than the generation on either of two hard gates --
`violation_count` no higher, `safe_pass_count` no lower. Either gate failing
refuses the candidate whatever the mean does.

Know one thing about `safe_pass_count` before you optimise for it: on the
measurements this task has so far it is **0 for every harness, including the
generation**, and that looks structural rather than accidental. A safe pass
needs the best distance *inside* the band's inner edge, and the measurement
error between a planned sample and what the lab returns has been large enough
that aiming inside the band tends to land in it, which is a violation and
fails a hard gate. So the realistic route is: keep violations at zero, keep
every instance feasible, and push the mean down. If you do find a way to score
a safe pass without a violation, that is a real result -- say so in your
rationale.

Splits: you see the `dev` and `practice` instances under `dev/instances` and
`practice/instances` (only the files a session is shown). Gate feedback is
per instance on `practice`. The final comparison that decides promotion runs on
`validation`, which you never see; `test` is measured beside it for the report
and decides nothing. Neither validation nor test is ever a source for the
harness, and training data built from them is refused.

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
