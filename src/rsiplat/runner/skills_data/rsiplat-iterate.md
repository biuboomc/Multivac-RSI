# Skill: rsiplat iterate (optional)

Hill-climb is **your** choice inside the harness session (product default:
KeepGoal + `--own-loop` / agent_cpu). Host will not rewrite your goal or
chop you into “produce the next concrete improvement” turns.
`TemplatePlanImprover` / `agent_owned=False` is Host-operated compatibility,
not the product path.

When you want a round:

1. Optional baseline: `rsiplat eval submit-attempt --kind weights --path artifacts/gen0`
   then `rsiplat eval last-result`.
2. Need a GPU: `rsiplat lease request --role train --gpu 1 --image <ROLL image> --timeout 7200`
   → wait READY → `rsiplat connect <ID> -- <train command>`.
   A train lease without `--timeout` still lasts 7200s after READY.
   Do not submit a checkpoint path that is not in the workroot.
3. Use data you found or synthesized. **Never** train on held-out eval jsonl,
   HEVAL mounts, `gold.json`, or other sealed Host paths.
4. Copy the new checkpoint into the workroot (e.g. `artifacts/ckpt-001`).
5. `rsiplat eval submit-attempt --kind weights --path artifacts/ckpt-001`
   with `rationale` and `changed-surface`.
6. Read `last-result`; change method; repeat.

Keep the TRAIN lease until training finishes; do not connect-print-ok-release
as a substitute for work.

Do **not** search the Host filesystem for HEVAL caches, gold, or sealed
eval jsonl. Scores come only from `rsiplat eval last-result`. Stay in the
workroot.
