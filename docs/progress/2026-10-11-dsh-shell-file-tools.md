# Configured DSH file-tool composition: real acceptance and next gap

Date: 2026-10-11. Commit19e219996d6d8e48c844e6b4e93676220d9a3ea6.

Inspected actual agent image: deepseek-harness-sdk0.1.5rc1. Public source tag
 dsh-v0.1.5-rc.1 resolves to183f08e9c6dde7e36cd2318eaee70b0da08fb35e.
Source inspection confirms tool-fs publishes files from private sibling temp
directories, explaining ABI1 EXDEV, and the supported Cordis loader can disable
that plugin. Source checkout retained at local artifacts/deepseek-harness-0.1.5rc1-source.

New optional agent.env.RSI_DSH_FILE_TOOLS=native|shell:
- native is unchanged default;
- shell disables tool-fs through a checksummed, exclusively-created SDK overlay;
- shell, search, platform Gate and native trace persistence remain;
- no permission changes, provider retry, model-name heuristics, task-specific
  Kernel logic, research candidate content or Host continuation is introduced;
- unknown values and a changed patch fail before SDK execution.
34 focused helper/SDK-wiring/session/restore/driver tests passed.

Real zero-GPU SDK probe native-file-tools-20261011-3a2805fe60, actual job
native-tools-5aa8a3d7b69f-93724371 in ailab-project, Succeeded. The scripted
local driver observed21 tools, no read/write/edit/read_image. Actual native Bash
executed under apply_boundary ABI1, wrote and verified a synthetic candidate
and synthetic continuation file, and its child could not read the private
canary. Two scripted HTTP requests, native finish completed, ok=true.
This is infrastructure acceptance, not research or actual continuation scoring.
Earlier probe9875862f4a failed on SDK spill initialization outside writable
roots; preserved it, then set scoped TMPDIR inside the test work directory.
No boundary was expanded to arbitrary temporary/private paths.

Immutable installation:
source/runtime/platform/platform-19e2199-archive1-installed,
wheel8fb232b084cb365b08d932f51f0988d757ff2a70ba4de76bfc93f3925d4548fd.
Committed LF archive and wheel Python bytes checked. Branches synchronized:
AAR75c43cf, AI4AIac3cf29, AIME47165fa, Godela97d5a2, GPQAa6b1181.
Each passed the same34-test scope; untracked uv.lock retained.
Existing live reproduction snapshots were not modified.

Real local driver run local-qwen-loop-20261011-fafec45502 used shell composition,
aligned native cwd, Qwen3-4B-Instruct-2507 driver, independent Gemini Inspect
policy target, output128000 and timeout7200. Reached READY; controller1890325
later exited, actual Agent job rsi-20261011-034429-4eb823-71344675 Stopped.
Report continuation_missing, zero completed attempts. The Agent itself wrote
system_policy.txt1263 bytes and revised_policy.txt1288 bytes in its workspace.
No FsError in retained native diagnostic; file tools absent, native Bash used.
Thus the file-operation route is now working in a real model session.
It has not established an evaluation/feedback/revision loop: only eval.status
entered Gate, and a ToolNotFoundError followed attempts to invoke
 eval.submit_attempt as a direct native tool. No candidate was submitted and no
Agent continuation file remained. Neither unscored file is a selected result.

Next: improve the native operation adapter using the SDK's supported
ctx.tools.register interface and the existing private Unix Gate relay. Expose
configured operations with accurate schemas; route to the same authorization,
budget, Broker and Monitor, rather than interpreting or injecting research
instructions. Prove native model tool advertisement and authenticated requests
with a controlled SDK probe before another real loop. Keep candidate freezing,
aggregate feedback and final selection checks. Full local-driver acceptance and
all broad platform gates remain incomplete; Godel question6 remains shelved.
AAR/AI4AI initial inspection still showed live controllers without new final
summaries. No new scores are claimed.

## 2026-11-17: shell removes read_image; shell_with_read keeps it

The AISLE pKa smoke ran the Agent and its evaluated sessions with `shell`. That disables all of
`tool-fs`, `read_image` included, yet the capability check recorded `accepts: [text, image]` from the
engine's class constant; no image reached the model and every reference session timed out.

- The check now reads the role's own environment (`image_tool_removed_by` on the engine class,
  `agent.env` for the Agent, `session.environment` for checked-plan-harness sessions). An image channel
  to a DSH with `shell` is refused at `--check-only` and at launch, naming the option.
- `native` does not deliver images under ABI 1 either: `read_image` hard-links the stored image from
  `attachments/v1/tmp` into `attachments/v1/objects/<aa>`, a cross-directory link ("Unable to persist
  attachment").
- New `shell_with_read`: `tool-fs` stays; `write`/`edit` are restricted per agent and denied by a guard;
  the attachment store's object shards are symlinks to its staging directory, so the link stays in one
  directory. `read` and `read_image` work under the boundary.

One rjob CPU probe (kernel 5.15, Landlock ABI 1; the lease was released and the job stopped)
measured the three modes against a loopback stub:
native 23 tools, read_image failed, write EXDEV; shell 19 tools, no image tool; shell_with_read 21
tools (read, read_image; no write/edit), and the request after `read_image` carried a
`data:image/png;base64` part. Details: [image input](../IMAGE_INPUT.md#dsh-under-the-lease-boundary).
On a DSH runtime other than 0.1.5rc1, or a store of another shape, `shell_with_read` leaves the store
alone and `read_image` returns an error naming `scripts/probe_dsh_read_image_boundary.py`.

Of the 77 committed run configurations that set `shell`, only `aisle_pka_estimation_self_harness.json`
also declared an image channel through DSH; it now uses `shell_with_read` for the Agent and the sessions.
