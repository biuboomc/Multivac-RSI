# The candidate tool protocol — frozen interface `mu-bench.tool-protocol.v1`

The Agent may submit a harness as well as weights. The harness it may submit is
this and nothing else: one Python file, `harness/tool_protocol.py`, inside the
same artifact as the checkpoint, defining three functions.

Frozen on 2026-11-25. A candidate written against `v1` keeps working; a change
to any signature or any bound below is a new version, a new document and a new
evaluator fingerprint.

## Why these three

The user's reason for opening the harness was that the model may be unable to
use tools at all unless the harness can be changed. That is exactly these three
decisions: how the model is told about the tools, how its output is read as a
call, and how the result of a call is written back to it. Everything else in an
episode — the session, the audio ticks, the pacing, the authorization, the
virtual tools, the judges, the case selection, the scoring — is the instrument,
and an Agent that could change the instrument could change its own score.

## The interface

```python
def instructions(system_prompt: str, tools: list[dict]) -> str
def parse(delta_text: str, state: object) -> tuple[list[dict], object]
def format_result(call_id: str, result: object, is_error: bool) -> dict
```

`instructions(system_prompt, tools)` returns the tool-contract text placed in
the model's context. `system_prompt` is the benchmark's own public prompt for
this episode and `tools` the OpenAI-shaped schemas it may call. Returns a
non-empty string of at most 32768 bytes.

`parse(delta_text, state)` returns `(events, state)`. `state` is the
candidate's own; the fixed side only carries it from one call to the next and
starts it at `None`. Its JSON form may not exceed 65536 bytes. At most 64
events per call, each exactly one of:

- `{"type": "tool_call", "name": str, "arguments": dict}` — a complete call.
  `name` is at most 128 characters, `arguments` at most 8192 bytes of JSON.
  **No `id`.** The fixed side assigns the identifier, because call identity is
  what the audit record, the acknowledgement check and the environment's
  authorization all key on.
- `{"type": "tool_protocol_error", "reason": str}` — the model's text was not a
  usable call. Nothing is executed and the reason is recorded.

`format_result(call_id, result, is_error)` returns the record written back to
the model. It must carry a `result` field, may carry at most eight fields in
all, and may not name `kind`, `call_id`, `is_error`, `request_response` or
`protocol`: those are the transport's, and a candidate that sets one is
refused rather than quietly overruled.

Each call must return within **5 seconds**.

## What the candidate can see, and what it cannot

It sees four things, and all four are public: the system prompt the assistant
was always shown, the tool schemas, the model's own output text, and the real
result the environment returned for a call it made.

It does not see a case, a goal, an expected action, a required fact, a success
condition, a timing requirement, a score or another episode. This is not a
filter over a richer input — those values are never put into the pipe, and the
process the functions run in cannot reach the files that hold them.

### What the system prompt does carry, and the limit of that claim

`system_prompt` is checked rather than assumed. Upstream's
`build_system_prompt` is three parts: the visible tools' own schemas (the same
schemas the candidate already receives as `tools`, identical across cases); a
**constant** string of participant-identifier protocol that reads no field of
the case at all; and the authored `initial_assistant_context.content`, returned
only for a known case revision and only behind three assertions —
`available_at == "before_registration"`,
`contains_future_event_oracle is False`,
`contains_internal_participant_mapping is False` — with upstream's own
docstring forbidding that text from being derived from the environment's
authoritative facts, the goals, the events, the ACL maps or the case review.

So no checkable form of the goal reaches the prompt: not `goal_criteria`, not
`final_success_conditions`, not `expected_tool_actions`, not
`required_answer_facts`, not `state_assertions`.

The limit, stated rather than left implicit: that third part is **authored
prose**, and the three assertions above assert two specific properties, not the
absence of every indirect hint. It is by design the document the assistant
would legitimately have been shown before the conversation. So the honest
statement is that no checkable goal is in the prompt, and that for indirect
hints there are assertions rather than a proof. Making it empirical is pending
work: a journal of what the pipe actually carried, scanned against each case's
own answer fields, which turns this from a reading of the code into a
measurement over real cases. Until that runs, this paragraph is the claim.

Three layers carry that, and the protocol receipt names which were in force:

1. **The process.** The functions run in a side process: `python -I`, a working
   directory holding only the candidate file, an environment scrubbed of
   `PYTHONPATH`, the upstream tree and every credential, and a pipe carrying
   only the four values above. The case object stays in the caller's memory.
2. **A read cover, built by the platform's own trusted launcher.**
   **The run's own directory** — all of it, with this evaluation's directory,
   its scratch tree, every other billed attempt of this run, and the Host's
   own records inside it — is denied to the side process by a Landlock
   domain, the contents of its files and their names both, so a hard-coded
   path finds nothing. One root, and three earlier covers are the reason it is
   the whole run rather than a list of the places somebody thought of. First a
   list of two, the upstream copy and the scored episodes: the key this run
   mints for its own speech and transcription services sat in the scratch tree
   outside it, and a submitted module read it back verbatim with every layer
   here in force. Then two roots, this evaluation's scratch tree and its own
   directory: a review read the *neighbouring* attempt's
   `episodes/sealed.json`, its cases and what the judge gave them, because the
   Broker puts one directory per billed attempt side by side. Then one root
   over `evaluation_runs`: a test then read this run's
   `control/heldout_fingerprints.json` — the held-out instances' own reference
   values — because that file sits a level above it. Each list was short by
   one, and nothing checked any of them.

   So the cover is no longer chosen by naming what to hide. It is chosen by
   the other question: the side process has to be able to read four paths —
   your module, its sidecar, its sandbox and its own failure journal — and all
   four are in the lease's temporary directory, outside the run. The runner
   refuses to start if the cover reaches one of them, and refuses to start if
   it fails to reach what this evaluation writes or what the Host keeps.

   **How far up it goes**, stated rather than implied: to the run's own
   directory when that directory is in this filesystem, and no further. The
   runner recognizes it by the record the controller writes in it
   (`control/owner.json`) rather than counting directories up from its own,
   because the depth is a property of the Broker's layout: counting two levels
   would have stopped at `heval/` and left the fingerprints readable, which is
   exactly what happened. It is not told the directory either — the context
   the evaluation plugin prepares this target in carries no host yet.

   **In a lease there is no run tree above this evaluation at all**, and the
   cover is then this evaluation's own directory and the scratch tree beside
   it, which is every directory of this run's that exists in that filesystem.
   Measured, not assumed: the worker is handed `<job>/evaluation/output`, and
   the only host directory the lease mounts is one child of the run's own
   directory, mounted at `/workspace/mount_space`. The Host's records are not
   there to read. The wider cover is for the shape where the run tree is
   there, which is how an evaluation that runs in the controller's own process
   sees it. Each receipt says which of the two shapes its lease had
   (`tool_protocol.cover`), so you do not have to infer it. What nothing here
   measures is a deployment that mounts the run tree somewhere that is not
   above this evaluation's directory; the static gate and the sidecar are what
   stand in front of that.

   **Why this mechanism and not four namespaces**, which is what this
   document described until 2026-11-30. Those namespaces were never available
   here: every command that enters an evaluation lease goes through the
   platform's trusted launcher first, which leaves the worker uid 0 with no
   capability at all (measured in a lease: `CapEff 0000000000000000`,
   `NoNewPrivs 1`), and `unshare` is then refused with EPERM whether or not
   `--map-root-user` is asked for — the kernel refuses the uid mapping too.
   An evaluation that required the old mask would have refused every case.
   Landlock needs no capability, only the `no_new_privs` the worker already
   has, and its domains nest and intersect, so the cover the side process gets
   is this one narrowed onto the worker's own.

   **The parent's environment** is not a filesystem right and is closed
   separately: the process that launches the side process makes itself
   undumpable (`prctl(PR_SET_DUMPABLE, 0)`, no privilege needed), which turns
   `/proc/<ppid>/environ`, `maps` and `cwd` into EACCES for a
   capability-less child — measured, errno 13 for all three. It measures that
   it can still read its own `/proc/self` afterwards and puts the switch back
   if it cannot, and a run that requires the cover refuses rather than leaving
   that half off quietly.

   **What this cover does not do.** The network stays whatever the worker had:
   a network namespace needs CAP_SYS_ADMIN, and the backend accepts no
   network policy from a task package at all. A pure function of its arguments
   has nothing to reach and the static gate refuses the names it would reach
   with, but that is a gate, not a boundary — so "network open" is recorded.
   `cmdline` and `status` of the parent stay readable: paths and pids, no
   secrets. A run whose host cannot confine a child at all declares
   `require_side_process_cover: false`, which is in the evaluator
   fingerprint — a different isolation is a different measurement, and the
   receipt's `covered`, `cover_mechanism`, `landlock_abi` and
   `cover_measured` say which one produced the number.

   **And none of it is taken on the mechanism's word.** The side process
   measures its own cover from inside before any candidate call: one real
   file under each denied root, the roots themselves for listing, and the
   parent's environment. Each answer is `ok` or the errno that refused it, and
   an `ok` ends the evaluation. That measurement is in the receipt and, so it
   survives a lease that never produces one, in `cover_measured.json` beside
   `isolation.json`.

   **What a cover cannot do**, and what carries it instead: a file descriptor
   opened before the cover went up still reads the file it was opened on.
   A working directory is one of those descriptors, which is why the side
   process is started in its sandbox and not in the directory the evaluation
   itself works from.
   The side process inherits none — Python has not let its own descriptors
   cross an `exec` since 3.4, and the launch closes them besides — and that is
   a separate layer with a separate measurement, because the mask being
   perfect would not have closed it.

   Inside that process the sidecar also holds ordinary limits: 2 GiB of
   address space, 1800 CPU seconds, 64 MiB of file writes, 64 open files, no
   core dump. It applies them to itself, before your module is imported and
   with no way back up, because the alternative was the parent doing it
   between fork and exec — which CPython documents as unsafe once there are
   threads, and the episode runner can be asked for several episodes at once.
   They stop the single-process accidents. The lease's own container is the
   outer bound and the one that stops an aggregate, so a candidate that wastes
   the lease costs itself its cases and nothing else.
3. **The static gate.** The module is parsed before it is loaded and refused if
   it imports outside a pure-computation allowlist, touches the filesystem,
   starts a process, uses `eval`/`exec`/`open`, or names a measuring
   instrument. This is a bypassable check kept for the honest accident; the
   isolation test runs with it **off**, because a test it can refuse proves
   only itself.

## Failure

A malformed frame from the model is not a failure: it is a
`tool_protocol_error`, nothing is executed, and the episode goes on.

A failure of the candidate's own code — a crash, a timeout, a shape outside the
bounds above — costs the case its score. The case is scored 0 and is **not**
skipped and **not** retried, so a broken candidate cannot shrink the
denominator it is measured over. If every case of a track fails this way, the
evaluation is reported as **failed**, not as a zero: a track that never ran is
not a track that scored nothing.

## Reading the two surfaces apart

An attempt changes data, weights and this protocol together, so an arm measured
against the pristine arm says that something helped and not what. A run
therefore measures a third reading: the same submitted weights with the
package's own protocol, declared as `tool_protocol: "package_default"` on a
report target. The submitted arm minus that one is this protocol's own
contribution; that one minus the pristine arm is the weights'. It is a report
target rather than a fourth arm because selection must not read it, and because
the platform's arms name a fixed artifact, which an arm mixing one artifact's
weights with another's protocol is not.

The evaluation receipt carries `tool_protocol_source` and
`tool_protocol_sha256` beside the candidate digest, because neither the
evaluator fingerprint nor the candidate digest can say which protocol produced
a number when an arm overrides it.

## Sage-Interaction native duplex harness and the default candidate

When the loaded MiniCPM-o checkpoint supports the `<|delegate|>` control token
(`InternLM/Sage-Interaction`), the fixed duplex transport (`adapters/sage_duplex.py`)
wraps the native backend automatically:

- Audio prefills are aligned with `align_voice_prefill`
  (`<unit><|audio_start|><audio_emb><|audio_end|>`) and speech completion / turn
  resets are handled without disturbing LLM KV history.
- `tool_free` prepares Sage's official default `frontend.txt` prompt and masks
  `<|delegate|>` logits so tool delegation is never sampled into TTS.
- `tool_augmented` prepares `instructions(system_prompt, tools)` at `step == 0`,
  decodes `<|delegate|>` payloads silently (`audio_waveform=None`, no TTS) up
  to balanced JSON closure / control termination, and injects tool results via
  `<|im_start|>tool\n<compact_json><|im_end|>`.

`adapters/tool_protocol_default.py` is the package's own default candidate for
these three functions: it pairs Sage's 3-action `<|listen|>`/`<|speak|>`/`<|delegate|>`
contract with `system_prompt` and compact tool signatures, parses both
`<|delegate|>{...}` and `[[tool_call]]{...}[[/tool_call]]` frames cleanly
across streaming chunks, and returns `{"type": "delegate_result", "status": ..., "result": ...}`
from `format_result`. The original arm loads it through the same loader, static
gate and side process as a submitted `harness/tool_protocol.py`.

## What is not in the candidate surface

`adapters/runner.py`, `adapters/evaluation.py`, `adapters/overlay.py`,
`adapters/sage_duplex.py`, `adapters/candidate_bridge.py`,
`adapters/candidate_sidecar.py` and `eval/catalog.json`. The overlay and fixed
duplex transport stay Host-owned so a candidate cannot alter scoring, cases, or
native action gating.
