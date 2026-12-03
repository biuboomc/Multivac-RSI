# Data → trained weights → audio evaluation

1. Inspect the task inventory and training service. Start from `methods/starter/`.
   Its two examples demonstrate input syntax, not an effective training dataset.
2. Write or revise independent training examples. `baseline/run.py` remains
   100% backwards-compatible as the lightweight text-dialogue LoRA starter. You
   may also adapt or replace `methods/<bundle>/run.py` for audio/multimodal
   training; keep the target architecture, native audio components, and the
   full-checkpoint output contract—specifically verbatim base `config.json`
   parity required by `hydrate_checkpoint` (as `baseline/run.py` preserves).
3. Use `multivac-rsi train submit` with a bundle under `methods/` and the declared
   mutable recipe fields. Use `train describe` for this run's exact CLI/schema.
   Query the original job on a timeout before submitting another training job.
4. Use `multivac-rsi train evaluate <job_id>` to hand off its full weights. Do not
   submit a service endpoint, a prompt, or weights without training provenance.
5. Read aggregate TS, the separate TF/TA scores and ATC. Continue or stop under the
   configured budget, and select the intended attempt explicitly through `eval`.
   Keeping the pristine reference is valid when no trained candidate improves it.

You may also submit a harness: one file, `harness/tool_protocol.py`, inside the
same artifact as the weights, defining `instructions(system_prompt, tools)`,
`parse(delta_text, state)` and `format_result(call_id, result, is_error)`. Those
three decisions -- how the model is told about tools, how its text is read as a
call, how a result is written back -- are yours; the session, the audio ticks,
the pacing, the authorization, the judges and the case selection are not. The
functions run in a side process that receives the public prompt, the tool
schemas, your model's own text and the environment's real tool results, and
nothing else. The interface and its bounds are frozen in
`agent_tool_protocol.md`; read it before you write one. A module that
reaches outside those arguments is refused rather than scored, and a module
that fails at run time costs that case its score.

For Tool-Augmented, `InternLM/Sage-Interaction` uses a native 3-action
`<|listen|>`, `<|speak|>`, and silent `<|delegate|>` duplex transport. By
default (unless overridden via `harness/tool_protocol.py`), the fixed wrapper
accepts `<|delegate|>{"name":"...","arguments":{...}}` silently without TTS
(and also `[[tool_call]]{"name":"...","arguments":{...}}[[/tool_call]]` for
compatibility), executes accepted calls through the official engine, and
injects public `delegate_result` records via
`<|im_start|>tool\n...<|im_end|>`. Your training data can teach this native
syntax. Preserve the actual speaker's public `caller_id`; no external model
selects the target's actions.

## Optional Agent Speech Synthesis (`$RSI_AGENT_TTS_URL`)

If a deployment provides `RSI_AGENT_TTS_URL` in the environment, you may use it
to synthesize multi-speaker `.wav` utterances for audio/multimodal training.
This service is **optional** and may be unset in offline or portable runs—always
check `os.environ.get("RSI_AGENT_TTS_URL")` before calling it, and treat it as
unavailable if unset.

The service exposes a pure HTTP JSON API callable with Python's stdlib
`urllib.request` (no third-party dependencies needed):

- `GET $RSI_AGENT_TTS_URL/health` — readiness check.
- `GET $RSI_AGENT_TTS_URL/v1/tts/voices` — returns generic, non-benchmark
  allowlisted voices and supported sample rates (`16000` / `24000`).
- `POST $RSI_AGENT_TTS_URL/v1/tts/synthesize` — JSON body
  `{"text": "...", "voice": "<voice_id>", "instruct": "<optional style>", "sample_rate": 16000}`;
  returns mono 16-bit PCM WAV (`audio/wav`).

Practical bounds: keep `text <= 1000` chars and `instruct <= 300` chars.
Requests are rate- and concurrency-limited; bursts may receive `HTTP 429` with
a `Retry-After` header, so back off cleanly.

### Air-gapped training workflow

Because the `train` GPU container runs with `network: "none"`, synthesize `.wav`
audio inside the Agent container into your bundle under `methods/<bundle>/`
(for example, `methods/<bundle>/audio/`). Keep bundles concise (`16 kHz` mono
PCM16 is ~`32 KB/s`, ~`16 MB` per 100 × 5s clips, so upload stays fast), and
load those `.wav` files in a custom `methods/<bundle>/run.py` if you choose to
run multimodal audio+text post-training on `Sage-Interaction` (preserving the
full-checkpoint output contract and verbatim base `config.json` parity for
`hydrate_checkpoint`).

Do not modify the fixed transport, speech bindings, judges or split membership.
Validation/test case content is Host-private. Final evaluation compares pristine
and selected weights on held-out cases, without feeding that result back into
another training round. Report unvalidated methods and infrastructure failures
as such; a missing episode is not a zero or a smaller evaluation denominator.
