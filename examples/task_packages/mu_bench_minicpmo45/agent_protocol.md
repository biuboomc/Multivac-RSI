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

## Sage-Interaction Duplex Framing & Multimodal Training Contracts

1. **Live Streaming Duplex Framing (`adapters/sage_duplex.py`)**:
   - Each incoming audio unit is prefilled as
     `<unit><|audio_start|><audio_emb><|audio_end|>` via `align_voice_prefill`.
   - Each model action unit emits `<|listen|>` (stay silent),
     `<|speak|>...<|turn_eos|>` (spoken response synthesized via TTS), or
     silent `<|delegate|>{"name":"...","arguments":{...}}` without TTS
     (plus `[[tool_call]]{"name":"...","arguments":{...}}[[/tool_call]]`
     compatibility). `<|delegate|>` is logit-masked in `tool_free`.
   - Accepted tool calls execute through the official engine and inject public
     `delegate_result` records via `<|im_start|>tool\n...<|im_end|>`. Preserve
     the actual speaker's public `caller_id`; no external model selects the
     target's actions.
   - Note that offline ChatML `<|im_start|>user\n<audio>./</audio><|im_end|>`
     SFT does not automatically match the live streaming
     `<unit><|audio_start|>...<|audio_end|>` / `<|listen|>` /
     `<|speak|>...<|turn_eos|>` framing if you train audio-conditioned duplex
     behavior.
2. **`MiniCPMO` Processor Initialization**:
   - `AutoModel.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)`
     does **not** populate `model.processor` in `MiniCPMO.__init__` (accessing
     `model.processor` directly raises `AttributeError`). Call
     `model.prepare_processor()` or
     `AutoProcessor.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)`
     explicitly before using the processor.
3. **Bundle Path Resolution (`RSI_TRAINING_BUNDLE`) & Fail-Fast Loading**:
   - Training executes with `cwd=/job/training`, whereas your uploaded method
     bundle is unpacked at `Path(os.environ["RSI_TRAINING_BUNDLE"])`
     (`/job/training/inputs/data`). Always resolve relative `.jsonl` and `.wav`
     paths against `Path(os.environ["RSI_TRAINING_BUNDLE"])` (see
     `resolve_bundle_path` in `baseline/run.py`), never relative to `cwd`.
   - Fail fast on missing audio files, empty usable examples, or
     `max_length` truncation that masks all supervised assistant tokens to
     `-100`; never silently swallow load failures with `except Exception: continue`.
4. **Truthful `audio_modules_trained` Receipt**:
   - Derive `audio_modules_trained` from actual `model.named_parameters()` with
     `requires_grad=True` (checking `apm`, `audio_projection`, `tts`, or audio
     encoder modules) before `merge_and_unload()` (see
     `summarize_trainable_modules` in `baseline/run.py`), rather than
     hardcoding a self-reported boolean.

## Optional Agent Speech Synthesis & Transcription (`$RSI_AGENT_TTS_URL`, `$RSI_AGENT_ASR_URL`)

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

### Optional Agent Speech Transcription (`$RSI_AGENT_ASR_URL`)

If a deployment also provides `RSI_AGENT_ASR_URL` in the environment, you may
use it to transcribe or verify self-generated `.wav`/`.flac`/`.ogg`/`.mp3`
clips inside the Agent container. Like `$RSI_AGENT_TTS_URL`, this service is
**optional** and may be unset—always check `os.environ.get("RSI_AGENT_ASR_URL")`
before calling it, and fall back gracefully if unset.

- `GET $RSI_AGENT_ASR_URL/health` — readiness check.
- `POST $RSI_AGENT_ASR_URL/v1/audio/transcriptions` — OpenAI-compatible
  `multipart/form-data` (`file`, optional `language`, `prompt`,
  `response_format` in `json`/`verbose_json`/`text`) or raw `audio/wav` body;
  returns `{"text": "...", "language": "...", "duration_s": ..., "segments": [...]}`
  (or plain text when `response_format=text`).

Practical bounds: uploads up to `25 MiB` and `180 s` audio duration;
requests are rate- and concurrency-limited (`HTTP 429` with `Retry-After`).
The Agent speech services are strictly isolated from evaluation audio.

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
