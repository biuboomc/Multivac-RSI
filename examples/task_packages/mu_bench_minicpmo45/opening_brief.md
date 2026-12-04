Improve the training data, training method, and candidate tool protocol used to
post-train `InternLM/Sage-Interaction` (a MiniCPM-o 4.5 full-duplex omni
checkpoint with 3-action `<|listen|>`, `<|speak|>`, and silent `<|delegate|>`
control) for shared multi-user voice interaction. Both mu-Bench audio tracks
(`tool_free` and `tool_augmented`) are scored.

At inference time, the fixed duplex transport (`adapters/sage_duplex.py`)
prefills each incoming audio unit as `<unit><|audio_start|><audio_emb><|audio_end|>`
via `align_voice_prefill`, generates `<|listen|>`, `<|speak|>...<|turn_eos|>`,
or (in `tool_augmented`) silent `<|delegate|>` payloads without TTS, masks
`<|delegate|>` in `tool_free`, and injects tool results via
`<|im_start|>tool\n...<|im_end|>`. Your submitted artifact may
evolve model weights alongside `harness/tool_protocol.py` (`instructions`,
`parse`, `format_result`; see `agent_tool_protocol.md`). Text-dialogue LoRA
(`baseline/run.py`) remains the lightweight default starter; if
`$RSI_AGENT_TTS_URL` or `$RSI_AGENT_ASR_URL` is configured in the environment,
you may optionally synthesize and verify generic multi-speaker `.wav` utterances
into your `methods/<bundle>/` directory for audio/multimodal training (see `agent_protocol.md` for `MiniCPMO`
`prepare_processor()`, `RSI_TRAINING_BUNDLE` path resolution, streaming duplex
framing, and truthful `audio_modules_trained` receipts).

Design experiments, submit training, evaluate the resulting candidate, learn
from feedback and select your final candidate yourself. Read `.rsi/inventory.json`,
`multivac-rsi train describe` and the supplied protocol. Your research Driver is
distinct from the target model, and you must develop on the visible
`development/` material only.
