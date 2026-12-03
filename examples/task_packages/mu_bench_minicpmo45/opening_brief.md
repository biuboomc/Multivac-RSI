Improve the training data, training method, and candidate tool protocol used to
post-train `InternLM/Sage-Interaction` (a MiniCPM-o 4.5 full-duplex omni
checkpoint with 3-action `<|listen|>`, `<|speak|>`, and silent `<|delegate|>`
control) for shared multi-user voice interaction. Both mu-Bench audio tracks
(`tool_free` and `tool_augmented`) are scored.

At inference time, the fixed duplex transport aligns audio units via
`align_voice_prefill`, masks `<|delegate|>` in `tool_free`, decodes
`<|delegate|>` payloads silently without TTS in `tool_augmented`, and injects
tool results via `<|im_start|>tool\n...<|im_end|>`. Your submitted artifact may
evolve model weights alongside `harness/tool_protocol.py` (`instructions`,
`parse`, `format_result`; see `agent_tool_protocol.md`). Text-dialogue LoRA
(`baseline/run.py`) remains the lightweight default starter; if
`$RSI_AGENT_TTS_URL` is configured in the environment, you may optionally
synthesize generic multi-speaker `.wav` utterances into your `methods/<bundle>/`
directory for audio/multimodal training (see `agent_protocol.md`).

Design experiments, submit training, evaluate the resulting candidate, learn
from feedback and select your final candidate yourself. Read `.rsi/inventory.json`,
`multivac-rsi train describe` and the supplied protocol. Your research Driver is
distinct from the target model, and you must develop on the visible
`development/` material only.
