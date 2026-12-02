"""Fixed-side native full-duplex adapter for InternLM/Sage-Interaction checkpoints.

Adapted from InternLM/Sage-Interaction (Apache License 2.0):
  - demo/sage_demo/streaming_actions.py
  - demo/sage_demo/prompts/frontend.txt
  - demo/sage_demo/protocol.py
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import random
from typing import Any

try:
    from experiments.mu_bench.logical_time.openweight.session import NativeOutput
except ImportError:  # pragma: no cover - standalone unit tests without upstream package
    @dataclass
    class NativeOutput:
        pcm16: bytes = b""
        diagnostic_text: str = ""
        events: list[dict[str, Any]] = field(default_factory=list)


DELEGATE_TOKEN = "<|delegate|>"
FRONTEND_PROMPT = 'You are a real-time assistant for streaming audio-video understanding. Inputs arrive incrementally as time-aligned units. For each unit, choose exactly one action: <|listen|>, <|speak|>, or <|delegate|>.\n\n1. Use <|listen|> when:\n   - No relevant event has started or the current input is irrelevant;\n   - An event or user utterance is still in progress; or\n   - There is not enough information for a complete answer.\n\n2. Use <|speak|> only when:\n   - The relevant event or utterance has concluded; or\n   - The available context is sufficient to answer fully.\n   Answer completely, naturally, and concisely. Do not give partial answers or speculate. End the turn when complete.\n\n3. Use <|delegate|> when:\n   - The request needs external, current, user-specific, retrieved, or operational information; or\n   - It needs specialist verification, multi-step calculation, experimental planning, or safety-sensitive troubleshooting.\n   Do not delegate routine facts, simple calculations, ordinary explanations, or questions answerable from the observed stream.\n\nDelegate payloads and tool results are structured data and must never be spoken. Results arrive asynchronously: acknowledge briefly if needed, use <|listen|> while pending, and <|speak|> after the matching result arrives. Time-based reminders, countdowns and scheduled routines are backend tasks: emit a delegate query with the requested timing and reminder content; delegate updates, pauses, resumptions and cancellations too. Preserve ordinary dialogue while pending. Speak the reminder only after the matching delegate_result time_up event arrives.'


def _pcm(waveform) -> bytes:
    import numpy as np
    return (np.clip(np.asarray(waveform).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()


def _float(pcm: bytes):
    import numpy as np
    return np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0


def _seed(torch_mod, seed: int) -> None:
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.manual_seed_all(seed)


def _inference_mode(owner):
    torch_mod = getattr(owner, "torch", None)
    if torch_mod is not None and callable(getattr(torch_mod, "inference_mode", None)):
        return torch_mod.inference_mode()
    return nullcontext()


def _cache_targets(duplex, owner=None):
    seen = set()
    targets = []
    for obj in (getattr(duplex, "model", None), getattr(owner, "model", None), duplex):
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            targets.append(obj)
    return targets


def _clear_audio_past_key_values(duplex, owner=None) -> None:
    for target in _cache_targets(duplex, owner):
        if hasattr(target, "audio_past_key_values"):
            target.audio_past_key_values = None


def _clear_audio_and_tts_caches(duplex, owner=None) -> None:
    for target in _cache_targets(duplex, owner):
        if hasattr(target, "audio_past_key_values"):
            target.audio_past_key_values = None
        tts = getattr(target, "tts", None)
        audio_tok = getattr(tts, "audio_tokenizer", None) if tts is not None else None
        if audio_tok is not None:
            if hasattr(audio_tok, "cache"):
                audio_tok.cache = None
            if hasattr(audio_tok, "stream_cache"):
                audio_tok.stream_cache = None
            if hasattr(audio_tok, "hift_cache_dict"):
                audio_tok.hift_cache_dict = {}


def is_sage_duplex(duplex) -> bool:
    """Return True iff duplex tokenizer defines a valid <|delegate|> token."""
    if duplex is None:
        return False
    tokenizer = getattr(duplex, "tokenizer", None)
    if tokenizer is None or not callable(getattr(tokenizer, "convert_tokens_to_ids", None)):
        return False
    token_id = tokenizer.convert_tokens_to_ids(DELEGATE_TOKEN)
    if not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
        return False
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None and token_id == unk_id:
        return False
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab):
        vocab = get_vocab()
        if isinstance(vocab, dict) and DELEGATE_TOKEN not in vocab:
            return False
    return True


def align_voice_prefill(duplex, tokenizer, add_timestamps: bool = False):
    """Align streaming audio prefill to <unit><|audio_start|><audio_emb><|audio_end|>."""
    original_prefill = duplex.streaming_prefill
    original_feed = duplex.decoder.feed
    audio_start = int(tokenizer.convert_tokens_to_ids("<|audio_start|>"))
    audio_end = int(tokenizer.convert_tokens_to_ids("<|audio_end|>"))
    state = {"inside": False, "feeds": 0, "unit": 0, "timestamp_ids": []}

    def _feed(embeddings, *args, **kwargs):
        if not state["inside"]:
            return original_feed(embeddings, *args, **kwargs)
        state["feeds"] += 1
        if state["feeds"] == 1:
            result = original_feed(embeddings, *args, **kwargs)
            for token_id in state["timestamp_ids"]:
                original_feed(duplex.decoder.embed_token(token_id))
                duplex.total_ids.append(token_id)
            return result
        original_feed(duplex.decoder.embed_token(audio_start))
        original_feed(embeddings, *args, **kwargs)
        return original_feed(
            duplex.decoder.embed_token(audio_end),
            return_logits=kwargs.get("return_logits", False),
        )

    def _prefill(audio_waveform=None, **kwargs):
        state["unit"] += 1
        state["inside"], state["feeds"] = True, 0
        state["timestamp_ids"] = (
            tokenizer.encode(f"<{state['unit']:.1f} seconds>\n", add_special_tokens=False)
            if add_timestamps
            else []
        )
        try:
            result = original_prefill(audio_waveform=audio_waveform, **kwargs)
        finally:
            state["inside"] = False
        if result.get("success") and getattr(duplex, "_current_unit_prefill_tokens", None):
            audio_marker = duplex._current_unit_prefill_tokens[-1]
            duplex._current_unit_prefill_tokens = [
                duplex.unit_token_id,
                *state["timestamp_ids"],
                audio_start,
                audio_marker,
                audio_end,
            ]
        return result

    duplex.decoder.feed = _feed
    duplex.streaming_prefill = _prefill
    return original_prefill, original_feed


def configure_speech_completion(duplex, final_max_tokens: int = 128) -> None:
    """Idempotently give completed text units enough TTS budget to finish speech."""
    model = getattr(duplex, "model", None) or duplex
    tts = getattr(model, "tts", None)
    if tts is None or not callable(getattr(tts, "generate_chunk", None)):
        return
    tts._sage_final_max_tokens = max(
        int(getattr(tts, "_sage_final_max_tokens", 0)),
        int(final_max_tokens),
    )
    if getattr(tts, "_sage_speech_completion_configured", False):
        return
    native_generate = tts.generate_chunk

    def _generate_chunk(*args, **kwargs):
        if getattr(duplex, "current_turn_ended", False):
            kwargs["max_new_token"] = max(
                int(kwargs.get("max_new_token", 0)),
                int(tts._sage_final_max_tokens),
            )
        return native_generate(*args, **kwargs)

    tts.generate_chunk = _generate_chunk
    tts._sage_speech_completion_configured = True


def reset_speech_turn(duplex, *, close_language_turn: bool = False) -> None:
    """Discard unfinished speech without touching input audio or LLM history."""
    if close_language_turn and not getattr(duplex, "current_turn_ended", True):
        ids = [
            int(duplex.unit_token_id),
            int(duplex.speak_token_id),
            int(duplex.turn_eos_token_id),
            int(duplex.chunk_eos_token_id),
            int(duplex.tokenizer.convert_tokens_to_ids("</unit>")),
        ]
        duplex.decoder.feed(duplex.decoder.embed_tokens(ids))
        duplex.total_ids.extend(ids)
        duplex.total_hidden.append([])
        duplex.decoder.register_unit_end(
            input_type="audio",
            generated_tokens=ids[1:-1],
            is_listen=False,
            generated_text="",
        )
    duplex.current_turn_ended = True
    duplex.tts_text_start_pos = 0
    duplex.tts_past_key_values = None
    duplex.tts_current_turn_start_time = None
    reset_t2w = getattr(duplex, "_reset_token2wav_for_new_turn", None)
    if callable(reset_t2w):
        reset_t2w()


def format_tool_result_event(payload: dict[str, Any]) -> str:
    """Format a tool result payload into Sage-Interaction native tool envelope."""
    cleaned = {k: v for k, v in payload.items() if k != "kind"} if isinstance(payload, dict) else payload
    body = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    return f"<|im_start|>tool\n{body}<|im_end|>"


def inject_tool_result(duplex, event_text: str, *, batch: bool = True) -> list[int]:
    """Encode and feed a formatted tool result event into the duplex decoder."""
    ids = duplex.tokenizer.encode(event_text, add_special_tokens=False)
    if batch:
        duplex.decoder.feed(duplex.decoder.embed_tokens(ids))
        duplex.total_ids.extend(int(token_id) for token_id in ids)
    else:
        for token_id in ids:
            duplex.decoder.feed(duplex.decoder.embed_token(int(token_id)))
            duplex.total_ids.append(int(token_id))
    return [int(token_id) for token_id in ids]


def _mask_token_logit(logits, token_id: int):
    if hasattr(logits, "clone"):
        masked = logits.clone()
    elif hasattr(logits, "copy"):
        masked = logits.copy()
    else:
        masked = logits
    masked[..., token_id] = float("-inf")
    return masked


def _has_complete_json_object(text: str) -> bool:
    """Return True iff text starts with a complete balanced top-level JSON object."""
    depth = 0
    in_string = False
    escape = False
    started = False
    for ch in text:
        if not started:
            if ch.isspace():
                continue
            if ch == "{":
                started = True
                depth = 1
            else:
                return False
        else:
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return True
    return False


def generate_control_action(
    duplex,
    native_generate,
    generation_kwargs: dict[str, Any],
    *,
    allow_delegate: bool = True,
    max_delegate_tokens: int = 256,
    allow_interruption: bool = True,
    native_action_policy: bool = True,
) -> dict[str, Any]:
    """Select <|listen|>, <|speak|>, or silent <|delegate|> with optional logit masking."""
    tokenizer = duplex.tokenizer
    action_ids = {
        name: int(tokenizer.convert_tokens_to_ids(f"<|{name}|>"))
        for name in ("listen", "speak", "delegate")
    }
    if getattr(duplex, "pending_logits", None) is None:
        return {
            "action": "listen",
            "is_listen": True,
            "text": "",
            "audio_waveform": None,
            "end_of_turn": False,
        }
    if not allow_delegate:
        duplex.pending_logits = _mask_token_logit(duplex.pending_logits, action_ids["delegate"])

    if native_action_policy and (
        duplex.is_session_stop_set()
        or duplex.is_break_set()
        or duplex._streaming_generate_count < duplex.force_listen_count
    ):
        return native_generate(**generation_kwargs)
    if not bool(duplex.current_turn_ended) and not allow_interruption:
        return native_generate(**generation_kwargs)

    vector = duplex.pending_logits.reshape(-1, duplex.pending_logits.shape[-1])[-1]
    scores = {name: float(vector[token].item()) for name, token in action_ids.items()}
    allowed_names = ("listen", "speak", "delegate") if allow_delegate else ("listen", "speak")

    if native_action_policy:
        native_decode = duplex.decoder.decode
        first_token = native_decode(
            logits=duplex.pending_logits,
            mode=generation_kwargs.get("decode_mode", "sampling"),
            temperature=generation_kwargs.get("temperature", 0.7),
            top_k=generation_kwargs.get("top_k", 100),
            top_p=generation_kwargs.get("top_p", 0.8),
            listen_top_k=generation_kwargs.get("listen_top_k"),
            listen_prob_scale=generation_kwargs.get("listen_prob_scale", 1.0),
            text_repetition_penalty=generation_kwargs.get("text_repetition_penalty", 1.05),
            text_repetition_window_size=generation_kwargs.get("text_repetition_window_size", 512),
        )
        token_to_name = {action_ids[name]: name for name in allowed_names}
        selected = token_to_name.get(int(first_token.item()), "speak")
    else:
        selected = max(allowed_names, key=scores.__getitem__)

    interrupted = not bool(duplex.current_turn_ended) and selected != "speak"
    if interrupted:
        reset_speech_turn(duplex)

    if selected != "delegate":
        if native_action_policy:
            first_pending = True

            def _decode(*args, **kwargs):
                nonlocal first_pending
                if first_pending:
                    first_pending = False
                    return first_token
                return native_decode(*args, **kwargs)

            duplex.decoder.decode = _decode
            try:
                result = native_generate(**generation_kwargs)
            finally:
                duplex.decoder.decode = native_decode
        else:
            forced = duplex.pending_logits.clone()
            forced[..., action_ids[selected]] = forced.max() + 100.0
            duplex.pending_logits = forced
            result = native_generate(**generation_kwargs)
        result["action"] = selected
        result["speech_interrupted"] = interrupted
        result["action_scores"] = scores
        return result

    duplex.pending_logits = None
    delegate_id = action_ids["delegate"]
    duplex.total_ids.append(delegate_id)
    logits, _ = duplex.decoder.feed(duplex.decoder.embed_token(delegate_id), return_logits=True)

    stop_ids = {
        *action_ids.values(),
        int(duplex.chunk_eos_token_id),
        int(duplex.turn_eos_token_id),
        int(tokenizer.convert_tokens_to_ids("</unit>")),
        int(duplex.tts_bos_token_id),
    }
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if isinstance(im_end_id, int) and not isinstance(im_end_id, bool) and im_end_id >= 0 and im_end_id != unk_id:
        stop_ids.add(im_end_id)

    payload_ids: list[int] = []
    for _ in range(max_delegate_tokens):
        next_id = int(
            duplex.decoder.decode(
                logits=logits,
                mode="greedy",
                temperature=0.7,
                top_k=100,
                top_p=0.8,
                listen_prob_scale=1.0,
                text_repetition_penalty=1.05,
                text_repetition_window_size=512,
            ).item()
        )
        if next_id in stop_ids:
            break
        payload_ids.append(next_id)
        logits, _ = duplex.decoder.feed(duplex.decoder.embed_token(next_id), return_logits=True)
        decoded_so_far = tokenizer.decode(payload_ids, skip_special_tokens=True)
        if _has_complete_json_object(decoded_so_far):
            break

    chunk_eos = int(duplex.chunk_eos_token_id)
    unit_end = int(tokenizer.convert_tokens_to_ids("</unit>"))
    duplex.decoder.feed(duplex.decoder.embed_token(chunk_eos))
    duplex.decoder.feed(duplex.decoder.embed_token(unit_end))
    duplex.total_ids.extend(payload_ids + [chunk_eos, unit_end])
    duplex.current_turn_ended = True
    duplex.total_hidden.append([])

    payload_text = tokenizer.decode(payload_ids, skip_special_tokens=True).strip()
    duplex.decoder.register_unit_end(
        input_type=duplex.current_mode.lower() if getattr(duplex, "current_mode", None) else "audio",
        generated_tokens=payload_ids,
        is_listen=False,
        generated_text=payload_text,
    )
    return {
        "action": "delegate",
        "is_listen": False,
        "text": DELEGATE_TOKEN + payload_text,
        "audio_waveform": None,
        "end_of_turn": True,
        "n_tokens": len(payload_ids),
        "speech_interrupted": interrupted,
        "action_scores": scores,
    }


class SageDuplexBackend:
    """Wrap MiniCPMNative with Sage-Interaction voice alignment and silent delegate decoding."""

    def __init__(self, backend, *, allow_delegate: bool = False) -> None:
        self.backend = backend
        self.allow_delegate = bool(allow_delegate)
        self.pending_contexts: list[dict[str, Any]] = []
        self.step_count = 0
        self.last_seed: int | None = None
        self.native_prefill = None
        self.native_feed = None

    def __getattr__(self, name: str):
        return getattr(self.backend, name)

    def _prepare_session(self, duplex, owner, system_prompt: str) -> None:
        if self.native_prefill is not None:
            duplex.streaming_prefill = self.native_prefill
        if self.native_feed is not None and getattr(duplex, "decoder", None) is not None:
            duplex.decoder.feed = self.native_feed
        _clear_audio_and_tts_caches(duplex, owner)
        duplex.prepare(
            prefix_system_prompt=system_prompt,
            ref_audio=owner.ref_audio,
            prompt_wav_path=owner.prompt_wav_path,
        )
        _clear_audio_past_key_values(duplex, owner)
        configure_speech_completion(duplex, 128)
        self.native_prefill, self.native_feed = align_voice_prefill(
            duplex, duplex.tokenizer, add_timestamps=False
        )

    def start(self, *, seed: int, max_media_ms: int) -> None:
        del max_media_ms
        owner = self.backend.owner
        duplex = owner.duplex
        self.last_seed = seed
        self.step_count = 0
        self.pending_contexts = []
        _seed(getattr(owner, "torch", None), seed)
        with _inference_mode(owner):
            self._prepare_session(duplex, owner, FRONTEND_PROMPT)

    def queue_context(self, payload: dict[str, Any]) -> None:
        self.pending_contexts.append(payload)

    def step(self, pcm16: bytes) -> NativeOutput:
        owner = self.backend.owner
        duplex = owner.duplex
        with _inference_mode(owner):
            applied = self.pending_contexts
            self.pending_contexts = []
            for payload in applied:
                kind = payload.get("kind") if isinstance(payload, dict) else None
                if kind == "tool_contract":
                    contract_instructions = str(payload.get("instructions") or FRONTEND_PROMPT)
                    if self.step_count == 0:
                        if self.last_seed is not None:
                            _seed(getattr(owner, "torch", None), self.last_seed)
                        self._prepare_session(duplex, owner, contract_instructions)
                    else:
                        res = self.native_prefill(text_list=[contract_instructions], max_slice_nums=1)
                        if not res.get("success", False):
                            raise RuntimeError(f"MiniCPM native_prefill failed: {res}")
                else:
                    inject_tool_result(duplex, format_tool_result_event(payload), batch=True)

            result = duplex.streaming_prefill(audio_waveform=_float(pcm16))
            if not result.get("success", False):
                raise RuntimeError(f"MiniCPM streaming_prefill failed: {result}")

            generated = generate_control_action(
                duplex,
                duplex.streaming_generate,
                dict(
                    prompt_wav_path=owner.prompt_wav_path,
                    max_new_speak_tokens_per_chunk=20,
                    decode_mode="sampling",
                ),
                allow_delegate=self.allow_delegate,
                max_delegate_tokens=256,
                allow_interruption=True,
                native_action_policy=True,
            )
            self.step_count += 1
            waveform = generated.get("audio_waveform")
            listen = bool(generated.get("is_listen", True))
            action = str(generated.get("action") or ("listen" if listen else "speak"))
            pcm_out = (
                _pcm(waveform)
                if waveform is not None and not listen and action != "delegate"
                else b""
            )
            events = [
                {
                    "type": "ablation_context_applied",
                    "payload_sha256": hashlib.sha256(
                        json.dumps(p, sort_keys=True).encode()
                    ).hexdigest(),
                    "kind": p["kind"],
                }
                for p in applied
            ] + [
                {
                    "type": "native_state",
                    "is_listen": listen,
                    "end_of_turn": bool(generated.get("end_of_turn", False)),
                    "action": action,
                    "sage_native_harness": True,
                }
            ]
            return NativeOutput(
                pcm16=pcm_out,
                diagnostic_text=str(generated.get("text", "")),
                events=events,
            )

    def finish(self) -> None:
        owner = self.backend.owner
        duplex = owner.duplex
        duplex.set_session_stop()
        if self.native_prefill is not None:
            duplex.streaming_prefill = self.native_prefill
        if self.native_feed is not None and getattr(duplex, "decoder", None) is not None:
            duplex.decoder.feed = self.native_feed
        _clear_audio_and_tts_caches(duplex, owner)


def maybe_wrap_sage_backend(backend, *, allow_delegate: bool = False):
    """Wrap MiniCPMNative iff its loaded duplex tokenizer supports <|delegate|>."""
    owner = getattr(backend, "owner", None)
    duplex = getattr(owner, "duplex", None) if owner is not None else None
    if is_sage_duplex(duplex):
        return SageDuplexBackend(backend, allow_delegate=allow_delegate)
    return backend
