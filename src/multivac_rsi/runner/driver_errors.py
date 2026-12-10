"""Decode structured errors only for a Host-selected proxy scope."""
import json
import re
from collections.abc import Mapping

_KINDS={'budget_exhausted':'budget_exhausted','usage_unresolved':'driver_usage_unresolved',
    'driver_service_unavailable':'driver_service_unavailable','request_already_sent':'driver_request_already_sent',
    'driver_upstream_failed':'driver_upstream_failed','driver_service_busy':'driver_service_busy'}


# SDK error codes that may wrap a proxy response: pi-ai maps HTTP 400 to
# INVALID_REQUEST and other proxy failures to PI_AI_ERROR.
PI_AI_CODES=frozenset({'pi_ai_error','invalid_request'})


def proxy_error_kind(failure, scope_id, codes=PI_AI_CODES):
    if not isinstance(scope_id,str) or not scope_id or not isinstance(failure,Mapping):return None
    # The harness names the SDK codes that may carry a proxy response; the
    # scoped envelope below remains the authority.
    if str(failure.get('code','')).lower() not in codes:return None
    message=failure.get('message')
    if not isinstance(message,str):return None
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('ambiguous proxy error')
            result[key]=value
        return result
    decoder=json.JSONDecoder(object_pairs_hook=pairs)
    found=[]
    index=0
    while index<len(message):
        if message[index]!='{':
            index+=1
            continue
        try:value,end=decoder.raw_decode(message[index:])
        except ValueError:
            index+=1
            continue
        index+=end
        if not isinstance(value,dict):continue
        # pi-ai unwraps the OpenAI error envelope in some SDK versions.
        # Both forms retain the typed scope; never classify a plain message.
        error=value if value.get('type')=='platform_driver_error' else value.get('error')
        if not isinstance(error,dict) or error.get('type')!='platform_driver_error' or error.get('scope_id')!=scope_id:continue
        code=error.get('code')
        # One table, read twice. It used to be written out three times -- here,
        # below, and in ``_KINDS`` -- so a new code could be added to one and
        # silently classified as nothing by the others.
        if code in _KINDS:found.append(code)
    if len(found)!=1:return None
    return _KINDS[found[0]]


def proxy_error_kind_from_text(text, scope_id):
    """Classify a client that reports only the proxy message, ``<code> scope=<id>``."""
    if not isinstance(scope_id,str) or not scope_id or not isinstance(text,str):return None
    found={code for code,scope in re.findall(r'\b('+'|'.join(_KINDS)+r') scope=([0-9a-f]{32})\b',text) if scope==scope_id}
    return _KINDS[found.pop()] if len(found)==1 else None


def is_session_latch_refusal_text(*parts: object) -> bool:
    """Detect permanent provider session-latch refusals across any harness.

    Matches only explicit session-latch refusal signatures (e.g. refusal text that
    tells the caller to start a new session, or explicit latch markers) so ordinary
    upstream service errors (502/503/timeout/rate-limit) keep native session context.
    """
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, Mapping):
            if str(part.get("subtype") or "").strip().lower() == "refusal":
                return True
            if str(part.get("error") or "").strip().lower() == "refusal":
                return True
            for key in ("result", "error", "message"):
                val = part.get(key)
                if isinstance(val, str) and val.strip():
                    chunks.append(val)
            errs = part.get("errors")
            if isinstance(errs, list):
                for item in errs:
                    if isinstance(item, str) and item.strip():
                        chunks.append(item)
        elif isinstance(part, str) and part.strip():
            chunks.append(part)
    if not chunks:
        return False
    text = " ".join(chunks).replace("\u2019", "'").replace("\u2018", "'").lower()
    text = " ".join(text.split())
    if "start a new session" in text and any(
        marker in text
        for marker in ("can't help", "cannot help", "unable to help", "refus", "blocked", "policy")
    ):
        return True
    if "session" in text and any(
        marker in text
        for marker in ("atis-latch", "permanently refused", "session is latched", "session latched")
    ):
        return True
    return False
