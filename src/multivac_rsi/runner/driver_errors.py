"""Decode structured errors only for a Host-selected proxy scope."""
import json
import re
from collections.abc import Mapping

_KINDS={'budget_exhausted':'budget_exhausted','usage_unresolved':'driver_usage_unresolved',
    'driver_service_unavailable':'driver_service_unavailable','request_already_sent':'driver_request_already_sent',
    'driver_upstream_failed':'driver_upstream_failed'}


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
        if code in {'budget_exhausted','usage_unresolved','driver_service_unavailable','request_already_sent',
                    'driver_upstream_failed'}:found.append(code)
    if len(found)!=1:return None
    return {'budget_exhausted':'budget_exhausted','usage_unresolved':'driver_usage_unresolved',
        'driver_service_unavailable':'driver_service_unavailable','request_already_sent':'driver_request_already_sent',
        'driver_upstream_failed':'driver_upstream_failed'}[found[0]]


def proxy_error_kind_from_text(text, scope_id):
    """Classify a client that reports only the proxy message, ``<code> scope=<id>``."""
    if not isinstance(scope_id,str) or not scope_id or not isinstance(text,str):return None
    found={code for code,scope in re.findall(r'\b('+'|'.join(_KINDS)+r') scope=([0-9a-f]{32})\b',text) if scope==scope_id}
    return _KINDS[found.pop()] if len(found)==1 else None
