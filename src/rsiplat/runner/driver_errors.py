"""Decode structured errors only for a Host-selected proxy scope."""
import json
from collections.abc import Mapping


def proxy_error_kind(failure, scope_id):
    if not isinstance(scope_id,str) or not scope_id or not isinstance(failure,Mapping):return None
    if str(failure.get('code','')).lower()!='pi_ai_error':return None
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
    for index,character in enumerate(message):
        if character!='{':continue
        try:value,_=decoder.raw_decode(message[index:])
        except ValueError:continue
        if not isinstance(value,dict):continue
        error=value.get('error')
        if not isinstance(error,dict) or error.get('type')!='platform_driver_error' or error.get('scope_id')!=scope_id:continue
        code=error.get('code')
        if code in {'budget_exhausted','usage_unresolved'}:found.append(code)
    if len(found)!=1:return None
    return {'budget_exhausted':'budget_exhausted','usage_unresolved':'driver_usage_unresolved'}[found[0]]
