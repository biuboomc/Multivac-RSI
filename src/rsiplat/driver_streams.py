"""Bounded OpenAI-compatible SSE usage parsing, independent of model content."""
from __future__ import annotations

import json
from typing import Mapping

from rsiplat.driver_requests import DriverUsageUnavailable, openai_usage_tokens


class OpenAIStreamUsage:
    """Accept terminal usage only; partial events never become a receipt.

    The sender must request Chat stream usage. Responses terminal events carry
    their own response usage. Original stream bytes are never rewritten here.
    """

    def __init__(self, protocol: str, *, max_event_bytes: int = 67108864,
                 max_chunk_bytes: int = 4194304):
        if protocol not in {'responses', 'chat_completions'}:
            raise ValueError('unsupported driver stream protocol')
        if type(max_event_bytes) is not int or max_event_bytes < 1:
            raise ValueError('driver stream event limit must be positive')
        if type(max_chunk_bytes) is not int or max_chunk_bytes < 1:
            raise ValueError('driver stream chunk limit must be positive')
        self.protocol=protocol;self.limit=max_event_bytes
        self.chunk_limit=max_chunk_bytes
        self._buffer=b'';self._data=[];self._event_size=0
        self._receipt=None;self._response_id=None;self._terminal=False;self._invalid=False

    def _fail(self, message):
        self._invalid=True
        raise DriverUsageUnavailable(message)

    def _bind_id(self, identity):
        if identity is None:return
        if not isinstance(identity,str) or not identity or len(identity)>512:
            self._fail('invalid streaming response identity')
        if self._response_id is not None and identity!=self._response_id:
            self._fail('streaming response identity changed')
        self._response_id=identity

    def _usage(self, response):
        try:openai_usage_tokens(response,protocol=self.protocol)
        except (ValueError,DriverUsageUnavailable):self._fail('invalid streaming terminal usage')
        receipt={'usage':dict(response['usage'])}
        if self._receipt is not None and receipt!=self._receipt:
            self._fail('conflicting streaming usage receipts')
        self._receipt=receipt

    def _event(self):
        if not self._data:return
        raw=b'\n'.join(self._data)
        if raw.strip()==b'[DONE]':
            if self.protocol=='chat_completions':self._terminal=True
            elif not self._terminal:self._fail('Responses stream ended without a terminal response')
            return
        if self._terminal:self._fail('provider data follows terminal stream marker')
        def pairs(items):
            result={}
            for key,value in items:
                if key in result:self._fail('duplicate provider SSE JSON key')
                result[key]=value
            return result
        def constant(_):self._fail('nonfinite provider SSE value')
        try:value=json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=constant)
        except (ValueError,UnicodeError):self._fail('invalid provider SSE JSON')
        if not isinstance(value,Mapping):self._fail('provider SSE data is not an object')
        if self.protocol=='chat_completions':
            self._bind_id(value.get('id'))
            if value.get('usage') is not None:self._usage(value)
            return
        kind=value.get('type')
        response=value.get('response')
        if isinstance(response,Mapping):self._bind_id(response.get('id'))
        if kind in {'response.completed','response.failed','response.incomplete'}:
            expected={'response.completed':'completed','response.failed':'failed','response.incomplete':'incomplete'}[kind]
            if not isinstance(response,Mapping) or response.get('status')!=expected:
                self._fail('Responses terminal status is inconsistent')
            self._usage(response);self._terminal=True

    def feed(self, chunk: bytes):
        if self._invalid:self._fail('driver stream is already invalid')
        if not isinstance(chunk,bytes):self._fail('driver stream chunks must be bytes')
        if len(chunk)>self.chunk_limit:self._fail('provider stream chunk exceeds its bound')
        self._buffer+=chunk
        while b'\n' in self._buffer:
            line,self._buffer=self._buffer.split(b'\n',1)
            if line.endswith(b'\r'):line=line[:-1]
            self._event_size+=len(line)+1
            if self._event_size>self.limit:self._fail('provider SSE event exceeds its bound')
            if not line:
                self._event()
                self._data=[];self._event_size=0
            elif line.startswith(b'data:'):
                value=line[5:]
                if value.startswith(b' '):value=value[1:]
                self._data.append(value)
        if len(self._buffer)+self._event_size>self.limit:
            self._fail('unfinished provider SSE event exceeds its bound')

    def finish(self) -> Mapping:
        if self._invalid or self._buffer.strip() or self._data or not self._terminal or self._receipt is None:
            raise DriverUsageUnavailable('driver stream has no complete terminal usage receipt')
        return self._receipt
