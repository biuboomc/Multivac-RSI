"""Bounded OpenAI-compatible SSE usage parsing, independent of model content."""
from __future__ import annotations

import json
import re
from typing import Mapping

from multivac_rsi.driver_requests import (
    DriverUpstreamStreamError,
    DriverUsageUnavailable,
    openai_usage_tokens,
)

_ERROR_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def _sanitize_error_token(raw: object) -> str | None:
    if isinstance(raw, (str, int)) and not isinstance(raw, bool) and _ERROR_TOKEN.fullmatch(str(raw)):
        return str(raw)
    return None


def _stream_error_fields(value: Mapping) -> tuple[str | None, str | None]:
    """Extract sanitized ``(provider_error_code, provider_error_type)`` from an SSE error object."""
    inner = value.get("error") if isinstance(value.get("error"), Mapping) else {}
    raw_code = inner.get("code") if inner.get("code") is not None else value.get("code")
    raw_type = inner.get("type")
    if raw_type is None:
        top_type = value.get("type")
        if isinstance(top_type, str) and top_type != "error":
            raw_type = top_type
    return _sanitize_error_token(raw_code), _sanitize_error_token(raw_type)


class OpenAIStreamUsage:
    """Accept terminal usage only; partial events never become a receipt.

    The sender must request Chat stream usage. Responses terminal events carry
    their own response usage. Original stream bytes are never rewritten here.
    """

    def __init__(self, protocol: str, *, max_event_bytes: int = 67108864,
                 max_chunk_bytes: int = 4194304):
        if protocol not in {'responses', 'chat_completions', 'messages'}:
            raise ValueError('unsupported driver stream protocol')
        self._messages_usage=None
        if type(max_event_bytes) is not int or max_event_bytes < 1:
            raise ValueError('driver stream event limit must be positive')
        if type(max_chunk_bytes) is not int or max_chunk_bytes < 1:
            raise ValueError('driver stream chunk limit must be positive')
        self.protocol=protocol;self.limit=max_event_bytes
        self.chunk_limit=max_chunk_bytes
        self._buffer=b'';self._data=[];self._event_size=0
        self._receipt=None;self._response_id=None;self._terminal=False;self._invalid=False;self._seen_any_bytes=False
        #: Why the provider stopped generating, as the stream itself said it.
        #: Diagnostic only: it is kept beside the usage receipt, never in it,
        #: so a stream that names no reason meters exactly as before.
        self.finish_reason=None

    def _fail(self, message):
        self._invalid=True
        raise DriverUsageUnavailable(message)

    def _fail_upstream(self, message: str, value: Mapping) -> None:
        self._invalid = True
        code, kind = _stream_error_fields(value)
        raise DriverUpstreamStreamError(
            message,
            provider_error_code=code,
            provider_error_type=kind,
        )

    def _bind_id(self, identity):
        if identity is None:return
        if not isinstance(identity,str) or not identity or len(identity)>512:
            self._fail('invalid streaming response identity')
        if self._response_id is not None and identity!=self._response_id:
            self._fail('streaming response identity changed')
        self._response_id=identity

    def _note_finish(self, reason):
        # Short provider names only (``stop``, ``length``, ``max_tokens``...);
        # anything else is not a stop reason and is not recorded.
        if isinstance(reason,str) and reason and len(reason)<=64:
            self.finish_reason=reason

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
            elif not self._terminal:
                self._invalid=True
                raise DriverUpstreamStreamError(
                    'Responses stream ended without a terminal response',
                    provider_error_code='stream_incomplete',
                    provider_error_type='upstream_stream_error',
                )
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
            # Azure OpenAI opens every stream with a content-filter preamble:
            # ``id`` is "" and it carries no choices and no usage, only
            # ``prompt_filter_results``. Nothing in it is metered or bound, so
            # it neither names nor changes the response identity; any other
            # empty identity is still refused.
            if (value.get('id')=='' and value.get('choices')==[] and value.get('usage') is None
                    and 'prompt_filter_results' in value):
                return
            if value.get('error') is not None and 'choices' not in value:
                self._fail_upstream('Chat completions stream reported an error', value)
            self._bind_id(value.get('id'))
            usage=value.get('usage')
            # Some providers (MiniMax) attach an all-zero placeholder to every
            # chunk before the terminal usage; it carries no counters to meter.
            placeholder=(isinstance(usage,Mapping) and not {'prompt_tokens','completion_tokens'}&set(usage)
                         and all(type(item) is int and item==0 for item in usage.values()))
            if usage is not None and not placeholder:self._usage(value)
            # The stop reason rides on the last content chunk's choice, not on
            # the usage chunk that follows it; a streamed reply has no other
            # place that says it, which is why 312 of 321 ``llm`` rows of a
            # tasr26 run settled with ``finish_reason`` null.
            choices=value.get('choices')
            if isinstance(choices,list):
                for choice in choices:
                    if isinstance(choice,Mapping) and choice.get('index',0)==0:
                        self._note_finish(choice.get('finish_reason'))
            return
        if self.protocol=='messages':
            # message_start carries input counters; each message_delta carries
            # cumulative counters; message_stop ends the stream.
            kind=value.get('type')
            if kind=='error':self._fail_upstream('Messages stream reported an error',value)
            if kind=='message_start':
                message=value.get('message')
                if not isinstance(message,Mapping) or not isinstance(message.get('usage'),Mapping):
                    self._fail('Messages start lacks usage')
                self._bind_id(message.get('id'))
                if self._messages_usage is not None:self._fail('repeated Messages start')
                self._messages_usage=dict(message['usage'])
            elif kind=='message_delta':
                usage=value.get('usage')
                if self._messages_usage is None or not isinstance(usage,Mapping):
                    self._fail('Messages delta lacks usage or precedes start')
                self._messages_usage.update({key:item for key,item in usage.items() if item is not None})
                delta=value.get('delta')
                if isinstance(delta,Mapping):self._note_finish(delta.get('stop_reason'))
            elif kind=='message_stop':
                if self._messages_usage is None:self._fail('Messages stream stopped before start')
                self._usage({'usage':self._messages_usage});self._terminal=True
            return
        kind=value.get('type')
        if kind=='error':self._fail_upstream('Responses stream reported an error',value)
        response=value.get('response')
        if isinstance(response,Mapping):self._bind_id(response.get('id'))
        if kind in {'response.completed','response.failed','response.incomplete'}:
            expected={'response.completed':'completed','response.failed':'failed','response.incomplete':'incomplete'}[kind]
            if not isinstance(response,Mapping) or response.get('status')!=expected:
                self._fail('Responses terminal status is inconsistent')
            self._usage(response);self._terminal=True
            incomplete=response.get('incomplete_details')
            self._note_finish(incomplete.get('reason') if isinstance(incomplete,Mapping)
                              and incomplete.get('reason') else response.get('status'))

    def feed(self, chunk: bytes):
        if self._invalid:self._fail('driver stream is already invalid')
        if not isinstance(chunk,bytes):self._fail('driver stream chunks must be bytes')
        if len(chunk)>self.chunk_limit:self._fail('provider stream chunk exceeds its bound')
        if chunk:self._seen_any_bytes=True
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

    def streamed_usage(self) -> Mapping | None:
        """The provider's counters as the stream has reported them so far, or None.

        Only a Messages stream reports any before its end (``message_start``
        carries the input counters, each ``message_delta`` the cumulative
        output); Chat and Responses streams count nothing until their terminal
        event. Never a receipt: it is what a stream whose client went away is
        settled with (``settlement: partial_stream``).
        """
        if self._invalid or self.protocol!='messages' or self._messages_usage is None:return None
        return dict(self._messages_usage)

    def streamed_tokens(self) -> int | None:
        """:meth:`streamed_usage` summed the way a Messages receipt is, or None."""
        usage=self.streamed_usage()
        if usage is None:return None
        values=[usage.get(name) for name in ('input_tokens','output_tokens',
                'cache_creation_input_tokens','cache_read_input_tokens') if usage.get(name) is not None]
        if not values or any(type(value) is not int or value<0 for value in values):return None
        return sum(values)

    def finish(self) -> Mapping:
        if not self._invalid and not self._seen_any_bytes and not self._terminal and self._receipt is None:
            self._invalid = True
            raise DriverUpstreamStreamError(
                'provider returned an empty SSE stream',
                provider_error_code='empty_stream',
                provider_error_type='upstream_stream_error',
            )
        if self._invalid or self._buffer.strip() or self._data or not self._terminal or self._receipt is None:
            raise DriverUsageUnavailable('driver stream has no complete terminal usage receipt')
        return self._receipt
