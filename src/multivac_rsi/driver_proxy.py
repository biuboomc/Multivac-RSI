"""Scoped SSE endpoint for harnesses whose providers own their HTTP clients.

Upstream secrets remain with the Host driver. The caller receives only a scoped
proxy credential. Network isolation and an enforced request-bound transport are
separate required capabilities, not inferred from the existence of this proxy.
"""
from __future__ import annotations

import hmac
import json
import secrets
import select
import socket
import hashlib
import re
from urllib.parse import urlsplit
from uuid import uuid4
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from socketserver import TCPServer
from threading import Thread

from multivac_rsi.budget import TokenBudgetRejected,TokenUsageUnresolved
from multivac_rsi.driver_requests import DriverClientDisconnected,DriverRequestAlreadySent,DriverUsageUnavailable
from multivac_rsi.driver_service import DriverServiceBusy, DriverServiceUnavailable


def failure_event(fields):
    """The journal event for one ``on_failure`` report of this proxy.

    ``driver_client_disconnect``: the proxy's own client went away mid-reply
    (writing to it failed); the upstream answered and the request is settled
    (:mod:`multivac_rsi.driver_requests`). ``driver_refused_request``: the proxy
    refused the request (``code``). Anything else is ``driver_upstream_failure``.
    Until 11-16 a client that left mid-stream was reported as an upstream
    failure with ``response_started`` true, indistinguishable from the provider
    dropping the stream.
    """
    if fields.get('client_disconnect'):
        # Two different facts used to share one word. A client that left
        # mid-reply is the case above: the upstream answered and the request is
        # settled. A client that was already gone when the service slot came
        # free is not that at all -- nothing was reserved, nothing was sent and
        # nothing is billed -- and it is the one a reader checking card-hours
        # or token spend needs to be able to count on its own.
        return ('driver_client_gone_before_dispatch' if fields.get('before_dispatch')
                else 'driver_client_disconnect')
    return 'driver_refused_request' if fields.get('code') else 'driver_upstream_failure'


#: How long one write to this proxy's own client may take before the client is
#: treated as gone. A client that is reading takes milliseconds; this is slack
#: for a loaded host, not for a client that has stopped reading.
CLIENT_WRITE_BOUND_S = 60.0


class _ClientGone(Exception):
    """Writing to this proxy's client failed; ``error`` is the socket error."""
    def __init__(self,error):
        super().__init__(type(error).__name__);self.error=error


def _unique_json_object(items):
    """Reject duplicate request keys before a proxy rewrites a dialect alias."""
    value={}
    for key,item in items:
        if key in value:raise ValueError('duplicate driver request JSON key')
        value[key]=item
    return value


def _normalize_nonstream_output_limit(driver,payload):
    """Map a trusted OpenAI client's chat-limit spelling to the configured one.

    Some benchmark checkers instantiate the stock OpenAI Python client, which
    emits ``max_tokens`` even when the selected upstream model requires
    ``max_completion_tokens``.  Only a non-streaming chat request may use this
    compatibility path; the rewritten bytes still pass the configured Host
    request-bound validator before they can be sent upstream.
    """
    if driver.spec.api_protocol!='chat_completions':return payload
    expected=driver.spec.output_limit_parameter
    if expected not in {'max_tokens','max_completion_tokens'}:return payload
    alternate='max_completion_tokens' if expected=='max_tokens' else 'max_tokens'
    try:
        request=json.loads(payload,object_pairs_hook=_unique_json_object)
        if not isinstance(request,dict) or expected in request or alternate not in request:return payload
        request[expected]=request.pop(alternate)
        return json.dumps(request,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    except (TypeError,ValueError,UnicodeError):
        # The normal forwarded-request validator reports malformed/unreviewed
        # payloads without this helper broadening what is accepted.
        return payload


def _unsigned_thinking_edit(driver,payload):
    """Drop a ``thinking`` block whose ``signature`` is empty before forwarding.

    A gateway can answer a Messages request with a ``thinking`` block carrying
    one character of text and an empty ``signature`` -- its own receipt saying
    ``thinking_tokens`` 0 for that turn. A harness keeps the block, because it
    is part of the assistant turn, and resends it on every later request; the
    same gateway then refuses the request it produced, 400
    ``invalid_request_format``, and a history only grows, so the session never
    recovers. Measured 2026-11-23 on ``tasr26smk04-20261123a``: five answers,
    then 58 consecutive refusals over an hour. The identical history with that
    block removed is answered 200, which is why this is a request-side edit and
    not a retry.

    Narrow by intent: the Messages protocol only, an ``assistant`` turn (a
    thinking block belongs to one, and the provider refuses it elsewhere),
    ``type`` exactly ``thinking``, a ``signature`` that is the empty string --
    a missing or null signature is a different shape and is left alone, so a
    gateway that spells the defect another way is not silently assumed covered
    -- and the turn must keep another block, since sending an empty content
    list is a different refusal and such a turn is left for the provider to
    answer for. A payload with nothing to drop is returned unchanged rather
    than re-serialized, so every other request reaches the upstream byte for
    byte.

    Returns the payload to forward and at most one record, summing what this
    request carried: ``found_blocks``, ``dropped_blocks``, ``kept_blocks``,
    ``thinking_chars_total``, the distinct ``roles`` and ``reasons``, and the
    span of turns (``first_message_index``, ``last_message_index``). One row
    per request and not per block, because the gateway returns such a block on
    nearly every reply while the harness resends every one it has accumulated:
    measured 2026-11-24 on ``tasr26smk04-20261124a``, 343 blocks over about 29
    settled calls, the per-request count climbing 1, 2, 3, ... 19. A row per
    block would therefore grow with the square of the conversation -- hundreds
    of thousands of rows in a 30-attempt run, slowing every reader of the
    journal -- while saying nothing the sums do not. A request whose blocks
    were all found and none dropped still reports: a refusal nobody can count
    afterwards is what made this cost an hour.
    """
    if driver.spec.api_protocol!='messages':return payload,()
    try:request=json.loads(payload,object_pairs_hook=_unique_json_object)
    except (TypeError,ValueError,UnicodeError):return payload,()
    messages=request.get('messages') if isinstance(request,dict) else None
    if not isinstance(messages,list):return payload,()
    roles=[];turns=[];reasons=[];found=0;dropped=0;chars=0;changed=False
    for index,message in enumerate(messages):
        if not isinstance(message,dict) or message.get('role')!='assistant':continue
        content=message.get('content')
        if not isinstance(content,list):continue
        hits=[position for position,block in enumerate(content) if isinstance(block,dict)
              and block.get('type')=='thinking' and block.get('signature')=='']
        if not hits:continue
        found+=len(hits);turns.append(index)
        role=message.get('role')
        if isinstance(role,str) and role not in roles:roles.append(role)
        for position in hits:
            text=content[position].get('thinking')
            if isinstance(text,str):chars+=len(text)
        # Every block in the turn is one of these, so removing them would send
        # an empty content list; that is a refusal of its own, not a fix.
        if len(hits)>=len(content):
            if 'turn_would_be_empty' not in reasons:reasons.append('turn_would_be_empty')
            continue
        keep=set(hits)
        message['content']=[block for position,block in enumerate(content) if position not in keep]
        dropped+=len(hits);changed=True
    if not found:return payload,()

    def summary(dropped_blocks,extra=None):
        why=reasons if extra is None or extra in reasons else [*reasons,extra]
        return {'roles':roles or None,'found_blocks':found,'dropped_blocks':dropped_blocks,
            'kept_blocks':found-dropped_blocks,'thinking_chars_total':chars,
            'first_message_index':turns[0],'last_message_index':turns[-1],
            'reasons':why or None}

    if not changed:return payload,(summary(0),)
    try:
        edited=json.dumps(request,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')
    except (TypeError,ValueError,UnicodeError):
        # ``NaN`` and ``Infinity`` parse and will not re-serialize strictly.
        # Such a request is refused either way -- the driver rejects non-finite
        # request JSON on purpose -- but raising from here answers for that
        # guard and names the wrong cause, so stand down and let it speak. Say
        # so in the row too: a row claiming blocks were dropped while they are
        # still on the wire is worse than no row, since being countable is the
        # whole point of it.
        return payload,(summary(0,'payload_not_serializable'),)
    return edited,(summary(dropped),)

def validate_request_identity(header,namespace):
    if header is None and namespace is None:return
    if (not isinstance(header,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]{0,63}',header)
            or header.lower() in {'authorization','content-length','content-type','transfer-encoding','host','connection'}
            or not isinstance(namespace,str) or not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',namespace)):
        raise ValueError('logical request identity requires a dedicated header and stable namespace')


class DriverStreamProxy:
    def __init__(self, driver, *, host='127.0.0.1',port=0,max_body_bytes=16777216,
                 request_identity_header=None,request_identity_namespace=None,on_failure=None,
                 on_request_edit=None,stop_reason=None):
        validate_request_identity(request_identity_header,request_identity_namespace)
        if driver.request_budget_owner is None:
            raise ValueError('driver proxy requires a metered upstream transport')
        if type(max_body_bytes) is not int or max_body_bytes<1:
            raise ValueError('driver proxy body limit must be positive')
        self.driver=driver;self.api_key=secrets.token_urlsafe(32)
        self.scope_id=uuid4().hex
        self._worker=None;self._closed=False
        # Receives only the exception class and upstream HTTP status, never text.
        self.on_failure=on_failure
        # Receives the shape of a request block this proxy removed, never its text.
        self.on_request_edit=on_request_edit
        self.stop_reason=stop_reason
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def setup(self):
                super().setup()
                self.connection.settimeout(owner.driver.spec.timeout_s)
                # One tag per connection, for the reservation row to carry. The
                # proxy sends ``Connection: close``, so a tag names one
                # request's sender; what it answers afterwards is which
                # requests belonged to the same caller, which no record said.
                self.client_tag = uuid4().hex[:12]
            def log_message(self,*args):pass
            def authorized(self):
                supplied=self.headers.get('Authorization','')
                return hmac.compare_digest(supplied.encode(),('Bearer '+owner.api_key).encode())
            def reply(self,status,value,extra_headers=()):
                raw=json.dumps(value).encode()
                self.send_response(status);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(raw)));self.send_header('Connection','close')
                for header,header_value in extra_headers:self.send_header(header,header_value)
                self.end_headers();self.wfile.write(raw);self.close_connection=True
            def client_live(self):
                """Is the client that asked for this request still there?

                Asked once the service slot is held and before anything is
                reserved or sent upstream. ``select`` and a peek, never
                ``send(b'')``: a zero-length send does not raise on a closed
                peer, so a check written that way cannot detect anything. A
                socket with nothing to read is a live client waiting for its
                answer; a readable socket that yields no byte is a closed one.
                """
                try:
                    ready,_,_=select.select([self.connection],[],[],0)
                    if not ready:return True
                    return bool(self.connection.recv(1,socket.MSG_PEEK))
                except (OSError,ValueError):
                    return False
            def stream_chunk(self,value):
                """Write one HTTP/1.1 chunk without buffering an SSE response."""
                self.wfile.write(format(len(value),'X').encode('ascii')+b'\r\n')
                self.wfile.write(value)
                self.wfile.write(b'\r\n')
                self.wfile.flush()
            def end_stream(self):
                self.wfile.write(b'0\r\n\r\n')
                self.wfile.flush()
            def error(self,status,code,extra_headers=()):
                # Some clients surface only the message text; it carries the
                # scope so their harness can still classify the failure.
                self.reply(status,{'error':{'type':'platform_driver_error','code':code,
                    'message':f'{code} scope={owner.scope_id}','scope_id':owner.scope_id}},extra_headers)
            def refused(self,failure,code,started):
                """Record a refusal this proxy decided, where an operator can read it.

                The client's half stays a bare code: research code learns that
                its request was refused and nothing about why.  The run's own
                journal is the other half, and it had no entry at all -- so a
                refusal arrived as ``driver_request_or_usage_invalid`` with the
                deciding condition discarded, and the only way to narrow it was
                to re-run.  ``reason`` is this platform's own message about a
                request the agent sent, never provider response text, which is
                why the upstream branch below still passes none.
                """
                if owner.on_failure is None:return
                try:owner.on_failure(error_type=type(failure).__name__,code=code,
                    reason=str(failure)[:200] or None,response_started=started)
                except Exception:pass
            def edited(self,record):
                """Journal one gateway-made thinking block this proxy found.

                One event per block, dropped or not, so a session that hits it
                can be counted from the journal instead of re-run. The record
                carries shapes only -- role, position, text length -- never the
                block's text.
                """
                if owner.on_request_edit is None:return
                try:owner.on_request_edit(**record)
                except Exception:pass
            def operation_path(self):
                # Clients may add query flags (Claude Code sends ?beta=true);
                # they are not forwarded, the Host driver owns the upstream URL.
                return urlsplit(self.path).path
            def do_GET(self):
                if not self.authorized():self.error(401,'unauthorized');return
                if self.operation_path()!='/v1/models':self.error(404,'unsupported_operation');return
                self.reply(200,{'object':'list','data':[{'id':owner.driver.spec.model,'object':'model','owned_by':'configured-driver'}]})
            def do_POST(self):
                if not self.authorized():self.error(401,'unauthorized');return
                if self.operation_path()!='/v1'+owner.driver.spec.operation:self.error(404,'unsupported_operation');return
                if owner.stop_reason is not None:
                    try:
                        stopped=owner.stop_reason()
                    except Exception:
                        stopped=None
                    if stopped:
                        self.error(403,str(stopped));return
                if self.headers.get('Transfer-Encoding') is not None:
                    self.error(400,'unsupported_request_encoding');return
                lengths=self.headers.get_all('Content-Length',[])
                if len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit():
                    self.error(400,'invalid_request_length');return
                length=int(lengths[0])
                if not 0<length<=max_body_bytes:self.error(413,'request_body_limit');return
                identity=None;invalid_identity=False
                if request_identity_header is not None:
                    ids=self.headers.get_all(request_identity_header,[])
                    if len(ids)!=1 or not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',ids[0]):
                        invalid_identity=True
                    else:
                        binding=[request_identity_namespace,owner.driver.spec.base_url,owner.driver.spec.model,
                                 owner.driver.spec.api_protocol,ids[0]]
                        identity='driver-logical-'+hashlib.sha256(json.dumps(binding,separators=(',',':')).encode()).hexdigest()
                stream=None
                started=False
                chunked=False
                try:
                    payload=self.rfile.read(length)
                    if len(payload)!=length:raise ValueError('truncated request')
                    if invalid_identity:
                        # Drain only the already authenticated, valid bounded
                        # frame before closing, so unread body bytes cannot
                        # reset the connection and hide the rejection response.
                        self.error(400,'invalid_request_identity');return
                    # From here on this socket is only written to. The timeout
                    # set in setup() is the upstream request timeout (7200 s in
                    # the shipped configuration), which as a bound on *writing*
                    # means a client that stopped reading can hold this
                    # request -- and with it the service's slot -- for hours. A
                    # live client reads a chunk in milliseconds.
                    self.connection.settimeout(CLIENT_WRITE_BOUND_S)
                    payload,edits=_unsigned_thinking_edit(owner.driver,payload)
                    for record in edits:self.edited(record)
                    kwargs={'reject_unresolved':True}
                    if identity is not None:kwargs['request_id']=identity
                    if json.loads(payload).get('stream') is not True:
                        # Judge and evaluator clients -- OSWorld's and
                        # WildClawBench's alike -- use ordinary non-streaming
                        # chat completions, while Agent harnesses usually
                        # stream. Both paths use the same Host-owned metered
                        # transport; only the framing differs.
                        # only the response framing differs.
                        kwargs.pop('reject_unresolved')
                        payload=_normalize_nonstream_output_limit(owner.driver,payload)
                        result=owner.driver.forward_request(payload,client=self.client_tag,client_live=self.client_live,**kwargs)
                        started=True
                        try:self.reply(200,dict(result))
                        except OSError as gone:raise _ClientGone(gone) from gone
                        return
                    stream=owner.driver.stream_request(payload,client=self.client_tag,client_live=self.client_live,**kwargs)
                    first=next(stream)  # Admission/dispatch precede successful headers.
                    try:
                        self.send_response(200);self.send_header('Content-Type','text/event-stream')
                        # An HTTP/1.1 client cannot reliably treat connection
                        # teardown as an SSE body delimiter.  Chunk framing keeps
                        # the response streaming while giving it an explicit end.
                        self.send_header('Transfer-Encoding','chunked')
                        self.send_header('Connection','close')
                        self.end_headers()
                        started=True
                        chunked=True
                        self.stream_chunk(first)
                    except OSError as gone:raise _ClientGone(gone) from gone
                    # Reading the upstream stays outside the guard: an error
                    # there is the provider's, never the client's.
                    for chunk in stream:
                        try:self.stream_chunk(chunk)
                        except OSError as gone:raise _ClientGone(gone) from gone
                except _ClientGone as gone:
                    # The client left; the provider did not fail. The stream
                    # settles from what it had streamed, and the report says so.
                    if stream is not None:
                        try:stream.throw(DriverClientDisconnected(str(gone)))
                        except (DriverClientDisconnected,StopIteration):pass
                        except Exception:pass  # Settlement already recorded what it could.
                    if owner.on_failure is not None:
                        try:owner.on_failure(error_type=type(gone.error).__name__,client_disconnect=True,
                                             response_started=started)
                        except Exception:pass
                except DriverClientDisconnected as gone:
                    # Nothing was reserved, nothing was sent and nothing is
                    # billed; there is also nobody left to answer, so no reply
                    # is attempted. The journal is the only record this leaves,
                    # which is why it gets a name of its own.
                    if owner.on_failure is not None:
                        try:owner.on_failure(error_type=type(gone).__name__,client_disconnect=True,
                                             before_dispatch=True,response_started=started)
                        except Exception:pass
                except TokenBudgetRejected:
                    if not started:self.error(402,'budget_exhausted')
                except TokenUsageUnresolved as failure:
                    self.refused(failure,'usage_unresolved',started)
                    if not started:self.error(400,'usage_unresolved')
                except DriverServiceBusy as failure:
                    # 429, not 409: the service is working and the same request
                    # a little later is likely to be answered. RATE_LIMIT is in
                    # the client's own retry list, and Retry-After keeps the
                    # retry from arriving straight back into a full queue.
                    self.refused(failure,'driver_service_busy',started)
                    if not started:self.error(429,'driver_service_busy',
                        (('Retry-After',str(max(1,int(failure.retry_after_s)))),))
                except DriverServiceUnavailable as failure:
                    self.refused(failure,'driver_service_unavailable',started)
                    if not started:self.error(409,'driver_service_unavailable')
                except DriverRequestAlreadySent as failure:
                    self.refused(failure,'request_already_sent',started)
                    if not started:self.error(409,'request_already_sent')
                except (ValueError,DriverUsageUnavailable) as failure:
                    self.refused(failure,'driver_request_or_usage_invalid',started)
                    if not started:self.error(400,'driver_request_or_usage_invalid')
                except Exception as failure:
                    # Do not expose provider exception text or retry upstream.
                    # 502 lets the harness client retry with a new request.
                    if owner.on_failure is not None:
                        from multivac_rsi.agent_driver import upstream_error_facts
                        try:owner.on_failure(error_type=type(failure).__name__,
                            http_status=getattr(failure,'code',None) if type(getattr(failure,'code',None)) is int else None,
                            response_started=started,**upstream_error_facts(failure))
                        except Exception:pass
                    if not started:self.error(502,'driver_upstream_failed')
                finally:
                    if stream is not None:
                        try:stream.close()
                        except Exception:pass  # Ledger already retains uncertain/settled state.
                    if chunked:
                        try:self.end_stream()
                        except Exception:pass  # The downstream may have disconnected.
                    self.close_connection=True
        self.server=ThreadingHTTPServer((host,port),Handler)
        # Accepted requests must finish/account before Host teardown returns.
        self.server.daemon_threads=False

    @property
    def base_url(self):
        host,port=self.server.server_address[:2]
        return f'http://{host}:{port}/v1'

    def start(self):
        if self._closed:raise ValueError('driver proxy already closed')
        if self._worker is None:
            self._worker=Thread(target=self.server.serve_forever,daemon=True);self._worker.start()
        return self

    def close(self):
        if self._closed:return
        self._closed=True
        if self._worker is not None:
            self.server.shutdown();self._worker.join(timeout=5)
        from multivac_rsi.controller_stop import stop_requested
        if stop_requested():
            # An operator stop must not wait on a request whose client stopped
            # reading; close the listener without joining request threads.
            TCPServer.server_close(self.server);return
        self.server.server_close()

    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()
