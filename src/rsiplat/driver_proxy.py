"""Scoped SSE endpoint for harnesses whose providers own their HTTP clients.

Upstream secrets remain with the Host driver. The caller receives only a scoped
proxy credential. Network isolation and an enforced request-bound transport are
separate required capabilities, not inferred from the existence of this proxy.
"""
from __future__ import annotations

import hmac
import json
import secrets
import hashlib
import re
from urllib.parse import urlsplit
from uuid import uuid4
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from socketserver import TCPServer
from threading import Thread

from rsiplat.budget import TokenBudgetRejected,TokenUsageUnresolved
from rsiplat.driver_requests import DriverRequestAlreadySent,DriverUsageUnavailable
from rsiplat.driver_service import DriverServiceUnavailable


def validate_request_identity(header,namespace):
    if header is None and namespace is None:return
    if (not isinstance(header,str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9-]{0,63}',header)
            or header.lower() in {'authorization','content-length','content-type','transfer-encoding','host','connection'}
            or not isinstance(namespace,str) or not re.fullmatch(r'[A-Za-z0-9._:-]{1,128}',namespace)):
        raise ValueError('logical request identity requires a dedicated header and stable namespace')


class DriverStreamProxy:
    def __init__(self, driver, *, host='127.0.0.1',port=0,max_body_bytes=16777216,
                 request_identity_header=None,request_identity_namespace=None,on_failure=None):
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
        owner=self
        class Handler(BaseHTTPRequestHandler):
            protocol_version='HTTP/1.1'
            def setup(self):
                super().setup()
                self.connection.settimeout(owner.driver.spec.timeout_s)
            def log_message(self,*args):pass
            def authorized(self):
                supplied=self.headers.get('Authorization','')
                return hmac.compare_digest(supplied.encode(),('Bearer '+owner.api_key).encode())
            def reply(self,status,value):
                raw=json.dumps(value).encode()
                self.send_response(status);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(raw)));self.send_header('Connection','close')
                self.end_headers();self.wfile.write(raw);self.close_connection=True
            def error(self,status,code):
                # Some clients surface only the message text; it carries the
                # scope so their harness can still classify the failure.
                self.reply(status,{'error':{'type':'platform_driver_error','code':code,
                    'message':f'{code} scope={owner.scope_id}','scope_id':owner.scope_id}})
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
                stream=None;started=False
                try:
                    payload=self.rfile.read(length)
                    if len(payload)!=length:raise ValueError('truncated request')
                    if invalid_identity:
                        # Drain only the already authenticated, valid bounded
                        # frame before closing, so unread body bytes cannot
                        # reset the connection and hide the rejection response.
                        self.error(400,'invalid_request_identity');return
                    kwargs={'reject_unresolved':True}
                    if identity is not None:kwargs['request_id']=identity
                    if json.loads(payload).get('stream') is not True:
                        # Evaluators such as OSWorld use ordinary OpenAI chat
                        # completions, while Agent harnesses usually stream.
                        # Both paths use the same Host-owned metered transport;
                        # only the response framing differs.
                        kwargs.pop('reject_unresolved')
                        result=owner.driver.forward_request(payload,**kwargs)
                        started=True;self.reply(200,dict(result));return
                    stream=owner.driver.stream_request(payload,**kwargs)
                    first=next(stream)  # Admission/dispatch precede successful headers.
                    self.send_response(200);self.send_header('Content-Type','text/event-stream')
                    self.send_header('Connection','close');self.end_headers();started=True
                    self.wfile.write(first);self.wfile.flush()
                    for chunk in stream:self.wfile.write(chunk);self.wfile.flush()
                except TokenBudgetRejected as failure:
                    self.refused(failure,'budget_exhausted',started)
                    if not started:self.error(402,'budget_exhausted')
                except TokenUsageUnresolved as failure:
                    self.refused(failure,'usage_unresolved',started)
                    if not started:self.error(400,'usage_unresolved')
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
                        try:owner.on_failure(error_type=type(failure).__name__,
                            http_status=getattr(failure,'code',None) if type(getattr(failure,'code',None)) is int else None,
                            response_started=started)
                        except Exception:pass
                    if not started:self.error(502,'driver_upstream_failed')
                finally:
                    if stream is not None:
                        try:stream.close()
                        except Exception:pass  # Ledger already retains uncertain/settled state.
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
        from rsiplat.controller_stop import stop_requested
        if stop_requested():
            # An operator stop must not wait on a request whose client stopped
            # reading; close the listener without joining request threads.
            TCPServer.server_close(self.server);return
        self.server.server_close()

    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()
