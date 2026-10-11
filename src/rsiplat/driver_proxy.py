"""Scoped SSE endpoint for harnesses whose providers own their HTTP clients.

Upstream secrets remain with the Host driver. The caller receives only a scoped
proxy credential. Network isolation and an enforced request-bound transport are
separate required capabilities, not inferred from the existence of this proxy.
"""
from __future__ import annotations

import hmac
import json
import secrets
from uuid import uuid4
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread

from rsiplat.budget import TokenBudgetRejected,TokenUsageUnresolved
from rsiplat.driver_requests import DriverRequestAlreadySent,DriverUsageUnavailable
from rsiplat.driver_service import DriverServiceUnavailable


class DriverStreamProxy:
    def __init__(self, driver, *, host='127.0.0.1',port=0,max_body_bytes=16777216):
        if driver.request_budget_owner is None:
            raise ValueError('driver proxy requires a metered upstream transport')
        if type(max_body_bytes) is not int or max_body_bytes<1:
            raise ValueError('driver proxy body limit must be positive')
        self.driver=driver;self.api_key=secrets.token_urlsafe(32)
        self.scope_id=uuid4().hex
        self._worker=None;self._closed=False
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
                self.reply(status,{'error':{'type':'platform_driver_error','code':code,'message':code,
                    'scope_id':owner.scope_id}})
            def do_GET(self):
                if not self.authorized():self.error(401,'unauthorized');return
                if self.path!='/v1/models':self.error(404,'unsupported_operation');return
                self.reply(200,{'object':'list','data':[{'id':owner.driver.spec.model,'object':'model','owned_by':'configured-driver'}]})
            def do_POST(self):
                if not self.authorized():self.error(401,'unauthorized');return
                expected='/v1/responses' if owner.driver.spec.api_protocol=='responses' else '/v1/chat/completions'
                if self.path!=expected:self.error(404,'unsupported_operation');return
                if self.headers.get('Transfer-Encoding') is not None:
                    self.error(400,'unsupported_request_encoding');return
                lengths=self.headers.get_all('Content-Length',[])
                if len(lengths)!=1 or not lengths[0].isascii() or not lengths[0].isdigit():
                    self.error(400,'invalid_request_length');return
                length=int(lengths[0])
                if not 0<length<=max_body_bytes:self.error(413,'request_body_limit');return
                stream=None;started=False
                try:
                    payload=self.rfile.read(length)
                    if len(payload)!=length:raise ValueError('truncated request')
                    stream=owner.driver.stream_request(payload,reject_unresolved=True)
                    first=next(stream)  # Admission/dispatch precede successful headers.
                    self.send_response(200);self.send_header('Content-Type','text/event-stream')
                    self.send_header('Connection','close');self.end_headers();started=True
                    self.wfile.write(first);self.wfile.flush()
                    for chunk in stream:self.wfile.write(chunk);self.wfile.flush()
                except TokenBudgetRejected:
                    if not started:self.error(402,'budget_exhausted')
                except TokenUsageUnresolved:
                    if not started:self.error(400,'usage_unresolved')
                except DriverServiceUnavailable:
                    if not started:self.error(409,'driver_service_unavailable')
                except DriverRequestAlreadySent:
                    if not started:self.error(400,'request_already_sent')
                except (ValueError,DriverUsageUnavailable):
                    if not started:self.error(400,'driver_request_or_usage_invalid')
                except Exception:
                    # Do not expose provider exception text or retry upstream.
                    if not started:self.error(400,'driver_request_failed')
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
        self.server.server_close()

    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()
