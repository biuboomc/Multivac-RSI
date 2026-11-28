"""Metering ledger: client disconnects, request purposes and partial settlement.

A client that leaves mid-stream is not an upstream failure: the proxy names it
``driver_client_disconnect`` and settles the request with the tokens the
provider had counted when the client left (or the reserved bound when the
stream counts nothing until its end), so it does not stay ``uncertain`` and
quarantine every later request of a capped run. Every token request carries
the purpose its consumer was opened for, and accounting sums tokens by it.
"""
import json
import socket
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from multivac_rsi.budget import Budget, Ledger, LedgerEntry, LedgerIntegrityError, LedgerKind
from multivac_rsi.driver_requests import BudgetedDriverRequests, DriverClientDisconnected
from multivac_rsi.spec import BudgetSpec


def frame(value):
    return b'data: ' + json.dumps(value).encode() + b'\n\n'


MESSAGES_START = frame({'type': 'message_start', 'message': {'id': 'm1', 'usage': {
    'input_tokens': 20, 'output_tokens': 1, 'cache_read_input_tokens': 4}}})
MESSAGES_DELTA = frame({'type': 'message_delta', 'delta': {'stop_reason': None}, 'usage': {'output_tokens': 9}})
CHAT_CHUNK = frame({'id': 'c1', 'choices': [{'index': 0, 'delta': {'content': 'x'}}], 'usage': None})


def budget_at(tmp_path, cap=1000):
    path = tmp_path / 'ledger.jsonl'
    return Budget(BudgetSpec(wall_s=600, llm_tokens=cap), Ledger(path)), path


def disconnect_after(gate, protocol, chunks, *, taken, request_id='left', bound=60):
    stream = gate.execute_stream(operation=protocol, payload=b'input', token_bound=bound, protocol=protocol,
                                 request_id=request_id, send=lambda: iter(chunks), reject_unresolved=True)
    for _ in range(taken):
        next(stream)
    with pytest.raises(DriverClientDisconnected):
        stream.throw(DriverClientDisconnected('client left'))


# -- (c) settlement of a stream the client left -------------------------------------

def test_a_messages_stream_the_client_left_settles_with_the_tokens_the_provider_counted(tmp_path):
    budget, path = budget_at(tmp_path)
    gate = BudgetedDriverRequests(budget)
    disconnect_after(gate, 'messages', [MESSAGES_START, MESSAGES_DELTA, frame({'type': 'message_stop'})], taken=2)
    request = budget.token_request('left')
    assert (request.state, request.actual_tokens, request.settlement) == ('settled', 33, 'partial_stream')
    row = budget.ledger.of_kind(LedgerKind.LLM)[-1]
    assert row.tokens == 33 and row.data['settlement'] == 'partial_stream'
    assert budget.remaining().llm_tokens == 1000 - 33
    restored = Budget.resume(budget.spec, Ledger(path, load_existing=True))
    assert restored.token_request('left').settlement == 'partial_stream'
    assert restored.remaining().llm_tokens == 1000 - 33


def test_a_stream_that_counts_nothing_before_its_end_settles_at_the_reserved_bound(tmp_path):
    budget, _ = budget_at(tmp_path)
    disconnect_after(BudgetedDriverRequests(budget), 'chat_completions', [CHAT_CHUNK, CHAT_CHUNK], taken=1)
    request = budget.token_request('left')
    assert (request.state, request.actual_tokens, request.settlement) == ('settled', 60, 'bound')


def test_a_settled_disconnect_does_not_quarantine_the_next_request_of_a_capped_run(tmp_path):
    budget, _ = budget_at(tmp_path)
    gate = BudgetedDriverRequests(budget)
    disconnect_after(gate, 'chat_completions', [CHAT_CHUNK, CHAT_CHUNK], taken=1)
    # Before: the request stayed ``uncertain`` and every later request of a
    # capped run was refused as usage_unresolved.
    budget.reserve_tokens('next', 10, reject_unresolved=True)


def test_a_disconnect_after_the_terminal_receipt_settles_on_the_receipt(tmp_path):
    budget, _ = budget_at(tmp_path)
    wire = [MESSAGES_START, MESSAGES_DELTA, frame({'type': 'message_stop'}), b': heartbeat\n\n']
    disconnect_after(BudgetedDriverRequests(budget), 'messages', wire, taken=4)
    request = budget.token_request('left')
    assert (request.state, request.actual_tokens, request.settlement) == ('settled', 33, None)


def test_a_plain_close_is_still_uncertain(tmp_path):
    budget, _ = budget_at(tmp_path)
    stream = BudgetedDriverRequests(budget).execute_stream(operation='messages', payload=b'input', token_bound=60,
        protocol='messages', request_id='closed', send=lambda: iter([MESSAGES_START, MESSAGES_DELTA]))
    next(stream)
    stream.close()
    assert budget.token_request('closed').state == 'uncertain'


def test_a_settlement_kind_is_only_written_on_a_settled_row_and_only_a_known_one(tmp_path):
    budget, path = budget_at(tmp_path)
    budget.reserve_tokens('one', 50)
    budget.dispatch_token_request('one')
    with pytest.raises(ValueError):
        budget.settle_token_request('one', 5, settlement='guessed')
    budget.settle_token_request('one', 5, settlement='bound')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]['data']['settlement'] = 'guessed'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(LedgerIntegrityError):
        Budget.resume(budget.spec, Ledger(path, load_existing=True))


# -- (b) purpose ----------------------------------------------------------------------

def _settle(budget, identity, tokens, purpose):
    budget.reserve_tokens(identity, 100, purpose=purpose)
    budget.dispatch_token_request(identity)
    budget.settle_token_request(identity, tokens)


def test_every_request_row_carries_its_purpose_and_accounting_sums_tokens_by_it(tmp_path):
    budget, path = budget_at(tmp_path)
    _settle(budget, 'a1', 30, 'agent')
    _settle(budget, 'h1', 12, 'harness_evaluation')
    _settle(budget, 'h2', 8, 'harness_evaluation')
    _settle(budget, 'x1', 5, None)
    budget.charge_tokens(7, 'legacy', charge_id='legacy-1')
    rows = [row for row in budget.ledger if row.data.get('request_id') in {'a1', 'h1'}]
    assert {row.data['purpose'] for row in rows} == {'agent', 'harness_evaluation'}
    assert all('purpose' not in row.data for row in budget.ledger if row.data.get('request_id') == 'x1')
    accounting = budget.token_accounting()
    assert accounting['by_purpose'] == {'agent': 30, 'harness_evaluation': 20}
    assert accounting['unattributed'] == 12 and accounting['total'] == 62
    restored = Budget.resume(budget.spec, Ledger(path, load_existing=True))
    assert restored.token_accounting() == accounting


def test_a_purpose_is_a_short_name_and_cannot_change_after_reservation(tmp_path):
    budget, path = budget_at(tmp_path)
    with pytest.raises(ValueError):
        budget.reserve_tokens('bad', 10, purpose='Agent Loop!')
    _settle(budget, 'h1', 12, 'harness_evaluation')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-1]['data']['purpose'] = 'agent'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(LedgerIntegrityError):
        Budget.resume(budget.spec, Ledger(path, load_existing=True))


def test_the_request_gateway_stamps_its_purpose_on_streams_and_plain_requests(tmp_path):
    budget, _ = budget_at(tmp_path)
    gate = BudgetedDriverRequests(budget, purpose='harness_evaluation')
    wire = [MESSAGES_START, MESSAGES_DELTA, frame({'type': 'message_stop'})]
    list(gate.execute_stream(operation='messages', payload=b'x', token_bound=60, protocol='messages',
                             request_id='s', send=lambda: iter(wire)))
    gate.execute(operation='chat', payload=b'y', token_bound=60, request_id='p',
                 send=lambda: {'usage': {}}, usage=lambda response: 4)
    assert budget.token_accounting()['by_purpose'] == {'harness_evaluation': 37}
    with pytest.raises(ValueError):
        BudgetedDriverRequests(budget, purpose='')


def test_a_request_row_names_the_client_connection_it_came_from(tmp_path):
    """Which sender a request belonged to, which no record used to say.

    Measured on ``pkasmoke07-20261126zb``: the records could say that 76
    requests never overlapped and that 20 of them ended with their client
    already gone, but not which connection any ``request_id`` came from. So
    "how many senders were concurrent" had no answer on disk -- only two
    readings that both fit, and no way to choose. One field on the admitting
    row settles it.
    """
    budget, path = budget_at(tmp_path)
    budget.reserve_tokens('a1', 100, purpose='agent', client='c0ffee01')
    budget.dispatch_token_request('a1')
    budget.settle_token_request('a1', 10)
    budget.reserve_tokens('a2', 100, purpose='agent', client='decafbad')
    rows = [row for row in budget.ledger if row.data.get('request_id') in {'a1', 'a2'}]
    admitting = [row for row in rows if row.data.get('state') == 'reserved']
    assert [row.data['client'] for row in admitting] == ['c0ffee01', 'decafbad']
    # Only the admitting row carries it: the later rows are state changes of a
    # request whose sender is already named.
    assert all('client' not in row.data for row in rows if row.data['state'] != 'reserved')
    # A request admitted without one stays legal: not every caller has a
    # connection to name.
    budget.reserve_tokens('a3', 100, purpose='agent')
    assert all('client' not in row.data for row in budget.ledger
               if row.data.get('request_id') == 'a3')
    restored = Budget.resume(budget.spec, Ledger(path, load_existing=True))
    assert restored.token_accounting() == budget.token_accounting()


def test_a_client_tag_is_a_short_token_and_only_on_the_admitting_row(tmp_path):
    """The shape is checked here because the value reaches a durable ledger.

    And the row it may appear on is checked too: a tag on a later row would be
    a second claim about the same request's sender, which nothing writes and
    which a reader would have to reconcile.
    """
    budget, path = budget_at(tmp_path)
    for bad in ('', 'ab', 'Has Capitals', 'has space', 'x' * 33, 7, True, b'bytes'):
        with pytest.raises(ValueError):
            budget.reserve_tokens('bad', 10, purpose='agent', client=bad)
    budget.reserve_tokens('a1', 100, purpose='agent', client='c0ffee01')
    budget.dispatch_token_request('a1')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]['data']['state'] == 'dispatched'
    rows[-1]['data']['client'] = 'c0ffee01'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(LedgerIntegrityError):
        Budget.resume(budget.spec, Ledger(path, load_existing=True))


def test_two_client_connections_leave_two_different_tags(tmp_path):
    """The proxy's half: a tag per connection, not per driver or per run.

    Two requests over two connections, both answered. Without this the field
    could be a constant and every clause above would still pass.
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            # The driver reads 8 KiB at a time; the padding fills the first
            # read so the proxy can commit its own headers.
            self.wfile.write(MESSAGES_START + b': ' + b'p' * 8192 + b'\n\n')
            self.wfile.write(MESSAGES_DELTA)
            self.wfile.write(frame({'type': 'message_stop'}))
            self.wfile.flush()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    budget, _ = budget_at(tmp_path)
    spec = AgentDriverSpec(kind='local_serve', model='scripted',
                           base_url='http://127.0.0.1:%d/v1' % server.server_port,
                           api_protocol='messages', output_limit_parameter='max_tokens')
    driver = OpenAICompatibleDriver(spec, api_key='upstream-test-key', budget=budget,
                                    request_token_bound=lambda path, raw: 500)
    payload = json.dumps({'model': 'scripted', 'stream': True, 'messages': []}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            address = urlsplit(proxy.base_url)
            for _ in range(2):
                client = socket.create_connection((address.hostname, address.port), timeout=10)
                client.sendall(b'POST /v1/messages HTTP/1.1\r\nHost: proxy\r\nAuthorization: Bearer '
                               + proxy.api_key.encode()
                               + b'\r\nContent-Type: application/json\r\nContent-Length: '
                               + str(len(payload)).encode() + b'\r\n\r\n' + payload)
                seen = b''
                while True:
                    chunk = client.recv(65536)
                    if not chunk:
                        break
                    seen += chunk
                assert b'200' in seen, seen[:200]
                client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    tags = [row.data['client'] for row in budget.ledger if row.data.get('state') == 'reserved']
    assert len(tags) == 2, tags
    assert len(set(tags)) == 2, 'the tag names the connection, not the proxy: %r' % (tags,)


def test_the_ledger_projection_reports_tokens_by_purpose_and_partial_settlements(tmp_path):
    from multivac_rsi.monitoring.usage import project_ledger, unknown_usage
    budget, path = budget_at(tmp_path)
    _settle(budget, 'a1', 30, 'agent')
    _settle(budget, 'h1', 12, 'harness_evaluation')
    budget.reserve_tokens('h2', 50, purpose='harness_evaluation')
    budget.dispatch_token_request('h2')
    budget.settle_token_request('h2', 50, settlement='bound')
    budget.charge_tokens(7, 'legacy', charge_id='legacy-1')
    usage = project_ledger(path.read_bytes())
    assert usage['tokens_by_purpose'] == {'agent': 30, 'harness_evaluation': 62, 'unattributed': 7}
    assert usage['partial_settlements'] == 1
    assert unknown_usage('missing')['tokens_by_purpose'] is None


def test_the_run_result_carries_the_token_accounting(tmp_path):
    from multivac_rsi.monitoring.runtime import RuntimeObserver
    budget, _ = budget_at(tmp_path)
    _settle(budget, 'a1', 30, 'agent')
    host = SimpleNamespace(run_dir=tmp_path, budget=budget, monitor_resources=lambda: [])
    RuntimeObserver(host, interval_s=60).start().close(report={'ok': True, 'stop': 'done'})
    result = json.loads((tmp_path / 'control' / 'monitor_result.json').read_text())
    assert result['token_accounting']['by_purpose'] == {'agent': 30}


def test_a_configured_model_client_stamps_the_purpose_it_was_opened_for(gpu_host, monkeypatch):
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import BOUND_VERSION, configured_model_client
    class Bound:
        def capabilities(self):
            return {'version': BOUND_VERSION, 'enforced_total_tokens': True, 'protocols': ['chat_completions']}
        def bound_request(self, path, payload):
            return 100
    monkeypatch.setattr('multivac_rsi.driver_transport.selected_bound_entry',
                        lambda name: SimpleNamespace(load=lambda: lambda **kwargs: Bound()))
    monkeypatch.setenv('UPSTREAM_KEY', 'upstream-secret')
    driver = AgentDriverSpec(kind='openai_compatible', base_url='http://upstream.invalid/v1', model='m',
                             api_key_env='UPSTREAM_KEY', api_protocol='chat_completions')
    try:
        transport = {'kind': 'budgeted_proxy', 'bounds_plugin': 'test-bound'}
        with configured_model_client(gpu_host, driver, transport, purpose='harness_evaluation') as client:
            assert client._request_budget.purpose == 'harness_evaluation'
        with configured_model_client(gpu_host, driver, transport) as client:
            assert client._request_budget.purpose is None
    finally:
        gpu_host.close()


# -- (a) classification ---------------------------------------------------------------

def test_failure_events_name_a_client_disconnect_apart_from_upstream_failures():
    from multivac_rsi.driver_proxy import failure_event
    assert failure_event({'client_disconnect': True, 'response_started': True}) == 'driver_client_disconnect'
    assert failure_event({'code': 'usage_unresolved'}) == 'driver_refused_request'
    assert failure_event({'error_type': 'HTTPError', 'response_started': False}) == 'driver_upstream_failure'


def test_the_proxy_names_a_mid_stream_client_disconnect_and_settles_it(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy
    release = threading.Event()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            # The driver reads the upstream 8 KiB at a time; the padding
            # comment fills the first read so the proxy can answer.
            self.wfile.write(MESSAGES_START + b': ' + b'p' * 8192 + b'\n\n')
            self.wfile.flush()
            release.wait(10)
            for _ in range(400):
                try:
                    self.wfile.write(frame({'type': 'content_block_delta', 'delta': {'type': 'text_delta',
                                                                                     'text': 'y' * 200}}))
                    self.wfile.flush()
                except OSError:
                    return
                if stop.wait(0.005):
                    return
    stop = threading.Event()
    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    budget, _ = budget_at(tmp_path)
    spec = AgentDriverSpec(kind='local_serve', model='scripted', base_url=f'http://127.0.0.1:{server.server_port}/v1',
                           api_protocol='messages', output_limit_parameter='max_tokens')
    driver = OpenAICompatibleDriver(spec, api_key='upstream-test-key', budget=budget,
                                    request_token_bound=lambda path, raw: 500)
    failures, reported = [], threading.Event()

    def on_failure(**fields):
        failures.append(fields)
        reported.set()
    payload = json.dumps({'model': 'scripted', 'stream': True, 'messages': []}).encode()
    try:
        with DriverStreamProxy(driver, on_failure=on_failure) as proxy:
            address = urlsplit(proxy.base_url)
            client = socket.create_connection((address.hostname, address.port), timeout=10)
            client.sendall(b'POST /v1/messages HTTP/1.1\r\nHost: proxy\r\nAuthorization: Bearer ' + proxy.api_key.encode()
                           + b'\r\nContent-Type: application/json\r\nContent-Length: ' + str(len(payload)).encode()
                           + b'\r\n\r\n' + payload)
            assert b'200' in client.recv(4096)
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b'\x01\x00\x00\x00\x00\x00\x00\x00')
            client.close()
            release.set()
            assert reported.wait(10)
    finally:
        stop.set()
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert len(failures) == 1
    fields = failures[0]
    assert fields['client_disconnect'] is True and fields['response_started'] is True
    assert fields['error_type'] in {'BrokenPipeError', 'ConnectionResetError', 'ConnectionAbortedError'}
    request = next(iter(budget._token_requests.values()))
    assert (request.state, request.actual_tokens, request.settlement) == ('settled', 25, 'partial_stream')
def test_a_resend_from_another_connection_is_still_the_same_request(tmp_path):
    """The tag is provenance, not identity -- and that distinction is load-bearing.

    A logical request identity exists so a client can resend the same request
    after its own timeout and be *refused* rather than billed twice. That
    resend arrives on a new connection, so it carries a new tag. While the tag
    took part in deciding whether an event had been seen before, the two
    signatures disagreed, the replay was read as ledger corruption, and the
    proxy could only report the duplicate as 502 instead of
    409 ``request_already_sent`` -- measured on
    ``test_proxy_retry_and_restart_never_redispatch_same_identity``.

    So the resend is the same request, it writes no second admitting row, and
    the tag that stays is the connection the request was admitted from.
    """
    budget, _ = budget_at(tmp_path)
    budget.reserve_tokens('shared', 100, purpose='agent', client='c0ffee01')
    assert budget.dispatch_token_request('shared') is True
    budget.reserve_tokens('shared', 100, purpose='agent', client='decafbad')
    assert budget.dispatch_token_request('shared') is False, (
        'the resend must be refused as a duplicate, not raise')
    reserved = [row for row in budget.ledger if row.data.get('state') == 'reserved']
    assert [row.data['client'] for row in reserved] == ['c0ffee01'], (
        'one admitting row, carrying the connection that admitted it')


def test_a_plain_request_through_the_proxy_carries_its_connection_tag(tmp_path):
    """The proxy's other branch: a request without ``stream`` goes through
    ``forward_request``, not ``stream_request``, and passes the tag on its own
    line. The clause above drives only the streaming branch, so this one could
    lose the tag with every other clause still green.
    """
    import re
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    from multivac_rsi.agent_driver import AgentDriverSpec, OpenAICompatibleDriver
    from multivac_rsi.driver_proxy import DriverStreamProxy

    reply = json.dumps({'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': 'scripted',
                        'content': [{'type': 'text', 'text': 'ok'}], 'stop_reason': 'end_turn',
                        'usage': {'input_tokens': 3, 'output_tokens': 5}}).encode()

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    budget, _ = budget_at(tmp_path)
    spec = AgentDriverSpec(kind='local_serve', model='scripted',
                           base_url='http://127.0.0.1:%d/v1' % server.server_port,
                           api_protocol='messages', output_limit_parameter='max_tokens')
    driver = OpenAICompatibleDriver(spec, api_key='upstream-test-key', budget=budget,
                                    request_token_bound=lambda path, raw: 500)
    payload = json.dumps({'model': 'scripted', 'max_tokens': 16, 'messages': []}).encode()
    try:
        with DriverStreamProxy(driver) as proxy:
            address = urlsplit(proxy.base_url)
            client = socket.create_connection((address.hostname, address.port), timeout=10)
            client.sendall(b'POST /v1/messages HTTP/1.1\r\nHost: proxy\r\nAuthorization: Bearer '
                           + proxy.api_key.encode()
                           + b'\r\nContent-Type: application/json\r\nContent-Length: '
                           + str(len(payload)).encode() + b'\r\n\r\n' + payload)
            seen = b''
            while True:
                chunk = client.recv(65536)
                if not chunk:
                    break
                seen += chunk
            client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert b'200' in seen.split(b'\r\n', 1)[0], seen[:200]
    assert b'text/event-stream' not in seen, 'this clause is about the plain branch'
    reserved = [row for row in budget.ledger if row.data.get('state') == 'reserved']
    assert len(reserved) == 1, reserved
    assert re.fullmatch(r'[0-9a-f]{12}', str(reserved[0].data.get('client'))), reserved[0].data
    others = [row for row in budget.ledger if row.data.get('state') not in (None, 'reserved')]
    assert others and all('client' not in row.data for row in others), [r.data for r in others]
