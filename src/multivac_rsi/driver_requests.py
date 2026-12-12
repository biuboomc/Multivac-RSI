"""Host-owned request admission, measured settlement and uncertain usage.

The transport must provide a genuinely enforced conservative bound. This
module does not turn a token estimate or a caller declaration into such a bound.
Upstream credentials and actual dispatch remain with the selected transport.

A stream whose client went away before the provider's terminal usage arrived
(the proxy throws :class:`DriverClientDisconnected` into it) is settled, not
left ``uncertain``: with the counters the stream had reported
(``settlement: partial_stream``) or, when the protocol counts nothing before
its end, with the request's reserved bound (``settlement: bound``). An
``uncertain`` request holds its bound and, in a capped run, refuses every
later request as unresolved; a client that disconnected is not a reason to.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Mapping
from uuid import uuid4

from multivac_rsi.budget import Budget, TokenBoundExceeded


class DriverUsageUnavailable(RuntimeError):
    """A sent request has no trustworthy terminal token receipt."""


class DriverUpstreamStreamError(RuntimeError):
    """An upstream SSE stream reported a provider error event."""

    def __init__(
        self,
        message: str,
        *,
        provider_error_code: str | None = None,
        provider_error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider_error_code = provider_error_code
        self.provider_error_type = provider_error_type


class DriverRequestAlreadySent(RuntimeError):
    """A persisted request identity must not dispatch another upstream call."""


def _require_a_client(client_live):
    """Refuse to start a request whose client is already gone.

    Called once the service slot is held and before anything is reserved, which
    is the only place it can do any good: a request that waited for a slot sent
    no byte, so its client may well have run out its own idle bound while it
    queued. Dispatching then produces a full generation written into a closed
    socket and billed to a run that will never see it.

    Measured, naming the run each number comes from -- both in the *lower* run
    of a pKa layer2 smoke, on that run's own service, which is a second
    deployment on its own lease and not the upper run's (they register under
    the same name, ``configured-driver``, which is what makes them easy to
    confuse):

    ``pkasmoke07-20261126zb`` (the weights arm), 20 abandoned requests, every
    one of them the Agent's: 16 ``BrokenPipeError`` and 4 ``TimeoutError``,
    settled at the full bound for 3,276,800 tokens -- 59% of that child run's
    5,533,308 charged tokens.

    ``pkasmoke08-20261123zb`` (the harness arm), 22: 7 the Agent's and 15 an
    evaluated session's, settled at their bounds for 3,598,777 of 20,124,091,
    about 18%. The 15 are also the evidence that in the harness arm the
    evaluated sessions share this service rather than a separate candidate
    one.

    Note which state these are in: they **settle**, they do not go
    ``uncertain``. The upstream answered in full and reported usage at the
    bound; what died was the proxy's write of that reply to its own client,
    which the budget never observes. So a reader looking for this waste in a
    ledger wants settlements at the bound, and an ``uncertain`` row is the
    wrong thing to search for.
    """
    if client_live is None or client_live():
        return
    raise DriverClientDisconnected('the client of this request left before it was dispatched')


class DriverClientDisconnected(ConnectionError):
    """The client of a proxied stream went away before the stream ended.

    Thrown into :meth:`BudgetedDriverRequests.execute_stream` by the HTTP owner
    when writing to its client fails; the request is settled from what was
    streamed and the exception is raised back to the owner.
    """


def openai_usage_tokens(response: Mapping, *, protocol: str) -> int:
    fields = {'chat_completions': ('prompt_tokens', 'completion_tokens'),
              'responses': ('input_tokens', 'output_tokens')}
    if protocol not in fields and protocol != 'messages':
        raise ValueError('unsupported driver usage protocol')
    usage = response.get('usage')
    if not isinstance(usage, Mapping):
        raise DriverUsageUnavailable('terminal provider usage is missing')
    if protocol == 'messages':
        # Anthropic Messages: cache writes and reads are billed beside, not
        # inside, input_tokens, so every present counter adds to the total.
        values = [usage.get('input_tokens'), usage.get('output_tokens')]
        values += [usage[name] for name in ('cache_creation_input_tokens', 'cache_read_input_tokens')
                   if usage.get(name) is not None]
        if any(type(value) is not int or value < 0 for value in values):
            raise DriverUsageUnavailable('terminal provider token counters are invalid')
        return sum(values)
    names = fields[protocol]
    values = [usage.get(name) for name in names]
    if any(type(value) is not int or value < 0 for value in values):
        raise DriverUsageUnavailable('terminal provider token counters are invalid')
    total = sum(values)
    if 'total_tokens' in usage and (type(usage['total_tokens']) is not int or usage['total_tokens'] != total):
        raise DriverUsageUnavailable('terminal provider token total is inconsistent')
    # OpenAI cache/reasoning counters are subsets of input/output, not extra use.
    for key, field, upper in ((names[0]+'_details', 'cached_tokens', values[0]),
                             (names[1]+'_details', 'reasoning_tokens', values[1])):
        if key in usage and usage[key] is not None:
            detail = usage[key]
            if not isinstance(detail, Mapping):
                raise DriverUsageUnavailable('provider token details are invalid')
            if field in detail and detail[field] is not None and (type(detail[field]) is not int or not 0 <= detail[field] <= upper):
                raise DriverUsageUnavailable('provider token subset exceeds its counter')
    return total


def _stream_facts(receipt: Mapping, finish_reason: str | None = None) -> dict | None:
    """A streamed receipt's counts and stop reason; a stream's text never passes through here.

    The stop reason is what the stream's own events said
    (:attr:`multivac_rsi.driver_streams.OpenAIStreamUsage.finish_reason`): a usage
    object carries none, so a stream settled from usage alone recorded every
    reply's ``finish_reason`` as unknown -- including the ``length`` stops an
    empty answer is diagnosed from.
    """
    from multivac_rsi.driver_reply import checked_facts, usage_facts
    try:
        facts = usage_facts(receipt.get('usage'))
        if isinstance(finish_reason, str) and finish_reason:
            facts['finish_reason'] = finish_reason
        return checked_facts(facts) or None
    except Exception:  # noqa: BLE001 - diagnostics never fail a billed reply
        return None


class BudgetedDriverRequests:
    """One shared Budget for local serve and remote driver transports."""

    def __init__(self, budget: Budget, *, purpose: str | None = None):
        from multivac_rsi.budget import check_purpose
        self.budget = budget
        #: Stamped on every request this gateway admits (``agent``,
        #: ``harness_evaluation``, ...), so accounting can say who spent what.
        self.purpose = check_purpose(purpose)

    def execute(self, *, operation: str, payload: bytes, token_bound: int,
                send: Callable[[], Mapping], usage: Callable[[Mapping], int],
                request_id: str | None = None,
                reply: Callable[[Mapping], Mapping] | None = None,
                client: str | None = None,
                client_live: Callable[[], bool] | None = None) -> Mapping:
        """Admit, send once, settle on measured usage.

        ``reply`` reads the response's counts and stop reason
        (:func:`multivac_rsi.driver_reply.reply_facts`) into the settled row. It is
        diagnostic: a reply it cannot read settles with no facts rather than
        failing a request the provider already answered and billed.
        """
        if not isinstance(operation, str) or not operation or not isinstance(payload, bytes):
            raise ValueError('driver operation and exact request bytes are required')
        identity = request_id if request_id is not None else 'driver-'+uuid4().hex
        binding = hashlib.sha256(operation.encode()+bytes([0])+payload).hexdigest()
        with self.budget.driver_ref_gate('driver-request:'+binding):
            return self._execute_once(operation=operation, payload=payload, token_bound=token_bound,
                send=send, usage=usage, identity=identity, binding=binding, reply=reply,
                client=client, client_live=client_live)

    def _execute_once(self, *, operation, payload, token_bound, send, usage, identity, binding, reply,
                      client=None, client_live=None):
        _require_a_client(client_live)
        self.budget.reserve_tokens(identity, token_bound, ref='driver-request:'+binding,
                                   purpose=self.purpose, client=client)
        if not self.budget.dispatch_token_request(identity):
            raise DriverRequestAlreadySent('driver request identity already dispatched or terminated')
        try:
            response = send()
            if not isinstance(response, Mapping):
                raise DriverUsageUnavailable('provider response is not a token-receipt object')
            tokens = usage(response)
            if type(tokens) is not int or tokens < 0:
                raise DriverUsageUnavailable('normalized provider token usage is invalid')
        except BaseException:
            self.budget.mark_token_request_uncertain(identity)
            raise
        facts = None
        if reply is not None:
            from multivac_rsi.driver_reply import checked_facts
            try:
                facts = checked_facts(reply(response)) or None
            except Exception:  # noqa: BLE001 - diagnostics never fail a billed reply
                facts = None
        # A ledger/diagnostic failure or exceeded bound never resends send().
        self.budget.settle_token_request(identity, tokens, reply=facts)
        return response

    def execute_stream(self, *, operation: str, payload: bytes, token_bound: int,
                       send, protocol: str, request_id: str | None = None,
                       max_event_bytes: int = 67108864, max_chunk_bytes: int = 4194304,
                       reject_unresolved: bool = False, client: str | None = None,
                       client_live: Callable[[], bool] | None = None):
        """Yield exact bytes; retain known terminal usage even on downstream close.

        Admission is lazy at first iteration. The HTTP owner must iterate once
        before committing successful response headers. Sender is never retried.
        """
        if not isinstance(operation,str) or not operation or not isinstance(payload,bytes):
            raise ValueError('driver operation and exact request bytes are required')
        binding=hashlib.sha256(operation.encode()+bytes([0])+payload).hexdigest()
        # The gate is held from the reservation to the settlement, so these
        # bytes' one slot covers the stream's whole life and not its admission
        # alone. A generator holds it until it is exhausted or closed, which is
        # when its accounting is settled either way.
        with self.budget.driver_ref_gate('driver-request:'+binding):
            yield from self._execute_stream_once(operation=operation,payload=payload,
                token_bound=token_bound,send=send,protocol=protocol,request_id=request_id,
                max_event_bytes=max_event_bytes,max_chunk_bytes=max_chunk_bytes,
                reject_unresolved=reject_unresolved,binding=binding,client=client,client_live=client_live)

    def _execute_stream_once(self,*,operation,payload,token_bound,send,protocol,request_id,
                             max_event_bytes,max_chunk_bytes,reject_unresolved,binding,client=None,
                             client_live=None):
        from multivac_rsi.driver_streams import OpenAIStreamUsage
        _require_a_client(client_live)
        parser=OpenAIStreamUsage(protocol,max_event_bytes=max_event_bytes,max_chunk_bytes=max_chunk_bytes)
        identity=request_id if request_id is not None else 'driver-'+uuid4().hex
        self.budget.reserve_tokens(identity,token_bound,ref='driver-request:'+binding,
            reject_unresolved=reject_unresolved,purpose=self.purpose,client=client)
        if not self.budget.dispatch_token_request(identity):
            raise DriverRequestAlreadySent('driver stream identity already dispatched or terminated')
        source=None
        try:
            source=iter(send())
            for chunk in source:
                parser.feed(chunk)
                yield chunk
            receipt=parser.finish()
        except DriverClientDisconnected:
            try:receipt=parser.finish()
            except (DriverUsageUnavailable,DriverUpstreamStreamError):
                streamed=parser.streamed_tokens()
                tokens,settlement=(streamed,'partial_stream') if streamed is not None else (token_bound,'bound')
                try:self.budget.settle_token_request(identity,tokens,settlement=settlement,
                                                     reply=_stream_facts({'usage':parser.streamed_usage()})
                                                     if streamed is not None else None)
                except TokenBoundExceeded:pass  # Retained as overrun; the disconnect is what is raised.
            else:self.budget.settle_token_request(identity,openai_usage_tokens(receipt,protocol=protocol),
                                                  reply=_stream_facts(receipt,parser.finish_reason))
            raise
        except BaseException:
            try:receipt=parser.finish()
            except (DriverUsageUnavailable,DriverUpstreamStreamError):self.budget.mark_token_request_uncertain(identity)
            else:self.budget.settle_token_request(identity,openai_usage_tokens(receipt,protocol=protocol),
                                                  reply=_stream_facts(receipt,parser.finish_reason))
            raise
        else:
            self.budget.settle_token_request(identity,openai_usage_tokens(receipt,protocol=protocol),
                                             reply=_stream_facts(receipt,parser.finish_reason))
        finally:
            # Resource cleanup must not rewrite accounting or resend a request.
            close=getattr(source,'close',None)
            if close is not None:close()
