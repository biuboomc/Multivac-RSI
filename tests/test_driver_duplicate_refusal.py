import json
from types import SimpleNamespace
from multivac_rsi.runner.driver_errors import proxy_error_kind
from multivac_rsi.runner.own_loop import _failure_stop

def test_duplicate_refusal_requires_typed_current_proxy_scope():
    envelope={'error':{'type':'platform_driver_error','scope_id':'selected-scope','code':'request_already_sent'}}
    failure={'code':'PI_AI_ERROR','message':'409 '+json.dumps(envelope)}
    assert proxy_error_kind(failure,'selected-scope')=='driver_request_already_sent'
    assert proxy_error_kind(failure,'old-scope') is None
    assert proxy_error_kind({'code':'PI_AI_ERROR','message':'request_already_sent'},'selected-scope') is None
    assert _failure_stop(SimpleNamespace(error_kind='driver_request_already_sent'))=='driver_request_already_sent'
