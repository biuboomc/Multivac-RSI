"""Configured Host-owned driver transport and transient worker credentials."""
import json
import math
import time
from pathlib import Path
from contextlib import contextmanager,nullcontext
from dataclasses import dataclass,field,replace
from collections.abc import Callable,Mapping
import ipaddress
import os
from urllib.parse import urlsplit

from multivac_rsi.agent_driver import OpenAICompatibleDriver
from multivac_rsi.driver_proxy import DriverStreamProxy,failure_event,validate_request_identity

GROUP='multivac_rsi.driver_bounds'
BOUND_VERSION='multivac_rsi.driver_bound.v1'
SCOPE_ENV='RSI_DRIVER_PROXY_SCOPE_ID'
#: How a consumer reaches the budgeted proxy: ``tcp`` connects to it;
#: ``shared_file`` exchanges the same scoped requests through a directory both
#: sides see (multivac_rsi.driver_file_bridge), for consumers with no route to the Host.
DELIVERIES=('tcp','shared_file')


def _worker_proxy_bypass_env(env,host_name):
    """Make a worker's Host-owned model proxy bypass its inherited egress proxy.

    Agent runner images commonly retain lowercase ``http_proxy`` settings.
    Python's proxy discovery gives lowercase ``no_proxy`` precedence, so merely
    carrying a caller's uppercase ``NO_PROXY`` is not sufficient.  The Host
    proxy is a local control-plane endpoint, not an Internet destination: make
    both spellings agree and retain every explicitly configured exclusion.
    """
    values=[]
    seen=set()
    for key in ('NO_PROXY','no_proxy'):
        for value in str(env.get(key,'')).split(','):
            value=value.strip()
            if value and value.lower() not in seen:
                values.append(value)
                seen.add(value.lower())
    if host_name.lower() not in seen:
        values.append(host_name)
    joined=','.join(values)
    return {**dict(env),'NO_PROXY':joined,'no_proxy':joined}


def validate_transport(value):
    if not value:return {}
    if not isinstance(value,Mapping) or set(value)-{'kind','bounds_plugin','options','listen_host','advertise_host','port','service_binding','service_identity','request_identity_header','request_identity_namespace','delivery'}:
        raise ValueError('invalid configured driver transport fields')
    result=dict(value)
    validate_request_identity(result.get('request_identity_header'),result.get('request_identity_namespace'))
    if result.get('kind')!='budgeted_proxy' or not isinstance(result.get('bounds_plugin'),str) or not result['bounds_plugin']:
        raise ValueError('driver transport requires budgeted_proxy and an explicit bounds plugin')
    if not isinstance(result.get('options',{}),Mapping):raise ValueError('driver bounds options must be an object')
    if 'service_binding' in result and (not isinstance(result['service_binding'],str) or not result['service_binding'].strip()):
        raise ValueError('driver service_binding requires a configured service name')
    if 'service_identity' in result and (not isinstance(result['service_identity'],str)
            or result['service_identity'] not in {'lease','process'} or not result.get('service_binding')):
        raise ValueError('driver service_identity requires lease/process and service_binding')
    for name in ('listen_host','advertise_host'):
        if name in result and (not isinstance(result[name],str) or not result[name] or any(c in result[name] for c in '/\\\r\n @?#')):
            raise ValueError('invalid driver proxy address')
        if name in result and ':' in result[name]:
            try:ipaddress.IPv6Address(result[name])
            except ValueError:raise ValueError('invalid driver proxy IPv6 address') from None
    port=result.get('port',0)
    if type(port) is not int or not 0<=port<=65535:raise ValueError('invalid driver proxy port')
    if result.get('delivery','tcp') not in DELIVERIES:
        raise ValueError('driver transport delivery must be one of '+', '.join(DELIVERIES))
    return result


def selected_bound_entry(name):
    from multivac_rsi.plugin_reference import resolve
    entry,=resolve(GROUP,(name,),missing='driver bound selection must identify exactly one plugin')
    return entry


@dataclass(frozen=True)
class DriverTransportBinding:
    spec: object
    credential: str | None = None
    upstream_key_env: str = ''


@contextmanager
def configured_model_client(host,driver_spec,transport,*,opener=None,purpose=None):
    """Trusted clients and Agent proxies share admission, binding and settlement.

    ``purpose`` (``agent``, ``harness_evaluation``, ``evaluator``...) is stamped
    on every token request the client makes, so accounting can sum by it.

    Caller owns the context lifetime. This does not relax worker isolation or
    supply a bound for an unknown route. Credentials never leave the Host.
    """
    config=validate_transport(transport)
    if not config:
        raise ValueError('configured model client requires explicit request-bound transport')
    guard=None
    if config.get('service_binding'):
        from multivac_rsi.driver_service import DriverServiceGuard
        guard=DriverServiceGuard(host,config['service_binding'],driver_spec,
            require_process_identity=config.get('service_identity','lease')=='process')
        with guard.request():pass  # Refuse stale deployment before proxy/worker allocation.
    served=None
    if guard is None:
        # A run served from above holds no binding; its limit is the one
        # ``attach_served_driver`` set, for the endpoint it was served only.
        from multivac_rsi.managed_driver import served_slots
        served=served_slots(host,driver_spec)
    bound=selected_bound_entry(config['bounds_plugin']).load()(driver=driver_spec,**dict(config.get('options',{})))
    active=True
    @contextmanager
    def request_scope(*,bounded=False):
        if not active:raise RuntimeError('configured model client context is closed')
        with (guard.request(bounded=bounded) if guard is not None
              else served.request(bounded=bounded) if served is not None else nullcontext()):
            yield
    try:
        caps=bound.capabilities()
        protocols=caps.get('protocols') if isinstance(caps,Mapping) else None
        if (not isinstance(caps,Mapping) or caps.get('version')!=BOUND_VERSION or caps.get('enforced_total_tokens') is not True
                or not isinstance(protocols,(list,tuple)) or any(p not in {'responses','chat_completions','messages'} for p in protocols)
                or driver_spec.api_protocol not in protocols or not callable(getattr(bound,'bound_request',None))):
            raise ValueError('driver bound plugin cannot satisfy enforced request metering')
        key=os.environ.get(driver_spec.api_key_env) if driver_spec.api_key_env else None
        if driver_spec.api_key_env and not key:raise ValueError('configured model credential environment variable is missing')
        yield OpenAICompatibleDriver(driver_spec,api_key=key,budget=host.budget,request_token_bound=bound.bound_request,
            request_prepare=getattr(bound,'prepare_request',None),
            request_context=request_scope,opener=opener,purpose=purpose)
    finally:
        active=False
        close=getattr(bound,'close',None)
        if close is not None:close()


def _finish_grace_expired_reason(run_dir, *, clock=None):
    """Return a refusal code once control/finish_request.json grace has elapsed."""
    if run_dir is None:
        return None
    run_root = Path(run_dir)
    ctrl_dir = run_root / 'control'
    req = ctrl_dir / 'finish_request.json'
    if run_root.is_symlink() or ctrl_dir.is_symlink() or req.is_symlink() or not req.is_file():
        return None
    try:
        raw = json.loads(req.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    at = raw.get('at')
    grace = raw.get('grace_s', 0.0)
    if (
        isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(float(at))
        or isinstance(grace, bool) or not isinstance(grace, (int, float))
        or not math.isfinite(float(grace)) or float(grace) < 0
    ):
        return None
    now = time.time() if clock is None else float(clock())
    if now >= float(at) + float(grace):
        return 'operator_finish_grace_expired'
    return None


@contextmanager
def configured_driver_transport(host,spec,*,worker=None):
    config=validate_transport(spec.driver_transport)
    if not config:
        yield DriverTransportBinding(spec)
        return
    from multivac_rsi.runner.engines import routes_driver_proxy
    if not routes_driver_proxy(spec.harness):
        raise ValueError('configured budget proxy requires a harness that routes all model traffic through it')
    if worker is None and host.task.isolation_label!='dev-open':
        raise ValueError('local driver proxy assembly requires the local dev-open transport')
    if worker is not None and not config.get('advertise_host'):
        raise ValueError('Compute worker driver proxy requires an explicit advertise_host')
    if worker is not None:
        from multivac_rsi.compute.lease import Role
        from multivac_rsi.compute.backend import NetworkMode
        role=Role(worker.get('role','agent'))
        if role not in {Role.AGENT,Role.WORKER} or host.gateway.task.roles[role].network is not NetworkMode.OPEN:
            raise ValueError('driver proxy worker requires a connected runtime role')
    if config.get('delivery','tcp')!='tcp':
        raise ValueError('an Agent harness reaches its driver proxy over tcp; shared_file delivery is for evaluator consumers')
    proxy=None
    with configured_model_client(host,spec.driver,config,purpose='agent') as driver:
        try:
            proxy=DriverStreamProxy(driver,host=config.get('listen_host','0.0.0.0' if worker is not None else '127.0.0.1'),
                port=config.get('port',0),request_identity_header=config.get('request_identity_header'),
                request_identity_namespace=config.get('request_identity_namespace'),
                on_failure=lambda **fields:host.trajectory_journal().append(failure_event(fields),purpose='agent',**fields),
                on_request_edit=lambda **fields:host.trajectory_journal().append(
                    'driver_unsigned_thinking_block',purpose='agent',**fields),
                stop_reason=lambda:_finish_grace_expired_reason(getattr(host,'run_dir',None))).start()
            host_name=config.get('advertise_host') or urlsplit(proxy.base_url).hostname
            host_part='['+host_name+']' if ':' in host_name else host_name
            endpoint=f'http://{host_part}:{proxy.server.server_port}/v1'
            from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
            transient_env={**dict(spec.env),SCOPE_ENV:proxy.scope_id}
            if worker is not None:
                transient_env=_worker_proxy_bypass_env(transient_env,host_name)
            transient=replace(spec,driver=replace(spec.driver,base_url=endpoint,api_key_env=DRIVER_CREDENTIAL_ENV),
                env=transient_env,driver_transport={})
            yield DriverTransportBinding(transient,proxy.api_key,spec.driver.api_key_env)
        finally:
            if proxy is not None:proxy.close()


@dataclass(frozen=True)
class BudgetedEndpoint:
    """What one consumer of the budgeted proxy is given; ``api_key`` is the scoped token, never the upstream key."""
    base_url: str
    api_key: str = field(repr=False)
    model: str = ''
    scope_id: str = ''
    operation: str = '/chat/completions'
    delivery: str = 'tcp'
    #: For ``shared_file``: the bridge directory as the consumer sees it.
    bridge_root: str | None = field(default=None, repr=False)
    #: For ``shared_file``: why the bridge stopped serving, or None while it serves
    #: (``reason`` and ``fault``; ``fault: "consumer"`` is the consumer's own breach).
    #: A caller that scores the consumer reads this at the end instead of relying
    #: on having heard ``on_limit`` at the time.
    bridge_stopped: Callable[[],dict|None]|None=field(default=None,repr=False)


def bridge_limits_kwargs(bridge_limits):
    """``SharedFileDriverBridge`` limit arguments for a run's ``bridge_limits``.

    Off (the default) means no limit at all, which is what every consumer of
    the bridge had before the limits existed. ``True`` takes the documented
    defaults; a mapping overrides those by name.
    """
    from multivac_rsi.driver_file_bridge import BRIDGE_LIMIT_DEFAULTS
    if not bridge_limits:return {}
    caps=dict(BRIDGE_LIMIT_DEFAULTS)
    if bridge_limits is not True:
        if not isinstance(bridge_limits,dict):raise ValueError('bridge_limits must be a boolean or a mapping')
        unknown=sorted(set(bridge_limits)-set(caps))
        if unknown:raise ValueError('unknown bridge limit: '+', '.join(unknown))
        caps.update(bridge_limits)
    return caps


@contextmanager
def budgeted_endpoint(host,driver_spec,transport,*,shared_root=None,consumer_shared_root=None,purpose='evaluator',
                      on_failure=None,on_rejection=None,on_limit=None,private_bridge=False,bridge_limits=None):
    """One short-lived scoped endpoint on the Host's budgeted proxy, for any task.

    ``transport`` is a configured ``budgeted_proxy`` transport. With
    ``delivery: shared_file`` the caller supplies ``shared_root``, a Host
    directory the consumer also sees -- for a compute lease, its
    ``host_mount_path`` -- and ``consumer_shared_root``, the same directory
    as the consumer names it (``agent_mount_path``). The bridge lives in a fresh
    random child of it and is removed with the endpoint.

    ``bridge_limits`` is off by default: the bridge counts nothing and serves
    whatever arrives. A task whose consumer must not be able to fill the shared
    directory passes ``True`` (or a mapping of overrides) and hears on
    ``on_limit`` once if the bridge stops -- with ``fault: "consumer"`` for a
    limit it breached, ``fault: "bridge"`` for a directory the Host could not
    read. The journal records that stop whether or not ``on_limit`` is given
    and whether or not it raises. ``private_bridge`` makes the directory
    enterable only by the Host's uid (``SharedFileDriverBridge``).
    """
    from multivac_rsi.driver_file_bridge import SharedFileDriverBridge
    config=validate_transport(transport)
    if not config:raise ValueError('a budgeted endpoint needs a configured budgeted_proxy transport')
    delivery=config.get('delivery','tcp')
    if delivery=='shared_file' and shared_root is None:
        raise ValueError('shared_file delivery needs a directory the Host and its consumer both see')
    try:journal=host.trajectory_journal()
    except (AttributeError,TypeError):journal=None
    def failure(**fields):
        if on_failure is not None:on_failure(**fields)
        if journal is not None:journal.append(failure_event(fields),purpose=purpose,**fields)
    def rejection(**fields):
        if on_rejection is not None:on_rejection(**fields)
        if journal is not None:journal.append('driver_request_rejected',purpose=purpose,**fields)
    def edited(**fields):
        if journal is not None:journal.append('driver_stream_usage_requested',purpose=purpose,**fields)
    caps=bridge_limits_kwargs(bridge_limits)
    def limit(**fields):
        # The journal line first, and whether or not anyone is listening: a
        # stop that scores a session has to leave a record even when the
        # caller's own handler raises. And the caller hears even when the
        # journal itself raises, so neither one can swallow the other.
        try:
            if journal is not None:
                journal.append('driver_bridge_limit' if fields.get('fault')=='consumer' else 'driver_bridge_stopped',
                               purpose=purpose,**fields)
        finally:
            if on_limit is not None:on_limit(**fields)
    with configured_model_client(host,driver_spec,config,purpose=purpose) as client:
        proxy=DriverStreamProxy(client,host=config.get('listen_host','0.0.0.0'),port=config.get('port',0),
                                on_failure=failure)
        proxy.start()
        bridge=None
        try:
            name=config.get('advertise_host') or '127.0.0.1'
            name='['+name+']' if ':' in name else name
            consumer_root=None
            if delivery=='shared_file':
                bridge=SharedFileDriverBridge(client,api_key=proxy.api_key,scope_id=proxy.scope_id,root_parent=shared_root,
                                              on_failure=failure,on_rejection=rejection,on_limit=limit,
                                              on_request_edit=edited,
                                              private=private_bridge,**caps).start()
                consumer_root=(str(bridge.root) if consumer_shared_root is None
                               else str(consumer_shared_root).rstrip('/')+'/'+bridge.root.name)
            held=bridge
            yield BudgetedEndpoint('http://'+name+':'+str(proxy.server.server_port)+'/v1',proxy.api_key,driver_spec.model,
                                   proxy.scope_id,driver_spec.operation,delivery,consumer_root,
                                   (lambda:held.stopped) if held is not None else None)
        finally:
            if bridge is not None:bridge.close()
            proxy.close()
