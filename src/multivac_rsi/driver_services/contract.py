"""The managed model service contract, independent of any serving library.

A weights location, a pinned image and a resource declaration go in; an
OpenAI-compatible endpoint comes out. The service takes its compute through the
device layer's lease mechanism, is subject to the run's budget and to the Host
process-identity guard, and is reclaimed on a time to live. It does not train,
it does not evaluate and it does not select candidates.

This module is the contract, and it holds everything that is true whichever
library serves: the DEPLOY lease, the weights transfer, the optional adapter
transfer, the staged platform runtime, the address observation, the readiness wait, the process-identity
binding, the request-bound probe, the fixed one-token settlement and the
reviewed receipt. What is left to an implementation is the part that really is
the library's own -- the argv that starts its server, how its model listing
confirms the context it was given, and the probe that proves it enforces that
bound -- plus whatever parameters only that library has.

So registering a second serving library is a *library registration*: one more
``multivac_rsi.driver_services`` entry point naming a subclass of
:class:`ManagedModelService`. It needs no new registration kind and no change
here. Nothing in this module names a serving library, and
``tests/test_model_service_contract.py`` holds it to that by reading this
module's own source and this class's own signature -- the check exists because
the first implementation wrote its own flag spellings, its free-form server
arguments and its tool-parser selection into what everyone read as the general
interface, and there was then no way to tell the contract from that one
library.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from multivac_rsi.driver_services.process_identity import LinuxProcessIdentityObserver
from multivac_rsi.serve import serve_pid_path


class DriverReloadError(RuntimeError):
    """A managed Driver reload failed; ``service_healthy`` tells whether the previous server remains live."""

    def __init__(self, message: str, *, service_healthy: bool):
        super().__init__(message)
        self.service_healthy = bool(service_healthy)


class DriverReloadDeferredError(DriverReloadError):
    """A managed Driver reload was deferred or rolled back cleanly; the previous service remains live."""

    def __init__(self, message: str):
        super().__init__(message, service_healthy=True)

#: The options that decide **what a service serves**, as opposed to how it
#: serves it. Two layers of a stack may share one service only when these
#: agree, so the comparison lives beside the contract that names them: a new
#: one is added here and the sharing check reads it, rather than being found
#: missing by a run that served the wrong weights. What reads it is one
#: function at any depth (``RunConfig.served_models``) and the one-hop
#: judgement beside it (``RunConfig._check_shared_service``).
SERVED_MODEL_OPTIONS = ('model_source', 'adapter_source', 'adapter_serving', 'base_revision')


def normalized_served_options(options) -> dict:
    """The served-model options as :class:`ManagedModelService` itself reads them.

    Comparing two configurations by their raw text answers a question nobody
    asked. ``adapter_source: ''`` is not an adapter: the constructor below
    reads it as ``None`` ("An empty adapter means the bare base: that is what
    generation 0 of an adapter chain serves"), ``adapter_serving`` defaults to
    ``native`` whether or not a configuration says so, and a weights directory
    is a path, so ``/w`` and ``/w/`` are the same weights. One normalization
    beside the names, used by every reader, rather than each caller inventing
    its own and two of them disagreeing.
    """
    options = dict(options or {})
    source = options.get('model_source')
    adapter = options.get('adapter_source')
    return {'model_source': str(Path(source)) if source else None,
            'adapter_source': str(Path(adapter)) if adapter else None,
            'adapter_serving': options.get('adapter_serving') or 'native',
            'base_revision': options.get('base_revision') or None}


def served_model_descriptor(options) -> tuple:
    """What a service is declared to serve, as one comparable value.

    The tuple is positional in :data:`SERVED_MODEL_OPTIONS`, so
    :func:`descriptor_difference` can name the keys two descriptors differ in
    without holding the mappings they came from.
    """
    normalized = normalized_served_options(options)
    return tuple(normalized[key] for key in SERVED_MODEL_OPTIONS)


def descriptor_difference(one: tuple, other: tuple) -> list[str]:
    """The names of the served-model options two descriptors differ in."""
    return [key for key, mine, theirs in zip(SERVED_MODEL_OPTIONS, one, other) if mine != theirs]


def compare_served_model(mine, theirs) -> list[str]:
    """The names of the served-model options two option mappings differ in.

    Free of any run: the comparison is between two declarations, and the two
    callers that make it -- the layered check that decides whether one service
    can serve a stack, and the service lifecycle that decides whether a
    running one can be handed on -- must not be able to drift apart.
    """
    return descriptor_difference(served_model_descriptor(mine), served_model_descriptor(theirs))

#: Where the contract puts the weights inside the deployment. The weights
#: location a configuration gives is the Host's; this is the deployment's, and
#: it is the platform's choice rather than any library's, so every
#: implementation serves from the same path.
WEIGHTS_TARGET = '/job/model'

#: Where an adapter goes, for the same reason. A service that is given one
#: serves the base weights *with* the adapter applied, under one served model
#: name, so a generation chain that trains adapters never moves its base.
ADAPTER_TARGET = '/job/adapter'

#: Where a merged base-plus-adapter tree is written when the serving library
#: cannot apply the adapter itself. It is the deployment's own scratch: it is
#: built inside the lease, served from there, and removed with the lease. It is
#: never taken into the run's storage, because what a generation of an adapter
#: chain keeps is the adapter.
MERGED_TARGET = '/job/merged_model'

#: How an adapter reaches the weights it modifies.
#:
#: ``native`` -- the serving library applies the adapter itself, which is what
#: a LoRA-capable server is for. ``merge_on_serve`` -- the adapter is merged
#: into a copy of the base inside the lease and the merged weights are served
#: with no adapter at all, for an image whose library cannot do the former for
#: this architecture.
ADAPTER_SERVING_MODES = ('native', 'merge_on_serve')

#: The options that name a **filesystem path** the service has to read, as
#: opposed to the ones that say how it serves. A configuration reaches the
#: service through placeholder substitution, and that substitution is a plain
#: replace that leaves a name it cannot fill exactly as written -- so a name
#: left in one of these would be handed over as a path, and the only thing
#: that noticed was ``__init__``'s own ``is_dir()``, at run time, on a card
#: somebody was already holding. ``RunConfig`` refuses it at load instead, and
#: reads this tuple rather than keeping its own list.
#:
#: It is these three and not every option because literal braces are ordinary
#: elsewhere in the block: 24 values under ``examples/`` carry one, all of them
#: in ``server_args`` (``{"enable_thinking": true}`` and
#: ``{"repetition_penalty": 1.05}``), which is JSON a serving library parses
#: itself. A new path option is added here.
SERVICE_PATH_OPTIONS = ('model_source', 'adapter_source', 'runtime_source_root')

#: The merge itself, in the staged platform runtime.
MERGE_SCRIPT = 'multivac_rsi/runtime_adapters/merge_lora_adapter.py'

#: Where the contract stages the implementation's request-bound probe, and
#: where that probe writes the two artifacts the receipt then freezes.
PROBE_TARGET = '/job/service_bound_probe.py'
PROBE_OUTPUT = '/job/service_bounds'

#: The binding name a configured managed Driver is registered under. One
#: managed service per run, so this is fixed rather than configured.
SERVICE_BINDING = 'configured-driver'

_UNLOCK_TREE = """
import os, pathlib, stat, sys
root = pathlib.Path(sys.argv[1])
if root.is_symlink():
    raise PermissionError('refusing to unlock symlink target')
if root.exists() and root.is_dir():
    os.chmod(root, stat.S_IMODE(root.lstat().st_mode) | 0o700)
    for dirpath, dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
        kept = []
        for name in dirnames:
            sub = pathlib.Path(dirpath) / name
            if sub.is_symlink():
                continue
            os.chmod(sub, stat.S_IMODE(sub.lstat().st_mode) | 0o700)
            kept.append(name)
        dirnames[:] = kept
"""


def _bypass_entries(saved, address):
    """The hosts to reach directly: what was already bypassed, plus this one.

    ``saved`` is the ``{NO_PROXY, no_proxy}`` pair as it stood before the
    service touched it, where ``None`` means the key was not set. Order is
    kept and the first occurrence of each entry wins, so the value is stable
    across servings rather than growing with them -- the two spellings
    normally hold the same list, and the address is already in it on every
    serving after the first.
    """
    entries = []
    for value in (*(saved.get(key) or '' for key in ('NO_PROXY', 'no_proxy')), address):
        for entry in value.split(','):
            entry = entry.strip()
            if entry and entry not in entries:
                entries.append(entry)
    return entries


def environment_argv(environment):
    """``env K=V ...`` -- how the contract hands a deployment its environment.

    An implementation prefixes its own server command with this instead of
    inventing a second way to pass environment into the lease.
    """
    return ['env', *[key + '=' + value for key, value in environment.items()]]


STATUS_TOOL = {'type': 'function', 'function': {'name': 'status', 'description': 'Return the service status.',
                                                 'parameters': {'type': 'object', 'properties': {
                                                     'detail': {'type': 'string', 'description': 'Which status.'}},
                                                     'required': ['detail']}}}


def tool_call_round_trip(measured, model, max_tokens):
    """One structured tool call and its result, as an Agent harness sends them; returns usage and what came back.

    The first request must come back with ``tool_calls`` naming ``status``
    with JSON-object arguments (not the call written out as text); the second
    replays that call with a tool result and must be answered. Thinking is
    switched off where the chat template has the switch, so the probe stays
    short; it is settled like every infrastructure request.
    """
    usage = measured.usage()
    messages = [{'role': 'user', 'content': 'Call the status tool with detail set to "ready". Do not reply in text.'}]
    first = measured.request_json('/chat/completions', {
        'model': model, 'messages': messages, 'tools': [STATUS_TOOL], 'tool_choice': 'auto',
        'max_tokens': max_tokens, 'chat_template_kwargs': {'enable_thinking': False}})
    message = ((first.get('choices') or [{}])[0] or {}).get('message') or {}
    calls = message.get('tool_calls') or []
    function = (calls[0].get('function') or {}) if calls and isinstance(calls[0], dict) else {}
    try:
        arguments = json.loads(function.get('arguments') or '')
    except ValueError:
        arguments = None
    if function.get('name') != 'status' or not isinstance(arguments, dict):
        raise RuntimeError('the served model returned no structured tool call: check the tool-call parser '
                           'against the model chat template')
    call_id = calls[0].get('id') or 'probe-status'
    messages += [{'role': 'assistant', 'content': None, 'tool_calls': [
                     {'id': call_id, 'type': 'function', 'function': {'name': 'status',
                                                                      'arguments': function['arguments']}}]},
                 {'role': 'tool', 'tool_call_id': call_id, 'content': 'ready'}]
    second = measured.request_json('/chat/completions', {
        'model': model, 'messages': messages, 'tools': [STATUS_TOOL], 'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False}})
    if not ((second.get('choices') or [{}])[0] or {}).get('message'):
        raise RuntimeError('the served model did not answer a tool result')
    after = measured.usage()
    delta = {key: after[key] - usage[key] for key in ('prompt_tokens', 'completion_tokens')}
    return {**delta, 'total_tokens': sum(delta.values()), 'tool': 'status', 'arguments': arguments}


def probe_image_data_url(size=32):
    """A plain ``size`` x ``size`` PNG as a data URL: the image a vision probe sends.

    Large enough for vision processors that refuse tiny images (patch size 14,
    merge 2), small enough to cost a handful of tokens.
    """
    import base64, struct, zlib
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    rows = b''.join(b'\x00' + b'\xff\xff\xff' * size for _ in range(size))
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')


class ManagedModelService:
    """One registered serving library, managed by the platform.

    A subclass declares its receipt schema and its evidence kind, states where
    its request-bound probe lives, and implements :meth:`server_argv` and
    :meth:`endpoint_serves`. It declares its own constructor keywords in full
    and forwards the contract's to ``super().__init__``: the run configuration
    layer binds the configured options against that signature, so a subclass
    that swallowed options in ``**kwargs`` would throw away the check that a
    configuration names only parameters its service really has.
    """

    #: ``schema_version`` of the receipt this implementation writes. The
    #: reviewed-context bounds plugin accepts the schemas it knows.
    receipt_schema_version = None

    #: What the receipt's evidence is, for a reader of the bound's
    #: capabilities. One string per implementation.
    evidence_kind = None

    #: Whether this library serves from a directory of weights. A single-file
    #: format (GGUF, for one) sets this False.
    weights_are_a_directory = True

    #: The sub-path the endpoint answers OpenAI requests on.
    api_path = '/v1'

    #: Whether this serving library supports reloading adapters at round boundaries.
    supports_adapter_reload = False

    def __init__(self, *, image, model_source, runtime_source_root, context, output_allowance,
                 ttl_s, ready_timeout_s=7200, gpu=1, cpu=8, mem_gb=128,
                 python='/usr/bin/python3.12', port=8000, identity_profile='executable',
                 environment=None, adapter_source=None, adapter_serving='native',
                 native_adapter_unsupported_architectures=(), base_revision=None,
                 max_concurrent_requests=1, request_queue_wait_s=None):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        self.image = assert_image_digest_pinned(image)
        self.model_source = Path(model_source)
        # An empty adapter means the bare base: that is what generation 0 of an
        # adapter chain serves, and the chain's configuration is one document
        # for every generation, so the absence has to be expressible in it.
        self.adapter_source = Path(adapter_source) if adapter_source else None
        self.adapter = None
        if self.adapter_source is not None:
            from multivac_rsi.self_iteration import validate_adapter
            self.adapter = validate_adapter(self.adapter_source)
        if adapter_serving not in ADAPTER_SERVING_MODES:
            raise ValueError('adapter_serving must be one of ' + ', '.join(ADAPTER_SERVING_MODES))
        # A capability declaration about the *image*: the architectures whose
        # adapters its serving library cannot apply itself. It names
        # architectures, never a model this platform would have to know about,
        # and it is stated by whoever pinned the image. An adapter chain's one
        # configuration serves every generation, so it is accepted in
        # generation 0 too, where there is no adapter yet.
        declared = tuple(native_adapter_unsupported_architectures or ())
        if any(not isinstance(name, str) or not name for name in declared):
            raise ValueError('a declared unsupported architecture must be a non-empty string')
        if base_revision is not None and (not isinstance(base_revision, str) or not base_revision):
            raise ValueError('a base revision must be a non-empty string')
        self.adapter_serving_option = adapter_serving
        self.native_adapter_unsupported_architectures = declared
        self.base_revision = base_revision
        #: Resolved in :meth:`prepare`; None until then, and None without an adapter.
        self.adapter_serving = None
        self.adapter_serving_reason = None
        #: The merge report, while a merged tree exists inside the lease.
        self.merged = None
        self.runtime = Path(runtime_source_root)
        for value in (context, output_allowance, ttl_s, ready_timeout_s, cpu, mem_gb, port):
            if type(value) is not int or value <= 0:
                raise ValueError('service resources and limits must be positive integers')
        served = self.model_source.is_dir() if self.weights_are_a_directory else self.model_source.is_file()
        if port > 65535 or not served or not self.runtime.is_dir():
            raise ValueError('invalid managed service assets or port')
        if identity_profile not in {'executable','lifecycle'}:
            raise ValueError('invalid process identity profile')
        # How many requests this one service answers at once, shared by
        # everything that points at it: the Agent, the Agent of a layer below
        # that shares the service, and every evaluated session. Not a number
        # each of them gets. It belongs with the session deadlines, because
        # more requests at once is a slower reply to each of them, and with the
        # serving library's own limit -- a server started with one running
        # sequence stays serial whatever this says.
        if type(max_concurrent_requests) is not int or not 1<=max_concurrent_requests<=64:
            raise ValueError('max_concurrent_requests must be an integer from 1 to 64')
        self.max_concurrent_requests = max_concurrent_requests
        # ``None`` means "whatever the registry's default is", so a
        # configuration that says nothing keeps one default and not two.
        from multivac_rsi.driver_service import DEFAULT_QUEUE_WAIT_S, _validated_queue_wait
        self.request_queue_wait_s = _validated_queue_wait(
            DEFAULT_QUEUE_WAIT_S if request_queue_wait_s is None else request_queue_wait_s)
        # A serving library that runs on CPU asks for no accelerator, so this is
        # a count and not a flag; it is the only resource that may be zero.
        if type(gpu) is not int or gpu < 0:
            raise ValueError('service GPU count must be a non-negative integer')
        self.context=context; self.output=output_allowance; self.ttl=ttl_s
        self.ready_timeout=ready_timeout_s; self.gpu=gpu; self.cpu=cpu; self.mem=mem_gb
        self.python=python; self.port=port; self.identity_profile=identity_profile
        #: Set only by a serving, as a pair; a reload refuses without it.
        self._bound_identity=None
        self.environment=dict(environment or {})
        if any(not isinstance(k,str) or not isinstance(v,str) for k,v in self.environment.items()):
            raise ValueError('service environment must be strings')
        if self.receipt_schema_version is None or self.evidence_kind is None:
            raise TypeError('a managed model service must declare its receipt schema and evidence kind')
        self.lease=None
        self.proxy_environment=None
        #: How many times this service has served weights. The first serving
        #: keeps the receipt and artifact names a reader already knows; a
        #: reload numbers its own (``serve``).
        self.servings=0
        #: What ``acquire`` staged in the deployment, which ``serve`` needs
        #: every time and must not stage again.
        self.runtime_environment=None
        #: The receipt of the serving that is current.
        self.receipt=None

    def base_architectures(self):
        """What the base checkpoint says it is, for a declaration to match.

        Both spellings a checkpoint uses -- ``model_type`` and
        ``architectures`` -- and the same two in a multimodal checkpoint's text
        sub-config, because an image's LoRA support is a property of the layers
        the adapter touches.
        """
        config = self.model_source / 'config.json' if self.model_source.is_dir() else None
        if config is None or not config.is_file():
            return ()
        try:
            document = json.loads(config.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return ()
        if not isinstance(document, dict):
            return ()
        names = [document.get('model_type'), *(document.get('architectures') or [])]
        nested = document.get('text_config')
        if isinstance(nested, dict):
            names += [nested.get('model_type'), *(nested.get('architectures') or [])]
        return tuple(name for name in names if isinstance(name, str) and name)

    def resolve_adapter_serving(self):
        """How this adapter reaches its weights, decided before any lease.

        ``(mode, reason)``, or None when there is no adapter to serve.
        ``native`` is the default. A deployment whose image cannot apply an
        adapter to this architecture says so in
        ``native_adapter_unsupported_architectures``, and the adapter is merged
        into the base inside the lease instead -- so the fallback is chosen by
        a declaration about the image, not by this platform recognising a model.
        """
        if self.adapter_source is None:
            return None
        if self.adapter_serving_option == 'merge_on_serve':
            return 'merge_on_serve', 'configured'
        matched = sorted(set(self.native_adapter_unsupported_architectures)
                         .intersection(self.base_architectures()))
        if matched:
            return 'merge_on_serve', 'declared_unsupported:' + ','.join(matched)
        return 'native', 'configured'

    def merge_adapter(self, environment):
        """Merge base and adapter inside the lease, and digest what was written."""
        argv = [*environment_argv(environment), self.python,
                environment['PYTHONPATH'] + '/' + MERGE_SCRIPT,
                WEIGHTS_TARGET, ADAPTER_TARGET, MERGED_TARGET]
        merge = self.compute.connect_exec(self.lease, argv, timeout_s=self.ready_timeout)
        if merge.exit_code or merge.timed_out:
            raise RuntimeError('merging the adapter into the base failed')
        report = json.loads(merge.stdout.strip().splitlines()[-1])
        if report.get('ok') is not True or not report.get('sha256'):
            raise RuntimeError('the merge produced no merged weights')
        return report

    # -- what an implementation supplies ----------------------------------

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        """The command that starts this library's OpenAI-compatible server.

        ``weights`` is the deployment path the weights were put at, ``adapter``
        the path an adapter was put at or None, ``runtime`` is what
        ``stage_platform_runtime`` returned, and ``environment`` is the
        environment the contract resolved -- prefix it with
        :func:`environment_argv`. The server must bind ``0.0.0.0:self.port``,
        answer as ``driver.model``, and enforce ``self.context``. With an
        adapter, ``driver.model`` must be the name that reaches the base *with*
        the adapter applied, so that the name a generation's Agent requests
        does not change when the weights behind it do.
        """
        raise NotImplementedError

    def endpoint_serves(self, models, driver):
        """Whether this model listing shows the model and context asked for.

        OpenAI's ``/v1/models`` carries no context field, so how an
        implementation confirms the bound it was given is the library's own.
        """
        raise NotImplementedError

    def bound_probe_source(self):
        """The local file this implementation's request-bound probe lives in."""
        raise NotImplementedError

    def parses_tool_calls(self):
        """Whether the server was started to return structured ``tool_calls``.

        When it was, :meth:`prepare` proves it with one tool-call round trip
        before the service is bound: an Agent harness whose tool calls came
        back as text would run a whole generation without acting once.
        """
        return False

    # -- the contract -----------------------------------------------------

    def prepare(self, host, driver):
        """Take a deployment and serve the weights on it, once.

        Two halves, because they cost different things and only one of them can
        happen again. :meth:`acquire` takes the lease, waits for it and puts the
        base weights there -- tens of GiB for a 27B base, and a placement wait
        that is this service's whole reason for holding a card. :meth:`serve`
        puts the adapter, starts the server, proves its bounds and writes the
        receipt. A service that is told to serve a different adapter later runs
        the second half again on the lease it already has (:meth:`reload`): the
        card never leaves, and the base is already in ``/job/model``.

        ``prepare`` is exactly the two in order, so a caller that serves once
        is unaffected by the split.
        """
        self.acquire(host, driver)
        return self.serve(host, driver)

    def runtime_packages(self) -> tuple[str, ...]:
        """Additional top-level plugin packages to stage alongside ``multivac_rsi``."""
        return ()

    def acquire(self, host, driver):
        """The half that happens once: the lease, and the base weights on it."""
        from multivac_rsi.agent_cpu import stage_platform_runtime
        from multivac_rsi.compute.lease import LeaseSpec,Role
        if driver.kind!='local_serve' or driver.api_protocol!='chat_completions' or driver.output_limit_parameter!='max_tokens' or driver.api_key_env:
            raise ValueError('this service supports a credential-free local chat Driver')
        self.compute=host.host_compute()
        self.lease=self.compute.request(LeaseSpec(Role.DEPLOY,self.image,self.ttl,gpu=self.gpu,cpu=self.cpu,mem_gb=self.mem,label='configured-driver'))
        from multivac_rsi.compute.readiness import wait_compute_ready
        wait_compute_ready(self.compute,self.lease,self.ready_timeout)
        self.compute.put(self.lease,self.model_source,WEIGHTS_TARGET)
        packages = self.runtime_packages()
        self.runtime_environment = (
            stage_platform_runtime(self.compute, self.lease, self.runtime, packages=packages)
            if packages
            else stage_platform_runtime(self.compute, self.lease, self.runtime)
        )
        return self.lease

    #: How long a stopped server may take to hand the card's memory back.
    #: A class attribute rather than a constructor parameter: it is a property
    #: of reloading, and the contract's parameter set is pinned by equality, so
    #: anything put there every serving library would have to carry.
    device_release_timeout = 300

    def await_device_release(self,host):
        """Wait for the stopped server to give the card's memory back.

        The process being gone is not the memory being free, and the next
        serving puts a set of weights on this same card: a reload that launches
        while the old allocation is still held fails as an out-of-memory start,
        which then reads as "the reload failed" rather than as "nobody waited".
        A deployment lease runs one compute process, so "no compute apps on the
        card" is the condition; a service holding no card has nothing to wait
        for and says so by returning.
        """
        if not self.gpu:return
        deadline=time.monotonic()+self.device_release_timeout
        while True:
            seen=self.compute.connect_exec(self.lease,['nvidia-smi','--query-compute-apps=pid',
                '--format=csv,noheader'],timeout_s=120)
            if seen.exit_code==0 and not seen.stdout.strip():return
            if time.monotonic()>=deadline:
                raise RuntimeError('the deployment did not release its device memory')
            time.sleep(5)

    def _remove_tree(self, target):
        """Remove a deployment tree, unlocking read-only non-symlink dirs on failure."""
        result = self.compute.connect_exec(self.lease, ['rm', '-rf', target], timeout_s=600)
        if getattr(result, 'exit_code', 0) == 0 and not getattr(result, 'timed_out', False):
            return
        unlock = self.compute.connect_exec(
            self.lease, [self.python, '-c', _UNLOCK_TREE, target], timeout_s=600
        )
        if getattr(unlock, 'exit_code', 0) != 0 or getattr(unlock, 'timed_out', False):
            raise RuntimeError('failed to unlock tree before removal: %s' % target)
        retry = self.compute.connect_exec(self.lease, ['rm', '-rf', target], timeout_s=600)
        if getattr(retry, 'exit_code', 0) != 0 or getattr(retry, 'timed_out', False):
            raise RuntimeError('failed to remove tree after unlock: %s' % target)

    def _reload_pin_path(self, host):
        return host.run_dir/'control/driver_service/reload_pin.json'

    def _write_reload_pin(self, host, *, reload_id, previous_path, previous_sha256,
                          incoming_path, incoming_sha256):
        pin_path=self._reload_pin_path(host)
        pin_path.parent.mkdir(parents=True,exist_ok=True)
        payload={'schema_version':'multivac_rsi.driver_service_reload_pin.v1',
                 'reload_id':reload_id,'lease_id':str(self.lease),
                 'previous_adapter_dir':None if previous_path is None else str(previous_path),
                 'previous_adapter_sha256':previous_sha256,
                 'incoming_adapter_dir':None if incoming_path is None else str(incoming_path),
                 'incoming_adapter_sha256':incoming_sha256}
        temporary=pin_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
        os.replace(temporary,pin_path)
        return pin_path

    def _clear_reload_pin(self, host):
        try:
            self._reload_pin_path(host).unlink(missing_ok=True)
        except OSError:
            pass

    def reload(self, host, driver, *, adapter_source=None, allow_quiescent_shared=False,
               base_revision=None, drain_timeout_s=None):
        """Serve a different adapter on the deployment this service already holds.

        The lease, the card and its time to live are kept: a new lease would
        re-transfer the base (a 27B base measured at 51.77 GiB), re-enter
        placement, and hold either two cards or none while it did. So the
        serving process is stopped and started again on the same deployment,
        and everything that identifies the running server changes with it --
        which is why the request guard re-observes the process after a reload
        rather than trusting the identity it bound before.

        The caller decides *when* this may happen; ``allow_quiescent_shared``
        still refuses unless every running served child is verified quiescent at
        a round boundary. Candidate adapter shape and ``base_revision`` are
        validated BEFORE draining or stopping the running server, both weights
        are pinned in ``control/driver_service/reload_pin.json`` across the
        transition, and a failed ``serve()`` attempts one explicit rollback to
        the previous adapter before failing closed.
        """
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi.driver_service import (
            drain_driver_service,
            mark_driver_service_draining,
            resume_driver_service,
        )
        from multivac_rsi.managed_driver import refuse_reload_while_serving
        refuse_reload_while_serving(host, quiescent_shared=allow_quiescent_shared)
        if self.lease is None or getattr(self,'endpoint',None) is None:
            raise ValueError('a managed Driver is reloaded after it has served, not before')
        bound=getattr(self,'_bound_identity',None)
        if bound is None:
            raise ValueError('a managed Driver is reloaded after it has served, not before')
        identity,profile=bound
        previous_path=self.adapter_source
        previous_adapter=self.adapter
        previous=None if previous_path is None else str(previous_path)
        incoming_path=Path(adapter_source) if adapter_source else None
        reload_id=hashlib.sha256(('%s|%s|%s|%.6f' % (
            self.lease,self.port,self.servings,time.time())).encode()).hexdigest()[:16]
        host.trajectory_journal().append('driver_service_reload_started',reload_id=reload_id,
            lease_id=str(self.lease),model=driver.model,previous_adapter_dir=previous,
            adapter_dir=None if incoming_path is None else str(incoming_path))
        stage='validating_adapter'
        pinned=False
        try:
            # Fail closed on candidate shape or base_revision BEFORE draining or stopping.
            incoming_adapter=None
            if incoming_path is not None:
                from multivac_rsi.self_iteration import validate_adapter
                incoming_adapter=validate_adapter(incoming_path)
            if base_revision is not None and base_revision != self.base_revision:
                raise ValueError(
                    'candidate base_revision %r does not match service base_revision %r'
                    % (base_revision, self.base_revision)
                )
            previous_sha256=None if previous_path is None else path_identity(previous_path)['sha256']
            incoming_sha256=None if incoming_path is None else path_identity(incoming_path)['sha256']
            self._write_reload_pin(host,reload_id=reload_id,previous_path=previous_path,
                previous_sha256=previous_sha256,incoming_path=incoming_path,
                incoming_sha256=incoming_sha256)
            pinned=True
            stage='draining'
            drain_driver_service(host,self.lease,timeout_s=drain_timeout_s)
            stage='stopping'
            host.stop_model_service(self.lease,port=self.port,
                expect_identity=identity,identity_profile=profile)
            stage='awaiting_device_release'
            self.await_device_release(host)
            if self.merged is not None:
                # The merged tree belongs to the weights that are going away.
                stage='removing_merged_tree'
                self._remove_tree(MERGED_TARGET)
                self.merged=None
            self.adapter_source=incoming_path
            self.adapter=incoming_adapter
            if previous_path is not None or self.adapter_source is None:
                stage='removing_adapter'
                self._remove_tree(ADAPTER_TARGET)
            # Back to what __init__ left them: resolve_adapter_serving decides again
            # for the adapter that is about to be served, or for the bare base.
            self.adapter_serving,self.adapter_serving_reason=None,None
            stage='serving'
            served=self.serve(host, driver)
        except Exception as error:
            if stage=='validating_adapter':
                try:
                    error.service_healthy=True
                except Exception:
                    pass
                host.trajectory_journal().append('driver_service_reload_finished',
                    reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                    error_type=type(error).__name__)
                raise
            if stage=='draining':
                resume_driver_service(host,self.lease)
                if pinned:
                    self._clear_reload_pin(host)
                host.trajectory_journal().append('driver_service_reload_finished',
                    reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                    error_type=type(error).__name__)
                raise DriverReloadDeferredError(
                    'driver service reload deferred during %s (%s: %s); previous service remains live'
                    % (stage, type(error).__name__, error)
                ) from error
            if stage=='serving':
                host.trajectory_journal().append('driver_service_reload_rollback_started',
                    reload_id=reload_id,lease_id=str(self.lease),failed_stage=stage,
                    error_type=type(error).__name__,rollback_adapter_dir=previous)
                try:
                    # Re-enter draining BEFORE stopping if rearm_driver_service cleared
                    # service_draining during the failed serve() attempt.
                    try:
                        drain_driver_service(host,self.lease,timeout_s=drain_timeout_s)
                    except Exception:
                        mark_driver_service_draining(host,self.lease)
                    if getattr(self,'_last_serve_launched',False):
                        try:
                            alive=host.serve_process_alive(self.lease,port=self.port)
                        except Exception:
                            alive=False
                        if alive:
                            try:
                                expect=LinuxProcessIdentityObserver(
                                    self.compute,self.lease,pid_file=serve_pid_path(self.port),
                                    python=self.python,identity_profile=self.identity_profile)()
                            except Exception:
                                expect=getattr(self,'_bound_identity',None)
                                expect=expect[0] if expect is not None else None
                            if not expect:
                                raise RuntimeError(
                                    'rollback cannot verify running serve process identity before stopping'
                                )
                            host.stop_model_service(self.lease,port=self.port,
                                expect_identity=expect,identity_profile=self.identity_profile)
                            self.await_device_release(host)
                    if self.merged is not None:
                        self._remove_tree(MERGED_TARGET)
                        self.merged=None
                    self.adapter_source=previous_path
                    self.adapter=previous_adapter
                    self._remove_tree(ADAPTER_TARGET)
                    self.adapter_serving,self.adapter_serving_reason=None,None
                    self.serve(host, driver)
                except Exception as rollback_error:
                    mark_driver_service_draining(host,self.lease)
                    host.trajectory_journal().append('driver_service_reload_rollback_finished',
                        reload_id=reload_id,lease_id=str(self.lease),ok=False,
                        error_type=type(rollback_error).__name__)
                    host.trajectory_journal().append('driver_service_reload_finished',
                        reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                        error_type=type(error).__name__,rolled_back=False)
                    raise DriverReloadError(
                        'driver service reload failed during %s (%s) and rollback also failed (%s)'
                        % (stage, error, rollback_error),
                        service_healthy=False,
                    ) from rollback_error
                self._clear_reload_pin(host)
                resume_driver_service(host,self.lease)
                host.trajectory_journal().append('driver_service_reload_rollback_finished',
                    reload_id=reload_id,lease_id=str(self.lease),ok=True)
                host.trajectory_journal().append('driver_service_reload_finished',
                    reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                    error_type=type(error).__name__,rolled_back=True)
                raise DriverReloadDeferredError(
                    'driver service reload failed during %s (%s: %s); rolled back to previous weights'
                    % (stage, type(error).__name__, error)
                ) from error
            mark_driver_service_draining(host,self.lease)
            host.trajectory_journal().append('driver_service_reload_finished',
                reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                error_type=type(error).__name__)
            raise DriverReloadError(str(error), service_healthy=False) from error
        except BaseException as error:
            host.trajectory_journal().append('driver_service_reload_finished',
                reload_id=reload_id,lease_id=str(self.lease),ok=False,stage=stage,
                error_type=type(error).__name__)
            raise
        self._clear_reload_pin(host)
        resume_driver_service(host,self.lease)
        host.trajectory_journal().append('driver_service_reload_finished',
            reload_id=reload_id,lease_id=str(self.lease),ok=True,stage='served')
        return served

    def serve(self, host, driver):
        """The half that can happen again: this adapter, a server, a receipt.

        Repeatable, so nothing here may assume it is the first: the evidence
        directory already exists, the proxy environment was already captured
        (capturing it twice would save the value this service itself set), and
        the receipt and the probe artifacts are numbered from the second
        serving on so that the first one's evidence is still readable.
        """
        from multivac_rsi.driver_service import bind_driver_service,DriverServiceGuard
        from multivac_rsi.agent_driver import OpenAICompatibleDriver
        from dataclasses import replace
        self.servings+=1
        self._last_serve_launched=False
        env=self.runtime_environment
        if env is None:
            raise ValueError('a managed Driver serves on a deployment it has acquired')
        adapter=None
        if self.adapter_source is not None:
            self.compute.put(self.lease,self.adapter_source,ADAPTER_TARGET)
            adapter=ADAPTER_TARGET
        served_weights=WEIGHTS_TARGET
        resolved=self.resolve_adapter_serving()
        if resolved is not None:
            self.adapter_serving,self.adapter_serving_reason=resolved
            if self.adapter_serving=='merge_on_serve':
                # The library cannot apply this adapter, so the lease merges it
                # into a copy of the base and serves that, with no adapter and
                # under the same served name. The merged tree is the
                # deployment's scratch: it never enters the run's storage and
                # it goes when the lease does.
                self.merged=self.merge_adapter({'PYTHONPATH':env['PYTHONPATH'],**self.environment})
                served_weights=MERGED_TARGET
                adapter=None
        address=self.compute.connect_exec(self.lease,['python3','-c','import socket;print(socket.gethostbyname(socket.gethostname()))'],timeout_s=30)
        if address.exit_code or address.timed_out:
            raise RuntimeError('cannot observe service address')
        # The name the Agent requests. With an adapter it is what reaches the
        # base *with* the adapter applied, which is the whole point of serving
        # one: a generation changes behind a name that does not change.
        self.served_name=driver.model
        environment={'PYTHONPATH':env['PYTHONPATH'],**self.environment}
        argv=self.server_argv(driver=driver,weights=served_weights,adapter=adapter,
                              environment=environment,runtime=env)
        self._last_serve_launched=True
        endpoint=host.launch_model_service(self.lease,weight_dir=served_weights,public_host=address.stdout.strip(),argv=argv,port=self.port)+self.api_path
        # Host transport must reach the internal service directly even when
        # its control shell inherits a download proxy. Preserve both dialects.
        if self.proxy_environment is None:
            self.proxy_environment={key:os.environ.get(key) for key in ('NO_PROXY','no_proxy')}
        # From what was there before this service touched it, not from what is
        # there now. Both keys below are set to the same value, so reading
        # them back makes every serving ``old + old + address``: the length
        # doubles per serving. One serving per service hid that; a reload
        # serves again, and five reloads measured [24, 58, 126, 262, 534,
        # 1078] characters before this changed. Deduped and in order, so the
        # result is the same whichever serving produced it.
        bypass=','.join(_bypass_entries(self.proxy_environment,address.stdout.strip()))
        os.environ['NO_PROXY']=bypass
        os.environ['no_proxy']=bypass
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+self.ready_timeout
        while True:
            try:
                models=json.load(opener.open(endpoint+'/models',timeout=5))
                if not self.endpoint_serves(models,driver):
                    raise ValueError('unexpected service model metadata')
                break
            except (OSError,ValueError):
                try:
                    alive=host.serve_process_alive(self.lease,port=self.port)
                except (OSError,RuntimeError,ValueError):
                    # An unavailable process-state observation is not verified exit.
                    alive=None
                if alive is False:
                    raise RuntimeError('Driver exited during startup')
                if time.monotonic()>=deadline:
                    raise TimeoutError('Driver did not become ready')
                time.sleep(5)
        pid_file=serve_pid_path(self.port)
        observer=LinuxProcessIdentityObserver(self.compute,self.lease,pid_file=pid_file,python=self.python,identity_profile=self.identity_profile)
        identity_before=observer()
        self.compute.put(self.lease,self.bound_probe_source(),PROBE_TARGET)
        proof=self.compute.connect_exec(self.lease,[self.python,PROBE_TARGET,f'http://127.0.0.1:{self.port}',
            driver.model,str(self.context),str(self.output),pid_file,PROBE_OUTPUT],timeout_s=300)
        if proof.exit_code or proof.timed_out or observer()!=identity_before:
            raise RuntimeError('fresh Driver bounds verification failed')
        probe=json.loads(proof.stdout.strip().splitlines()[-1])
        if probe.get('ok') is not True:
            raise RuntimeError('Driver proof is not successful')
        # A name is bound once, and what a reload replaces is the process behind
        # it, so this binds or re-arms by what the registry already holds rather
        # than by which serving this is.
        binding=bind_driver_service(host,name=SERVICE_BINDING,lease_id=self.lease,base_url=endpoint,model=driver.model,identity_observer=observer,
            max_concurrent_requests=self.max_concurrent_requests,
            request_queue_wait_s=self.request_queue_wait_s)
        if binding.process_identity!=identity_before:
            raise RuntimeError('Driver identity changed before binding')
        # One assignment, because the digest is computed over the profile: an
        # identity and the profile it was observed under are one fact, and a
        # stop that resolves under a different profile refuses every time.
        self._bound_identity=(binding.process_identity,self.identity_profile)
        # Fixed infrastructure inference follows the same reservation/settlement
        # and process guard as research calls. The negative test has no generation.
        live_driver=replace(driver,base_url=endpoint)
        guard=DriverServiceGuard(host,SERVICE_BINDING,live_driver,require_process_identity=True)
        measured=OpenAICompatibleDriver(live_driver,opener=opener.open,budget=host.budget,
            request_token_bound=lambda path,payload:self.context+1,request_context=guard.request)
        measured.request_json('/chat/completions',{'model':driver.model,
            'messages':[{'role':'user','content':'Reply OK.'}],'max_tokens':1})
        usage=measured.usage()
        short_usage={key:usage[key] for key in ('prompt_tokens','completion_tokens')}
        short_usage['total_tokens']=sum(short_usage.values())
        if not 0 < short_usage['completion_tokens'] <= 1:
            raise ValueError('service did not enforce completion allowance')
        replay_usage={}
        for field in ('reasoning_content','reasoning'):
            before=measured.usage()
            measured.request_json('/chat/completions',{'model':driver.model,'messages':[
                {'role':'user','content':'Inspect a tool status, then reply OK.'},
                {'role':'assistant','content':None,field:'Inspect the status before replying.',
                 'tool_calls':[{'id':'fixed-status','type':'function','function':{'name':'status','arguments':'{}'}}]},
                {'role':'tool','tool_call_id':'fixed-status','content':'running'}],
                'tools':[{'type':'function','function':{'name':'status','description':'Return a fixed status',
                          'parameters':{'type':'object','properties':{}}}}],'max_tokens':1})
            delta={key:measured.usage()[key]-before[key] for key in ('prompt_tokens','completion_tokens')}
            delta['total_tokens']=sum(delta.values())
            if not 0 < delta['completion_tokens'] <= 1:
                raise ValueError('service did not enforce replay completion allowance')
            replay_usage[field]=delta
        tool_round_trip=None
        if self.parses_tool_calls():
            tool_round_trip=tool_call_round_trip(measured,driver.model,min(self.output,2048))
        modalities=['text']
        if getattr(driver,'image_input',False):
            # The driver says the served model takes images: prove it on the
            # running server before the receipt lets the bound admit one.
            before=measured.usage()
            measured.request_json('/chat/completions',{'model':driver.model,'messages':[{'role':'user','content':[
                {'type':'text','text':'Reply OK.'},{'type':'image_url','image_url':{'url':probe_image_data_url()}}]}],
                'max_tokens':1})
            delta={key:measured.usage()[key]-before[key] for key in ('prompt_tokens','completion_tokens')}
            if not 0 < delta['completion_tokens'] <= 1:
                raise ValueError('service did not enforce the image request completion allowance')
            replay_usage['image_input']={**delta,'total_tokens':sum(delta.values())}
            modalities.append('image')
        evidence=host.run_dir/'control/driver_service'
        evidence.mkdir(exist_ok=True)
        # The first serving keeps the names a reader and a receipt consumer
        # already know; a reload numbers its own, so the evidence of what this
        # service served before it is still there to read.
        suffix='' if self.servings==1 else '-%d'%self.servings
        manifest={'schema_version':self.receipt_schema_version,'base_url':endpoint,'model':driver.model,
            'max_model_len':self.context,'single_sequence_prompt_limit_verified':True,'completion_limit_verified':True,
            'reasoning_text_replay_verified':True,'reasoning_alias_text_replay_verified':True,
            'input_modalities':modalities,**({'tool_call_round_trip_verified':True} if tool_round_trip else {})}
        # The limits this serving really ran under. Afterwards they could only
        # be inferred from "the source default, and no override in the
        # configuration", which is what reading one smoke's concurrency came
        # down to -- the effective value appeared in no receipt at all. The
        # client's two numbers are here as well, because what a queue refusal
        # can buy is ``retry_attempts * min(retry_max_delay_s, Retry-After)``:
        # the server's own bound says nothing on its own about whether a
        # refusal reaches anybody, and the relation between the four is the
        # fact a reader needs.
        manifest['service_limits']={'max_concurrent_requests':self.max_concurrent_requests,
            'request_queue_wait_s':self.request_queue_wait_s,
            'client_retry_attempts':driver.retry_attempts,
            'client_retry_max_delay_s':driver.retry_max_delay_s}
        if self.servings>1:
            manifest['serving']=self.servings
        if self.adapter_source is None:
            self._adapter_sha256_source=None
            self._adapter_sha256=None
        else:
            from multivac_rsi.artifacts import path_identity
            # What was really served, for a reader of the generation's lineage:
            # the adapter and the base it modifies, how it reached them, and --
            # when it was merged -- the digest of the tree that was served and
            # the statement that the tree was not kept.
            manifest['adapter_serving']={'mode':self.adapter_serving,'reason':self.adapter_serving_reason,
                'adapter_dir':str(self.adapter_source),
                'adapter_sha256':self.served_adapter_sha256(),
                'base_dir':str(self.model_source),'base_revision':self.base_revision,
                'merged_weight_dir':None if self.merged is None else MERGED_TARGET,
                'merged_tree_sha256':None if self.merged is None else self.merged['sha256'],
                'merged_tree_persisted':False}
        for name in ('implementation','negative_test'):
            artifact=self.compute.get(self.lease,PROBE_OUTPUT+'/'+name+'.json')
            path=evidence/(name+suffix+'.json')
            path.write_bytes(host.artifacts.resolve(artifact).read_bytes())
            if name=='negative_test':
                negative=json.loads(path.read_text())
                negative['short_usage']=short_usage
                negative['reasoning_replay_usage']=replay_usage
                if tool_round_trip:negative['tool_call_round_trip']=tool_round_trip
                path.write_text(json.dumps(negative,indent=2)+'\n')
            manifest[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        receipt=evidence/('reviewed_receipt'+suffix+'.json')
        receipt.write_text(json.dumps(manifest,indent=2)+'\n')
        if self.adapter_source is not None:
            host.trajectory_journal().append('driver_service_adapter_served',lease_id=str(self.lease),
                model=driver.model,**{key:value for key,value in manifest['adapter_serving'].items()
                                      if key!='adapter_dir'})
        host.trajectory_journal().append('driver_service_prepared',lease_id=str(self.lease),model=driver.model,
            infrastructure_tokens=short_usage['total_tokens']+sum(row['total_tokens'] for row in replay_usage.values())
                +(tool_round_trip or {}).get('total_tokens',0),
            gpu=self.gpu,cpu=self.cpu,mem_gb=self.mem,identity_profile=self.identity_profile)
        self.endpoint=endpoint
        self.receipt=receipt
        return {'base_url':endpoint,'service_binding':SERVICE_BINDING,'bounds_options':
            {'receipt':str(receipt),'receipt_sha256':hashlib.sha256(receipt.read_bytes()).hexdigest()}}

    def served_adapter_sha256(self):
        """SHA-256 of the currently served adapter directory, or None on bare base."""
        if self.adapter_source is None:
            return None
        if getattr(self,'_adapter_sha256_source',None)==self.adapter_source and getattr(self,'_adapter_sha256',None):
            return self._adapter_sha256
        from multivac_rsi.artifacts import path_identity
        digest=path_identity(self.adapter_source)['sha256']
        self._adapter_sha256_source=self.adapter_source
        self._adapter_sha256=digest
        return digest

    def served_model(self):
        """The weights and endpoint this service actually serves, after prepare."""
        if self.lease is None or getattr(self,'endpoint',None) is None:
            raise ValueError('managed Driver is not prepared')
        return {'lease_id':self.lease,'weight_dir':str(self.model_source),'serve_url':self.endpoint,
                'adapter_dir':None if self.adapter_source is None else str(self.adapter_source),
                'adapter_rank':(self.adapter or {}).get('rank'),
                'adapter_serving':self.adapter_serving,
                'merged_tree_sha256':None if self.merged is None else self.merged['sha256'],
                'served_model_name':getattr(self,'served_name',None)}

    def close(self, host):
        # Host.close drains fixed evaluations and releases all its own leases.
        # This is safe even after partially failed prepare; no external job exists.
        if self.merged is not None and self.lease is not None:
            # The merged weights die with the lease in any case; removing them
            # here states it, and makes the end of their life observable.
            try:
                self.compute.connect_exec(self.lease,['rm','-rf',MERGED_TARGET],timeout_s=600)
            except Exception:
                # A lease already gone has already taken its scratch with it.
                pass
            self.merged=None
        if self.proxy_environment is not None:
            for key,value in self.proxy_environment.items():
                if value is None:
                    os.environ.pop(key,None)
                else:
                    os.environ[key]=value
            self.proxy_environment=None


def reserved_server_args(args, reserved, *, message='server args cannot override service identity or bounds'):
    """Refuse extra server arguments that would move what the contract fixed.

    Which spellings those are is the library's -- ``--max-model-len`` and
    ``--context-length`` are the same bound under two names -- so each
    implementation passes its own set and this only applies it.
    """
    values=list(args or [])
    if any(not isinstance(a,str) or a.split('=',1)[0] in reserved for a in values):
        raise ValueError(message)
    return values


__all__ = ['ADAPTER_SERVING_MODES', 'ADAPTER_TARGET', 'MERGED_TARGET', 'MERGE_SCRIPT',
           'ManagedModelService', 'PROBE_OUTPUT', 'PROBE_TARGET', 'SERVICE_BINDING',
           'WEIGHTS_TARGET', 'environment_argv', 'reserved_server_args']
