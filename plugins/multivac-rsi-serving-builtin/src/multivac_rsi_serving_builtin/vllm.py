"""vLLM as one implementation of the managed model service contract.

Everything the platform does for any serving library lives in
``multivac_rsi.driver_services.contract``. What is left here is vLLM's own: the
``vllm.entrypoints.openai.api_server`` command, the flag spellings that carry
the model, the served name and the context, the tool-call parsers this platform
or its plugins ship for models vLLM does not parse natively, and a free-form
``server_args`` whose vLLM-specific reserved set is stated below.

Selected as ``driver_service.plugin: managed-vllm``; a self-iteration run
supplies the generation's weights as ``model_source``. Behaviour for an
existing configuration is unchanged by the split -- the constructor accepts the
same keywords, the argv is assembled in the same order, and the receipt keeps
the ``multivac_rsi.vllm_context_bound.v1`` schema it has always written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from multivac_rsi.driver_services.contract import (
    ManagedModelService,
    environment_argv,
    reserved_server_args,
)

DEFAULT_VLLM_PORT = 8000
DEFAULT_VLLM_BIND_HOST = "0.0.0.0"
# Configurable shape; images may expose ``vllm serve`` instead — callers may override.
DEFAULT_VLLM_MODULE = "vllm.entrypoints.openai.api_server"

TOOL_PARSER_ENTRY_POINT_GROUP = "multivac_rsi.tool_parsers"

# Parsers shipped with the staged platform runtime, selectable by name.
# Entry points in ``multivac_rsi.tool_parsers`` merge over this fallback.
TOOL_PARSER_PLUGINS = {'minicpm5': 'multivac_rsi/runtime_adapters/minicpm5_tool_parser.py'}

#: Parsers vLLM ships itself, selectable by their vLLM name with no plugin
#: file. ``qwen3_coder`` parses XML-style calls (``<tool_call><function=...>
#: <parameter=...>``); ``hermes`` parses JSON inside ``<tool_call>``. Which
#: one a model needs is in its chat template, and the managed service proves
#: the choice with a tool-call round trip at startup.
BUILTIN_TOOL_PARSERS = ('hermes', 'qwen3_coder', 'qwen3_xml')

#: vLLM's spellings for what the contract fixes: the weights, the served name,
#: the context bound, and the address the Host binds and then reaches.
RESERVED_SERVER_ARGS = {'--model', '--served-model-name', '--max-model-len', '--port', '--host'}

#: Also reserved once the contract hands this service an adapter: these three
#: flags are how vLLM is told which adapter answers under the served name.
RESERVED_WITH_ADAPTER = {'--enable-lora', '--lora-modules', '--max-lora-rank'}

#: vLLM allocates its LoRA slots at a rank from this set, so an adapter's own
#: rank is rounded up to the next one it can serve rather than passed through.
LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)

#: The base model's own card while an adapter answers under the served name.
#: vLLM lists one card per name, so the two cannot share one.
BASE_NAME_SUFFIX = '-base'

#: Also reserved once a platform-shipped parser is selected, so free-form args
#: cannot point the server at a different one alongside it.
RESERVED_WITH_TOOL_PARSER = {'--tool-call-parser', '--tool-parser-plugin', '--enable-auto-tool-choice'}


def build_vllm_serve_argv(
    weight_dir: Path | str,
    *,
    host: str = DEFAULT_VLLM_BIND_HOST,
    port: int = DEFAULT_VLLM_PORT,
    module: str = DEFAULT_VLLM_MODULE,
    extra: Sequence[str] = (),
    adapter: Path | str | None = None,
    adapter_name: str | None = None,
    max_lora_rank: int | None = None,
) -> list[str]:
    """Build a configurable vLLM OpenAI-API server argv.

    Default shape::

        python -m vllm.entrypoints.openai.api_server --model <dir> --host 0.0.0.0 --port <port>

    Override ``module`` / ``extra`` (or pass a full argv to Host.launch_model_service)
    when the image uses ``vllm serve`` instead.

    With ``adapter``, the server serves ``weight_dir`` *with* that LoRA applied
    and answers for it under ``adapter_name``, at the rank vLLM must allocate
    its slots for. The weights stay the base model's: this is how a run scores
    an adapter candidate without ever merging or copying a base model.
    """
    if (adapter is None) != (adapter_name is None) or (adapter is None) != (max_lora_rank is None):
        raise ValueError("serving an adapter needs the adapter, the name it answers under and its rank")
    lora = [] if adapter is None else [
        "--enable-lora",
        "--lora-modules",
        f"{adapter_name}={adapter}",
        "--max-lora-rank",
        str(int(max_lora_rank)),
    ]
    return [
        "python",
        "-m",
        module,
        "--model",
        str(weight_dir),
        "--host",
        host,
        "--port",
        str(int(port)),
        *lora,
        *[str(x) for x in extra],
    ]


def _coerce_tool_parser_path(loaded: object, name: str) -> str:
    if callable(loaded):
        loaded = loaded()
    if isinstance(loaded, (str, Path)):
        raw = str(loaded)
    elif hasattr(loaded, "plugin_path"):
        raw = str(getattr(loaded, "plugin_path"))
    elif hasattr(loaded, "relative_path"):
        raw = str(getattr(loaded, "relative_path"))
    else:
        raise TypeError(f"{TOOL_PARSER_ENTRY_POINT_GROUP}:{name} must resolve to a path string, Path, or callable")
    resolved = raw.strip()
    if not resolved:
        raise ValueError(f"{TOOL_PARSER_ENTRY_POINT_GROUP}:{name} resolved to an empty path")
    return resolved


def _discover_tool_parser_plugins() -> dict[str, str]:
    from multivac_rsi import plugin_reference

    plugins = dict(TOOL_PARSER_PLUGINS)
    seen: set[str] = set()
    entries = sorted(
        plugin_reference.installed(TOOL_PARSER_ENTRY_POINT_GROUP),
        key=lambda item: (str(getattr(item, "name", "")), str(getattr(item, "value", ""))),
    )
    for entry in entries:
        raw_name = getattr(entry, "name", None)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{TOOL_PARSER_ENTRY_POINT_GROUP} entry point name must be a non-empty string")
        name = raw_name.strip()
        if name in seen:
            raise ValueError(f"duplicate {TOOL_PARSER_ENTRY_POINT_GROUP} entry point {name!r}")
        seen.add(name)
        plugins[name] = _coerce_tool_parser_path(entry.load(), name)
    return plugins


class ManagedVllmService(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.vllm_context_bound.v1'
    evidence_kind = 'operator-reviewed-vllm-single-sequence'
    supports_adapter_reload = True

    def __init__(self, *, image, model_source, runtime_source_root, context, output_allowance,
                 ttl_s, ready_timeout_s=7200, gpu=1, cpu=8, mem_gb=128,
                 python='/usr/bin/python3.12', port=8000, identity_profile='executable',
                 environment=None, server_args=None, tool_parser=None, adapter_source=None,
                 max_lora_rank=None, adapter_serving='native',
                 native_adapter_unsupported_architectures=(), base_revision=None,
                 max_concurrent_requests=1, request_queue_wait_s=None,
                 follows_selection=False):
        super().__init__(image=image, model_source=model_source, runtime_source_root=runtime_source_root,
                         context=context, output_allowance=output_allowance, ttl_s=ttl_s,
                         ready_timeout_s=ready_timeout_s, gpu=gpu, cpu=cpu, mem_gb=mem_gb,
                         python=python, port=port, identity_profile=identity_profile,
                         environment=environment, adapter_source=adapter_source,
                         adapter_serving=adapter_serving, base_revision=base_revision,
                         native_adapter_unsupported_architectures=native_adapter_unsupported_architectures,
                         max_concurrent_requests=max_concurrent_requests,
                         request_queue_wait_s=request_queue_wait_s)
        if type(follows_selection) is not bool:
            raise ValueError('follows_selection must be a boolean')
        self.follows_selection = follows_selection
        reserved = set(RESERVED_SERVER_ARGS)
        self.max_lora_rank = None
        self._configured_max_lora_rank = None
        if self.adapter_source is not None or self.follows_selection:
            # Reserved whichever way the adapter is served, and whenever the
            # service may reload into an adapter at a round boundary.
            reserved |= RESERVED_WITH_ADAPTER
        if self.adapter_source is not None and self.resolve_adapter_serving()[0] == 'merge_on_serve':
            # Merged weights are served as weights: no LoRA flags are passed,
            # and a rank for an adapter this server will never see is refused.
            if max_lora_rank is not None:
                raise ValueError('merged weights are served without a LoRA rank')
        elif self.adapter_source is not None:
            if max_lora_rank is not None:
                self._configured_max_lora_rank = lora_rank(max_lora_rank)
            self.max_lora_rank = self._effective_max_lora_rank()
        elif self.follows_selection:
            if max_lora_rank is not None:
                self._configured_max_lora_rank = lora_rank(max_lora_rank)
        elif max_lora_rank is not None:
            raise ValueError('a max LoRA rank without an adapter serves nothing')
        self._tool_parser_plugins: dict[str, str] = {}
        if tool_parser is not None:
            self._tool_parser_plugins = _discover_tool_parser_plugins()
            # A platform-shipped parser is resolved inside the staged runtime;
            # free-form server args cannot select a different one alongside it.
            if tool_parser not in self._tool_parser_plugins and tool_parser not in BUILTIN_TOOL_PARSERS:
                raise ValueError('unknown platform tool parser')
            reserved |= RESERVED_WITH_TOOL_PARSER
        self.tool_parser = tool_parser
        self.args = reserved_server_args(server_args, reserved)

    def runtime_packages(self) -> tuple[str, ...]:
        if self.tool_parser is None:
            return ()
        plugin_path = self._tool_parser_plugins.get(self.tool_parser)
        if plugin_path is None or Path(plugin_path).is_absolute():
            return ()
        top_pkg = plugin_path.lstrip('/').split('/', 1)[0]
        if top_pkg and top_pkg.isidentifier() and top_pkg != 'multivac_rsi':
            return (top_pkg,)
        return ()

    def _effective_max_lora_rank(self):
        if self.adapter is None:
            if self._configured_max_lora_rank is None:
                raise ValueError('a LoRA adapter with a declared rank is required')
            return self._configured_max_lora_rank
        adapter_rank = lora_rank(self.adapter['rank'])
        if self._configured_max_lora_rank is not None:
            return max(self._configured_max_lora_rank, adapter_rank)
        return adapter_rank

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        # With an adapter, the stable name the Agent requests is the adapter
        # module's; the base keeps a name of its own so both are listed.
        self.base_name = driver.model if adapter is None else driver.model + BASE_NAME_SUFFIX
        argv = [*environment_argv(environment), self.python, '-m', DEFAULT_VLLM_MODULE,
                '--model', weights, '--served-model-name', self.base_name, '--host', '0.0.0.0', '--port', str(self.port),
                '--max-model-len', str(self.context), *self.args]
        if adapter is not None:
            self.max_lora_rank = self._effective_max_lora_rank()
            argv += ['--enable-lora', '--lora-modules', driver.model + '=' + adapter,
                     '--max-lora-rank', str(self.max_lora_rank)]
        else:
            self.max_lora_rank = None
        if self.tool_parser is not None:
            argv += ['--enable-auto-tool-choice', '--tool-call-parser', self.tool_parser]
            plugin_path = self._tool_parser_plugins.get(self.tool_parser)
            if plugin_path is not None:
                if Path(plugin_path).is_absolute():
                    resolved_path = plugin_path
                else:
                    pythonpath_head = runtime['PYTHONPATH'].split(':')[0].rstrip('/')
                    resolved_path = pythonpath_head + '/' + plugin_path.lstrip('/')
                argv += ['--tool-parser-plugin', resolved_path]
        return argv

    def parses_tool_calls(self):
        return self.tool_parser is not None

    def endpoint_serves(self, models, driver):
        # ``max_model_len`` is vLLM's own addition to the OpenAI model card;
        # the context a server was asked for is not an OpenAI field.
        rows = models['data']
        if self.adapter_source is None:
            return any(r['id'] == driver.model and r['max_model_len'] == self.context for r in rows)
        # An adapter is listed as its own card, with the base as its parent.
        # The bound is read from the base card: a LoRA card carries
        # ``max_model_len`` in some builds, omits it in others, and in the one
        # this platform runs sets it to **null** -- which is a card stating no
        # bound of its own, not a card stating a different one. Reading null as
        # a different bound is how a correctly served generation was refused
        # for the whole of its readiness window: in v02lora-chain-20261117a
        # gen1's server was up, had logged ``Loaded new LoRA adapter``, and
        # answered /v1/models 200 with exactly the two cards below, while the
        # service polled it until the run was stopped by hand.
        base = any(r['id'] == self.base_name and r['max_model_len'] == self.context for r in rows)
        served = next((r for r in rows if r['id'] == driver.model), None)
        if not base or served is None:
            return False
        stated = served.get('max_model_len')
        return stated is None or stated == self.context

    def bound_probe_source(self):
        return Path(__file__).with_name('vllm_bound_probe.py')


def lora_rank(rank):
    """The rank vLLM is configured with for an adapter of rank ``rank``."""
    if type(rank) is not int or rank <= 0:
        raise ValueError('a LoRA rank must be a positive integer')
    allowed = [value for value in LORA_RANKS if value >= rank]
    if not allowed:
        raise ValueError('adapter rank exceeds the ranks vLLM allocates: ' + str(rank))
    return allowed[0]
