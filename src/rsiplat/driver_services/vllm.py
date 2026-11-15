"""vLLM as one implementation of the managed model service contract.

Everything the platform does for any serving library lives in
``rsiplat.driver_services.contract``. What is left here is vLLM's own: the
``vllm.entrypoints.openai.api_server`` command, the flag spellings that carry
the model, the served name and the context, the tool-call parsers this platform
ships for models vLLM does not parse natively, and a free-form ``server_args``
whose vLLM-specific reserved set is stated below.

Selected as ``driver_service.plugin: managed-vllm``; a self-iteration run
supplies the generation's weights as ``model_source``. Behaviour for an
existing configuration is unchanged by the split -- the constructor accepts the
same keywords, the argv is assembled in the same order, and the receipt keeps
the ``rsiplat.vllm_context_bound.v1`` schema it has always written.
"""
from pathlib import Path

from rsiplat.driver_services.contract import (ManagedModelService, environment_argv,
                                              reserved_server_args)

# Parsers shipped with the staged platform runtime, selectable by name.
TOOL_PARSER_PLUGINS = {'minicpm5': 'rsiplat/runtime_adapters/minicpm5_tool_parser.py'}

#: Parsers vLLM ships itself, selectable by their vLLM name with no plugin
#: file. ``qwen3_coder`` parses the XML calls (``<tool_call><function=...>
#: <parameter=...>``) the Qwen3.5-family chat templates (Qwen3.8-27B among
#: them) ask the model for; ``hermes`` parses the JSON-in-``<tool_call>`` form
#: of Qwen2.5/Qwen3. Which one a model needs is in its chat template, and the
#: managed service proves the choice with a tool-call round trip at startup.
BUILTIN_TOOL_PARSERS = ('hermes', 'qwen3_coder', 'qwen3_xml')

#: vLLM's spellings for what the contract fixes: the weights, the served name,
#: the context bound, and the address the Host binds and then reaches.
RESERVED_SERVER_ARGS = {'--model','--served-model-name','--max-model-len','--port','--host'}

#: Also reserved once a platform-shipped parser is selected, so free-form args
#: cannot point the server at a different one alongside it.
RESERVED_WITH_TOOL_PARSER = {'--tool-call-parser','--tool-parser-plugin','--enable-auto-tool-choice'}


class ManagedVllmService(ManagedModelService):
    receipt_schema_version = 'rsiplat.vllm_context_bound.v1'
    evidence_kind = 'operator-reviewed-vllm-single-sequence'

    def __init__(self, *, image, model_source, runtime_source_root, context, output_allowance,
                 ttl_s, ready_timeout_s=7200, gpu=1, cpu=8, mem_gb=128,
                 python='/usr/bin/python3.12', port=8000, identity_profile='executable',
                 environment=None, server_args=None, tool_parser=None):
        super().__init__(image=image, model_source=model_source, runtime_source_root=runtime_source_root,
                         context=context, output_allowance=output_allowance, ttl_s=ttl_s,
                         ready_timeout_s=ready_timeout_s, gpu=gpu, cpu=cpu, mem_gb=mem_gb,
                         python=python, port=port, identity_profile=identity_profile,
                         environment=environment)
        reserved=set(RESERVED_SERVER_ARGS)
        if tool_parser is not None:
            # A platform-shipped parser is resolved inside the staged runtime;
            # free-form server args cannot select a different one alongside it.
            if tool_parser not in TOOL_PARSER_PLUGINS and tool_parser not in BUILTIN_TOOL_PARSERS:
                raise ValueError('unknown platform tool parser')
            reserved|=RESERVED_WITH_TOOL_PARSER
        self.tool_parser=tool_parser
        self.args=reserved_server_args(server_args,reserved)

    def server_argv(self, *, driver, weights, environment, runtime):
        argv=[*environment_argv(environment),self.python,'-m','vllm.entrypoints.openai.api_server',
              '--model',weights,'--served-model-name',driver.model,'--host','0.0.0.0','--port',str(self.port),
              '--max-model-len',str(self.context),*self.args]
        if self.tool_parser is not None:
            argv+=['--enable-auto-tool-choice','--tool-call-parser',self.tool_parser]
            if self.tool_parser in TOOL_PARSER_PLUGINS:
                argv+=['--tool-parser-plugin',runtime['PYTHONPATH']+'/'+TOOL_PARSER_PLUGINS[self.tool_parser]]
        return argv

    def parses_tool_calls(self):
        return self.tool_parser is not None

    def endpoint_serves(self, models, driver):
        # ``max_model_len`` is vLLM's own addition to the OpenAI model card;
        # the context a server was asked for is not an OpenAI field.
        return any(r['id']==driver.model and r['max_model_len']==self.context for r in models['data'])

    def bound_probe_source(self):
        return Path(__file__).with_name('vllm_bound_probe.py')
