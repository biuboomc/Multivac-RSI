"""SGLang as a second implementation of the managed model service contract.

This exists to make the contract's generality something the repository can be
held to rather than something a document asserts. It is a library
registration: ``managed-sglang`` in ``multivac_rsi.driver_services``, selectable by
configuration alone. No platform module names SGLang -- the only mentions of it
outside this file and its probe are the entry point in ``pyproject.toml``, the
library catalogue row, and the tests that select it the way a configuration
does.

Every flag and response field below was read out of the SGLang release this
project has locked, 0.5.6, rather than from upstream documentation or memory:

* ``python -m sglang.launch_server`` (``sglang/launch_server.py``).
* ``--model-path``, ``--context-length``, ``--host``, ``--port`` and
  ``--served-model-name`` (``sglang/srt/server_args.py``).
* ``GET /v1/models`` answers ``ModelCard(id=served_model_name,
  max_model_len=model_config.context_len)``
  (``sglang/srt/entrypoints/http_server.py``, ``.../openai/protocol.py``), so
  the same listing check vLLM's implementation makes is available here.
* ``POST /tokenize`` takes ``{model, prompt}`` -- a string, not chat messages,
  which is where its probe has to differ from vLLM's -- and answers
  ``{tokens, count, max_model_len}`` (``.../openai/protocol.py``).
* An input at or over the context raises ``ValueError`` unless
  ``allow_auto_truncate``, whose default is ``False``
  (``sglang/srt/managers/tokenizer_manager.py``, ``server_args.py``), and the
  OpenAI serving base turns a ``ValueError`` into HTTP 400
  (``.../openai/serving_base.py``). That pair is what makes the contract's
  single-sequence prompt bound real here, so ``--allow-auto-truncate`` is
  reserved: a configuration that could switch it on could make the receipt's
  ``single_sequence_prompt_limit_verified`` a false claim.

What has *not* happened: this server has never been launched on this cluster.
SGLang 0.5.6 itself has -- it served a real 14B Qwen3 checkpoint on one H200 at
453.9 output tokens/s, and this project's SGLang batch-inference adapter ran
end to end through the real platform path -- but both of those used the
in-process ``Engine``, not this HTTP entry point, and there is no digest-pinned
image carrying SGLang for a configuration to name. ``docs/LIBRARY_SUPPORT.md``
records both gates.
"""
from pathlib import Path

from multivac_rsi.driver_services.contract import (ManagedModelService, environment_argv,
                                              reserved_server_args)

#: SGLang's spellings for what the contract fixes, plus three of its own that
#: would move a bound the receipt claims: ``--allow-auto-truncate`` turns the
#: over-context refusal into a silent truncation, ``--api-key`` makes the
#: endpoint reject the contract's own credential-free Driver, and
#: ``--tokenizer-path`` would count prompts against a tokenizer that is not the
#: served weights'.
RESERVED_SERVER_ARGS = {'--model-path','--served-model-name','--context-length','--port','--host',
                        '--allow-auto-truncate','--api-key','--tokenizer-path'}


class ManagedSglangService(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'operator-reviewed-sglang-single-sequence'
    supports_adapter_reload = False

    def __init__(self, *, image, model_source, runtime_source_root, context, output_allowance,
                 ttl_s, ready_timeout_s=7200, gpu=1, cpu=8, mem_gb=128,
                 python='/usr/bin/python3.12', port=8000, identity_profile='executable',
                 environment=None, server_args=None, adapter_source=None,
                 adapter_serving='native', native_adapter_unsupported_architectures=(),
                 base_revision=None, max_concurrent_requests=1, request_queue_wait_s=None):
        super().__init__(image=image, model_source=model_source, runtime_source_root=runtime_source_root,
                         context=context, output_allowance=output_allowance, ttl_s=ttl_s,
                         ready_timeout_s=ready_timeout_s, gpu=gpu, cpu=cpu, mem_gb=mem_gb,
                         python=python, port=port, identity_profile=identity_profile,
                         environment=environment, adapter_source=adapter_source,
                         adapter_serving=adapter_serving, base_revision=base_revision,
                         native_adapter_unsupported_architectures=native_adapter_unsupported_architectures,
                         max_concurrent_requests=max_concurrent_requests,
                         request_queue_wait_s=request_queue_wait_s)
        # SGLang has --lora-paths, but no run here has served one, so this
        # implementation declares the contract's parameter and refuses it
        # rather than passing weights nothing has verified it applies.
        if self.adapter_source is not None:
            raise ValueError('this SGLang service serves a base model without an adapter')
        self.args=reserved_server_args(server_args,RESERVED_SERVER_ARGS)

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        # SGLang serves LoRA adapters too, but nothing here has run one on a
        # real unit, so this implementation declares that it serves none.
        if adapter is not None:
            raise ValueError('this SGLang service serves a base model without an adapter')
        return [*environment_argv(environment),self.python,'-m','sglang.launch_server',
                '--model-path',weights,'--served-model-name',driver.model,'--host','0.0.0.0',
                '--port',str(self.port),'--context-length',str(self.context),*self.args]

    def endpoint_serves(self, models, driver):
        # ``max_model_len`` is on SGLang's model card as it is on vLLM's. The
        # two agreeing is a fact about these two libraries, not an OpenAI
        # guarantee, which is why the contract asks rather than assumes.
        return any(r['id']==driver.model and r['max_model_len']==self.context for r in models['data'])

    def bound_probe_source(self):
        return Path(__file__).with_name('sglang_bound_probe.py')
