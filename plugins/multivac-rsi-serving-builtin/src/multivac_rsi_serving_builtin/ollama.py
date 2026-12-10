"""Ollama as an implementation of the managed model service contract.

Registered as ``managed-ollama`` in ``multivac_rsi.driver_services``,
selectable by configuration alone. No platform core module names Ollama.

Verified behavior against the pinned Ollama v0.40.13 + Python client 0.6.3
image (``examples/framework_images/pjlab_ollama_existing.json``):

* ``ollama create <served_model_name> -f Modelfile`` creates a local model from
  a staged GGUF file with ``PARAMETER num_ctx <context>`` and
  ``PARAMETER num_thread <cpu>`` completely offline (zero network access).
* ``POST /api/show`` returns ``parameters`` containing ``num_ctx <context>``
  and ``details`` (format, family, parameter_size, quantization_level, runner).
* ``POST /v1/chat/completions`` enforces ``max_tokens`` (``completion_tokens <= 1``
  on the 1-token settlement probe), accepts both ``reasoning_content`` and
  ``reasoning`` assistant replay turns with tool calls, and natively rejects
  over-context prompts with HTTP 400
  (``request (<N> tokens) exceeds the available context size (<C> tokens)``).
* Because ``ollama serve`` alone does not expose ``GET /health`` or a
  ``max_model_len`` field on ``GET /v1/models`` and does not auto-register a
  staged GGUF file on startup, ``server_argv`` launches
  ``multivac_rsi_serving_builtin.ollama_launcher`` which boots
  ``/opt/ollama/bin/ollama serve`` on loopback, registers the GGUF model via
  ``ollama create``, exposes ``GET /health`` and ``GET /v1/models`` (reading
  live ``num_ctx`` from ``/api/show``), and transparently proxies
  ``/v1/chat/completions`` and ``/api/*`` to the local Ollama server.
"""
from pathlib import Path

from multivac_rsi.driver_services.contract import (
    ManagedModelService,
    environment_argv,
    reserved_server_args,
)

DEFAULT_OLLAMA_BIN = '/opt/ollama/bin/ollama'
DEFAULT_OLLAMA_LAUNCHER = 'multivac_rsi_serving_builtin.ollama_launcher'

#: Arguments owned by the managed service contract so free-form ``server_args``
#: cannot move the served weights, model name, listener binding, or context bound.
RESERVED_SERVER_ARGS = {
    '--ollama-bin',
    '--weights',
    '--served-model-name',
    '--host',
    '--port',
    '--context-length',
    '--num-parallel',
    '--num-gpu',
}


class ManagedOllamaService(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'operator-reviewed-ollama-single-sequence'
    supports_adapter_reload = False

    def __init__(
        self,
        *,
        image,
        model_source,
        runtime_source_root,
        context,
        output_allowance,
        ttl_s,
        ready_timeout_s=7200,
        gpu=0,
        cpu=4,
        mem_gb=8,
        python='/usr/local/bin/python',
        port=11434,
        identity_profile='executable',
        environment=None,
        server_args=None,
        ollama_bin=DEFAULT_OLLAMA_BIN,
        adapter_source=None,
        adapter_serving='native',
        native_adapter_unsupported_architectures=(),
        base_revision=None,
        max_concurrent_requests=1,
        request_queue_wait_s=None,
    ):
        super().__init__(
            image=image,
            model_source=model_source,
            runtime_source_root=runtime_source_root,
            context=context,
            output_allowance=output_allowance,
            ttl_s=ttl_s,
            ready_timeout_s=ready_timeout_s,
            gpu=gpu,
            cpu=cpu,
            mem_gb=mem_gb,
            python=python,
            port=port,
            identity_profile=identity_profile,
            environment=environment,
            adapter_source=adapter_source,
            adapter_serving=adapter_serving,
            native_adapter_unsupported_architectures=native_adapter_unsupported_architectures,
            base_revision=base_revision,
            max_concurrent_requests=max_concurrent_requests,
            request_queue_wait_s=request_queue_wait_s,
        )
        if self.adapter_source is not None:
            raise ValueError('ManagedOllamaService does not serve LoRA adapters directly; provide a GGUF model')
        if not isinstance(ollama_bin, str) or not ollama_bin.strip():
            raise ValueError('ollama_bin must be a non-empty path')
        self.ollama_bin = ollama_bin
        self.args = reserved_server_args(server_args, RESERVED_SERVER_ARGS)

    def runtime_packages(self) -> tuple[str, ...]:
        return ('multivac_rsi_serving_builtin',)

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        if adapter is not None:
            raise ValueError('ManagedOllamaService does not serve LoRA adapters directly')
        argv = [
            *environment_argv(environment),
            self.python,
            '-m',
            DEFAULT_OLLAMA_LAUNCHER,
            '--ollama-bin',
            self.ollama_bin,
            '--weights',
            weights,
            '--served-model-name',
            driver.model,
            '--host',
            '0.0.0.0',
            '--port',
            str(self.port),
            '--context-length',
            str(self.context),
            '--num-thread',
            str(self.cpu),
            '--num-parallel',
            str(self.max_concurrent_requests),
        ]
        if self.gpu == 0:
            argv += ['--num-gpu', '0']
        argv += list(self.args)
        return argv

    def endpoint_serves(self, models, driver):
        rows = models.get('data') if isinstance(models, dict) else None
        if not isinstance(rows, list):
            return False
        return any(
            isinstance(row, dict)
            and row.get('id') == driver.model
            and row.get('max_model_len') == self.context
            for row in rows
        )

    def bound_probe_source(self):
        return Path(__file__).with_name('ollama_bound_probe.py')
