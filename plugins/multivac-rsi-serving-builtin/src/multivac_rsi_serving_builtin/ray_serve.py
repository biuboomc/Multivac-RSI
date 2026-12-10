"""Ray Serve as an implementation of the managed model service contract.

Registered as ``managed-ray-serve`` in ``multivac_rsi.driver_services``,
selectable by configuration alone. No platform core module names Ray Serve.

Built for the Gate 1 prepared image ``ray==2.59.0`` on ``{site:gpu_base}``
(``torch==2.10.0+cu130``, ``transformers``, ``fastapi==0.133.1``,
``starlette==0.52.1``, ``uvicorn==0.41.0``). ``server_argv`` launches
``multivac_rsi_serving_builtin.ray_serve_launcher``, which starts a local Ray
cluster + Ray Serve HTTP proxy, deploys a ``@serve.deployment`` holding the
checkpoint weights (on GPU when ``gpu > 0`` or CPU when ``gpu == 0``), exposes
``GET /health``, ``GET /v1/models``, ``POST /tokenize``, and
``POST /v1/chat/completions``, and strictly enforces ``context`` (HTTP 400 on
over-context prompts with zero silent truncation) and ``max_tokens``.
"""
from pathlib import Path

from multivac_rsi.driver_services.contract import (
    ManagedModelService,
    environment_argv,
    reserved_server_args,
)

DEFAULT_RAY_SERVE_LAUNCHER = 'multivac_rsi_serving_builtin.ray_serve_launcher'

#: Arguments owned by the managed service contract so free-form ``server_args``
#: cannot move the served weights, model name, listener binding, or context bound.
RESERVED_SERVER_ARGS = {
    '--model-path',
    '--served-model-name',
    '--host',
    '--port',
    '--context-length',
    '--num-gpus',
    '--num-cpus',
    '--max-ongoing-requests',
}


class ManagedRayServeService(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'operator-reviewed-ray-serve-single-sequence'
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
        gpu=1,
        cpu=4,
        mem_gb=64,
        python='/usr/bin/python3',
        port=8000,
        identity_profile='executable',
        environment=None,
        server_args=None,
        num_replicas=1,
        dtype='auto',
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
        if self.adapter_source is not None and self.adapter_serving_option != 'merge_on_serve':
            raise ValueError('ManagedRayServeService requires adapter_serving="merge_on_serve" for LoRA adapters')
        if type(num_replicas) is not int or num_replicas < 1:
            raise ValueError('num_replicas must be a positive integer')
        if dtype not in {'auto', 'bfloat16', 'float16', 'float32'}:
            raise ValueError('dtype must be one of auto, bfloat16, float16, float32')
        self.num_replicas = num_replicas
        self.dtype = dtype
        self.args = reserved_server_args(server_args, RESERVED_SERVER_ARGS)

    def runtime_packages(self) -> tuple[str, ...]:
        return ('multivac_rsi_serving_builtin',)

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        if adapter is not None:
            raise ValueError('ManagedRayServeService does not apply native LoRA adapters at serve time')
        return [
            *environment_argv(environment),
            self.python,
            '-m',
            DEFAULT_RAY_SERVE_LAUNCHER,
            '--model-path',
            weights,
            '--served-model-name',
            driver.model,
            '--host',
            '0.0.0.0',
            '--port',
            str(self.port),
            '--context-length',
            str(self.context),
            '--num-gpus',
            str(self.gpu),
            '--num-cpus',
            str(self.cpu),
            '--num-replicas',
            str(self.num_replicas),
            '--max-ongoing-requests',
            str(self.max_concurrent_requests),
            '--dtype',
            self.dtype,
            *self.args,
        ]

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
        return Path(__file__).with_name('ray_serve_bound_probe.py')
