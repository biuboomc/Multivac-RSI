"""NVIDIA Triton Inference Server as an implementation of the managed model service contract.

Registered as ``managed-triton-server`` in ``multivac_rsi.driver_services``,
selectable by configuration alone. No platform core module names Triton.

Built for the Gate 1 prepared image ``tritonserver 2.61.0``
(``nvcr.io/nvidia/tritonserver:25.09-py3`` mirrored to
``{site:project_images}@sha256:2d5c63386564712c5dbbadf3cb97820565da2474de03fa85dd048b1745a080b9``).
``server_argv`` launches ``multivac_rsi_serving_builtin.triton_server_launcher``,
which starts ``/opt/tritonserver/bin/tritonserver`` on loopback over the staged
model repository, verifies ``/v2/health/ready`` and model ``READY`` status, and
exposes an OpenAI-compatible HTTP surface (``/health``, ``/v1/models``,
``/tokenize``, ``/v1/chat/completions``) plus ``/v2/*`` passthrough backed by
real Triton KServe v2 ``/v2/models/<name>/infer`` calls.
"""
from pathlib import Path

from multivac_rsi.driver_services.contract import (
    ManagedModelService,
    environment_argv,
    reserved_server_args,
)

DEFAULT_TRITON_BIN = '/opt/tritonserver/bin/tritonserver'
DEFAULT_TRITON_LAUNCHER = 'multivac_rsi_serving_builtin.triton_server_launcher'

#: Arguments owned by the managed service contract so free-form ``server_args``
#: cannot move the model repository, served model name, listener binding, or
#: context bound.
RESERVED_SERVER_ARGS = {
    '--triton-bin',
    '--model-repository',
    '--served-model-name',
    '--host',
    '--port',
    '--context-length',
}


class ManagedTritonServerService(ManagedModelService):
    receipt_schema_version = 'multivac_rsi.reviewed_context_bound.v1'
    evidence_kind = 'operator-reviewed-triton-server-single-sequence'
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
        mem_gb=16,
        python='/usr/bin/python3',
        port=8000,
        identity_profile='lifecycle',
        environment=None,
        server_args=None,
        triton_bin=DEFAULT_TRITON_BIN,
        triton_model_name=None,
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
            raise ValueError('ManagedTritonServerService does not apply LoRA adapters directly; package them in the Triton model repository')
        if not isinstance(triton_bin, str) or not triton_bin.strip():
            raise ValueError('triton_bin must be a non-empty path')
        if triton_model_name is not None and (not isinstance(triton_model_name, str) or not triton_model_name.strip()):
            raise ValueError('triton_model_name must be a non-empty string when set')
        self.triton_bin = triton_bin
        self.triton_model_name = triton_model_name
        self.args = reserved_server_args(server_args, RESERVED_SERVER_ARGS)

    def runtime_packages(self) -> tuple[str, ...]:
        return ('multivac_rsi_serving_builtin',)

    def server_argv(self, *, driver, weights, adapter, environment, runtime):
        if adapter is not None:
            raise ValueError('ManagedTritonServerService does not apply LoRA adapters directly')
        argv = [
            *environment_argv(environment),
            self.python,
            '-m',
            DEFAULT_TRITON_LAUNCHER,
            '--triton-bin',
            self.triton_bin,
            '--model-repository',
            weights,
            '--served-model-name',
            driver.model,
            '--host',
            '0.0.0.0',
            '--port',
            str(self.port),
            '--context-length',
            str(self.context),
        ]
        if self.triton_model_name is not None:
            argv += ['--triton-model-name', self.triton_model_name]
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
        return Path(__file__).with_name('triton_server_bound_probe.py')
