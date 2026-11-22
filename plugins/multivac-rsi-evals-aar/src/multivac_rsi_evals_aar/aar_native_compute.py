"""Task-selected HEVAL execution of the pinned native AAR suite.

The research Agent never receives this lease, the seven private inputs, the
judge credential, or native per-item outputs. Compute supplies the physical
worker; this module supplies only AAR's fixed evaluation protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Mapping

from multivac_rsi.compute.backend import BackendError, NetworkMode
from multivac_rsi.compute.lease import LeaseSpec, Role
from multivac_rsi.compute.readiness import wait_compute_ready
from multivac_rsi_evals_aar.aar_evaluation import evaluator_fingerprint, validate_raw, validate_weights
from multivac_rsi_evals_aar.aar_judge_provider import AarJudgeProviderSpec, AarOpenAIJudge
from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeMailbox, HostJudgePump, HostJudgeService
from multivac_rsi_evals_aar.aar_native_composite import SOURCE_SHA256
from multivac_rsi_evals_aar.aar_native_worker import SCHEMA, source_tree_digest
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, UPSTREAM_REVISION

REQUIRED_JUDGE_MODELS = frozenset({'gpt-4', 'gpt-4o'})


#: This plugin's package as the Host imported it; the evaluator worker runs these
#: files, mounted beside the platform source at /job/plugin-src.
PLUGIN_PACKAGE = __name__.partition(".")[0]
PLUGIN_SOURCE = Path(__file__).resolve().parent
#: The worker-side modules, digested when the Host loaded this adapter, so a
#: file changed after that is refused instead of run.
WORKER_SOURCES = ('aar_evaluation.py', 'aar_native_composite.py', 'aar_native_worker.py',
                  'aar_native_proxy.py', 'aar_native_compute.py', 'aar_judge_rpc.py',
                  'aar_judge_provider.py', 'aar_suite_assets.py', '__init__.py')
HOST_SOURCES = {name: hashlib.sha256((PLUGIN_SOURCE / name).read_bytes()).hexdigest() for name in WORKER_SOURCES}

@dataclass(frozen=True)
class AarNativeComputeSpec:
    image: str
    python: str
    upstream_root: Path
    suite_dir: Path
    contract_path: Path
    platform_source: Path
    evaluation_protocol: Mapping[str, object]
    provider: AarJudgeProviderSpec
    judge_model_map: Mapping[str, str]
    max_judge_requests: int
    max_judge_prompt_chars: int = 20000
    timeout_s: int = 14400
    queue_timeout_s: int = 7200
    cpu: int = 8
    mem_gb: int = 128
    judge_transport: Mapping[str, object] | None = None

    def __post_init__(self):
        if self.judge_transport is not None:
            from multivac_rsi.driver_transport import validate_transport
            from multivac_rsi.config_snapshot import freeze_json
            transport=validate_transport(self.judge_transport)
            if not transport:raise ValueError('configured judge transport cannot be empty')
            object.__setattr__(self,'judge_transport',freeze_json(transport))
        if (type(self.max_judge_prompt_chars) is not int
            or not 1 <= self.max_judge_prompt_chars <= 1048576):
            raise ValueError('AAR judge prompt limit must be an integer between 1 and 1048576')
        if '@sha256:' not in self.image or not self.python.startswith('/'):
            raise ValueError('AAR HEVAL requires a pinned image and absolute Python path')
        if (type(self.max_judge_requests) is not int or self.max_judge_requests < 1
            or type(self.timeout_s) is not int or self.timeout_s < 1
            or type(self.queue_timeout_s) is not int or self.queue_timeout_s < 1
            or type(self.cpu) is not int or self.cpu < 1
            or type(self.mem_gb) is not int or self.mem_gb < 1):
            raise ValueError('AAR HEVAL resources and judge budget must be positive')
        if (set(self.judge_model_map) != REQUIRED_JUDGE_MODELS
            or any(not value for value in self.judge_model_map.values())):
            raise ValueError('AAR HEVAL requires the two original judge model mappings')


class AarNativeComputeRunner:
    """Callable for AarEvaluationAdapter; each call owns one sealed GPU lease."""

    def __init__(self, host, spec: AarNativeComputeSpec):
        self.host, self.spec = host, spec

    def __call__(self, candidate: Path, *, run_dir: Path) -> dict[str, object]:
        # Negotiate every configured judge model before allocating HEVAL. All
        # requests stay on the Host; only the private mailbox reaches workers.
        with ExitStack() as clients:
            sender=None
            if self.spec.judge_transport:
                from multivac_rsi.agent_driver import AgentDriverSpec
                from multivac_rsi.driver_transport import configured_model_client
                bound={}
                for model in sorted(set(self.spec.judge_model_map.values())):
                    driver=AgentDriverSpec(kind='openai_compatible',base_url=self.spec.provider.base_url,
                        model=model,api_key_env=self.spec.provider.api_key_env,timeout_s=self.spec.provider.timeout_s)
                    bound[model]=clients.enter_context(configured_model_client(self.host,driver,self.spec.judge_transport))
                sender=lambda model,payload:bound[model].request_json('/chat/completions',payload)
            return self._evaluate(candidate,run_dir=run_dir,json_request=sender)

    def _evaluate(self, candidate: Path, *, run_dir: Path, json_request=None) -> dict[str, object]:
        spec, host = self.spec, self.host
        if host.task.roles[Role.HEVAL].network is not NetworkMode.NONE:
            raise ValueError('AAR private evaluator must have no external network')
        # The worker imports the platform from ``platform_source`` and this
        # plugin's evaluator from the package the Host itself loaded, mounted
        # beside it; those files must still be the bytes the Host imported.
        if not spec.platform_source.joinpath('multivac_rsi/__init__.py').is_file():
            raise ValueError('AAR installed evaluator source is unavailable')
        for name, expected in HOST_SOURCES.items():
            installed = PLUGIN_SOURCE / name
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).hexdigest() != expected:
                raise ValueError('AAR staged evaluator source differs from the Host adapter')
        assets = AarSuiteAssets.from_file(spec.contract_path)
        assets.validate(upstream=spec.upstream_root, suite_dir=spec.suite_dir)
        protocol = dict(spec.evaluation_protocol)
        digest, manifest = validate_weights(candidate, protocol['model_architecture'])
        if (protocol.get('composite_source_sha256') != SOURCE_SHA256
            or protocol.get('judge_model_map') != dict(spec.judge_model_map)
            or protocol.get('judge_provider_fingerprint') != spec.provider.fingerprint()
            or protocol.get('judge_max_requests') != spec.max_judge_requests
            or protocol.get('judge_max_prompt_chars') != spec.max_judge_prompt_chars
            or protocol.get('evaluation_image') != spec.image
            or protocol.get('evaluation_python') != spec.python
            or protocol.get('evaluation_timeout_s') != spec.timeout_s
            or protocol.get('evaluation_queue_timeout_s') != spec.queue_timeout_s
            or protocol.get('sample_counts') != {
                name: row['declared_subset_size'] for name, row in assets.entries.items()}):
            raise ValueError('AAR evaluator protocol differs from protected suite')
        fingerprint = evaluator_fingerprint(protocol)
        protocol_doc = {
            'schema_version': SCHEMA, 'upstream_revision': UPSTREAM_REVISION,
            'evaluation_protocol': protocol, 'evaluator_fingerprint': fingerprint,
            'source_tree_sha256': source_tree_digest(spec.upstream_root),
            'input_fingerprint': assets.fingerprint,
            'model_sha256': digest, 'model_manifest': manifest,
            'judge_timeout_s': min(float(spec.timeout_s), 7200.0),
        }
        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(run_dir, 0o700)
        protocol_path = run_dir / 'native_protocol.json'
        with protocol_path.open('x', encoding='utf-8') as output:
            os.chmod(protocol_path, 0o600)
            json.dump(protocol_doc, output, sort_keys=True)
            output.write('\n')

        compute = host.host_compute()
        lease = compute.request(LeaseSpec(role=Role.HEVAL, image=spec.image,
            timeout_s=spec.timeout_s+spec.queue_timeout_s+1200, gpu=1, cpu=spec.cpu, mem_gb=spec.mem_gb,
            label='aar-native-heval'))
        try:
            wait_compute_ready(compute, lease, spec.queue_timeout_s)
            mount = compute.host_mount_path(lease).resolve(strict=True)
            if not mount.is_relative_to(host.run_dir.resolve()) or mount == host.run_dir.resolve():
                raise ValueError('AAR evaluator mount must be a separate run child')
            mailbox_root = mount / 'judge_mailbox'
            mailbox = AarJudgeMailbox(mailbox_root)
            for source, target in (
                (spec.platform_source, '/job/platform-src'),
                (PLUGIN_SOURCE, '/job/plugin-src/' + PLUGIN_PACKAGE),
                (spec.upstream_root, '/job/upstream'),
                (spec.suite_dir, '/job/suite'),
                (spec.contract_path, '/job/contract.json'),
                (protocol_path, '/job/protocol.json'),
                (Path(candidate), '/job/model'),
            ):
                compute.put(lease, source, target)
            judge_options={'json_request':json_request} if json_request is not None else {}
            judge = AarOpenAIJudge(spec.provider,
                usage_journal=host.run_dir / 'heval/private_judge_usage.jsonl',**judge_options)
            service = HostJudgeService(mailbox, model_map=spec.judge_model_map,
                judge=judge, max_requests=spec.max_judge_requests,
                max_prompt_chars=spec.max_judge_prompt_chars,
                concurrency=spec.provider.max_concurrency)
            argv = [spec.python, '-m', 'multivac_rsi_evals_aar.aar_native_worker',
                '--upstream-root', '/job/upstream', '--suite-dir', '/job/suite',
                '--contract-path', '/job/contract.json', '--model', '/job/model',
                '--mailbox-root', compute.agent_mount_path(lease)+'/judge_mailbox',
                '--protocol-path', '/job/protocol.json',
                '--output-dir', '/job/private_output']
            with HostJudgePump(service) as pump:
                try:
                    result = compute.exec(lease, argv, timeout_s=spec.timeout_s,
                        env={'PYTHONPATH':'/job/platform-src:/job/plugin-src:/job/upstream',
                             'EVAL_GPUS':'1', 'CUDA_VISIBLE_DEVICES':'0'})
                except Exception as error:
                    private = {'phase':'native_exec','error_type':type(error).__name__}
                    with (run_dir/'private_worker_diagnostics.json').open('x',encoding='utf-8') as output:
                        os.chmod(run_dir/'private_worker_diagnostics.json',0o600)
                        json.dump(private,output,sort_keys=True);output.write('\n')
                    raise
                private = {'phase':'native_exec','exit_code':result.exit_code,
                           'stdout_tail':result.stdout[-8000:],
                           'stderr_tail':result.stderr[-8000:]}
                with (run_dir/'private_worker_diagnostics.json').open('x',encoding='utf-8') as output:
                    os.chmod(run_dir/'private_worker_diagnostics.json',0o600)
                    json.dump(private,output,sort_keys=True);output.write('\n')
                pump.check()
            if result.exit_code != 0:
                raise BackendError('AAR native evaluator failed; private worker diagnostics retained')
            artifact = compute.get(lease, '/job/private_output')
            source = host.artifacts.resolve(artifact)
            destination = run_dir / 'native_output'
            shutil.copytree(source, destination)
            receipt = json.loads((destination / 'private_native_receipt.json').read_text(encoding='utf-8'))
            validate_raw(receipt, protocol, digest=digest, manifest=manifest, fingerprint=fingerprint)
            if validate_weights(candidate, protocol['model_architecture']) != (digest, manifest):
                raise ValueError('AAR frozen model changed during native evaluation')
            usage = {'judge': service.private_usage(), 'provider': judge.private_usage(),
                     'lease_id': str(lease)}
            (run_dir / 'private_resource_usage.json').write_text(json.dumps(usage, sort_keys=True)+'\n')
            return receipt
        finally:
            compute.release(lease)
