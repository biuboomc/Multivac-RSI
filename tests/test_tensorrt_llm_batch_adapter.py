"""Unit and protocol contract tests for TensorrtLlmBatchAdapter (library stubbed)."""
import json
import subprocess
import sys

import pytest

from multivac_rsi.candidate import Candidate, CandidateKind
from multivac_rsi.inference_runtime import inference_adapter_from_config
from multivac_rsi_inferencers_builtin import tensorrt_llm as mod
from test_configured_training import prepared  # noqa: F401  (fixture)


TRTLLM_STUB = '''import os
from pathlib import Path
from types import SimpleNamespace


class SamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)


class LLM:
    def __init__(self, model, trust_remote_code=False, **kwargs):
        assert Path(model).is_dir()
        assert trust_remote_code is False
        assert os.environ.get('OMPI_MCA_pml') == 'ob1'
        assert os.environ.get('OMPI_MCA_btl') == 'self,vader,tcp'
        self.model = model
        self.kwargs = dict(kwargs)
        self.closed = False

    def generate(self, prompts, sampling_params, use_tqdm=False):
        n = sampling_params.kwargs.get('n', 1)
        limit = sampling_params.kwargs['max_tokens']
        out = []
        for prompt in prompts:
            p_ids = [len(w) for w in prompt.split()]
            outputs = [
                SimpleNamespace(
                    text=f'trt:{prompt}:s{i}',
                    token_ids=list(range(min(limit, 2))),
                    finish_reason='stop',
                )
                for i in range(n)
            ]
            out.append(SimpleNamespace(prompt=prompt, prompt_token_ids=p_ids, outputs=outputs))
        return out

    def shutdown(self):
        self.closed = True
'''

TRANSFORMERS_STUB = '''class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path, trust_remote_code=False):
        assert trust_remote_code is False
        return cls()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return f"<chat thinking={kwargs.get('enable_thinking')}>{messages[0]['content']}</chat>"
'''


@pytest.fixture
def trt_batch(prepared, tmp_path):  # noqa: F811
    host, _, refs, _ = prepared
    package = tmp_path / 'trt-fixture'
    (package / 'tensorrt_llm').mkdir(parents=True)
    (package / 'tensorrt_llm/__init__.py').write_text(TRTLLM_STUB, encoding='utf-8')
    (package / 'transformers').mkdir()
    (package / 'transformers/__init__.py').write_text(TRANSFORMERS_STUB, encoding='utf-8')
    info = package / 'tensorrt_llm-1.3.0.dist-info'
    info.mkdir()
    (info / 'METADATA').write_text('Metadata-Version: 2.1\nName: tensorrt_llm\nVersion: 1.3.0\n', encoding='utf-8')

    config = {
        'adapter': 'tensorrt_llm',
        'version': '1.3.0',
        'python': sys.executable,
        'lease': {'image': 'gpu-label', 'gpu': 1, 'cpu': 4, 'mem_gb': 64, 'timeout_s': 600},
        'engine_args': {'tensor_parallel_size': 1},
        'env': {'PYTHONPATH': str(package)},
        'sampling': {'temperature': 0.7, 'max_tokens': 4, 'n': 2},
        'chat': {'template_kwargs': {'enable_thinking': False}},
        'required_input_types': ['text'],
    }
    candidate = Candidate.new(CandidateKind.WEIGHTS, [refs['model']])
    items = host.artifacts.add_text(
        json.dumps({'items': [{'id': 'one', 'prompt': 'hello there'},
                              {'id': 'two', 'prompt': 'world'}]}),
        'items.json',
    )
    return host, candidate, items, config, package


def test_tensorrt_llm_worker_executes_under_main_and_validates_outputs(trt_batch, tmp_path):
    host, candidate, items, config, package = trt_batch
    adapter = inference_adapter_from_config(config)
    assert adapter.env['OMPI_MCA_pml'] == 'ob1'
    assert adapter.env['OMPI_MCA_btl'] == 'self,vader,tcp'
    assert adapter.env['TLLM_WORKER_USE_SINGLE_PROCESS'] == '1'
    worker_cfg, _ = adapter.validate_inputs(candidate, items, artifacts=host.artifacts)
    script = tmp_path / 'tensorrt_llm_batch.py'
    script.write_text(
        'import json\nCONFIG=json.loads(' + repr(json.dumps(worker_cfg)) + ')\n' + mod._WORKER,
        encoding='utf-8',
    )
    out_dir = tmp_path / 'out'
    proc = subprocess.run(
        [sys.executable, str(script),
         '--candidate', str(host.artifacts.resolve(candidate.artifacts[0])),
         '--items', str(host.artifacts.resolve(items)),
         '--out', str(out_dir)],
        env={'PYTHONPATH': str(package)},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out_ref = host.artifacts.add_path(out_dir)
    from types import SimpleNamespace
    fake_result = SimpleNamespace(ok=True, outputs=out_ref)
    adapter.validate_result(fake_result, candidate, items, artifacts=host.artifacts)
    projected = adapter.project_outputs(fake_result, artifacts=host.artifacts)
    assert projected['schema_version'] == 'multivac_rsi.tensorrt_llm_batch.v1'
    assert projected['model_sha256'] == candidate.artifacts[0].sha256
    assert projected['dependency_versions'] == {'tensorrt_llm': '1.3.0'}
    assert [row['id'] for row in projected['predictions']] == ['one', 'two']
    assert len(projected['predictions'][0]['outputs']) == 2
    assert 'thinking=False' in projected['predictions'][0]['outputs'][0]['text']


def test_tensorrt_llm_config_validation_refuses_bad_settings(trt_batch):
    _, _, _, config, _ = trt_batch
    with pytest.raises(ValueError, match='at least 1 GPU'):
        inference_adapter_from_config({**config, 'lease': {**config['lease'], 'gpu': 0}})
    with pytest.raises(ValueError, match='cannot override'):
        inference_adapter_from_config({**config, 'engine_args': {'model': '/other'}})
    with pytest.raises(ValueError, match='cannot override'):
        inference_adapter_from_config({**config, 'engine_args': {'trust_remote_code': True}})
    with pytest.raises(ValueError, match='tensor_parallel_size'):
        inference_adapter_from_config({**config, 'engine_args': {'tensor_parallel_size': 2}})
    with pytest.raises(ValueError, match='temperature above 0'):
        inference_adapter_from_config({**config, 'sampling': {'max_tokens': 4, 'n': 2, 'temperature': 0.0}})
    with pytest.raises(ValueError, match='version declarations conflict'):
        inference_adapter_from_config({**config, 'dependencies': {'tensorrt_llm': '0.9.0'}})
