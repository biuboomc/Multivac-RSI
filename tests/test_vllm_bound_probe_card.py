"""Where the bound is read from when a LoRA card states none.

The managed vLLM service verifies the context bound twice: once from the
model listing before it binds the Driver, and once inside the deployment,
through the request-bound probe. Both used to read ``max_model_len`` off the
card the Agent requests -- and when that card is a LoRA module, this build
sets the field to null, because the bound belongs to the weights the adapter
is applied to. The first reading cost run v02lora-chain-20261117a its gen1,
and the second, fixed here, cost v02lora-chain-20261117c's gen1: the server
was up and serving base plus adapter correctly in both.

The listings below are as that server returned them.
"""
import importlib.util
from pathlib import Path

import pytest

import multivac_rsi_serving_builtin as serving_builtin

SPEC = importlib.util.spec_from_file_location(
    'multivac_rsi_vllm_bound_probe_under_test',
    Path(serving_builtin.__file__).with_name('vllm_bound_probe.py'))
probe_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe_module)

#: What the deployment really served for gen1: the base model's card, and the
#: adapter as a card of its own whose parent is the base.
SERVED = [
    {'id': 'minicpm-driver-base', 'max_model_len': 131072, 'root': '/job/model', 'parent': None},
    {'id': 'minicpm-driver', 'max_model_len': None, 'root': '/job/adapter',
     'parent': 'minicpm-driver-base'},
]


def test_a_lora_card_takes_the_bound_of_the_weights_it_names():
    stated, row = probe_module.stated_context(SERVED, 'minicpm-driver')
    assert stated == 131072
    assert row['id'] == 'minicpm-driver-base', 'the bound is read from the card that states it'


def test_a_card_that_states_its_own_bound_is_read_as_it_stands():
    stated, row = probe_module.stated_context(SERVED, 'minicpm-driver-base')
    assert (stated, row['id']) == (131072, 'minicpm-driver-base')
    own = [{'id': 'a', 'max_model_len': 4096, 'parent': 'b'},
           {'id': 'b', 'max_model_len': 131072, 'parent': None}]
    assert probe_module.stated_context(own, 'a') == (4096, own[0])


@pytest.mark.parametrize('rows, model', [
    ([{'id': 'a', 'max_model_len': None, 'parent': None}], 'a'),
    ([{'id': 'a', 'max_model_len': None, 'parent': 'missing'}], 'a'),
    ([{'id': 'a', 'max_model_len': None, 'parent': 'b'},
      {'id': 'b', 'max_model_len': None, 'parent': 'a'}], 'a'),
])
def test_a_listing_that_states_no_bound_anywhere_yields_none(rows, model):
    """Including a cycle: the probe refuses such a service, it does not hang."""
    stated, _row = probe_module.stated_context(rows, model)
    assert stated is None
