"""The name ``vllm-reviewed-context`` resolves to, kept so configurations work.

What this plugin checks never was vLLM's: it reads a receipt for a reviewed
single-sequence OpenAI-compatible chat endpoint. The code moved to
:mod:`multivac_rsi.driver_services.reviewed_bounds` when the managed model service
contract was split from its first implementation, and the neutral entry point
``reviewed-context-bound`` names it there. This module stays because
``multivac_rsi.driver_bounds`` still registers ``vllm-reviewed-context`` at this
path and run configurations select it by that name; new configurations should
select the neutral name instead.
"""
from multivac_rsi.driver_services.reviewed_bounds import (RECEIPT_SCHEMAS, ReviewedContextBound,
                                                     create, input_modalities, unique_object)

#: The name this plugin's class had while the contract and vLLM were one thing.
ReviewedVllmBound = ReviewedContextBound

__all__ = ['RECEIPT_SCHEMAS', 'ReviewedContextBound', 'ReviewedVllmBound', 'create',
           'input_modalities', 'unique_object']
