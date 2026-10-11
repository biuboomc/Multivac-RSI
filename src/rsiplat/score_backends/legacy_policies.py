"""Historical profile bindings owned by bundled task adapters.

This compatibility catalog preserves frozen runs. New evaluation plugins use
EvaluationBackend and own their validation/projection rather than adding task
branches to the common policy resolver.
"""
from rsiplat.legacy_eval_policy import SourceEvaluationPolicy
from rsiplat.score_backends.rsibench_gpqa_projection import GpqaLegacyEvaluationPolicy


def builtin_policy_factories():
    return {
        'rsibench_gpqa_heval': lambda profile: GpqaLegacyEvaluationPolicy(),
        'ai4ai_dpo': lambda profile: SourceEvaluationPolicy(),
        'godel_host_eval': lambda profile: SourceEvaluationPolicy(),
        'godel_solver': lambda profile: SourceEvaluationPolicy(),
    }
