"""Compatibility policies for profile-based evaluation, outside the RSI loop.

Modern EvaluationBackend targets own their candidate validation and feedback.
These hooks preserve older profile/scorer contracts without benchmark names
or privacy rules in EvalBroker. Factories are selected from frozen Host config.
"""
from rsiplat.heval import sanitize_task_view


class LegacyEvaluationPolicy:
    requires_weights_scorer=False
    requires_source_scorer=False
    weights_scorer_error='weights submission requires a Host checkpoint scorer'

    def task_view(self,profile):
        return sanitize_task_view(profile).to_dict()

    def project_result(self,payload,*,host_meta=None):
        return payload


class SourceEvaluationPolicy(LegacyEvaluationPolicy):
    requires_source_scorer=True
