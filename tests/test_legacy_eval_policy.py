"""Named profile compatibility policies, not benchmark decisions in the loop."""
from dataclasses import replace
import json

import pytest

from rsiplat.eval_backends import register_legacy_evaluation_policy
from rsiplat.eval_broker import EvalBroker,EvalBrokerError
from rsiplat.eval_contract import load_eval_profile
from rsiplat.legacy_eval_policy import LegacyEvaluationPolicy
from test_eval_broker_gate import _multi_profile


def test_custom_policy_selected_by_frozen_config_without_kernel_changes(tmp_path,monkeypatch):
    monkeypatch.setattr('rsiplat.eval_backends._PLUGIN_POLICIES',{})
    class Policy(LegacyEvaluationPolicy):
        requires_weights_scorer=True
        weights_scorer_error='custom checkpoint evaluator required'
        def task_view(self,profile):return {'profile_id':profile.profile_id,'custom_policy':True}
        def project_result(self,payload,*,host_meta=None):
            return {**payload,'profile_id':'custom-policy-projection'}
    register_legacy_evaluation_policy('custom-checkpoint',lambda profile:Policy())
    profile=load_eval_profile(_multi_profile(tmp_path))
    profile=replace(profile,raw={**profile.raw,'legacy_evaluation_policy':'custom-checkpoint'})
    root=tmp_path/'workspace';root.mkdir()
    (root/'candidate.json').write_text(json.dumps({'policy':'agree'}))
    broker=EvalBroker.open(profile,workroot=root,run_dir=tmp_path/'heval')
    try:
        assert broker.task_view()['custom_policy'] is True
        with pytest.raises(EvalBrokerError,match='custom checkpoint evaluator required'):
            broker.submit_attempt({'kind':'weights','path':'candidate.json'})
        calls=[]
        broker.weights_scorer=lambda path,profile:(calls.append(path) or {})
        broker.submit_attempt({'kind':'weights','path':'candidate.json','rationale':'contract fixture'})
        assert len(calls)==1
        assert broker.last_result()['profile_id']=='custom-policy-projection'
    finally:broker.close()


def test_unregistered_explicit_policy_rejected_before_accepting_candidates(tmp_path):
    profile=load_eval_profile(_multi_profile(tmp_path))
    profile=replace(profile,raw={**profile.raw,'legacy_evaluation_policy':'missing-operator-plugin'})
    with pytest.raises(ValueError,match='not registered'):
        EvalBroker.open(profile,workroot=tmp_path/'work',run_dir=tmp_path/'heval')
