"""Execution success and usable text are different evidence, including EOS-only output."""
import importlib.util
from pathlib import Path

path = Path(__file__).parents[1] / 'examples/minimal_agent_loop/collect_evidence.py'
spec = importlib.util.spec_from_file_location('pilot_evidence', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_completed_inference_does_not_hide_eos_only_outputs():
    state = {'job_id':'probe','state':'completed','model_id':'training/job',
             'predictions':{'model_sha256':'a'*64,'predictions':[
                 {'id':'eos','outputs':[{'text':'','tokens':1}]},
                 {'id':'answer','outputs':[{'text':'2','tokens':2}]},
             ]}}
    result = module.inference_summary(state)
    assert result['state']=='completed' and result['model_sha256']=='a'*64
    assert result['prediction_count']==2 and result['output_count']==2
    assert result['nonempty_text_output_count']==1 and result['generated_tokens']==3
    assert 'answer' not in str(result) and 'text' not in result


def test_failed_inference_has_no_invented_predictions():
    result = module.inference_summary({'job_id':'failed','state':'failed'})
    assert result['state']=='failed' and 'prediction_count' not in result
