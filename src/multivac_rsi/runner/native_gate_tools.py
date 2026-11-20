"""Optional native Harness advertisement of existing Agent Gate operations."""
import hashlib
import json
from pathlib import Path, PurePosixPath


def evaluation_operations(submission_fields=None):
    fields=['rationale','changed_surface'] if submission_fields is None else submission_fields
    if (not isinstance(fields,(list,tuple)) or any(not isinstance(f,str) or not f.strip() for f in fields)
            or len(set(fields))!=len(fields) or set(fields)&{'op','gate_token','async','answers'}):
        raise ValueError('invalid native submission field configuration')
    aid = {'type': 'string', 'description': 'Attempt identifier returned by submission.'}
    rows = [
        ('task_view', 'Read the configured evaluation task and submission requirements.', {}, []),
        ('status', 'Read aggregate iteration status.', {}, []),
        ('submit_reference', 'Request the configured baseline/reference evaluation.', {}, []),
        ('submit_attempt', 'Submit your frozen candidate for configured evaluation; do not supply your own score.',
         {'kind': {'type': 'string', 'description': 'Candidate kind required by task_view.'},
          'rationale': {'type': 'string', 'minLength': 1,
                        'description': 'Your own reason for this candidate, based on feedback when revising.'},
          'changed_surface': {'type': 'string', 'minLength': 1,
                              'description': 'Research surface actually changed under task permissions and Monitor rules, e.g. weights, harness, train_script, data, solver, solution, prompt, skill, config.'},
          'path': {'type': 'string', 'description': 'Candidate path relative to submission workspace.'},
          'answers': {'type': 'object', 'additionalProperties': True},
          'async': {'type': 'boolean'}}, ['kind', 'rationale', 'changed_surface']),
        ('attempt_status', 'Observe an existing evaluation attempt.', {'attempt_id': aid}, ['attempt_id']),
        ('wait', 'Wait on an existing attempt; a wait timeout does not mean evaluation failed.',
         {'attempt_id': aid, 'timeout_s': {'type': 'number', 'minimum': 0, 'maximum': 7200}}, ['attempt_id']),
        ('cancel', 'Cancel an existing evaluation if the configured backend supports it.', {'attempt_id': aid}, ['attempt_id']),
        ('last_result', 'Read permitted completed aggregate feedback before deciding the next research step.', {}, []),
        ('request_final', 'Choose a completed eligible candidate as your final result, or keep an evaluated '
         'reference (e.g. the base model) when no candidate beats it. Give exactly one of attempt_id or reference_id.',
         {'attempt_id': aid, 'reference_id': {'type': 'string', 'description': 'Evaluated reference to keep.'}}, []),
    ]
    submit=next(row for row in rows if row[0]=='submit_attempt')
    properties=submit[2]
    for field in fields:
        properties.setdefault(field,{'type':'string','minLength':1,'description':'Agent-authored metadata required by this task configuration.'})
    rows=[(suffix,description,properties, list(dict.fromkeys(['kind',*fields])))
          if suffix=='submit_attempt' else (suffix,description,props,required)
          for suffix,description,props,required in rows]
    return [{'name': 'rsi_eval_'+suffix, 'op': 'eval.'+suffix, 'description': description,
             'parameters': {'type': 'object', 'properties': properties,
                            'required': required, 'additionalProperties': True}}
            for suffix, description, properties, required in rows]


def native_gate_patch(profile, mode, endpoint, *, submission_fields=None):
    if mode == 'none':
        return None
    if mode != 'evaluation':
        raise ValueError('native Gate tools must select none or evaluation')
    unix_path = endpoint[7:] if isinstance(endpoint, str) and endpoint.startswith('unix://') else endpoint
    if (not isinstance(unix_path, str) or not unix_path.startswith('/') or unix_path.startswith('//')
        or unix_path == '/' or '..' in PurePosixPath(unix_path).parts
        or any(char in unix_path for char in ('\\', '\0', '\n', '\r'))):
        raise ValueError('native Gate tools require the worker Unix relay')
    module = Path(__file__).with_name('native_gate_tools.mjs').resolve(strict=True)
    identity = hashlib.sha256(module.read_bytes()).hexdigest()
    rows = [{'insert': [{'id': 'multivac-rsi-gate-tools', 'name': str(module),
             'config': {'operations': evaluation_operations(submission_fields), 'module_sha256': identity}}]}]
    data = (json.dumps(rows, sort_keys=True)+'\n').encode()
    directory = Path(profile)/'runtime_patches'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/('native-gate-'+hashlib.sha256(data).hexdigest()[:16]+'.json')
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError('native Gate tool configuration changed during the session')
    return path


def evaluation_tool_guide(submission_fields=None):
    """Transport instructions only; no task, method or continuation decisions."""
    operations=evaluation_operations(submission_fields)
    names=', '.join(row['name'] for row in operations)
    return ('Tool interface: native evaluation functions are '+names+'. '
            'Use their advertised JSON argument schemas. `multivac-rsi` is a shell CLI, '
            'not a native function name; run CLI examples through the bash tool. '
            'Tool-not-found for an invented function name does not establish that the CLI is unavailable.\n')
