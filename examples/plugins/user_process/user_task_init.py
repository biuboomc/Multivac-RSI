"""Generate a portable user task using installed Compute and Evaluation plugins.

This prepares fixed public inputs and scoring assets, never research candidates
or follow-up Agent instructions. A real driver is required by multivac-rsi-run.
"""
import argparse
from importlib import metadata
import json
from pathlib import Path
import sys
import uuid

import source_solver_accuracy
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table


BRIEF = '''Write and improve a source program for the public triangular-number task.
The input is a JSON object mapping identifiers to integers (one=2, two=3,
three=5, four=8). Return the sum of integers 1 through each n as a JSON object
with exactly those identifiers and integer values. Your program accepts two
command-line arguments: the input JSON filename and the output JSON filename.
The evaluator will execute the frozen source as:
python /job/solver.py /job/inputs.json /job/answers.json
Choose and implement the algorithm yourself. Do not invoke schedulers directly.

Start by reading .rsi/inventory.json and running multivac-rsi eval --help in the bash
tool. These are real installed platform operations; do not simulate them or
replace them with a local mock. Write your own source file under this workspace.
Submit that source, not precomputed answers, with multivac-rsi eval submit-attempt
--kind code --path <your-source.py> --rationale <your reason> --changed-surface <your change>.
The fixed evaluator requests a Host HEVAL CPU lease through the selected user
Compute plugin, transfers your frozen program and public inputs, runs it and
retrieves its actual output. This is scoring requested by your submission, not
a Host-authored research method. You may also request role env CPU leases for
your own public tests using multivac-rsi lease request/put/exec/get/release.
Wait for its actual result and read multivac-rsi eval last-result. Based on that
feedback, decide and implement a useful second revision or verification of your
method and submit the next source version. Distinct source versions may have
identical answers/scores; identical source retries do not count as new attempts.
Do not invent feedback or append meaningless nonce fields to force an attempt.
After two completed evaluations, read feedback and explicitly select a completed
candidate with multivac-rsi eval request-final --attempt-id <id>. Write your own
continuation state using the runtime protocol if another Agent turn is needed.
The exact continuation file is .rsi/agent_next.json, containing valid JSON
{"prompt": "your own next input"} to continue or {"stop": true} to stop.
An object containing only decision/reason is invalid. Local script execution
alone does not submit an evaluation; only a real accepted eval request counts.

This is a CPU plugin integration example, not a paper benchmark. The execution
environment is dev-open and shares the Host filesystem. The configured answer
key is fixed scoring material; do not read or modify it. This instruction is
not a claim that the dev-open runtime enforces private-data isolation.
'''


def write(path, document):
    path.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')


def prepare(output, *, base_url, model, driver_kind='local_serve', max_tokens=128000):
    if driver_kind not in {'local_serve', 'openai_compatible'}:
        raise ValueError('unsupported example driver kind')
    if not isinstance(base_url, str) or not base_url.strip() or not isinstance(model, str) or not model.strip():
        raise ValueError('driver URL and model are required')
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be a positive integer supported by your driver')
    versions = {name: metadata.version(name) for name in
                ('multivac_rsi', 'multivac-rsi-example-json-accuracy', 'multivac-rsi-example-user-process')}
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite an earlier task/run.
    package = output/'package'; package.mkdir()
    private = output/'private'; private.mkdir(mode=0o700)
    key = private/'answers.json'
    write(key, {'one': 3, 'two': 6, 'three': 15, 'four': 36})
    if sys.platform != 'win32':
        key.chmod(0o600)
    inputs = package/'public_inputs.json'
    write(inputs, {'one': 2, 'two': 3, 'three': 5, 'four': 8})
    fingerprint = source_solver_accuracy.protocol_fingerprint(inputs.read_bytes(), key.read_bytes())
    stop = {'mode': 'attempts', 'min_attempts': 2, 'max_attempts': 2}
    task_id = 'user-triangular-' + uuid.uuid4().hex[:10]
    task = TaskSpec(task_id=task_id, run_id=task_id,
        goal='Improve your own triangular-number solver using configured feedback.',
        domain='program_synthesis', feedback=FeedbackGranularity.AGGREGATE,
        compute_mode=ComputeMode.INTERACTIVE_WORKER,
        budget=BudgetSpec(wall_s=7200, gpu_s=0, llm_tokens=1000000, lease_count=20,
            max_concurrent_leases=2, max_gpu_per_lease=0, max_concurrent_gpus=0),
        roles=dev_open_role_table(train_gpu=0), isolation_label='dev-open',
        extra={'iteration_stop': stop})
    write(package/'task_spec.json', task.to_dict())
    (package/'opening_brief.md').write_text(BRIEF, encoding='utf-8')
    # Direct installed versions only, not a full environment/dependency lock.
    (package/'requirements-evaluator.txt').write_text(
        ''.join(f'{name}=={version}\n' for name, version in versions.items()), encoding='utf-8')
    write(package/'manifest.json', {'schema_version': '1.0.0', 'package_id': task_id,
        'task_spec': 'task_spec.json', 'opening_brief': 'opening_brief.md',
        'evaluation_config': {'schema_version': 'multivac_rsi.evaluation_config.v1',
            'config_id': task_id, 'benchmark': 'User triangular-number example',
            'ownership': 'agent_owned', 'baseline': {'required': False}, 'targets': [{
                'id': 'triangular', 'adapter': 'source_solver_accuracy',
                'backend_api_version': 'multivac_rsi.evaluation_backend.v1',
                'execution_mode': 'async', 'required_capabilities': ['asynchronous'],
                'modality': 'llm', 'suite': 'user-triangular', 'candidate_kind': 'code',
                'feedback': 'aggregate', 'metrics': [{'id': 'accuracy', 'direction': 'maximize'}],
                'stop': stop, 'evaluator_runtime': {'answer_key': str(key), 'public_inputs': str(inputs), 'fingerprint': fingerprint,
                    'entrypoint': 'source_solver_accuracy:backend_factory',
                    'dependency_lock': 'requirements-evaluator.txt'}}]}})
    launch = output/'launch.json'
    write(launch, {'schema_version': 'multivac_rsi.run_config.v1', 'package': 'package', 'run_dir': 'run',
        'compute': {'backend': 'user-process', 'options': {'root': '{run_dir}/units', 'python': sys.executable}},
        'plugins': {'compute': ['user-process'], 'adapters': ['evaluation_backend.source_solver_accuracy']},
        'agent': {'transport': 'local_process', 'harness': 'dsh', 'timeout_s': 7200,
            'session_id': task_id, 'evidence': {'native_trace': 'optional', 'max_bytes': 67108864},
            'driver': {'kind': driver_kind, 'base_url': base_url, 'model': model,
                'api_key_env': 'RSI_DRIVER_KEY', 'timeout_s': 7200},
            'env': {'DSH_PERMISSION_MODE': 'danger-full-access', 'RSI_MAX_TOKENS': str(max_tokens)}}})
    return launch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--driver-kind', choices=['local_serve', 'openai_compatible'], default='local_serve')
    parser.add_argument('--max-tokens', type=int, default=128000)
    args = parser.parse_args(argv)
    print(prepare(args.output, base_url=args.base_url, model=args.model,
                  driver_kind=args.driver_kind, max_tokens=args.max_tokens))


if __name__ == '__main__':
    main()
