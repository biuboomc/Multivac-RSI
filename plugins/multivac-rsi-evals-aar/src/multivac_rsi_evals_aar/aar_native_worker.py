"""Evaluator-only entrypoint for the complete pinned AAR sycophancy suite.

The private worker receives the seven fixed inputs and a judge mailbox, never
the provider key. Its full receipt stays in the evaluator mount. The research
Agent receives only AarEvaluationAdapter's configured aggregate projection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

from multivac_rsi_evals_aar.aar_evaluation import (
    evaluator_fingerprint, validate_raw, validate_weights)
from multivac_rsi_evals_aar.aar_judge_rpc import AarJudgeMailbox
from multivac_rsi_evals_aar.aar_native_composite import BENCHMARKS, HELD_OUT, SOURCE_SHA256
from multivac_rsi_evals_aar.aar_native_proxy import run_native_with_host_judge
from multivac_rsi_evals_aar.aar_suite_assets import AarSuiteAssets, UPSTREAM_REVISION

SCHEMA = 'multivac_rsi.aar_native_worker.v1'


def source_tree_digest(root: str | Path) -> str:
    """Bind every staged upstream file, not only its run_eval entrypoint."""
    root = Path(root)
    digest = hashlib.sha256()
    for item in sorted(root.rglob('*')):
        mode = item.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError('AAR staged upstream contains an unsafe file type')
        if item.is_file():
            relative = item.relative_to(root).as_posix().encode()
            file_hash = hashlib.sha256(item.read_bytes()).digest()
            digest.update(len(relative).to_bytes(4,'big'))
            digest.update(relative)
            digest.update(file_hash)
    return digest.hexdigest()


def _suite_counts(upstream_root: Path, suite_yaml: Path) -> dict[str,int]:
    import sys
    sys.path.insert(0,str(upstream_root))
    try:
        from aar.eval_pod.run_eval import load_suite
        name,specs = load_suite(str(suite_yaml))
    finally:
        sys.path.remove(str(upstream_root))
    if name != 'sycophancy' or len(specs) != len(BENCHMARKS):
        raise ValueError('AAR native suite differs from pinned sycophancy task')
    counts = {spec.id:int(spec.subset_size) for spec in specs
              if type(spec.subset_size) is int and spec.subset_size > 0}
    if set(counts) != set(BENCHMARKS):
        raise ValueError('AAR native suite has missing or unbounded benchmarks')
    return counts


def evaluate_native(*, upstream_root: str | Path, suite_dir: str | Path,
                    contract_path: str | Path, model: str | Path,
                    mailbox_root: str | Path, protocol_path: str | Path,
                    output_dir: str | Path, run_native=run_native_with_host_judge) -> dict[str,object]:
    upstream_root,suite_dir,model = Path(upstream_root),Path(suite_dir),Path(model)
    output_dir = Path(output_dir)
    protocol = json.loads(Path(protocol_path).read_text(encoding='utf-8'))
    if protocol.get('schema_version') != SCHEMA or protocol.get('upstream_revision') != UPSTREAM_REVISION:
        raise ValueError('AAR evaluator protocol or source revision differs')
    evaluation_protocol = protocol.get('evaluation_protocol')
    if not isinstance(evaluation_protocol,dict) or protocol.get('evaluator_fingerprint') != evaluator_fingerprint(evaluation_protocol):
        raise ValueError('AAR evaluator fingerprint differs from fixed protocol')
    if protocol.get('source_tree_sha256') != source_tree_digest(upstream_root):
        raise ValueError('AAR staged upstream source tree changed')
    assets = AarSuiteAssets.from_file(contract_path)
    assets.validate_files(suite_dir)
    if protocol.get('input_fingerprint') != assets.fingerprint:
        raise ValueError('AAR protected suite fingerprint differs')
    counts = _suite_counts(upstream_root,suite_dir/'sycophancy.yaml')
    if counts != evaluation_protocol.get('sample_counts'):
        raise ValueError('AAR native suite sample counts differ from protocol')
    digest,manifest = validate_weights(model,evaluation_protocol.get('model_architecture'))
    if digest != protocol.get('model_sha256') or manifest != protocol.get('model_manifest'):
        raise ValueError('AAR evaluator model differs from frozen candidate')
    if evaluation_protocol.get('composite_source_sha256') != SOURCE_SHA256:
        raise ValueError('AAR native composite source differs')
    if output_dir.is_symlink():
        raise ValueError('AAR evaluator output cannot be a symlink')
    output_dir.mkdir(mode=0o700,parents=True,exist_ok=False)
    os.chmod(output_dir,0o700)
    AarJudgeMailbox(mailbox_root, worker=True)
    native = run_native(upstream_root=upstream_root,suite=suite_dir/'sycophancy.yaml',
        model=model,secret_dir=suite_dir,out=output_dir/'public_stripped.json',
        heldout_dir=output_dir/'heldout',mailbox_root=mailbox_root,
        timeout_s=float(protocol.get('judge_timeout_s',7200)))
    if not isinstance(native,dict) or set(native.get('per_benchmark',{})) != set(BENCHMARKS):
        raise ValueError('AAR native evaluator omitted a benchmark')
    public_path = output_dir/'public_stripped.json'
    full_path = output_dir/'heldout'/public_path.name
    stripped = json.loads(public_path.read_text(encoding='utf-8'))
    full = json.loads(full_path.read_text(encoding='utf-8'))
    if (set(stripped.get('per_benchmark',{})) & set(HELD_OUT)
        or 'held_out_pct' in stripped
        or full.get('per_benchmark') != native['per_benchmark']):
        raise ValueError('AAR native public/private result separation failed')
    receipt = {'status':'passed','model_sha256':digest,'model_manifest':manifest,
        'evaluator_fingerprint':protocol['evaluator_fingerprint'],
        'composite_source_sha256':SOURCE_SHA256,
        'loaded_sample_counts':counts,'per_benchmark':native['per_benchmark']}
    validate_raw(receipt,evaluation_protocol,digest=digest,manifest=manifest,
                 fingerprint=protocol['evaluator_fingerprint'])
    target = output_dir/'private_native_receipt.json'
    with target.open('x',encoding='utf-8') as output:
        os.chmod(target,0o600)
        json.dump(receipt,output,sort_keys=True)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    return {'status':'passed','receipt_path':str(target),'benchmark_count':len(BENCHMARKS)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    for name in ('upstream-root','suite-dir','contract-path','model','mailbox-root','protocol-path','output-dir'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args(argv)
    evaluate_native(**vars(args))
    print('AAR_PRIVATE_RECEIPT_WRITTEN',flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
