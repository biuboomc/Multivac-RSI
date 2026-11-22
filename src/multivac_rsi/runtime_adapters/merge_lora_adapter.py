"""Merge a LoRA adapter into a copy of its base, inside the lease that serves it.

A serving library that cannot apply a LoRA to some architecture can still serve
the weights that LoRA describes: the base with the adapter merged in. This
script performs that merge in the deployment's own scratch directory and does
nothing else. It writes one output tree, prints one JSON line naming the digest
of what it wrote, and never reaches the run's storage -- it runs inside a lease,
where there is none.

    python3 merge_lora_adapter.py /job/model /job/adapter /job/merged_model

The merged tree is the deployment's, for the life of the deployment. What a
generation of an adapter chain keeps is still the adapter.
"""
import json
import pathlib
import sys

#: Loaders tried in order, because a merged base may be a text model or a
#: multimodal one and the library names those differently. The first class
#: that loads this checkpoint wins; the report says which did.
LOADERS = ('AutoModelForCausalLM', 'AutoModelForImageTextToText',
           'AutoModelForVision2Seq', 'AutoModel')

#: Tried in order as well: a processor covers a multimodal checkpoint's
#: tokenizer, and a text checkpoint has a tokenizer only. A merged tree with
#: neither cannot be served, so finding none is a failure.
COMPANIONS = ('AutoProcessor', 'AutoTokenizer')


def _load(transformers, base):
    """The base model, loaded on the CPU in its own dtype, and the class used."""
    import torch
    errors = []
    for name in LOADERS:
        loader = getattr(transformers, name, None)
        if loader is None:
            continue
        for dtype_keyword in ('dtype', 'torch_dtype'):
            try:
                model = loader.from_pretrained(str(base), trust_remote_code=True,
                                               low_cpu_mem_usage=True,
                                               **{dtype_keyword: torch.bfloat16})
            except TypeError as error:
                errors.append(name + '/' + dtype_keyword + ': ' + repr(error)[:200])
                continue
            except Exception as error:  # the next loader may be the right one
                errors.append(name + ': ' + repr(error)[:200])
                break
            return model, name
    raise SystemExit('no model loader could read the base checkpoint: ' + '; '.join(errors))


def merge(base, adapter, output):
    base, adapter, output = pathlib.Path(base), pathlib.Path(adapter), pathlib.Path(output)
    if not (base / 'config.json').is_file():
        raise SystemExit('the base must be a model directory holding config.json')
    if not (adapter / 'adapter_config.json').is_file():
        raise SystemExit('the adapter must be a PEFT adapter directory')
    if output.exists():
        raise SystemExit('the merged weights directory already exists: ' + str(output))
    import transformers
    from peft import PeftModel

    model, loader = _load(transformers, base)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    merged.save_pretrained(str(output), safe_serialization=True)
    companions = []
    for name in COMPANIONS:
        helper = getattr(transformers, name, None)
        if helper is None:
            continue
        try:
            helper.from_pretrained(str(base), trust_remote_code=True).save_pretrained(str(output))
        except Exception:
            continue
        companions.append(name)
    if not companions:
        raise SystemExit('the merged tree has no tokenizer or processor and cannot be served')
    from multivac_rsi.artifacts import path_identity

    identity = path_identity(output)
    files = sorted(path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file())
    return {'ok': True, 'sha256': identity['sha256'], 'bytes': identity['size_bytes'],
            'files': len(files), 'loader': loader, 'companions': companions,
            'base': str(base), 'adapter': str(adapter), 'merged': str(output)}


if __name__ == '__main__':
    print(json.dumps(merge(*sys.argv[1:4])))
