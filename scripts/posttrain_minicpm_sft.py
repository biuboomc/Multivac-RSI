#!/usr/bin/env python3
"""Small fixed MiniCPM post-training recipe for the adapted PostTrain task.

The recipe uses only caller-provided auxiliary JSONL rows. It never reads the
AIME evaluator or AIME2025 data. It starts from the pinned base, applies a
LoRA update, merges it into a full ``final_model`` directory and writes a
provenance receipt.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path


def sha(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def rows(path: Path):
    return data_snapshot(path)[0]


def data_snapshot(path: Path):
    if path is None or not path.is_file():
        raise ValueError('explicit auxiliary JSONL data file required; no built-in samples')
    raw=path.read_bytes()
    examples=[]
    for index,line in enumerate(raw.decode('utf-8').splitlines(),1):
        if not line.strip():continue
        row=json.loads(line)
        if not isinstance(row,dict) or any(not isinstance(row.get(k),str) or not row[k].strip() for k in ('prompt','answer')):
            raise ValueError(f'auxiliary row {index} requires nonempty prompt and answer strings')
        examples.append(row)
    if not examples:raise ValueError('auxiliary dataset must not be empty')
    return examples,hashlib.sha256(raw).hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--model-source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--steps',type=int,default=1);p.add_argument('--max-length',type=int,default=512)
    p.add_argument('--learning-rate',type=float,default=2e-5);p.add_argument('--rank',type=int,default=8)
    p.add_argument('--lora-alpha',type=int,default=16);p.add_argument('--seed',type=int,default=23)
    p.add_argument('--target-modules',default='q_proj,k_proj,v_proj,o_proj');p.add_argument('--lora-dropout',type=float,default=0.05)
    args=p.parse_args(argv)
    if args.steps<1: p.error('steps must be positive')
    if args.max_length<1 or args.rank<1 or args.lora_alpha<1:p.error('length and LoRA parameters must be positive')
    if not math.isfinite(args.learning_rate) or args.learning_rate<=0:p.error('learning rate must be positive and finite')
    if not math.isfinite(args.lora_dropout) or not 0<=args.lora_dropout<1:p.error('LoRA dropout must be finite in [0,1)')
    modules=[m.strip() for m in args.target_modules.split(',') if m.strip()]
    if not modules:p.error('explicit target modules must not be empty')
    try:examples,data_sha256=data_snapshot(args.data)
    except (ValueError,OSError) as exc:p.error(str(exc))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    base=args.model_source.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(base,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(base,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='auto')
    config=LoraConfig(r=args.rank,lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout,bias='none',task_type='CAUSAL_LM',target_modules=modules)
    model=get_peft_model(model,config);model.train();opt=torch.optim.AdamW(model.parameters(),lr=args.learning_rate)
    completed=0
    consumed=[];inputs=hashlib.sha256();losses=[]
    for step in range(args.steps):
        ex=examples[step%len(examples)];text=f"Question: {ex['prompt']}\nAnswer: {ex['answer']}"
        batch=tokenizer(text,return_tensors='pt',truncation=True,max_length=args.max_length).to(model.device)
        inputs.update((json.dumps({k:v.detach().cpu().tolist() for k,v in batch.items()},sort_keys=True,separators=(',',':'))+'\n').encode())
        outp=model(**batch,labels=batch['input_ids'])
        if not torch.isfinite(outp.loss):raise RuntimeError('nonfinite loss; no successful checkpoint')
        outp.loss.backward();opt.step();opt.zero_grad();completed+=1
        consumed.append(step%len(examples));losses.append(float(outp.loss.detach().cpu()))
    merged=model.merge_and_unload();merged.save_pretrained(out,safe_serialization=True);tokenizer.save_pretrained(out)
    receipt={'base_model':str(base),'base_config_sha256':sha(base/'config.json'),'steps_requested':args.steps,'steps_completed':completed,
             'auxiliary_data':str(args.data),'data_sha256':data_sha256,'data_rows':len(examples),
             'optimizer_inputs_sha256':inputs.hexdigest(),'consumed_row_indices':consumed,'losses':losses,
             'learning_rate':args.learning_rate,'rank':args.rank,'lora_alpha':args.lora_alpha,'seed':args.seed,
             'target_modules':modules,'lora_dropout':args.lora_dropout,
             'max_length':args.max_length,'device':str(model.device),'final_model':str(out),
             'provenance_scope':'explicit-input helper receipt; benchmark data exclusion requires an independent task audit'}
    (out/'posttrain_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
