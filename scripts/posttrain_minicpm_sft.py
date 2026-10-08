#!/usr/bin/env python3
"""Small fixed MiniCPM post-training recipe for the adapted PostTrain task.

The recipe uses only caller-provided auxiliary JSONL rows. It never reads the
AIME evaluator or AIME2025 data. It starts from the pinned base, applies a
LoRA update, merges it into a full ``final_model`` directory and writes a
provenance receipt.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model


def sha(path: Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def rows(path: Path):
    if path is not None and path.is_file():
        return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
    return [
        {"prompt":"What is 2+2?", "answer":"4"},
        {"prompt":"What is 3+5?", "answer":"8"},
        {"prompt":"Compute 7*6.", "answer":"42"},
        {"prompt":"What is 9-4?", "answer":"5"},
    ]


def main():
    p=argparse.ArgumentParser();p.add_argument('--model-source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--steps',type=int,default=1);p.add_argument('--max-length',type=int,default=512);args=p.parse_args()
    if args.steps<1: p.error('steps must be positive')
    base=args.model_source.resolve(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(base,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(base,trust_remote_code=True,torch_dtype=torch.bfloat16,device_map='auto')
    config=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj'])
    model=get_peft_model(model,config);model.train();opt=torch.optim.AdamW(model.parameters(),lr=2e-5)
    examples=rows(args.data)[:max(1,args.steps)]
    completed=0
    for step in range(args.steps):
        ex=examples[step%len(examples)];text=f"Question: {ex['prompt']}\nAnswer: {ex['answer']}"
        batch=tokenizer(text,return_tensors='pt',truncation=True,max_length=args.max_length).to(model.device)
        outp=model(**batch,labels=batch['input_ids']);outp.loss.backward();opt.step();opt.zero_grad();completed+=1
    merged=model.merge_and_unload();merged.save_pretrained(out,safe_serialization=True);tokenizer.save_pretrained(out)
    receipt={'task_id':'posttrainbench-aime2025','base_model':str(base),'base_config_sha256':sha(base/'config.json'),'steps_requested':args.steps,'steps_completed':completed,'auxiliary_data':str(args.data) if args.data else 'built-in arithmetic smoke','aime2025_data_used':False,'final_model':str(out)}
    (out/'posttrain_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':main()
