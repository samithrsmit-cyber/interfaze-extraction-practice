"""Rehearse exact JSON extraction with held-out evaluation and a LoRA adapter."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from jsonschema import Draft202012Validator
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

SYS = "Extract data from the provided document only. Return one JSON object matching the schema with no extra text. Copy exact values and preserve JSON types."

def fixtures(seed, count, split):
    r = random.Random(seed)
    cases = []
    vendors = ["Cedar Office", "Northwind Labs", "Brightline Compute", "Harbor Paper", "Cobalt Works", "Juniper Parts"]
    if split == "heldout":
        vendors = ["Aster Supply", "Maple Components", "Silver Birch Tools", "Orchid Office", "River Mill", "Cloudline Parts"]
    props = {"vendor": {"type":"string"}, "total": {"type":"number"}, "quantity":{"type":"integer"}}
    for i in range(count):
        invoice = r.randint(1000, 9890)
        selected = r.choice([["vendor","total"],["total","quantity"],["vendor","quantity"],["vendor","total","quantity"]])
        target_index = r.randrange(3)
        ids = [invoice+1, invoice+10]
        ids.insert(target_index, invoice)
        lines = []
        for j, inv in enumerate(ids):
            vendor = r.choice(vendors)
            total = round(r.randint(100,80000)/100,2)
            quantity = r.randint(1,28)
            if i % 3 == 0:
                lines.append(f"Invoice INV-{inv} | Vendor: {vendor} | Quantity: {quantity} | Total: USD {total:.2f}")
            elif i % 3 == 1:
                lines.append(f"Supplier {vendor} issued INV-{inv}. Amount due USD {total:.2f} for {quantity} units.")
            else:
                lines.append(f"Record INV-{inv}\nTotal: {total:.2f} USD\nVendor: {vendor}\nItems: {quantity}")
            if j == target_index:
                answer = {"vendor":vendor,"total":total,"quantity":quantity}
        schema={"type":"object","properties":{k:props[k] for k in selected},"required":selected,"additionalProperties":False}
        cases.append({"id":f"{split}-{i}","context":"\n\n".join(lines),
                      "question":f"Find invoice INV-{invoice}; return only {', '.join(selected)}.",
                      "schema":schema,"answer":{k:answer[k] for k in selected}})
    return cases

def messages(ex):
    return [{"role":"system","content":SYS},
            {"role":"user","content":f"Document:\n{ex['context']}\n\nQuestion: {ex['question']}\nJSON schema: {json.dumps(ex['schema'],separators=(',',':'),ensure_ascii=False)}"}]

def inputs(tok, ex, max_len):
    rendered=tok.apply_chat_template(messages(ex), tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids=tok(rendered, add_special_tokens=False).input_ids
    if len(ids)>max_len:
        raise ValueError(f"{ex['id']} prompt longer than {max_len}; never silently truncate")
    return ids

def leaves(x,path=()):
    if isinstance(x, dict) and x:
        return {k:v for a,b in x.items() for k,v in leaves(b,path+(a,)).items()}
    if isinstance(x,list) and x:
        return {k:v for a,b in enumerate(x) for k,v in leaves(b,path+(a,)).items()}
    return {path:x}

def equal(x,y):
    if type(x) in (float,int) and type(y) in (float,int):
        return x==y
    return type(x)==type(y) and x==y

def score(raw,case):
    try:
        val=json.loads(raw.strip(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, TypeError):
        return 0,0,0,len(leaves(case["answer"])),0
    exp=leaves(case["answer"])
    got=leaves(val)
    hit=sum(k in got and equal(got[k],v) for k,v in exp.items())
    exact=got.keys()==exp.keys() and hit==len(exp)
    return 1,int(Draft202012Validator(case["schema"]).is_valid(val)),hit,len(exp),int(exact)

@torch.inference_mode()
def evaluate(model,tok,cases,a,device,stage):
    model.eval()
    rows=[]
    for ex in cases:
        ids=torch.tensor([inputs(tok,ex,a.max_input)],device=device)
        if device.type=="cuda":
            torch.cuda.synchronize()
        t=time.perf_counter()
        out=model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),max_new_tokens=a.max_new,do_sample=False,
                           use_cache=True,pad_token_id=tok.pad_token_id)
        if device.type=="cuda":
            torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        generated=out[0,ids.shape[1]:]
        pred=tok.decode(generated,skip_special_tokens=True)
        valid, schema, hits, total, exact=score(pred,ex)
        rows.append(dict(id=ex["id"],expected=ex["answer"],prediction=pred,prompt_tokens=ids.shape[1],
                         generated_tokens=len(generated),seconds=round(seconds,3),valid_json=valid,
                         schema_valid=schema,field_hits=hits,fields=total,exact=exact))
    summary=dict(cases=len(rows),valid_json=sum(r["valid_json"] for r in rows),
                 schema_valid=sum(r["schema_valid"] for r in rows),field_hits=sum(r["field_hits"] for r in rows),
                 fields=sum(r["fields"] for r in rows),exact=sum(r["exact"] for r in rows),
                 median_seconds=round(statistics.median(r["seconds"] for r in rows),3))
    (a.out/f"{stage}.json").write_text(json.dumps({"summary":summary,"cases":rows},indent=2),encoding="utf-8")
    print(stage,summary,flush=True)
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="HuggingFaceTB/SmolLM2-135M-Instruct")
    p.add_argument("--out",type=Path,default=Path("results"))
    p.add_argument("--public-eval",type=Path)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--train-n",type=int,default=180)
    p.add_argument("--eval-n",type=int,default=12)
    p.add_argument("--max-input",type=int,default=2048)
    p.add_argument("--max-new",type=int,default=64)
    p.add_argument("--threads",type=int,default=5)
    p.add_argument("--qlora",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    set_seed(6038)
    torch.set_num_threads(a.threads)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.qlora and device.type!="cuda":
        raise SystemExit("4-bit QLoRA needs a CUDA GPU on this setup.")
    opts=dict()
    if a.qlora:
        opts.update(device_map={"":0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16))
    tok=AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    if "Qwen3.5" in a.model:
        from transformers import Qwen3_5ForCausalLM
        auto=Qwen3_5ForCausalLM
    else:
        auto=AutoModelForCausalLM
    base=auto.from_pretrained(a.model,**opts)
    if not a.qlora:
        base=base.to(device)
    if hasattr(base,"generation_config"):
        base.generation_config.temperature=None
        base.generation_config.top_p=None
        base.generation_config.top_k=None
    print(f"MODEL {a.model} DEVICE {device}",flush=True)
    cases=fixtures(96823,a.eval_n,"heldout")
    public=json.loads(a.public_eval.read_text()) if a.public_eval else []
    tr=fixtures(11719,a.train_n,"train")
    before=evaluate(base,tok,cases,a,device,"baseline")
    if public:
        evaluate(base,tok,public,a,device,"public_baseline")
    if a.steps<=0:
        return
    if a.qlora:
        base=prepare_model_for_kbit_training(base)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
                                      target_modules=["q_proj","v_proj"],task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-4)
    history=[]
    for step,ex in enumerate(tr[:a.steps],1):
        prompt=inputs(tok,ex,a.max_input)
        answer=tok(json.dumps(ex["answer"],ensure_ascii=False,separators=(',',':')),add_special_tokens=False).input_ids
        ids=torch.tensor([prompt+answer+[tok.eos_token_id]],device=device)
        labels=ids.clone()
        labels[0,:len(prompt)]=-100
        opt.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,labels=labels,use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        history.append(float(loss.detach()))
        if step==1 or step%8==0:
            print(f"step {step} loss {history[-1]:.4f}",flush=True)
    model.save_pretrained(a.out/"adapter",safe_serialization=True)
    tok.save_pretrained(a.out/"adapter")
    after=evaluate(model,tok,cases,a,device,"tuned")
    if public:
        evaluate(model,tok,public,a,device,"public_tuned")
    (a.out/"summary.json").write_text(json.dumps(dict(model=a.model,device=str(device),
        steps=len(history),train_loss=history,baseline=before,tuned=after),indent=2))

if __name__=="__main__":
    main()
