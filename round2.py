"""Second CPU extraction run. Never train on either evaluation split."""
import argparse
import json
import random
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from practice import fixtures, inputs, evaluate

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
OUT = Path("results-round2")

def training_data(count):
    examples = fixtures(923560, count, "train")
    rng = random.Random(4528)
    # Compositional names: exact spans, not a short list the model can memorize.
    first = ["Aspen", "Oak", "Copper", "Blue", "Ember", "Iron", "Hawthorn", "Amber",
             "Lumen", "Willow", "Golden", "Stone", "Red", "Elm", "Ivory", "Quartz"]
    second = ["Industries", "Stationery", "Logistics", "Precision", "Labs", "Retail",
              "Hardware", "Machines", "Group", "Textiles", "Trading", "Supply"]
    old = ["Cedar Office","Northwind Labs","Brightline Compute","Harbor Paper","Cobalt Works","Juniper Parts"]
    for ix, case in enumerate(examples):
        matching = rng.sample(first, len(old))
        for i, name in enumerate(old):
            new = matching[i] + " " + rng.choice(second)
            case["context"] = case["context"].replace(name, new)
            if case["answer"].get("vendor") == name:
                case["answer"]["vendor"] = new
        if ix % 5 == 0:
            # Shorter examples teach verbatim typed copying before harder row selection.
            target = case["question"].split(";")[0].split()[-1]
            case["context"] = next(block for block in case["context"].split("\n\n") if target in block)
        yield case

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=192)
    parser.add_argument("--threads",type=int,default=6)
    parser.add_argument("--max-new",type=int,default=64)
    parser.add_argument("--max-input",type=int,default=2048)
    a=parser.parse_args()
    a.out=OUT
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(a.threads)
    set_seed(6038)
    device=torch.device("cpu")
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    base.generation_config.temperature=None
    base.generation_config.top_p=None
    base.generation_config.top_k=None
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,
                         target_modules="all-linear",task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=4e-4)
    history=[]
    for step, ex in enumerate(training_data(a.steps),1):
        prompt=inputs(tok,ex,a.max_input)
        answer=tok(json.dumps(ex["answer"],ensure_ascii=False,separators=(",",":")),add_special_tokens=False).input_ids
        ids=torch.tensor([prompt+answer+[tok.eos_token_id]],device=device)
        labels=ids.clone()
        labels[0,:len(prompt)]=-100
        opt.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,labels=labels,use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step()
        history.append(float(loss.detach()))
        if step==1 or step%16==0: print(f"Step {step}: {history[-1]:.4f}",flush=True)
    model.save_pretrained(OUT/"adapter",safe_serialization=True)
    tok.save_pretrained(OUT/"adapter")
    # These seeds and contents never appear in training.
    original=fixtures(96823,12,"heldout")
    fresh=fixtures(538411,24,"heldout")
    assert not set((c["context"],c["question"]) for c in training_data(a.steps)) & set((c["context"],c["question"]) for c in original+fresh)
    del model
    # Independent reloads from disk ensure we score the saved weights.
    comparison={"model":MODEL,"device":"cpu","steps":a.steps,"train_loss":history,
                "original":{},"fresh":{}}
    for stage,path,loaded in [("round1","results/adapter",False),("round2",OUT/"adapter",True)]:
        b=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
        for name in ("temperature","top_p","top_k"): setattr(b.generation_config,name,None)
        m=PeftModel.from_pretrained(b,path)
        comparison["original"][stage]=evaluate(m,tok,original,a,device,f"{stage}_original")
        comparison["fresh"][stage]=evaluate(m,tok,fresh,a,device,f"{stage}_fresh")
        del m,b
    (OUT/"comparison.json").write_text(json.dumps(comparison,indent=2))
if __name__=="__main__":
    main()
