"""Select a small deterministic public SOB text test slice. Never use it for training."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer
from practice import inputs

def parsed(x):
    return json.loads(x) if isinstance(x,str) else x

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="Qwen/Qwen3.5-9B")
    p.add_argument("--n",type=int,default=50)
    p.add_argument("--max-input",type=int,default=2048)
    p.add_argument("--out",type=Path,default=Path("sob_text_test_slice.json"))
    a=p.parse_args()
    tok=AutoTokenizer.from_pretrained(a.model)
    ds=load_dataset("interfaze-ai/sob","default",split="test",streaming=True).shuffle(seed=2120,buffer_size=500)
    cases=[]
    source_ids=set()
    for row in ds:
        src=row.get("source_id") or row["record_id"]
        if src in source_ids:
            continue
        case={"id":row["record_id"],"context":row["context"],"question":row["question"],
              "schema":parsed(row["json_schema"]),
              "answer":parsed(row.get("validated_output") or row["ground_truth"])}
        try:
            inputs(tok,case,a.max_input)
        except ValueError:
            continue
        cases.append(case)
        source_ids.add(src)
        if len(cases)==a.n:
            break
    if len(cases)!=a.n:
        raise RuntimeError(f"Only found {len(cases)} eligible cases")
    a.out.write_text(json.dumps(cases,indent=2,ensure_ascii=False),encoding="utf-8")
    print(f"{len(cases)} public SOB text test records; no training use.")
if __name__=="__main__":
    main()
