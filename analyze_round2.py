"""Check saved metrics and summarize what improved or regressed."""
from collections import Counter
import json
from pathlib import Path
from practice import fixtures, score, equal

out=Path("results-round2")
series={}
for split,seed,n in [("original",96823,12),("fresh",538411,24)]:
    series[split]={}
    fixture=fixtures(seed,n,"heldout")
    for run in ("round1","round2"):
        result=json.loads((out/f"{run}_{split}.json").read_text())
        per_field=Counter()
        expected_counts=Counter()
        rows={}
        for c,r in zip(fixture,result["cases"],strict=True):
            assert (c["id"],c["answer"])==(r["id"],r["expected"])
            assert score(r["prediction"],c)==tuple(r[k] for k in ("valid_json","schema_valid","field_hits","fields","exact"))
            try: pred=json.loads(r["prediction"])
            except ValueError: pred={}
            for k,v in c["answer"].items():
                expected_counts[k]+=1
                per_field[k]+=int(isinstance(pred,dict) and k in pred and equal(pred[k],v))
            rows[c["id"]]=r["exact"]
        series[split][run]={"summary":result["summary"],"per_field":{key:[per_field[key],n] for key,n in sorted(expected_counts.items())},"exact_by_id":rows}
    one,two=(series[split][r]["exact_by_id"] for r in ("round1","round2"))
    series[split]["fixed_cases"]=[i for i in one if one[i]<two[i]]
    series[split]["regressed_cases"]=[i for i in one if one[i]>two[i]]
old=json.load(open("results/tuned.json"))
assert all(a["prediction"]==b["prediction"] for a,b in zip(old["cases"],json.loads((out/"round1_original.json").read_text())["cases"],strict=True)), "Round 1 reproduction differs from original run"
(out/"audit.json").write_text(json.dumps(series,indent=2), encoding="utf-8")
for split, s in series.items():
    print(split)
    for run in ("round1","round2"):
        print(run,s[run]["summary"],s[run]["per_field"])
    print("Fixed:",s["fixed_cases"],"Regressed:",s["regressed_cases"])
