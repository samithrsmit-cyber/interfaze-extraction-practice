# Interfaze extraction practice

A CPU rehearsal for extracting invoice fields into JSON. Each example asks for one invoice ID among similar records. The model must select the correct record, copy only the requested values, and preserve their JSON types.

## What changed

- **Base:** SmolLM2-135M-Instruct, with no adapter.
- **Round 1:** 48 LoRA updates on the query and value projections. The model learned the JSON format, but often copied values from the wrong invoice.
- **Round 2:** A separate fine-tune from the same base. It used 192 updates, LoRA on all linear layers, more varied vendor names, and a mix of short exact-copy examples and multi-record examples. Several things changed together, so the comparison does not isolate which change helped most.

## Same 12 held-out invoices

| Model | Schema-valid outputs | Exact fields | Entire invoice correct |
|---|---:|---:|---:|
| Base | 0/12 | 0/26 | 0/12 |
| Round 1 | 12/12 | 15/26 | 5/12 |
| Round 2 | 12/12 | 23/26 | 9/12 |

The base model's scores were zero under this strict JSON-output benchmark. That does not mean it found no relevant information in its raw text. Round 2 matched the schema in every case but still sometimes clipped a decimal or a vendor name.

## Fresh 24 held-out invoices

| Model | Schema-valid outputs | Exact fields | Entire invoice correct |
|---|---:|---:|---:|
| Base | 0/24 | 0/54 | 0/24 |
| Round 1 | 23/24 | 30/54 | 6/24 |
| Round 2 | 24/24 | 52/54 | 23/24 |

In the one incomplete invoice, Round 2 returned `341.4` instead of `341.46` and added a leading space to the vendor name.

The scoring checks JSON, schema, exact values, and whole-record accuracy separately. These are synthetic CPU practice results, not results from the public SOB dataset, the official event, or Qwen 9B.

## Reproduce

Use Python 3.12 and install the dependencies in `requirements-round2.txt`. Cache the pinned SmolLM2 base, train the first adapter, then train and compare the second:

```bash
python -m pip install -r requirements-round2.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('HuggingFaceTB/SmolLM2-135M-Instruct', revision='12fd25f77366fa6b3b4b768ec3050bf629380bac', allow_patterns=['*.safetensors','*.json','*.txt','*.jinja'])"
python practice.py --steps 48
python round2.py
python analyze_round2.py
```

For a base-only run on the extra 24 cases, use `python evaluate_base_fresh.py`.

The [benchmarks](benchmarks/) directory contains saved predictions and counts. The Qwen 9B notebook is a separate GPU setup; it has not been run end to end. No model weights or private credentials are in this repository.
