"""Reproduce the unmodified-base results on the fresh 24-item split."""
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from practice import evaluate, fixtures
from round2 import MODEL, REVISION


def main():
    torch.set_num_threads(6)
    device = torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    for name in ("temperature", "top_p", "top_k"):
        setattr(base.generation_config, name, None)
    out = Path("results-round2")
    out.mkdir(exist_ok=True)
    evaluate(base, tok, fixtures(538411, 24, "heldout"),
             SimpleNamespace(max_new=64, max_input=2048, out=out), device, "base_fresh")


if __name__ == "__main__":
    main()
