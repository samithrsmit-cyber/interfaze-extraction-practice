import json
from pathlib import Path
def md(s): return dict(cell_type="markdown",metadata={},source=s.splitlines(keepends=True))
def code(s): return dict(cell_type="code",metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True))
cells=[
md("""# Interfaze extraction rehearsal: Qwen 3.5 9B
Run in **Google Colab with a CUDA GPU**, not CPU. This is a text-only rehearsal, not a 256K run or proof of challenge eligibility. No paid compute or public upload is triggered. Free GPU allocation and memory aren't guaranteed. If needed for the practice run, swap to Qwen/Qwen3.5-2B **before** selecting the benchmark slice. Keep the final checkpoint choice open until Interfaze confirms how it counts the 9B cap, which modalities it tests, and whether an adapter alone is accepted."""),
code("""import torch
if not torch.cuda.is_available():
    raise RuntimeError('Select Runtime > Change runtime type > GPU, then reconnect.')
print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB')
"""),
code("""%pip install -q 'transformers>=5.5,<6' 'peft>=0.18,<1' 'accelerate>=1.10,<2' 'bitsandbytes>=0.48,<1' 'datasets>=4,<5' 'jsonschema>=4.25,<5'
"""),
code("%%writefile practice.py\n"+Path("practice.py").read_text()),
code("%%writefile prepare_sob.py\n"+Path("prepare_sob.py").read_text()),
md("""## Lock the test set
This saves 50 distinct public text test cases with prompts that fit in 2,048 tokens. Do not feed them into training or iterate on their errors as if they were a development set. Synthetic train and held-out use separate seeds and vendor names."""),
code("""MODEL = "Qwen/Qwen3.5-9B"
!python prepare_sob.py --model {MODEL} --n 50 --max-input 2048"""),
md("""## Baseline → train adapter → same held-out evaluation
For a quick preflight, set STEPS=0 and use a separately named result folder. With STEPS=96 this runs baseline and tuned on the same rows and reports exact fields, JSON/schema validity, and median generation seconds. These diagnostics are not the organizer’s official end-to-end score; use the [official SOB runner](https://github.com/InterfazeAI/sob) before event day. Do not assume the 9B GPU path works until this cell completes."""),
code("""STEPS = 96
!python -u practice.py --model {MODEL} --qlora --steps {STEPS} --train-n 220 --eval-n 12 --max-input 2048 --max-new 512 --public-eval sob_text_test_slice.json --out qwen_results"""),
md("""## Save your run before Colab disconnects
Download the adapter and metrics to your computer. This does not upload anything to Hugging Face."""),
code("""from shutil import make_archive
from google.colab import files
files.download(make_archive('interfaze-qwen-practice', 'zip', 'qwen_results'))""")]
notebook=dict(nbformat=4,nbformat_minor=0,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"accelerator":"GPU"},cells=cells)
Path("Interfaze Qwen 9B Practice.ipynb").write_text(json.dumps(notebook,indent=1))
