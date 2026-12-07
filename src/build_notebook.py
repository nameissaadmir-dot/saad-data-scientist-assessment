"""Generates notebooks/finetune.ipynb (Parts B and C: QLoRA fine-tune + inference).
Run: python src/build_notebook.py"""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# Fine-tune Qwen2.5-1.5B-Instruct with QLoRA (Parts B and C)

Runs on a free **Colab T4** or **Kaggle T4/P100** GPU (Runtime -> Change runtime type -> T4 GPU).

What it does:
1. loads the cleaned, chat-formatted `data/train.jsonl` and `data/val.jsonl` produced by `src/clean.py`
2. trains a QLoRA adapter with a fixed seed, logging train/validation loss, GPU, memory and time
3. runs the **base** model and the **fine-tuned** model on all 200 items of `data/test.jsonl`
   with the same prompt and greedy decoding, and saves raw outputs to `predictions.jsonl`

`test.jsonl` is only read in the inference section, after training has finished. It is never used for training,
early stopping or choosing hyperparameters.

**Getting the files in.** The setup cell asks you to upload 4 files from the project folder:
`data/train.jsonl`, `data/val.jsonl` (made by `src/clean.py`), `data/test.jsonl` and `src/gold.py`
(used for the quick score at the end). You can select all 4 in one upload dialog.
""")

code("""
!pip -q install "transformers>=4.45,<5" "peft>=0.13" "bitsandbytes>=0.44" "accelerate>=0.34" matplotlib
""")

code("""
import json, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

REPO_URL = ""   # optional: "https://github.com/nameissaadmir-dot/saad-data-scientist-assessment.git" once the code is pushed
if Path("/content").exists():            # Colab
    WORK = Path("/content/work")
elif Path("/kaggle/working").exists():   # Kaggle
    WORK = Path("/kaggle/working/work")
else:                                    # local Jupyter, run from notebooks/
    WORK = Path.cwd().parent

if REPO_URL and not (WORK / "data").exists():
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(WORK)], check=True)
DATA, OUT = WORK / "data", WORK / "outputs"
DATA.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WORK / "src"))

# Upload the 4 files when asked: train.jsonl, val.jsonl (made by src/clean.py), test.jsonl and src/gold.py.
# .jsonl files go to work/data/, gold.py to work/src/. Files already there are not asked for again.
(WORK / "src").mkdir(parents=True, exist_ok=True)
NEEDED = {"train.jsonl": DATA, "val.jsonl": DATA, "test.jsonl": DATA, "gold.py": WORK / "src"}
missing = [f for f, d in NEEDED.items() if not (d / f).exists()]
if missing:
    print("Please upload:", missing)
    from google.colab import files       # on Kaggle: add them as a dataset and copy them to these folders instead
    for name, content in files.upload().items():
        base = Path(name).name.split(" (")[0]          # Colab renames repeats to "x (1).jsonl"
        if base in NEEDED:
            (NEEDED[base] / base).write_bytes(content)
for f, d in NEEDED.items():
    assert (d / f).exists(), f"missing {d / f}"
print("files ready in", WORK)

SEED = 42
HP = dict(
    base_model="Qwen/Qwen2.5-1.5B-Instruct",
    quantization="4-bit NF4, double quant, fp16 compute (QLoRA)",
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    learning_rate=2e-4, lr_scheduler="cosine", warmup_ratio=0.03, weight_decay=0.0,
    per_device_train_batch_size=8, gradient_accumulation_steps=2,   # effective batch 16
    num_train_epochs=2, max_seq_length=512, max_grad_norm=1.0,
    optimizer="paged_adamw_8bit", precision="fp16", gradient_checkpointing=True,
    loss="assistant tokens only (prompt tokens masked with -100)",
    eval_every_steps=10, seed=SEED,
    gen_max_new_tokens=256, gen_decoding="greedy", gen_batch_size=16,
)

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
set_seed(SEED)

assert torch.cuda.is_available(), "Switch the runtime to a GPU"
GPU = torch.cuda.get_device_name(0)
print("GPU:", GPU, "| torch", torch.__version__)
""")

md("## 1. Data and chat template")

code("""
from transformers import AutoTokenizer

def load(p): return [json.loads(l) for l in open(p)]
train_rows, val_rows = load(DATA / "train.jsonl"), load(DATA / "val.jsonl")
print(len(train_rows), "train /", len(val_rows), "val")

tok = AutoTokenizer.from_pretrained(HP["base_model"])
tok.padding_side = "right"

# The pre-rendered text in train.jsonl must equal the model's own chat template.
mismatch = sum(tok.apply_chat_template(r["messages"], tokenize=False) != r["text"] for r in train_rows + val_rows)
if mismatch:   # should not happen; if it does, trust the tokenizer's template
    print(f"WARNING: {mismatch} rows differ from the tokenizer template, re-rendering them")
    for r in train_rows + val_rows:
        r["text"] = tok.apply_chat_template(r["messages"], tokenize=False)
else:
    print("chat template check passed: all", len(train_rows) + len(val_rows), "rows match")
print(train_rows[0]["text"])
""")

code("""
def encode(row):
    \"\"\"Prompt tokens get label -100 so the loss is computed on the answer only.\"\"\"
    prompt = tok.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    assert row["text"].startswith(prompt), row["id"]
    answer = row["text"][len(prompt):]            # answer + end-of-turn token(s), exactly as the template renders them
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[: HP["max_seq_length"]]
    labels = ([-100] * len(p_ids) + a_ids)[: HP["max_seq_length"]]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

train_ds = [encode(r) for r in train_rows]
val_ds = [encode(r) for r in val_rows]
lens = [len(x["input_ids"]) for x in train_ds + val_ds]
print(f"tokens per example: min {min(lens)}, mean {np.mean(lens):.0f}, max {max(lens)} "
      f"(max_seq_length {HP['max_seq_length']}, nothing truncated: {max(lens) <= HP['max_seq_length']})")
""")

md("## 2. Model, LoRA and training")

code("""
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(HP["base_model"], quantization_config=bnb,
                                             torch_dtype=torch.float16, device_map={"": 0})
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=HP["lora_r"], lora_alpha=HP["lora_alpha"],
                                         lora_dropout=HP["lora_dropout"], bias="none", task_type="CAUSAL_LM",
                                         target_modules=HP["lora_target_modules"]))
model.print_trainable_parameters()
""")

code("""
args = TrainingArguments(
    output_dir=str(OUT / "checkpoints"),
    per_device_train_batch_size=HP["per_device_train_batch_size"],
    gradient_accumulation_steps=HP["gradient_accumulation_steps"],
    per_device_eval_batch_size=16,
    num_train_epochs=HP["num_train_epochs"],
    learning_rate=HP["learning_rate"], lr_scheduler_type=HP["lr_scheduler"],
    warmup_ratio=HP["warmup_ratio"], weight_decay=HP["weight_decay"], max_grad_norm=HP["max_grad_norm"],
    optim=HP["optimizer"], fp16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=HP["eval_every_steps"], eval_strategy="steps", eval_steps=HP["eval_every_steps"],
    save_strategy="no", report_to="none", seed=SEED, data_seed=SEED,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

torch.cuda.reset_peak_memory_stats()
initial_eval = trainer.evaluate()                 # validation loss before any training (step 0)
t0 = time.time()
train_result = trainer.train()
train_seconds = time.time() - t0
peak_mem_gb = torch.cuda.max_memory_allocated() / 1024**3
print(f"training time {train_seconds/60:.1f} min | peak GPU memory {peak_mem_gb:.2f} GB | GPU {GPU}")
model.save_pretrained(OUT / "adapter")
""")

code("""
import matplotlib.pyplot as plt

hist = trainer.state.log_history
tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
va = [(0, initial_eval["eval_loss"])] + [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
steps_per_epoch = trainer.state.max_steps / HP["num_train_epochs"]

plt.figure(figsize=(7, 4))
plt.plot(*zip(*tr), label="train loss", marker="o", ms=3)
plt.plot(*zip(*va), label="validation loss", marker="s", ms=3)
for e in range(1, HP["num_train_epochs"]):
    plt.axvline(e * steps_per_epoch, color="grey", ls=":", lw=1)
plt.xlabel("optimizer step"); plt.ylabel("cross-entropy (answer tokens)"); plt.yscale("log")
plt.title("Qwen2.5-1.5B-Instruct QLoRA"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(OUT / "loss_curve.png", dpi=150); plt.show()

import transformers, peft, bitsandbytes, accelerate
training_log = dict(
    hyperparameters=HP, gpu=GPU, peak_gpu_memory_gb=round(peak_mem_gb, 2),
    training_time_min=round(train_seconds / 60, 2), total_steps=trainer.state.max_steps,
    train_examples=len(train_ds), val_examples=len(val_ds),
    final_train_loss=tr[-1][1], final_val_loss=va[-1][1], initial_val_loss=va[0][1],
    train_loss_history=tr, val_loss_history=va,
    versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                  bitsandbytes=bitsandbytes.__version__, accelerate=accelerate.__version__),
)
json.dump(training_log, open(OUT / "training_log.json", "w"), indent=2)
print(json.dumps({k: v for k, v in training_log.items() if "history" not in k}, indent=2))
""")

md("""
## 3. Inference on test.jsonl: base vs fine-tuned

Both models get exactly the same prompt (same system prompt + instruction, Qwen chat template) and greedy decoding.
"Base" is the same 4-bit model with the LoRA adapter switched off, so the adapter is the only difference.
Outputs are saved raw, without any post-processing.
""")

code("""
test_rows = load(DATA / "test.jsonl")
SYSTEM_PROMPT = train_rows[0]["messages"][0]["content"]
prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": r["instruction"]}],
                                   tokenize=False, add_generation_prompt=True) for r in test_rows]

model.eval()
model.gradient_checkpointing_disable()
model.config.use_cache = True
tok.padding_side = "left"

@torch.no_grad()
def generate(prompts, bs=HP["gen_batch_size"]):
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=HP["gen_max_new_tokens"], do_sample=False,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

t0 = time.time()
with model.disable_adapter():
    base_out = generate(prompts)
ft_out = generate(prompts)
print(f"inference time {(time.time() - t0)/60:.1f} min")

with open(WORK / "predictions.jsonl", "w") as f:
    for r, b, ft in zip(test_rows, base_out, ft_out):
        f.write(json.dumps({"id": r["id"], "base": b, "finetuned": ft}, ensure_ascii=False) + "\\n")
print("wrote", WORK / "predictions.jsonl")
""")

code("""
# Quick look at the scores (full report: python src/eval.py, run locally or here)
from gold import is_correct
for name, outs in (("base", base_out), ("finetuned", ft_out)):
    per = {}
    for r, o in zip(test_rows, outs):
        per.setdefault(r["task"], []).append(is_correct(r["task"], o, r["reference"]))
    print(name.ljust(10), {t: f"{sum(v)}/{len(v)}" for t, v in per.items()},
          f"overall {sum(sum(v) for v in per.values())}/{len(test_rows)}")
""")

code("""
# Download the results (Colab). Copy predictions.jsonl, outputs/loss_curve.png and outputs/training_log.json into the repo.
for p in [WORK / "predictions.jsonl", OUT / "loss_curve.png", OUT / "training_log.json"]:
    print(p, p.exists())
try:
    from google.colab import files
    for p in [WORK / "predictions.jsonl", OUT / "loss_curve.png", OUT / "training_log.json"]:
        files.download(str(p))
except ImportError:
    pass
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent.parent / "notebooks" / "finetune.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
