"""
Autoresearch pretraining script (baseline). Single-GPU, step-based.

The model definition lives in model_def.py (self-contained) so that
train.py can copy it into the model artifact and grade.py can rebuild
the model without importing this file.

Usage: uv run train.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import gc
import importlib.util
import json
import math
import shutil
import sys
import time

import torch
import torch.nn.functional as F

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_CODE_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "eval"))
from prepare import MAX_SEQ_LEN, Tokenizer, make_dataloader
from model_def import build_model

ARTIFACT_DIR = os.path.join(_REPO_ROOT, "model_artifact")
VAL_CURVE_PATH = os.path.join(_REPO_ROOT, "val_curve.jsonl")

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

TOTAL_STEPS = 27312        # ~8 epochs of the 4-shard train set (223.7M tokens / 65,536 per step)
DEVICE_BATCH_SIZE = 32     # per-device batch size (rows)
TRAIN_SHARDS = 4           # training streams only the first N train shards

DEPTH = 8                  # number of transformer layers
N_EMBD = 512               # embedding dimension
N_HEAD = 8                 # number of attention heads

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
WARMUP_STEPS = 500
FINAL_LR_FRAC = 0.1
GRAD_CLIP = 1.0

SEED = 42

# Validation monitoring (training-time signal; official grading is grade.py)
VAL_EVERY = 500            # run a val check every N steps
VAL_BATCH = 16
VAL_STEPS = 64             # 16 * 2048 * 64 = 2M tokens per val check

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.set_float32_matmul_precision("high")
device = torch.device("cuda")
autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

t_start = time.time()
tokenizer = Tokenizer.from_directory()
vocab_size = tokenizer.get_vocab_size()
print(f"Vocab size: {vocab_size:,}")

build_kwargs = dict(vocab_size=vocab_size, block_size=MAX_SEQ_LEN,
                    n_layer=DEPTH, n_head=N_HEAD, n_embd=N_EMBD)
model = build_model(**build_kwargs).to(device)
num_params = sum(p.numel() for p in model.parameters())
print(f"Model: {DEPTH} layers, {N_EMBD} dim, {num_params:,} params")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                              betas=BETAS, weight_decay=WEIGHT_DECAY)

tokens_per_step = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
print(f"Tokens per step: {tokens_per_step:,} | Total tokens: {tokens_per_step * TOTAL_STEPS:,}")

train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train",
                               train_shards=TRAIN_SHARDS)
x, y, epoch = next(train_loader)

# ---------------------------------------------------------------------------
# LR schedule (based on step progress)
# ---------------------------------------------------------------------------

def get_lr(step):
    if step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS
    p = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    return LEARNING_RATE * (FINAL_LR_FRAC + 0.5 * (1 - FINAL_LR_FRAC) * (1 + math.cos(math.pi * p)))

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

val_loader = make_dataloader(tokenizer, VAL_BATCH, MAX_SEQ_LEN, "val")

def evaluate_val():
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for _ in range(VAL_STEPS):
            x, y, _ = next(val_loader)
            with autocast_ctx:
                loss = model(x, y)
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
    model.train()
    return total_loss / total_tokens

best_val_loss = float("inf")
best_step = -1
best_state = None

print("Training...")
t_last = time.time()
for step in range(TOTAL_STEPS):
    for group in optimizer.param_groups:
        group["lr"] = get_lr(step)

    with autocast_ctx:
        loss = model(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    x, y, epoch = next(train_loader)

    loss_f = loss.item()
    if math.isnan(loss_f) or loss_f > 100:
        print("FAIL")
        exit(1)

    if step == 0:
        gc.collect()
    if step % 10 == 0 or step == TOTAL_STEPS - 1:
        now = time.time()
        print(f"step {step:04d}/{TOTAL_STEPS} | loss {loss_f:.4f} | lr {get_lr(step):.2e} | tok/s {int(tokens_per_step / max(now - t_last, 1e-9))}", flush=True)
        t_last = now

    if step > 0 and (step % VAL_EVERY == 0 or step == TOTAL_STEPS - 1):
        val_loss = evaluate_val()
        with open(VAL_CURVE_PATH, "a") as f:
            f.write(json.dumps({"step": step, "val_loss": val_loss, "train_loss": loss_f}) + "\n")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  val @ step {step}: {val_loss:.4f} (best {best_val_loss:.4f} @ {best_step})", flush=True)

# ---------------------------------------------------------------------------
# Save model artifact (best validation point)
# ---------------------------------------------------------------------------

if best_state is not None and best_step < TOTAL_STEPS - 1:
    model.load_state_dict(best_state)
    print(f"Restored best val state @ step {best_step} (val_loss {best_val_loss:.4f})")

os.makedirs(ARTIFACT_DIR, exist_ok=True)
shutil.copy(os.path.join(_CODE_DIR, "model_def.py"), os.path.join(ARTIFACT_DIR, "model.py"))
torch.save(model.state_dict(), os.path.join(ARTIFACT_DIR, "weights.pt"))

meta = dict(
    train_steps=TOTAL_STEPS,
    total_tokens=tokens_per_step * TOTAL_STEPS,
    num_params=num_params,
    train_seconds=round(time.time() - t_start, 1),
    peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1048576, 1),
    best_val_step=best_step,
    best_val_loss=best_val_loss,
)
with open(os.path.join(ARTIFACT_DIR, "config.json"), "w") as f:
    json.dump(dict(build_kwargs=build_kwargs, meta=meta), f, indent=2)

# Self-check: rebuild the artifact and verify the eval interface works
spec = importlib.util.spec_from_file_location("artifact_model", os.path.join(ARTIFACT_DIR, "model.py"))
artifact_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifact_mod)
artifact_model = artifact_mod.build_model(**build_kwargs).to(device)
artifact_model.load_state_dict(torch.load(os.path.join(ARTIFACT_DIR, "weights.pt"), map_location="cpu"))
artifact_model.eval()
with torch.no_grad(), autocast_ctx:
    probe = torch.randint(0, vocab_size, (2, MAX_SEQ_LEN), device=device)
    logits = artifact_model(probe).float()
assert logits.shape == (2, MAX_SEQ_LEN, vocab_size), f"unexpected logits shape {logits.shape}"
assert torch.isfinite(logits).all(), "non-finite logits in artifact"
print(f"Artifact OK: {ARTIFACT_DIR}/ (logits {tuple(logits.shape)}, params {num_params:,})")

print("---")
print(f"total_seconds:    {time.time() - t_start:.1f}")
