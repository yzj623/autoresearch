"""
One-time prep: build the frozen hard-set (hard_set.pt).

Runs the baseline model artifact over every validation document, computes
per-document bits-per-byte, and freezes the top HARD_FRAC of documents by
bpb as the hard set used by the hard_bpb subtask.

Usage: uv run eval/make_hard_set.py <baseline_checkpoint_path>
"""

import math
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "grading"))

import torch
import torch.nn.functional as F

from prepare import MAX_SEQ_LEN, Tokenizer, get_token_bytes
from grade import load_artifact, load_val_docs, tokenize_docs, load_token_cache, save_token_cache

HARD_FRAC = 0.10
EVAL_BATCH = 16
FROZEN_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "eval")
OUT_PATH = os.path.join(FROZEN_DIR, "hard_set.pt")


def main():
    if len(sys.argv) != 2:
        print("usage: uv run scripts/make_hard_set.py <baseline_checkpoint_path>", file=sys.stderr)
        sys.exit(1)
    checkpoint_path = sys.argv[1]

    model, _ = load_artifact(checkpoint_path)
    device = torch.device("cuda:0")
    model = model.to(device).eval()

    tokenizer = Tokenizer.from_directory()
    token_bytes = get_token_bytes()
    docs = load_val_docs()
    cache = load_token_cache()

    doc_nats = torch.zeros(len(docs), device=device)
    doc_bytes = torch.zeros(len(docs), dtype=torch.int64, device=device)
    rows = []

    def flush():
        nonlocal rows
        if not rows:
            return
        xs, ys, ds = zip(*rows)
        rows = []
        x = torch.tensor(xs, dtype=torch.long).to(device)
        y = torch.tensor(ys, dtype=torch.long).to(device)
        d = torch.tensor(ds, dtype=torch.long).to(device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
        nats = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                               y.view(-1), reduction="none")
        nb = token_bytes.to(device)[y.view(-1)]
        sel = nb > 0
        df = d.view(-1)[sel]
        doc_nats.index_add_(0, df, nats[sel])
        doc_bytes.index_add_(0, df, nb[sel].long())

    cap = MAX_SEQ_LEN + 1
    doc_indices = list(range(len(docs)))
    row, row_docs = [], []
    for i in range(0, len(docs), 64):
        batch = doc_indices[i:i + 64]
        toks_batch = tokenize_docs(tokenizer, docs, batch, cache)
        for toks, di in zip(toks_batch, batch):
            t = toks.tolist()
            while t:
                space = cap - len(row)
                take, t = t[:space], t[space:]
                row.extend(take)
                row_docs.extend([di] * len(take))
                if len(row) == cap:
                    rows.append((row[:-1], row[1:], row_docs[1:]))
                    if len(rows) >= EVAL_BATCH:
                        flush()
                    row, row_docs = [], []
        if i % 8192 == 0:
            print(f"  docs processed: {min(i + 64, len(docs))} / {len(docs)}", flush=True)
    flush()
    save_token_cache(cache)

    doc_nats = doc_nats.cpu()
    doc_bytes = doc_bytes.cpu()
    with torch.no_grad():
        valid = doc_bytes > 0
        doc_bpb = torch.full((len(docs),), float("inf"))
        doc_bpb[valid] = doc_nats[valid] / (math.log(2) * doc_bytes[valid])

    n_hard = int(HARD_FRAC * len(docs))
    order = torch.argsort(doc_bpb, descending=True, stable=True)
    hard_set = order[:n_hard].tolist()

    os.makedirs(FROZEN_DIR, exist_ok=True)
    torch.save(hard_set, OUT_PATH)

    overall_bpb = doc_nats[valid].sum().item() / (math.log(2) * doc_bytes[valid].sum().item())
    hard_bpb = doc_nats[hard_set].sum().item() / (math.log(2) * doc_bytes[hard_set].sum().item())
    print(f"Saved {OUT_PATH}")
    print(f"Docs: {len(docs)} | hard set: {n_hard} (top {HARD_FRAC:.0%} by baseline bpb)")
    print(f"Overall bpb: {overall_bpb:.4f} | hard-set bpb: {hard_bpb:.4f}")


if __name__ == "__main__":
    main()
