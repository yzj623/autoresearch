"""
One-time prep: build the frozen token frequency table (freq_table.pt).

Scans the first NUM_SHARDS train shards (sorted file order, deterministic)
and counts token frequencies over documents (capped at 10K chars each,
matching prepare.text_iterator). The bottom RARE_QUANTILE of token ids by
frequency is the "rare" set used by the rare_bpb subtask.

Usage: uv run eval/make_freq_table.py
"""

import os
import sys

import torch

from prepare import DATA_DIR, VAL_FILENAME, Tokenizer

NUM_SHARDS = 10
DOC_CAP = 10_000
FROZEN_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "eval")
OUT_PATH = os.path.join(FROZEN_DIR, "freq_table.pt")


def list_train_shards():
    files = sorted(f for f in os.listdir(DATA_DIR)
                   if f.endswith(".parquet") and not f.endswith(".tmp") and f != VAL_FILENAME)
    return files[:NUM_SHARDS]


def main():
    import pyarrow.parquet as pq

    shards = list_train_shards()
    if len(shards) == 0:
        print(f"no training shards found at {DATA_DIR} (run prepare.py first)", file=sys.stderr)
        sys.exit(1)
    print(f"Scanning {len(shards)} shards: {', '.join(shards[:3])} ...")

    tokenizer = Tokenizer.from_directory()
    vocab_size = tokenizer.get_vocab_size()
    counts = torch.zeros(vocab_size, dtype=torch.int64)
    total_tokens = 0

    for shard in shards:
        pf = pq.ParquetFile(os.path.join(DATA_DIR, shard))
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            texts = [t[:DOC_CAP] for t in rg.column("text").to_pylist()]
            for start in range(0, len(texts), 128):
                enc = tokenizer.encode(texts[start:start + 128], num_threads=8)
                for toks in enc:
                    if toks:
                        counts[toks] += 1
                        total_tokens += len(toks)
        print(f"  {shard}: total tokens so far {total_tokens:,}")

    os.makedirs(FROZEN_DIR, exist_ok=True)
    torch.save(counts, OUT_PATH)

    n_rare = int(0.10 * vocab_size)
    rare_ids = torch.argsort(counts, stable=True)[:n_rare]
    zero_count = int((counts == 0).sum().item())
    print(f"Saved {OUT_PATH}")
    print(f"Tokens scanned: {total_tokens:,} | vocab {vocab_size}")
    print(f"Rare set (bottom 10%): {n_rare} token ids | zero-count tokens in scan: {zero_count}")


if __name__ == "__main__":
    main()
