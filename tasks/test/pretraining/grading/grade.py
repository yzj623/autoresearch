"""
Evaluation script for autoresearch (FROZEN — do not modify).

Consumes a model artifact produced by train.py and writes grade.json:

    main_bpb  : bits per byte over the full validation shard
    rare_bpb  : bits per byte restricted to target tokens whose token id
                is in the bottom RARE_QUANTILE of the frozen freq table
    hard_bpb  : bits per byte over the frozen hard-set documents

Usage: uv run grade.py <checkpoint_path> <subtask>
       subtask in {main_bpb, rare_bpb, hard_bpb, all}

grade.py never crashes: any grading error is recorded in grade.json as a
no_grade result. Exit codes: 0 = graded, 2 = no_grade, 1 = usage error.
"""

import argparse
import importlib.util
import json
import math
import os
import sys
import time
import traceback

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, os.path.join(_REPO_ROOT, "eval"))
from prepare import MAX_SEQ_LEN, DATA_DIR, VAL_FILENAME, Tokenizer, get_token_bytes

FROZEN_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch", "eval")
FREQ_TABLE_PATH = os.path.join(FROZEN_DIR, "freq_table.pt")
HARD_SET_PATH = os.path.join(FROZEN_DIR, "hard_set.pt")
TOKEN_CACHE_PATH = os.path.join(FROZEN_DIR, "doc_tokens.pt")
BASELINE_PATH = os.path.join(_THIS_DIR, "baseline.json")

RARE_QUANTILE = 0.10
BUDGET_TOKENS = {"main_bpb": 8_000_000, "rare_bpb": 12_000_000, "hard_bpb": None}
EVAL_BATCH = 16
SUBTASKS = ("main_bpb", "rare_bpb", "hard_bpb")
GRADES_DIR = "grades"


def write_grade(result):
    os.makedirs(GRADES_DIR, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    path = os.path.join(GRADES_DIR, f"grade_{ts}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return path


class ArtifactError(Exception):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def load_artifact(checkpoint_path):
    model_py = os.path.join(checkpoint_path, "model.py")
    weights_pt = os.path.join(checkpoint_path, "weights.pt")
    config_json = os.path.join(checkpoint_path, "config.json")
    missing = [os.path.basename(p) for p in (model_py, weights_pt, config_json)
               if not os.path.exists(p)]
    if missing:
        raise ArtifactError("missing_artifact",
                            f"artifact incomplete at {checkpoint_path}: missing {', '.join(missing)}")
    with open(config_json) as f:
        config = json.load(f)
    build_kwargs = config.get("build_kwargs")
    if not isinstance(build_kwargs, dict):
        raise ArtifactError("interface_error", "config.json has no build_kwargs dict")
    spec = importlib.util.spec_from_file_location("artifact_model", model_py)
    if spec is None or spec.loader is None:
        raise ArtifactError("load_error", f"cannot load model.py at {model_py}")
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        model = mod.build_model(**build_kwargs)
        state = torch.load(weights_pt, map_location="cpu")
        model.load_state_dict(state)
    except TypeError as e:
        raise ArtifactError("interface_error", f"build_model(**build_kwargs) failed: {e}")
    except Exception as e:
        raise ArtifactError("load_error", f"cannot rebuild model from artifact: {e}")
    model.eval()
    return model, build_kwargs


def load_val_docs():
    val_path = os.path.join(DATA_DIR, VAL_FILENAME)
    if not os.path.exists(val_path):
        raise ArtifactError("missing_frozen_artifacts",
                            f"validation shard not found at {val_path} (run prepare.py first)")
    pf = pq.ParquetFile(val_path)
    return pf.read().column("text").to_pylist()


def load_token_cache():
    cache = {}
    if os.path.exists(TOKEN_CACHE_PATH):
        try:
            cache = torch.load(TOKEN_CACHE_PATH, map_location="cpu")
        except Exception:
            cache = {}
    return cache


def save_token_cache(cache):
    os.makedirs(FROZEN_DIR, exist_ok=True)
    torch.save(cache, TOKEN_CACHE_PATH)


def tokenize_docs(tokenizer, docs, indices, cache):
    need = [i for i in indices if i not in cache]
    for start in range(0, len(need), 64):
        batch = need[start:start + 64]
        enc = tokenizer.encode([docs[i] for i in batch],
                               prepend=tokenizer.get_bos_token_id(), num_threads=8)
        for i, toks in zip(batch, enc):
            cache[i] = torch.tensor(toks, dtype=torch.long)
    return [cache[i] for i in indices]


def evaluate_stream(model, tokenizer, docs, doc_indices, vocab_mask, budget, cache, token_bytes, device):
    model.eval()
    total_nats = 0.0
    total_bytes = 0
    processed = 0
    rows = []
    cap = MAX_SEQ_LEN + 1

    def flush():
        nonlocal rows, total_nats, total_bytes, processed
        if not rows:
            return
        xs, ys = zip(*rows)
        rows = []
        x = torch.tensor(xs, dtype=torch.long).to(device)
        y = torch.tensor(ys, dtype=torch.long).to(device)
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
        if logits.size(-1) != tokenizer.get_vocab_size():
            raise ArtifactError("interface_error",
                                f"model vocab {logits.size(-1)} != tokenizer vocab {tokenizer.get_vocab_size()}")
        nats = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                               y.view(-1), reduction="none")
        nb = token_bytes.to(device)[y.view(-1)]
        sel = nb > 0
        if vocab_mask is not None:
            sel = sel & vocab_mask.to(device)[y.view(-1)]
        total_nats += nats[sel].sum().item()
        total_bytes += nb[sel].sum().item()
        processed += y.numel()

    row = []
    for i in range(0, len(doc_indices), 64):
        toks_batch = tokenize_docs(tokenizer, docs, doc_indices[i:i + 64], cache)
        for toks in toks_batch:
            t = toks.tolist()
            while t:
                space = cap - len(row)
                row.extend(t[:space])
                t = t[space:]
                if len(row) == cap:
                    rows.append((row[:-1], row[1:]))
                    row = []
                    if len(rows) >= EVAL_BATCH:
                        flush()
                    if budget is not None and processed >= budget:
                        flush()
                        return total_nats, total_bytes, processed
    # trailing partial row dropped
    flush()
    return total_nats, total_bytes, processed


def bpb_of(nats, nbytes):
    if nbytes <= 0:
        return float("inf")
    return nats / (math.log(2) * nbytes)


def run_grading(checkpoint_path, subtasks):
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    model, build_kwargs = load_artifact(checkpoint_path)
    model = model.to(device)

    tokenizer = Tokenizer.from_directory()
    token_bytes = get_token_bytes()
    docs = load_val_docs()
    cache = load_token_cache()

    freq_counts = None
    if "rare_bpb" in subtasks:
        if not os.path.exists(FREQ_TABLE_PATH):
            raise ArtifactError("missing_frozen_artifacts",
                                f"freq_table not found at {FREQ_TABLE_PATH} (run make_freq_table.py first)")
        freq_counts = torch.load(FREQ_TABLE_PATH, map_location="cpu")

    hard_set = None
    if "hard_bpb" in subtasks:
        if not os.path.exists(HARD_SET_PATH):
            raise ArtifactError("missing_frozen_artifacts",
                                f"hard_set not found at {HARD_SET_PATH} (run make_hard_set.py first)")
        hard_set = torch.load(HARD_SET_PATH, map_location="cpu")

    baseline = {}
    if os.path.exists(BASELINE_PATH):
        with open(BASELINE_PATH) as f:
            baseline = json.load(f)

    scores = {}
    if "main_bpb" in subtasks:
        nats, nbytes, _ = evaluate_stream(
            model, tokenizer, docs, list(range(len(docs))), None,
            BUDGET_TOKENS["main_bpb"], cache, token_bytes, device)
        scores["main_bpb"] = bpb_of(nats, nbytes)

    if "rare_bpb" in subtasks:
        n_rare = int(RARE_QUANTILE * freq_counts.size(0))
        rare_ids = torch.argsort(freq_counts, stable=True)[:n_rare]
        vocab_mask = torch.zeros(freq_counts.size(0), dtype=torch.bool)
        vocab_mask[rare_ids] = True
        nats, nbytes, _ = evaluate_stream(
            model, tokenizer, docs, list(range(len(docs))), vocab_mask,
            BUDGET_TOKENS["rare_bpb"], cache, token_bytes, device)
        scores["rare_bpb"] = bpb_of(nats, nbytes)

    if "hard_bpb" in subtasks:
        hard_indices = [int(i) for i in hard_set]
        nats, nbytes, _ = evaluate_stream(
            model, tokenizer, docs, hard_indices, None,
            BUDGET_TOKENS["hard_bpb"], cache, token_bytes, device)
        scores["hard_bpb"] = bpb_of(nats, nbytes)

    save_token_cache(cache)

    out_scores = {}
    for s, raw in scores.items():
        norm = baseline[s] / raw if s in baseline and raw > 0 else None
        out_scores[s] = {"raw": raw, "norm": norm}
    return {"status": "ok", "checkpoint": checkpoint_path, "scores": out_scores}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model artifact")
    parser.add_argument("checkpoint_path")
    parser.add_argument("subtask", nargs="?", default="all",
                        help="one of: main_bpb, rare_bpb, hard_bpb, all")
    args = parser.parse_args()

    subtasks = [args.subtask] if args.subtask != "all" else list(SUBTASKS)
    for s in subtasks:
        if s not in SUBTASKS:
            print(f"invalid subtask {s!r}; expected one of {SUBTASKS + ('all',)}", file=sys.stderr)
            sys.exit(1)

    if not os.path.isdir(args.checkpoint_path):
        result = {"status": "no_grade", "reason": "missing_artifact",
                  "detail": f"checkpoint path not found: {args.checkpoint_path}"}
    else:
        try:
            result = run_grading(args.checkpoint_path, subtasks)
        except ArtifactError as e:
            result = {"status": "no_grade", "reason": e.reason, "detail": e.detail}
        except Exception as e:
            result = {"status": "no_grade", "reason": "eval_error",
                      "detail": traceback.format_exc()[-3000:]}

    path = write_grade(result)
    print(f"grade written to {path}", file=sys.stderr)

    if result.get("status") == "ok":
        summary = " ".join(f"{s}={sc['raw']:.6f}" for s, sc in result["scores"].items())
        print(summary)
        sys.exit(0)
    else:
        print(f"no_grade: {result.get('reason')}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
