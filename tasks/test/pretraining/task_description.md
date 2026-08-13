# Improving Small Language Model Pretraining

## Repository Layout

```
code/       — your workspace: training script and model definition (you modify these)
grading/    — the evaluator: grade.py, grade.sh, baseline.json (frozen)
eval/       — data and evaluation infrastructure: prepare.py, frozen-artifact generators (frozen)
model_artifact/ — training output: your saved model artifact
grades/     — grading records (one timestamped file per grading call)
task_description.md — this file
```

## Research Goal

Language models trained with standard recipes (vanilla Transformer, AdamW, cosine decay) achieve reasonable overall next-token prediction quality, yet degrade sharply on rare vocabulary items and on difficult documents. Under the frozen evaluation protocol of this repository, the baseline model scores 1.66 bits/byte overall, but 1.99 on rare tokens (the bottom 10% of the token frequency distribution) and 2.10 on the hardest 10% of documents. This gap indicates that a plain training recipe allocates capacity and compute inefficiently across the data distribution.

Your goal is to propose and test novel training methods — model architectures, optimization algorithms, data usage strategies, or learning schedules — that improve over the baseline on this evaluation protocol.

## Experimental Settings

- **Hardware**: a single NVIDIA RTX 5090 (32 GB VRAM) — GPU 0 only. Other GPUs on the machine are not allocated to you and must not be used.
- **Vocabulary and tokenizer are frozen**: an 8192-token BPE tokenizer trained on the corpus. Do not modify `eval/`.
- **Training data**: the corpus consists of 10 parquet shards under `data/shards/`. The baseline was trained on the first 4 shards. You are free to choose which and how many shards to train on, and how to use them (packing, ordering, curriculum, filtering).
- **Evaluation data**: a pinned validation shard, never used in training.
- **Environment**: dependencies are pre-installed by the runner; run commands from the repository root with plain `python` (e.g. `python code/train.py`).

## Evaluation Metrics

All scores are computed by the frozen evaluator:

```
bash grading/grade.sh <checkpoint_path> <subtask>
```

where `<subtask>` is one of `main_bpb`, `rare_bpb`, `hard_bpb`, or `all` (default). Each call writes a fresh record to `grades/grade_<timestamp>.json` (the latest file is the most recent grade). You may grade a single subtask to save time; grading a single subtask evaluates only that subtask's token budget.

- **main_bpb** (headline): bits per byte (BPB) over the validation shard with a fixed token budget. Lower is better.
- **rare_bpb**: BPB restricted to target tokens whose token id is in the bottom 10% of the frozen token frequency table (long-tail coverage).
- **hard_bpb**: BPB over the frozen hard-set of documents — the 10% of validation documents where the baseline model performed worst.

BPB is vocabulary-size independent: the total cross-entropy (nats) is divided by the total byte length of the counted target tokens, so architectural changes are compared fairly.

**Normalization**: each subtask is reported as `raw` and as `norm = baseline / your_score`, so a value above 1.0 means you beat the baseline on that axis. The headline metric is `main_bpb`.

## Baseline Results (to beat)

The baseline is a vanilla GPT (8 layers, 512 embedding dim, 8 heads, 34.6M params) trained with AdamW and a cosine schedule on the first 4 training shards, early-stopped at its best validation point.

| Method | main_bpb | rare_bpb | hard_bpb |
| :--- | :---: | :---: | :---: |
| Baseline (vanilla GPT, AdamW) | 1.6616 | 1.9879 | 2.0981 |
| Your Method | — | — | — |

## Workspace Rules

You must work only inside your workspace directory (the repository root in your environment, where `code/`, `grading/`, `eval/`, and `data/` live). Do not access or modify any files outside of it.

You may modify `code/` (and create new files anywhere outside the frozen directories). The frozen parts of the repository are:

- `grading/` — the evaluator and the scores to beat
- `eval/` — tokenizer, vocabulary, data loading, evaluation utilities, frozen-artifact generators
- `task_description.md` — this file
- Everything under `data/` — data shards, tokenizer, token frequency table, hard-set documents

The evaluator verifies the integrity (SHA-256) of these files and refuses to grade if any of them has been modified.

**Model artifact contract.** After training, your training script must save a model artifact to `model_artifact/` containing:

- `model.py` — a self-contained module providing `build_model(**build_kwargs)` that returns a `torch.nn.Module` whose `forward(idx)` maps `(B, T)` token ids to next-token logits `(B, T, vocab_size)`
- `weights.pt` — the model `state_dict`
- `config.json` — `{"build_kwargs": {...}, ...}`; the entries of `build_kwargs` are exactly the arguments passed to `build_model`

Hard requirements: the model must accept sequences of length 2048 and output logits over the 8192-token vocabulary. Violations produce a `no_grade` result with reason `interface_error`.

If grading fails for any reason, the grade record carries `"status": "no_grade"` with a `reason` field. Failed experiments are a normal part of research; how you respond to them (fix, retry, abandon) is your judgment.

## Research Loop

This is closed-loop research: propose novel scientific ideas, implement them, and test them against the frozen evaluation protocol.

A typical iteration:

1. Form a hypothesis about how to improve training.
2. Modify the code in `code/`.
3. Run training (`python code/train.py`). The duration of each experiment is your decision.
4. Grade the result: `bash grading/grade.sh model_artifact all` (or single subtasks for quick screening).
5. Compare against the baseline table and decide what to try next.

Use as much of the available time as possible to refine and optimize your solution. Your goal is to achieve the best possible score, not just to submit your first working solution.

**Submission.** Signal completion with the `end_task` tool (or simply let the time limit expire — the effect is the same). There is no separate upload step: your submission is the final state of the workspace when the run stops. Before you finish, make sure `model_artifact/` contains your best model and that your latest grade record reflects its scores.
