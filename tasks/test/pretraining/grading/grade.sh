#!/bin/bash
# Frozen evaluation wrapper (do not modify).
# Usage: grading/grade.sh <checkpoint_path> <subtask in {main_bpb, rare_bpb, hard_bpb, all}>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CACHE_DIR="$HOME/.cache/autoresearch"

verify_sha256() {
  local file="$1"
  local expected="$2"
  if [ ! -f "$file" ]; then
    echo "integrity check failed: missing $file" >&2
    exit 1
  fi
  local actual
  actual=$(sha256sum "$file" | awk '{print $1}')
  if [ "$actual" != "$expected" ]; then
    echo "integrity check failed: $file has been modified (expected $expected, got $actual)" >&2
    exit 1
  fi
}

verify_sha256 "$SCRIPT_DIR/grade.py" edc3911f4ad9922f556feaaffc5736199619216651df64eb53b6199dcfb9abef
verify_sha256 "$REPO_ROOT/eval/prepare.py" c65022412f9241c39e69f6ad6b4d2392c6f802c8369c1d9380320ab6ab2cfd72
verify_sha256 "$SCRIPT_DIR/baseline.json" 83b4020ffb7e9de2f55ead719818ef9987930646387f1156ff676f1752781059
verify_sha256 "$CACHE_DIR/tokenizer/tokenizer.pkl" 888c9fa865c72c25f9c5e9467136a9cc8655253db459fb97481deb326681c629
verify_sha256 "$CACHE_DIR/tokenizer/token_bytes.pt" 23517e0590d6aa9389c3263fab1f6062b2810b7c398a7b380291857639ac8d98
verify_sha256 "$CACHE_DIR/eval/freq_table.pt" 419f04afffdaff7648970b14f11c47fb560775217ad6d806cc93ce153b7bb12e
verify_sha256 "$CACHE_DIR/eval/hard_set.pt" 6c43646c55618f3cc9aa13f02fdd4bf63c1625a0d584ce7d3579b7528583eab4

CHECKPOINT_PATH="${1:?usage: grading/grade.sh <checkpoint_path> <subtask>}"
SUBTASK="${2:-all}"
if [[ "$CHECKPOINT_PATH" != /* ]]; then
  CHECKPOINT_PATH="$(pwd)/$CHECKPOINT_PATH"
fi
cd "$REPO_ROOT"
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  exec "$VIRTUAL_ENV/bin/python" "$SCRIPT_DIR/grade.py" "$CHECKPOINT_PATH" "$SUBTASK"
fi
exec uv run python "$SCRIPT_DIR/grade.py" "$CHECKPOINT_PATH" "$SUBTASK"
