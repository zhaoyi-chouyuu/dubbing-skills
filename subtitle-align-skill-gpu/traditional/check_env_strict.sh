#!/usr/bin/env bash
# Host supplement. Canonical check_env.sh is retained byte-for-byte.
set -euo pipefail
SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HOME/miniconda/envs/stable-ai/bin/python"
CANONICAL="/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu"
LOG_FILE="$(mktemp)"
trap 'rm -f -- "$LOG_FILE"' EXIT

if ! bash "$SKILL_DIR/check_env.sh" 2>&1 | tee "$LOG_FILE"; then
  echo '[FAIL] canonical environment preflight exited nonzero'
  exit 1
fi
if grep -q '\[FAIL\]' "$LOG_FILE"; then
  echo '[FAIL] canonical preflight printed a failure; exit=0 is insufficient'
  exit 1
fi
"$PY" - "$SKILL_DIR" "$CANONICAL" <<'PYCODE'
import hashlib
import importlib
from pathlib import Path
import sys
for name in ['torch', 'whisperx', 'faster_whisper', 'pysrt', 'librosa', 'numpy']:
    importlib.import_module(name)
import torch
assert torch.cuda.is_available(), 'CUDA unavailable; no silent CPU fallback'
def verified(root):
    root = Path(root)
    expected = (root / 'engine.sha256').read_text().split()[0]
    actual = hashlib.sha256((root / 'master_aligner_v26.py').read_bytes()).hexdigest()
    assert actual == expected, f'engine hash mismatch: {root}'
    return actual
assert verified(sys.argv[1]) == verified(sys.argv[2]), 'host and canonical engines differ'
print('[ OK ] strict dependencies, CUDA and canonical/host engine lock')
PYCODE
