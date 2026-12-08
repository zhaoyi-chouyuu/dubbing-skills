#!/usr/bin/env bash
# check_env.sh — 字幕对齐 skill 开工前自检（在 WSL Ubuntu 内运行）
# 用法：bash check_env.sh    （退出码 0 = 可以开工，1 = 有阻断项）
set -u

SKILL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HOME/miniconda/envs/stable-ai/bin/python"
BASE="/mnt/e/短剧配音字幕对齐"
WS_ENGINE="$HOME/.openclaw/workspace/master_aligner_v26.py"

FAIL=0
WARN=0
ok()   { printf '  [ OK ] %s\n' "$1"; }
bad()  { printf '  [FAIL] %s\n' "$1"; FAIL=$((FAIL+1)); }
warn() { printf '  [WARN] %s\n' "$1"; WARN=$((WARN+1)); }

echo "== 1. Python 环境 =="
if [ -x "$PY" ]; then
  ok "conda stable-ai: $("$PY" -V 2>&1)  ($PY)"
else
  bad "找不到 $PY（conda env stable-ai 未安装）"
fi

echo "== 2. 依赖与版本 =="
if [ -x "$PY" ]; then
  "$PY" - <<'EOF' 2>/dev/null || echo "  [FAIL] 依赖导入失败"
import importlib, sys
from importlib import metadata
mods = [("torch","torch"),("whisperx","whisperx"),("faster_whisper","faster-whisper"),
        ("pysrt","pysrt"),("librosa","librosa"),("numpy","numpy")]
for mod, name in mods:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", None)
        if not ver:
            try:
                ver = metadata.version(name)
            except Exception:
                ver = "?"
        print(f"  [ OK ] {name:<14} {ver}")
    except Exception as e:
        print(f"  [FAIL] {name:<14} 导入失败: {e}")
import numpy
try:
    assert int(numpy.__version__.split('.')[0]) >= 2
    print(f"  [ OK ] numpy 主版本 >= 2 (whisperx 需要)")
except Exception:
    print(f"  [WARN] numpy {numpy.__version__} < 2，whisperx 可能报错")
sys.exit(0)
EOF
fi

echo "== 3. GPU =="
if [ -x "$PY" ]; then
  "$PY" - <<'EOF' 2>/dev/null
import torch
if not torch.cuda.is_available():
    print("  [FAIL] CUDA 不可用 —— 会退化成 CPU，批量任务不要开跑")
else:
    p = torch.cuda.get_device_properties(0)
    print(f"  [ OK ] CUDA {torch.version.cuda} | {p.name} | {p.total_memory/1024**3:.1f} GB")
EOF
  [ $? -ne 0 ] && bad "GPU 探测失败"
fi

echo "== 4. 模型 =="
for f in "/mnt/e/AI_Models/Whisper/large-v3-turbo.pt" \
         "/mnt/e/AI_Models/Whisper/medium.pt"; do
  [ -f "$f" ] && ok "$(basename "$f")" || bad "缺模型 $f"
done
[ -d "/mnt/e/AI_Models/huggingface/hub/models--jonatasgrosman--wav2vec2-large-xlsr-53-japanese" ] \
  && ok "Wav2Vec2 JA (jonatasgrosman)" || bad "缺 Wav2Vec2 JA 模型目录"
[ -d "/mnt/e/AI_Models/torch/hub/snakers4_silero-vad_master" ] \
  && ok "Silero VAD (torch.hub 缓存)" || warn "缺 Silero VAD 缓存，首次运行需联网"

echo "== 5. 素材目录 =="
for d in "$BASE/vocal" "$BASE/subtitle(no alignment)" "$BASE/output"; do
  [ -d "$d" ] && ok "$d" || bad "缺目录 $d"
done

echo "== 6. 引擎一致性 =="
if [ -f "$SKILL_DIR/engine.sha256" ]; then
  ( cd "$SKILL_DIR" && sha256sum -c engine.sha256 >/dev/null 2>&1 ) \
    && ok "skill 内引擎 hash 与 engine.sha256 一致" \
    || bad "skill 内引擎 hash 不匹配（引擎被改过，需回归或更新 engine.sha256）"
else
  warn "缺 engine.sha256，无法校验引擎"
fi
if [ -f "$WS_ENGINE" ]; then
  h1=$(sha256sum "$SKILL_DIR/master_aligner_v26.py" 2>/dev/null | cut -d' ' -f1)
  h2=$(sha256sum "$WS_ENGINE" 2>/dev/null | cut -d' ' -f1)
  [ "$h1" = "$h2" ] && ok "workspace 运行副本与真源一致" \
                    || warn "workspace 引擎与真源不一致（跑批前建议同步，见 SKILL.md §8）"
else
  warn "workspace 根没有 master_aligner_v26.py"
fi

echo "== 7. 权限 =="
[ -w "$BASE/output" ] && ok "output 可写" || bad "output 不可写（DSH 需 danger-full-access）"

echo
if [ "$FAIL" -gt 0 ]; then
  echo "结论：$FAIL 项阻断 / $WARN 项警告 —— 先修环境再开工。"
  exit 1
fi
echo "结论：可以开工（$WARN 项警告，不阻断）。"
exit 0
