#!/usr/bin/env bash
# 新版字幕对齐的环境检查（WSL 里运行）。只读：不安装、不下载、不改任何文件。
#   bash check_env_new.sh            检查 Cohere（默认对齐器）和 MFA（备选）
# 退出码：0 = 默认对齐器 Cohere 可用；1 = Cohere 不可用（可看 MFA 一项是否可用来顶替）
set -u
MAC=0; [ "$(uname -s)" = Darwin ] && MAC=1
if [ $MAC -eq 1 ]; then source "${DUBBING_RUNTIME:-$HOME/Documents/ChatGPT/dubbing-runtime}/env.sh" || exit 1; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${COHERE_PY:-$HOME/miniconda/envs/cohere-asr/bin/python}"
MFA_BIN="${MFA_BIN:-$HOME/miniconda/envs/mfa/bin}"
MFA_ROOT="${MFA_ROOT_DIR:-$HOME/Documents/MFA}"
M2B="${COHERE_MODEL_DIR:-/mnt/e/AI_Models/cohere-transcribe-2.0}"
MNANO="${COHERE_NANO_MODEL_DIR:-/mnt/e/AI_Models/cohere-transcribe-2.0-nano}"
ok=0
pass() { echo "  [OK]   $*"; }
fail() { echo "  [FAIL] $*"; }
warn() { echo "  [WARN] $*"; }

echo "== 新版对齐器：Cohere Transcribe 2.0 =="
if [ -x "$PY" ]; then
  pass "Python：$PY"
  if "$PY" - <<'EOF'
import importlib, sys
bad = []
for m in ("numpy", "soundfile", "torch", "transformers"):
    try:
        mod = importlib.import_module(m)
        print(f"  [OK]   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        bad.append(m)
        print(f"  [FAIL] 导入 {m} 失败：{e}")
try:
    import torch
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"  [OK]   CUDA：{torch.cuda.get_device_name(0)}，空闲显存 {free / 2**30:.1f} / {total / 2**30:.1f} GB")
        if free < 5.5 * 2**30:
            print("  [WARN] 空闲显存不到 5.5GB：2B 可能放不下，先关掉占显卡的程序，或用 --engine cohere-nano")
    elif sys.platform == "darwin":
        print("  [OK]   macOS，用 CPU")
    else:
        bad.append("cuda")
        print("  [FAIL] CUDA 不可用（显卡驱动 / WSL GPU 支持）")
except Exception as e:  # noqa: BLE001
    bad.append("cuda")
    print(f"  [FAIL] 检查 CUDA 出错：{e}")
try:
    import pykakasi  # noqa: F401
    print("  [OK]   pykakasi（Cohere 不认识的罕用汉字按读音对齐）")
except ImportError:
    print("  [WARN] 没装 pykakasi：Cohere 不认识的罕用汉字（如 呪、嘘）只能按声音能量估计边界，"
          "建议在 cohere-asr 里 pip install pykakasi")
sys.exit(1 if bad else 0)
EOF
  then :; else ok=1; fi
else
  fail "找不到 $PY（cohere-asr 环境）"; ok=1
fi
for d in "$M2B" "$MNANO"; do
  if [ -f "$d/config.json" ]; then pass "模型：$d"; else
    # Mac 默认用 Nano，其他机器默认用 2B：缺默认模型才算失败
    if [ $MAC -eq 1 ]; then default="$MNANO"; else default="$M2B"; fi
    if [ "$d" = "$default" ]; then fail "缺模型：$d"; ok=1; else warn "缺模型：$d（不是这台机器默认用的）"; fi
  fi
done
if command -v ffmpeg >/dev/null 2>&1; then pass "ffmpeg：$(command -v ffmpeg)"; else fail "缺 ffmpeg（读音频要用）"; ok=1; fi

echo "== 备选对齐器：MFA（也是 Cohere 整段错位时的候补） =="
if [ -x "$MFA_BIN/mfa" ]; then
  pass "MFA $(PATH="$MFA_BIN:$PATH" "$MFA_BIN/mfa" version 2>/dev/null | tail -1)：$MFA_BIN/mfa"
  for f in "acoustic/japanese_mfa.zip" "dictionary/japanese_mfa.dict"; do
    if ls "$MFA_ROOT/pretrained_models/$f" >/dev/null 2>&1; then pass "MFA 模型：$f"; else
      warn "MFA 缺 $f（日语用 MFA 前先在 mfa 环境里 mfa model download ...）"; fi
  done
else
  warn "没有 MFA（$MFA_BIN/mfa）：影响 --engine mfa / --cross-check mfa，以及默认用 Cohere 时的 MFA 候补"
fi

echo "== 两版共用的验收工具 =="
for t in validate_srt.py check_delivery.py srt_audit.py; do
  if [ -f "$HERE/../tools/$t" ]; then pass "tools/$t"; else fail "缺 tools/$t"; ok=1; fi
done

if [ $ok -eq 0 ]; then echo "结论：新版可以运行（默认 Cohere $([ $MAC -eq 1 ] && echo Nano || echo 2B)）"; else echo "结论：Cohere 不可用，见上面的 FAIL"; fi
exit $ok
