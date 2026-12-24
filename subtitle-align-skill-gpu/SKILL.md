---
name: subtitle-align-skill-gpu
description: Align subtitle timecodes to dubbing audio (Japanese first; English, Chinese and Korean also work) while keeping every subtitle's text, line breaks, count and order unchanged, and produce per-episode SRT plus QC reports. Default is the new version (Cohere Transcribe 2.0 forced alignment, Nano for low VRAM, MFA as the lightweight fallback). The traditional DeepSeek V26 Whisper/Qwen workflow runs only when the user asks for 传统版, V26, Whisper or Qwen.
metadata:
  version: new-1.4-2026-12-09 (traditional V26-2026-11-11)
---

# 字幕对齐：新版（Cohere / MFA，默认）+ 传统版（Whisper / Qwen）

给定「文字正确、时间待修」的 SRT 和对应音频，只修时间码。两个版本放在同一个 skill 里，每次任务只用一个版本。

## macOS 运行

在 Mac 上用本节的命令，代替下文的 PowerShell、WSL 和 `E:\` 路径；流程、关卡和验收规则不变。只用 CPU。每个新终端、每次命令前先载入环境（运行目录不在这里时，改 `DUBBING_RUNTIME`）：

```bash
source "${DUBBING_RUNTIME:-$HOME/Documents/ChatGPT/dubbing-runtime}/env.sh"
```

```bash
dubbing align-preflight                                                  # 换机器或报错时才需要
dubbing align --engine cohere-nano --audio "$audio" --srt "$srt" --out "$out"   # 单集
dubbing align --engine cohere-nano --audio "$dialogue" --audio "$monologue" --srt "$srt" --out "$out"
dubbing align --engine cohere-nano --base "$project" --show "$show" --episodes 1-10   # 整部剧
dubbing v26 --audio "$audio" --srt "$srt" --out "$out"                   # 只在用户说「传统版」时
```

- 直接用配音音频对一次就交付。不加 `--cross-check`，也不先做人声分离：6 分钟的音频用 Nano 约 1 分钟，加上 MFA 交叉检查跑了 16 分钟还没有结果。
- MFA 候补默认是开的，在 Mac 上也可能很慢。用户在等结果时加 `--no-rescue`；QC 里连续几条都标 ASR_MISMATCH 或 MOVED_FAR 时告诉用户，再决定要不要为这一集重跑。
- 退出码 1 表示有条目要复核，SRT 已经写好了。
- 用户没指定时用 Nano，要写明 `--engine cohere-nano`；指定 2B 用 `--engine cohere`，指定 MFA 用 `--engine mfa`。
- 设备保持默认的 CPU。M2（16GB）上用 6 分钟音频实测：Nano 用 CPU 46 秒，用 GPU（`--device mps`）48 秒，时间码完全一样；2B 用 GPU 4 分钟没跑完，用 CPU 3 分钟没跑完。

## 先选版本

| 用户怎么说 | 用哪个 | 按哪份文件执行 |
|---|---|---|
| 没指定版本，或说「用新版 / 用 Cohere」 | 新版，`--engine cohere`（Cohere 2B） | 本文件 + [新版完整流程](references/new-workflow.md) |
| 「显存不够 / 用 Nano」 | 新版，`--engine cohere-nano` | 同上 |
| 「用 MFA / 要轻量 / 没有显卡」 | 新版，`--engine mfa` | 同上 |
| 「用传统版 / 用 V26 / 用 Whisper 组合 / 用 Qwen 组合」 | 传统版 | 只按 [传统版流程](references/traditional-workflow.md) 执行，本文件下面的新版步骤不适用 |

只有用户明确要求 A/B 时才两版都跑；输出文件名用不同后缀分开，不互相覆盖。两份结果可用 `new/compare_srt_timing.py` 对比。

## 两版共同的红线

- 只改时间码。文字、换行、条数、顺序都不动。需要改字时先走文字修订，用户确认后再冻结新的文字基线对齐。
- 不覆盖源音频和源字幕，成品写到 `output/<剧名>/`。
- 画面字（不念出来的字）不进对齐。真实重复（相邻同文、`- A/- A`）和双人叠说不能删、不能合并。
- 交付门：每条至少 0.4 秒，顺序对白间隔至少 33ms，UTF-8 BOM + LF。`tools/validate_srt.py` 和 `tools/check_delivery.py` 都要跑过。
- QC 报告里的复核条目要逐条处理，或如实列为未解决。没有真正全部通过时，不报“全部通过”。

## 新版怎么跑

新版用的是真正的强制对齐：把已知字幕文字交给模型，模型直接给出每个字的时间（10ms 精度），不会改字、不会编出不存在的句子。传统版为了弥补 Whisper/wav2vec2 的缺陷而加的步骤（15 秒切块、幻觉守卫、端点修补、第二个模型复听、重复句折叠、空识别压到 0.5 秒等）在新版里都去掉了，改为生成 QC 标记供人复核。去掉了哪些、为什么去掉，见 [新版完整流程](references/new-workflow.md)。

新版自己补的两处：
- MFA 作为 Cohere 的候补：Cohere 偶尔会把连续几条整段对错位置，程序拿听写逐条核对，发现这种段落时只用 MFA 重对这一段，听写更一致才换成 MFA 的结果（默认开，`--no-rescue` 关掉）。单独一条对不上的只标记，不跑 MFA。
- 换过读音的条目、以及落在明显静音里的入点和出点，会按声音能量挪到起声、收声处。

环境（都在 WSL，不碰传统版的 `stable-ai` 环境）：
- Python：`~/miniconda/envs/cohere-asr/bin/python`。新版所有脚本都用它跑，`--engine mfa` 也一样，脚本会自己去调用 mfa 环境里的命令。
- 模型：`E:\AI_Models\cohere-transcribe-2.0`（2B，约 4–5GB 显存）、`E:\AI_Models\cohere-transcribe-2.0-nano`（约 1–2GB）。MFA 在 `~/miniconda/envs/mfa`，日语模型是 `japanese_mfa`，只用 CPU。默认用 Cohere 时，MFA 候补也要用到这个环境；没有的话这一步跳过，QC 里写明。
- cohere-asr 里要装 `pykakasi`：Cohere 不认识的罕用汉字（呪、嘘等）靠它换成读音再对齐；听写和字幕也靠它都转成读音再比较，「嘘」和「うそ」不会被当成对不上。`check_env_new.sh` 会检查。

```bash
SK="$PWD"  # 在已安装的 subtitle-align-skill-gpu 目录运行
PY=~/miniconda/envs/cohere-asr/bin/python
bash $SK/new/check_env_new.sh                      # 只读检查，FAIL 先停下处理

# 单集（台词 + 独白两条轨时给两个 --audio，会自动混合）
$PY $SK/new/align_new.py --audio 01.wav --srt 01.srt --out /mnt/e/短剧配音字幕对齐/output/剧名/剧名_01_cohere.srt

# 整部剧：按 E:\短剧配音字幕对齐 的目录规范自动配对，模型只加载一次，可断点续跑
$PY $SK/new/align_new.py --show 剧名 [--episodes 1-10] [--screen-ids 16:1]

# 显存不够 / 轻量；要更稳时加交叉检查。听写检查 Cohere 默认开（--no-qc-asr 关掉）
... --engine cohere-nano    ... --engine mfa    ... --cross-check mfa
```

步骤：
1. 确认范围和素材配对；画面字用 `--screen-ids` 排除（单集写编号，批量写 `集:编号`）。跑 `check_env_new.sh`。批量模式会打印音频和字幕各按哪条规则认集数，核对一下。
2. 运行 `align_new.py`。每集输出成品 SRT，以及 `qc_reports/` 下的 `_QC.md`（给人看）和 `_QC.json`。两个验收脚本已自动跑过，结果写在 QC 里。
3. 读每集 `_QC.md`。结论为「通过」的可以交付。结论为「需要复核」的，按 [新版完整流程](references/new-workflow.md) 里的 QC 标记表逐条处理：
   - 画面字补进 `--screen-ids` 后重跑。
   - 文字和声音对不上的报告给用户，不擅自改字。
   - 源字幕条目顺序和声音相反（ORDER_MISMATCH）的报告给用户，由用户决定要不要调顺序。
   - 对齐器之间有分歧的，听过以后再定。
   - 「提示」里写着「已改用 MFA 的结果」的段落，抽听一两条确认。写着「MFA 也没有更好」的，逐条听，或者这一集改用 `--engine mfa` 重跑。
4. 交付：逐集 SRT、QC 报告、未解决项清单，并写明实际用的对齐器和参数。

批量 3 集以上或预计超过 10 分钟时，在 Claude Code 里用 PowerShell 工具执行 `wsl -e bash -lc "..."`，以 `run_in_background: true` 启动，结束时会自动通知，不要用 sleep 轮询。中途看进度读 `output/<剧名>/.progress_new.json`。显存不足时先关掉占用显卡的程序，再改用 `--engine cohere-nano`，不要悄悄退到 CPU。

新版在 2026-12 仍处于验证期，验证情况记录在 [新版完整流程](references/new-workflow.md) 的「验证状态」一节。

## 目录

```text
SKILL.md                       入口：选版本、共同红线、新版用法
new/                           新版（默认）
  align_new.py                 主程序（单集 / 批量）
  core.py                      字幕读写、文字映射、间隔规则、能量检查（不依赖模型）
  engines.py                   Cohere 2B / Nano 和 MFA 的调用
  compare_srt_timing.py        对比两份 SRT 的时间轴（A/B、验证用，只读）
  check_env_new.sh             新版环境检查（只读）
  tests/                       离线测试，不需要显卡：python3 new/tests/test_core.py、test_pipeline.py
traditional/                   传统版 V26 引擎、引擎锁和环境检查（原样同步）
tools/                         两版共用的验收和扫描工具
references/
  new-workflow.md              新版完整流程、去掉了什么、参数、QC 标记、验证状态
  traditional-workflow.md      传统版流程（原 SKILL.md 全文）
  deepseek-v26.md、qwen-models.md、short-transition-review.md   传统版资料
```
