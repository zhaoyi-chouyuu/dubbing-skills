---
name: subtitle-align-skill-gpu
description: Align Japanese subtitle timecodes to dubbing audio with the DeepSeek V26 GPU workflow or an opt-in Qwen model trial, preserving subtitle text and producing per-episode SRT and QC reports. Includes read-only checks for short transition residue, protecting real repetition and simultaneous speakers.
metadata:
  source: DeepSeek subtitle-align-skill-gpu
  version: V26-2026-11-11
---

# 日语字幕对齐：DeepSeek V26 宿主同步版

以 `C:/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/` 为引擎真源。执行前读 [完整同步的 DeepSeek 方法、参数与验收](references/deepseek-v26.md)。本目录原样同步 `master_aligner_v26.py`、`engine.sha256`、`validate_srt.py`、`check_env.sh`、`gd_download.sh`；不采用旧 workspace 浮动入口，不反向覆盖真源。历史说明中 `271a6237…` 已过期，当前锁以实际 `engine.sha256` 为准；同步时为 `753c819822e98f3e83a7010533fd450ea69be3853babbc1a6cc515d01aef0e24`。

以下宿主适配及用户明确的保护要求优先于同步手册中有冲突的绝对规则；不能把历史“全部重复必须为零”解释成删除真实对白的授权。

## 模型组合选择

每次任务可指定「用 Whisper 组合」或「用 Qwen 组合」。未指定时沿用 Whisper。记录实际组合和模型版本，按组合隔离候选、QC 和缓存。只有明确要求 A/B 时才跑两套。

- **Whisper（正式路径）**：沿用下方 V26 入口。WhisperX 的日语 Wav2Vec2 负责已知字幕文本的强制对齐，faster-whisper medium 负责 flagged 条目 QC。
- **Qwen（可选试跑路径）**：Qwen3-ASR-1.7B 负责识别与疑点核查，Qwen3-ForcedAligner-0.6B 负责把已知字幕正文对齐到语音。选中后读 [Qwen 本地试跑与候选验收](references/qwen-models.md)。步骤 2、4、5 的 V26 专用环境和引擎调用属于 Whisper 路径。Qwen 使用独立入口，其他正文保护、画面字、复听及交付验收要求适用。当前锁定的 V26 入口没有 Qwen 切换参数，Qwen 候选需完成正式接入验证后才可签发。

## 操作顺序

1. 明确范围，备份源稿，整理逐集音频/对白映射，画面字另存。纯对齐冻结正文、条数、顺序和换行；需文字返修则先完成已授权文字修订，留原稿、证据和 ID 映射，再冻结新的对白基线。
2. 在 WSL Ubuntu 运行 `check_env_strict.sh`，它调用原版 `check_env.sh`，拦截打印 FAIL 却返回0的情形，并强制检查依赖导入、CUDA和宿主/真源引擎锁。GPU 优先；失败先停 GPU 批次并记录，不能悄悄退 CPU。复杂命令写脚本落盘。普通文件检查可用 Windows Python，无需 GPU。沙盒权限按实际宿主处理，不照抄手册“本会话已开 danger-full-access”。
3. 运行 `validate_srt.py --self <input.srt>` 和 [极短夹带扫描](references/short-transition-review.md)。原稿不能空、坏块不能跳过。**Phase 0 会折叠相邻同文，包括 `- A/- A`**：真实重复、双人叠说先隔离；未验证的路径保留并记 needs_review。不可为 DUP=0 删除真实发话，不可将叠说串成顺序文本。可核验的逐发话/分轨处理后按原映射重组并复查；画面字不进音频引擎。
4. `XDG_CACHE_HOME=/mnt/e/AI_Models`，使用 `~/miniconda/envs/stable-ai/bin/python`。导入 `/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu`，核验锁、实际模块路径和 SHA256。用 `align_one(wav, srt, out, vad_mode="hybrid")`；不裸跑 `batch_process`。采用锁定版实际参数：长停顿≥1.5s切块；最短0.4s、顺序对白间隔33ms。
5. 按完整手册执行 `quality_check_and_autofix(...)` 生成 medium flagged 复听 QC 和 Auto-Fix 日志，运行前留 align_one 候选及 results 快照。它会覆盖候选并可能按空识别将时长压至0.5s，不能把启发式改动直接当语音结论；逐项核查声音与接缝后才定稿。anime test 的单 ASR/双 ASR 选择依其明确分支执行，未运行的 medium QC 如实记录，不伪称原版全部步骤已做。
6. 运行 `validate_srt.py <input> <output>`，再运行 `check_delivery.py <input> <output>`。原版验证器对不足33ms的间隔、源稿坏块等存在盲区，补充工具必须同跑；它还按每条原文严格比较换行与空格。最终重组版再扫描极短残留、核验源映射、画面字和真实叠说边界。语音复核、全范围覆盖、QC 明细与 Auto-Fix 审核独立于脚本通过。
7. 交付逐集 SRT、QC、未解决项、实际运行范围、引擎锁与最终哈希。原版 DUP 误报真实重复时留原版 FAIL 及证据，另记保护项，禁止宣称全 PASS；尚未完成保护路径或声音复核时不报整集完成。

## 常用检查

本目录工具同样可在 WSL 路径调用：Claude Code 安装位置为 `/mnt/c/Users/zhao-/.claude/skills/subtitle-align-skill-gpu/`，Codex 副本为 `/mnt/c/Users/zhao-/.agents/skills/subtitle-align-skill-gpu/`：

```text
python validate_srt.py --self input.srt
python check_short_transitions.py input.srt --output short-review.json
python validate_srt.py input.srt output.srt
python check_delivery.py input.srt output.srt --output delivery-review.json
```

新检查工具只读输入字幕，JSON 只能写到不同路径；退出0=该工具所查项通过，1=有待核/验收失败，2=解析/用法错误。真实短应答不会因<0.4s自动删除；这里0.4s是 V26 顺序对齐输出门，不是原稿文字判定门。用户要求保留原轴时在文字修订流程保留真实短句，不能为通过该时间门擅自改时。

## 协作与同步

批量≥3集或预计>10分钟时，在 Claude Code 中用 PowerShell 工具执行 `wsl -e bash -lc "..."`，以 `run_in_background: true` 启动长任务，完成会自动通知，不用 sleep 循环轮询；中途看进度读输出目录的 `.progress_v26.json`。剧名适配脚本放 `E:\短剧配音字幕对齐\runners\`。GPU 任务协调显存，不套用不存在的 DSH `subagent` 命令。主代理检查实际逐集文件和证据。源方法的模型/下载/多轨合并/参数及 A/B 要求见完整同步手册；此更新未改变引擎语义。未来真源变更时连同锁、验收器、环境脚本一起复核同步，保留本宿主真实重复/叠说保护和补充检查，不能只复制引擎。
