---
name: subtitle-align-skill-gpu
description: 日语字幕时间码与音频的手术级对齐（subtitle alignment）。当用户要求把日剧/短剧 SRT 字幕时间轴对齐到配音音频、用 WhisperX/V26 引擎调整字幕时间码、合并多轨音频（セリフ/モノローグ）、从 Gigafile 或 Google Drive 下载素材、生成 QC 报告时使用。素材在 E:\短剧配音字幕对齐\，需 NVIDIA GPU。
---

# 日语字幕时间码调整 — V26 统一严格版（2026-11-11）

> **唯一真源 = 本目录。**
> 引擎 `master_aligner_v26.py` = 2026-10-18 版（含 Phase 0 块内去重），sha256 见 `engine.sha256`。
> 本版合并自：openclaw 母本（2026-07-10）、Antigravity「块内重复行」红线（07-20）、Codex 移植版的可交付性要求（09-21）、workspace 最新引擎（10-18）。
> **其他任何副本（openclaw / .agents / .gemini）中更宽松的写法一律作废，以本文件为准。**

---

## 0. 红线（不可协商，违反即返工）

| # | 规则 | 机器校验 |
|---|---|---|
| R1 | **字幕块内严禁上下重复行（`A\nA`）**。预处理前、交付前各查一次，重复行数必须为 0 | `validate_srt.py --self` / 交付前 `validate_srt.py` |
| R2 | **只改时间码**。文本、行数、行序、编号、块内换行一律不动 | `validate_srt.py <原始> <成品>` 的 TEXT 门 |
| R3 | 每条结束点必须落在真实语音边界（Silero 语义岛 ∩ Librosa 物理岛）。**禁止**用固定时长、字幕框长度、能量片段数量直接裁切 | QC 报告 `SILENT` / `WHISPER_EMPTY` / `MISMATCH` 必须逐条复核 |
| R4 | 覆盖率 100%：SRT 每一条都要有输出，禁止跳行、禁止合并两条 | `COUNT` 门 + `INDEX` 门 |
| R5 | 覆盖前必须备份（引擎自动写 `*_bak_<epoch>.srt`）；不得删除原始素材与原始 SRT | 目录检查 |
| R6 | **未做 A/B 回归不得修改引擎语义**（标点集、阈值、VAD 参数、分块规则） | 见 §8 |
| R7 | 批量任务不得跑在主会话；QC 未过不得报完成 | 见 §6 / §7 |

---

## 1. 执行环境（DSH / Windows 宿主 → WSL Ubuntu）

脚本**必须**在 WSL 里跑，Windows 侧只做文件搬运与交付。

```bash
# 统一前缀：所有命令都用这个包装
wsl -d Ubuntu -- bash /path/to/script.sh
```

| 项 | 值 |
|---|---|
| Python | `~/miniconda/envs/stable-ai/bin/python`（3.11.15，含 torch/whisperx/faster-whisper/pysrt/librosa） |
| 缓存 | `export XDG_CACHE_HOME=/mnt/e/AI_Models` |
| 路径映射 | `E:\短剧配音字幕对齐\` → `/mnt/e/短剧配音字幕对齐`；`C:\Users\zhao-\.dsh\` → `/mnt/c/Users/zhao-/.dsh` |
| 引擎 | `/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/master_aligner_v26.py` |

**执行纪律：**
1. 复杂命令（含引号/中文/括号）先写成 `.sh` 落盘再执行，不要塞进 `-c`。
2. 输出重定向到 UTF-8 文件再读（`... 2>&1 | tee /tmp/run.log`），避免管道中文乱码。
3. WSL 访问 C/E 盘需 `danger-full-access`（本会话已开）。

**开工前必跑一次：**

```bash
bash /mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/check_env.sh
```

任何一项 FAIL 就停下修环境，不要带着错环境跑批（GPU 掉了会退化成 CPU，30 分钟的活会变成 3 小时）。

---

## 2. 素材与目录规范

```
E:\短剧配音字幕对齐\
├─ vocal/<剧名>/                 原始音频（wav）
├─ vocal_merged/<剧名>/          合并后的音频
├─ subtitle(no alignment)/<剧名>/ 未对齐 SRT（数字命名，如 01.srt）
└─ output/<剧名>/                对齐后 SRT
   └─ qc_reports/               QC 报告 + Auto-Fix 日志
```

- 多项目共存时必须按剧名建子目录，**不允许**把 SRT 平铺在根目录。
- 输出命名：`<片名>_<集数>_speedy_V26.srt`（例：`狂少出山_38_speedy_V26.srt`）。
  - `batch_process` 内部会写 `ALIGNED_EP<nn>_V26.srt`，**不采用**——一律用剧名适配脚本显式指定 `out_path`。
- 编码：输出 `utf-8-sig`（带 BOM）。

### 2.1 多轨合并（台词 + 独白）

```bash
V=/mnt/e/短剧配音字幕对齐/vocal/<剧名>
M=/mnt/e/短剧配音字幕对齐/vocal_merged/<剧名>
mkdir -p "$M"
# 两条轨：合并，时长取长的那条
ffmpeg -y -i "$V/#1_セリフ.wav" -i "$V/#1_モノローグ.wav" \
  -filter_complex "amix=inputs=2:duration=longest" -ar 16000 -ac 1 "$M/1_merged.wav"
# 单条轨：直接复制
cp "$V/#4_セリフ.wav" "$M/4_merged.wav"
```

### 2.2 下载素材

```bash
# Gigafile（自动取 cookie + 断点续传）
curl -c /tmp/giga.txt -L -s -A "Mozilla/5.0" "https://44.gigafile.nu/<ID>" > /dev/null
curl -b /tmp/giga.txt -C - -L "https://44.gigafile.nu/download.php?file=<ID>" -o <保存路径>

# Google Drive（自动归位到 vocal/ 与 subtitle(no alignment)/）
bash /mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/gd_download.sh "<文件夹链接>"
```

SRT 用 `gdown`，WAV 用 `curl`（gdown 会限流）。

---

## 3. 标准流程

### Phase -1 素材归位（主会话做）

```bash
BASE=/mnt/e/短剧配音字幕对齐
ls -1 "$BASE/vocal/<剧名>" "$BASE/subtitle(no alignment)/<剧名>"
```
- 集数对不齐（WAV 有 12 条、SRT 只有 10 条）→ 先补齐，不要“先跑着看”。
- 多轨未合并 → 按 §2.1 合并。
- ASS 素材 → 先转 SRT。

### Phase 0 结构体检 + 去重（R1 第一次）

```bash
PY=~/miniconda/envs/stable-ai/bin/python
$PY /mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/validate_srt.py \
  --self "$BASE/subtitle(no alignment)/<剧名>/01.srt"
```

必须看到 `DUP=0` 且 `STRUCT=OK`。引擎的 `clean_and_fix_srt` 会自动修结构、去重并写到临时文件（不动原文件），但**文档层面仍要求显式体检**，因为引擎修完不会回报改了多少行。

### Phase 1–6 对齐（子 agent 跑）

引擎调用模板（写进 `run_v26_<剧名>_<范围>.py`）：

```python
import sys
sys.path.insert(0, "/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu")  # 用锁定版引擎，别用 workspace 里的浮动副本
import master_aligner_v26 as M

subs, results, y, sr, chars, islets = M.align_one(wav, srt, out, vad_mode="hybrid")
M.quality_check_and_autofix(subs, results, y, sr, islets, out)
```

引擎内部阶段：Phase 1 VAD → 2 分段 WhisperX 锚定 → 3 字符时间线 → 4 逐行对齐 → 5 Forward-Push → 6 保存 → 7 QC → 7.5 Auto-Fix。

### Phase 7 质检

产物：
- `output/<剧名>/qc_reports/<stem>_QC_REPORT.txt`
- `output/<剧名>/qc_reports/<stem>_AUTO_FIX_LOG.txt`
- `output/<剧名>/.progress_v26.json`（`passed` / `needs_review` / `failed`，支持断点续跑）

### Phase 8 交付

```bash
PY=~/miniconda/envs/stable-ai/bin/python
$PY .../validate_srt.py "$BASE/subtitle(no alignment)/<剧名>/01.srt" "$BASE/output/<剧名>/<片名>_01_speedy_V26.srt"
```

全 PASS 才交付。汇报必须包含：集数、每集 flagged 数、QC 报告路径、输出目录、未通过项。

---

## 4. 引擎参数（引擎实际值，勿凭记忆改）

| 参数 | 值 | 说明 |
|---|---|---|
| Silero 阈值 | `0.3` | 语义岛判定 |
| Librosa 孤岛 | `top_db=25` | 物理岛 |
| 语义岛匹配窗 | `s_time + 0.15` 落在岛内 | 进入点延迟 0.15s |
| 分块 | **停顿 ≥1.5s 无条件切**（2026-11-11 补丁）；另 ≥12s 且停顿 ≥0.5s 切、25s 强制切；前后各留 2s | 防 Wav2Vec2 累计漂移；长空档（OP/静止画面）不得吞进同块 |
| 尾字幻觉熔断 | 单字 >0.6s → 截到 `start+0.3` | Hallucination Guard |
| 最大跨度 | `chars*0.35 + 1.2` s | 防长静音拉长 |
| 促音桥接 | 下一岛 <0.300s → 延伸到岛尾 | 促音吞字保护 |
| 最短时长保底 | `e < s+0.3` → `s+0.6` | 初始化保底 |
| Phase 5 | `MIN_GAP=0.033`、`MIN_DURATION=0.4`、起点单调 +0.1 | Forward-Push |
| 逐行匹配率 | <40% 判失败、不推进指针；前视 40 字 | `get_row_chars_robust` |
| QC 密度 | >12 c/s = HIGH_DENSITY；<2 c/s 且 >1.5s = LOW_DENSITY | 需复核 |
| QC 模型 | faster-whisper `medium`，`download_root=/mnt/e/AI_Models/Whisper` | 仅复听 flagged 行 |

> 旧文档写的「最小 0.5s / 间隔 50ms」是 V22 遗留，**以引擎的 0.4s / 33ms 为准**。

模型位置：
| 用途 | 路径 |
|---|---|
| Whisper large-v3-turbo | `/mnt/e/AI_Models/Whisper/large-v3-turbo.pt` |
| Whisper medium（QC） | `/mnt/e/AI_Models/Whisper/medium.pt` |
| Wav2Vec2 JA 对齐 | `/mnt/e/AI_Models/huggingface/hub/models--jonatasgrosman--wav2vec2-large-xlsr-53-japanese` |
| Silero VAD | `/mnt/e/AI_Models/torch/hub/snakers4_silero-vad_master` |

---

## 5. 引擎缺陷（已知，禁止擅自“修好”）

| # | 缺陷 | 影响 | 处置 |
|---|---|---|---|
| D1 | `strip_punctuation` 正则里是 mojibake 字符（`銆傘€侊紒锛`），**日文标点实际没被剥离** | 字数/密度统计偏高，逐行匹配率偏低，可能多出 `NO_WHISPERX_MATCH` | 要修必须 A/B：挑 5 集已交付成品重跑，中位偏移 ≤50ms 且 flagged 不增加才可合并 |
| D2 | `batch_process.base_dir` 是 mojibake 路径 | 裸跑 `python master_aligner_v26.py` 不落到正确目录 | 一律用剧名适配脚本直接调 `align_one` |
| D3 | QC 只复听 flagged 行，非全量；`MISMATCH` 阈值 0.3 偏松 | 漏检 | 交付前目视抽查首/中/尾各 10 条 |
| D4 | 文件内注释与 docstring 是 mojibake | 不影响运行 | 禁止为“美化”重写（制造 diff 噪音，且 R6 要求回归） |
| D5 | `WHISPER_MODEL_ROOT` 硬编码 `/mnt/e/AI_Models/Whisper` | 换机即失效 | 换机时同步改这里，其余不动 |
| D6 | 长句时长不足：源字幕若给长句只留 <1s，引擎按「匹配到的字符」定结束点，可能只覆盖句首（实测「しかし 厳島はいい所ですな」只落到「しかし」） | 成品出现 HIGH_DENSITY／MISMATCH，字幕闪得太快 | QC 里 `HIGH_DENSITY` + `MISMATCH` 同时出现的行要人工复核；根治需加「长句最短时长」规则，属 R6 范围，须 A/B |
| D7 | QC 的 `Heard` 是 0.4~3s 短片段复听，medium 模型易幻觉（日语常见 boilerplate 如「ご視聴ありがとうございました」） | `MISMATCH` 假阳性偏高（平家物语实测约 5.7%） | 不要把 `MISMATCH` 当结论；按 D6 的方式配合时长/密度一起看 |

---

## 6. 执行方式：单集 vs 批量

| 规模 | 做法 |
|---|---|
| 1–2 集 | 主会话直接跑，但必须前台可见、边跑边读 log |
| ≥3 集或预计 >10 分钟 | **必须** `subagent`（DSH 原生），主会话只做素材准备与验收 |

子 agent 任务模板（把 `<...>` 全部替换成实际值）：

```
字幕对齐任务：<剧名> EP<起>-EP<止>（共 N 集）。

1) 先跑 check_env.sh，任何 FAIL 立即回报，不要继续。
2) 写 /mnt/c/Users/zhao-/.dsh/tmp/run_v26_<剧名>_<起>_<止>.py，sys.path 指向
   /mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu，逐集调用
   align_one(wav, srt, out, vad_mode="hybrid") + quality_check_and_autofix(...)
3) 输出到 /mnt/e/短剧配音字幕对齐/output/<剧名>/，命名 <片名>_<集数>_speedy_V26.srt
4) 每集跑完立刻执行 validate_srt.py <原始> <成品>，把结果贴进回报。
5) 回报：每集 flagged 数、QC 报告路径、validate 结果、失败原因。
禁止修改字幕文本；禁止跳过 validate。
```

---

## 7. 验收门槛（全 PASS 才算完成）

```bash
PY=~/miniconda/envs/stable-ai/bin/python
V=/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu/validate_srt.py

$PY $V --self <原始.srt>                 # 单文件：结构 + 块内重复 + 时长
$PY $V <原始.srt> <成品.srt>             # 双文件：文本一致性 + 覆盖率 + 重叠 + 时长
```

| 门 | 判据 |
|---|---|
| STRUCT | 序号 1..N 连续，块间有空行，无 `\r` |
| DUP | 块内重复行 = 0（`A\nA`、`A\n-A` 均算重复） |
| COUNT | 输出条数 == 输入条数 |
| TEXT | 每条文本逐字符一致（忽略 `\r` 与行尾空格） |
| INDEX | 序号严格递增且从 1 开始 |
| ORDER | 起点单调递增，无倒序 |
| GAP | `end[i] <= start[i+1] - 0.033 + 2ms` |
| DUR | 每条时长 ≥ 0.4s − 2ms（末条可放宽） |
| 密度 | 报告 2.0–12.0 c/s 以外的条目，超阈值必须人工复核并在汇报中列出 |
| QC | 每集 QC 报告 + Auto-Fix 日志存在，flagged 明细已读 |
| 交付 | 只交付 `.srt` 与 `qc_reports/`；临时文件 `.temp/` 必须清掉 |

---

## 8. 与其他副本的关系（同步规则）

| 位置 | 状态（2026-11-11 已同步） | 处置 |
|---|---|---|
| 本目录（DSH） | **真源**，引擎 `271a6237…` | 一切修改在此发生 |
| `~/.openclaw/workspace/master_aligner_v26.py` | 同 hash 运行副本 | 只作为运行副本；改引擎后同步 |
| `~/.openclaw/workspace/skills/subtitle-align-skill(GPU)/` | 引擎已同 hash；文档为 07-10 母本 + 指针 | 文档仅作历史，正文以本文件为准 |
| `C:\Users\zhao-\.agents\skills\subtitle-align-skill-gpu\` | 引擎已同 hash；Codex 移植文档 + 指针 | 文档保留其英文 description，正文以本文件为准 |
| `C:\Users\zhao-\.gemini\config\skills\subtitle-align-skill\` | 引擎已同 hash（原为 06-03 旧版，缺去重）；文档 + 指针 | 文档保留去重红线原文，正文以本文件为准 |

上述三处的 `SKILL.md` 顶部都插入了指向本文件的指针（`SKILL.md.bak-20261111` 为改前备份）。

同步引擎（改完本目录后执行）：

```bash
SK=/mnt/c/Users/zhao-/.dsh/skills/subtitle-align-skill-gpu
cp -p "$SK/master_aligner_v26.py" ~/.openclaw/workspace/master_aligner_v26.py
cp -p "$SK/master_aligner_v26.py" "/home/zhaoyi/.openclaw/workspace/skills/subtitle-align-skill(GPU)/"
cp -p "$SK/master_aligner_v26.py" /mnt/c/Users/zhao-/.agents/skills/subtitle-align-skill-gpu/
cp -p "$SK/master_aligner_v26.py" /mnt/c/Users/zhao-/.gemini/config/skills/subtitle-align-skill/
sha256sum "$SK/master_aligner_v26.py"   # 4 处必须一致
```

**不许反向同步**（把别的副本的 SKILL.md 拖回来覆盖本文件）。

---

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-11 | **引擎补丁（A/B 通过）**：Phase 2 分块新增「停顿 ≥1.5s 无条件切」。修复长空档被吞进同一块、块内首句被对齐到 OP/静音的问题（平家物语 EP01 实测 #41 −112.7s、#207 −73.4s 两处错位 → 修复后 +0.4s/+0.06s）。回归：中位偏移不变 +64ms，最大偏差 112.7s→4.35s，flagged 38→28，耗时 240s→120s。engine.sha256 同步更新为 `271a6237…` |
| 2026-11-11 | 统一严格版：合并 4 处副本；补入 Antigravity「块内重复行」红线（此前 DSH 版缺失）；删除对 openclaw `sessions_spawn`/`message` 的死引用，改为 DSH `subagent`/`present`；引擎升到 10-18 版（含 Phase 0 去重）并加 sha256 锁定；新增 `check_env.sh` / `validate_srt.py` 与 7 道验收门；参数表改为引擎实际值；三处宿主副本引擎同步到同一 hash 并加统一版指针 |
| 2026-10-18 | 引擎新增 Phase 0 块内重复行去重 |
| 2026-09-21 | Codex 移植版（去飞书化） |
| 2026-07-20 | Antigravity 版加「严禁块内重复行」红线 |
| 2026-07-10 | openclaw 母本 |
