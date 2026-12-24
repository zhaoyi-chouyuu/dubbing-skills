# 短剧配音工作指南与 Skills

本仓库记录日语短剧配音与字幕的共用流程、工具和验收规则，并提供可安装的技能与脚本。安装示例使用 Claude Code，本机 Codex 可沿用其宿主适配。

| Skill | 用途 |
|---|---|
| `dubbing-script-preparation` | 配音素材发现、准备与匿名 Speaker 草稿（beta1.6） |
| `dubbing-script-automation` | 配音台本自动化（beta1.6），交付三份日文 Excel |
| `dubbing-vocal-assembly` | 按台本/字幕逐句剪辑并对齐配音 |
| `subtitle-align-skill-gpu` | 字幕时间码对齐：新版默认 Cohere Transcribe 2.0 强制对齐（Nano 省显存，MFA 轻量备选）；说「用传统版」走 V26（WhisperX / Qwen） |
| `shortdrama-translation-subtitle` | 按原轴翻译成日文观看字幕或配音字幕，交付全剧角色卡与 QC |
| `anime-jp-zh-subtitles-test` | 日语动画原声听写、字幕文字归属与校对 |
| `shortdrama-text-standards` | 短剧字幕文本规范与质检 |
| `cms-jp-postdub-subtitle-formatting` | 配音后日文字幕格式整理 |
| `vocal-separation-ensemble` | 人声 / BGM 分离 |

### 配音台本 beta1.6：标准方案 / 实验方案

每个新项目开始时，会先询问这次用哪个方案，并把选择记录在准备包里，整个项目只用这一个方案：

- **标准方案**：原有流程，行为不变。
- **实验方案**（可选）：人声分离前置、按字幕句切分说话人、按簇比对声纹、每个角色保留多个声纹样本、证据分级加抽样盲审。人工确认关卡、盲审、QC 和交付规则与标准方案相同。

详见 `dubbing-script-preparation/references/experimental-track.md` 和 `dubbing-script-automation/references/experimental-track.md`。实验方案的阈值都是初始值，第一次用于正式交付之前，先拿一部已经交付过的作品回测。离线回归测试：

```powershell
python dubbing-script-preparation\scripts\test_subtitle_segmentation.py
python dubbing-script-automation\scripts\test_experimental_track.py
```

### 字幕对齐：新版 / 传统版

`subtitle-align-skill-gpu` 里有两个版本，每次任务只用一个：

- **新版（默认）**：Cohere Transcribe 2.0 强制对齐，2B 默认，显存紧张用 Nano，没有显卡或要轻量时用 MFA。传统版为了弥补 Whisper 缺陷而加的步骤都去掉了，改为生成 QC 标记供人复核。见 `subtitle-align-skill-gpu/references/new-workflow.md`。
- **传统版**：DeepSeek V26（WhisperX + wav2vec2，可选 Qwen），说「用传统版 / V26 / Whisper / Qwen」时使用，内容和以前一样。

离线测试（不需要显卡；在 WSL 里用新版的 Python 跑，需要 ffmpeg）：

```bash
~/miniconda/envs/cohere-asr/bin/python subtitle-align-skill-gpu/new/tests/test_core.py
~/miniconda/envs/cohere-asr/bin/python subtitle-align-skill-gpu/new/tests/test_pipeline.py
```

## 在另一台电脑上安装

`~/.claude/skills` 目录不存在或为空时，直接克隆到该位置：

```powershell
gh repo clone zhaoyi-chouyuu/dubbing-skills "$env:USERPROFILE\.claude\skills"
```

已有其他技能时，把仓库克隆到独立目录，再将需要的技能文件夹安装到宿主加载的位置。直接克隆安装后，在对应仓库目录更新：

```powershell
git -C "$env:USERPROFILE\.claude\skills" pull
```

安装或更新后需新开一个 Claude Code 会话才会加载。

## 跨电脑工作指南

按手头素材选择入口。已有正确 SRT 只改时间时，直接进入字幕对齐。已有最终台本和分角色录音时，从配音剪辑开始。

| 阶段和输入 | 默认工具与分支 | 交给下一阶段的结果 |
|---|---|---|
| 外语 SRT → 日语字幕 | shortdrama-translation-subtitle 结合 shortdrama-text-standards；默认观看模式，配音模式另查可说时长。用原片核实说话人相关译义 | 保留时间轴的逐集日文 SRT、角色卡、QC；缺原片的复核项单列 |
| 原片与字幕 → 台本 | preparation 建匿名 Speaker 底稿，记录标准或实验方案。用户确认准备包后，automation 用声纹、对白、画面判断角色，必要时用 TalkNet 辅证；首集确认、独立盲审和交付检查见各入口 | 已审角色映射及三份日文 Excel |
| 分角色录音 → 逐集配音 | vocal-assembly 按录音是否跨集、是否已粗对位选模式；默认 Whisper large-v3-turbo 配合波形找句。Qwen3-ASR 与 ForcedAligner 仅供指定试跑 | 重开成品 WAV，逐句核对开口、尾音与反应声，实际试听且放行检查通过后交付 |
| 音视频 → 人声或 BGM | vocal-separation-ensemble 用 WSL audio-separator、FFmpeg。BGM 默认 BS-Roformer，人声默认 MelBand，双模型仅在明确指定时运行 | 请求的音轨或换轨视频，视频检查流及片长 |
| 正确 SRT 和配音 → 校时 | subtitle-align-skill-gpu 默认 Cohere 2B，低显存可选 Nano。连续低匹配段按条件尝试 MFA，CPU 也可显式选择 MFA。传统 V26 单独选择 | 逐集 SRT 与 QC，保留条数、顺序、换行和正文。1.4 默认尾延长 0 ms，能量修正单端移动超过 300 ms 标记 EDGE_MOVED |
| 配音后日文字幕 → 排版 | shortdrama-text-standards 定义文字规范；CMS 交付另走 cms-jp-postdub-subtitle-formatting 的格式检查 | 逐集成品及格式审核结果 |

### 在 Mac 上使用

配音相关的 6 个 skill（台本准备、台本自动化、配音剪辑、人声分离、字幕对齐、配音后字幕格式）开头都有「macOS 运行」一节，写明 Mac 上的命令。先载入本机环境，再用 `dubbing` 命令；下面第 1–4 条里的 WSL、盘符和 conda 环境只适用于 Windows 电脑。

```bash
source "${DUBBING_RUNTIME:-$HOME/Documents/ChatGPT/dubbing-runtime}/env.sh"
```

### 在目标电脑定位工具

1. 从宿主实际加载的 skill 目录运行。准备与台本自动化、翻译与文字规范分别成对安装在同一父目录。Claude Code 示例使用用户目录下的 .claude/skills；Codex 使用其已配置的技能目录。审阅人记录使用实际宿主身份。
2. 先确定项目输入、独立输出、模型根目录及 Windows/WSL 各自的 Python。各参考文件中已有的盘符、conda 环境名和显卡型号属于部署示例。Windows 路径传给 WSL 前使用 wslpath 转换。优先复用已验证的 GPU 环境与模型。
3. 分离器通过 -Distro、-AiModelsRootWsl、-AudioSeparatorWsl 和 -FfmpegWsl 指定安装位置。字幕新版先在技能目录执行 bash new/check_env_new.sh，按需设置 COHERE_PY、COHERE_MODEL_DIR、COHERE_NANO_MODEL_DIR、MFA_BIN、MFA_ROOT_DIR；运行时用所选 Python 并核对入口帮助中的模型参数。日语 MFA 需要声学模型和词典 japanese_mfa。
4. 传统 V26 单独检查它的引擎和 Whisper/Qwen 环境。台本声纹、TalkNet、动画听写、Qwen 试跑仅在选择对应流程时准备。运行各入口的环境检查和小样，记录实际工具版本、模型、设备与输出位置。

台本 WSL 启动器支持 PowerShell 环境变量 DUBBING_WSL_PYTHON 或 -Python。翻译阶段的音高提示用 NumPy、librosa、soundfile；视频抽帧用 OpenCV、Pillow，配音时长估算用 pyopenjtalk。这些工具按需加载。V26 的 V26_ENGINE_DIR 指向包含 master_aligner_v26.py 和 engine.sha256 的锁定引擎目录；旧引擎的标准预检沿用原有模型与素材目录布局，使用其他挂载点时先映射对应目录，再运行严格预检。
