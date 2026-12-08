# Claude Code 短剧配音 Skills

日语短剧配音与字幕相关的 Claude Code skills（由 Codex 版本迁移并适配 Claude Code）。

| Skill | 用途 |
|---|---|
| `dubbing-script-preparation` | 配音素材发现、准备与匿名 Speaker 草稿（beta1.6） |
| `dubbing-script-automation` | 配音台本自动化（beta1.6），交付三份日文 Excel |
| `dubbing-vocal-assembly` | 按台本/字幕逐句剪辑并对齐配音 |
| `subtitle-align-skill-gpu` | 字幕时间码对齐：新版默认 Cohere Transcribe 2.0 强制对齐（Nano 省显存，MFA 轻量备选）；说「用传统版」走 V26（WhisperX / Qwen） |
| `shortdrama-text-standards` | 短剧字幕文本规范与质检 |
| `cms-jp-postdub-subtitle-formatting` | 配音后日文字幕格式整理 |
| `cosyvoice3-voice-cloning` | CosyVoice3 声音克隆 WebUI |
| `style-bert-vits2-tts` | Style-Bert-VITS2 语音合成 |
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
gh repo clone zhaoyi-chouyuu/claude-dubbing-skills "$env:USERPROFILE\.claude\skills"
```

之后更新：

```powershell
git -C "$env:USERPROFILE\.claude\skills" pull
```

安装或更新后需新开一个 Claude Code 会话才会加载。

## 运行环境要求

Skill 文件可以直接同步，但脚本依赖本机环境。另一台电脑需要具备相同配置，否则需修改各 `SKILL.md` 中的路径：

- Windows 用户目录为 `C:\Users\zhao-`（路径写死在各 `SKILL.md` 中）
- `E:\AI_Models`：模型与 Windows Python 环境 `envs\windows\speaker-evidence312`
- WSL2 Ubuntu，conda 环境 `/home/zhaoyi/miniconda/envs/stable-ai`
- NVIDIA GPU（CUDA）
- 字幕对齐工作目录 `E:\短剧配音字幕对齐`
