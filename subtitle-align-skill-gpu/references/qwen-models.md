# Qwen 本地试跑与候选验收

## 本地模型与调用

- Windows 权重根目录为 `E:\AI_Models`，WSL 对应 `/mnt/e/AI_Models`。组合目录为 `Qwen3-ASR-1.7B` 和 `Qwen3-ForcedAligner-0.6B`。
- 优先在 WSL 的独立 `qwen-asr` 环境使用 Transformers 后端和 CUDA，记录包版本、实际设备与模型指纹。先检查模型目录和 CUDA，再以小批量验证。显存不足时先减批或分开加载模型。使用 CPU 时记录原因。
- 日语用 `language="Japanese"`。用 `Qwen3ASRModel.from_pretrained(本地ASR路径, dtype=torch.bfloat16, device_map="cuda:0", ...)`，需要给原始转写打时间戳时传入本地 `forced_aligner` 路径及相应设备参数，调用 `transcribe(..., return_time_stamps=True)`。
- 给已知台词对齐时，单独用 `Qwen3ForcedAligner.from_pretrained(本地对齐模型路径, dtype=torch.bfloat16, device_map="cuda:0")`，调用 `align(audio=音频窗, text=已知日文, language="Japanese")`，读取 `text/start_time/end_time`。按安全边界划窗，每窗最多 5 分钟，窗口时间戳加原始音频偏移还原。记录窗范围、源文件哈希、文本来源和对应 ID。区分原始 ASR 转写、转写时间戳和用已知文本得到的强制对齐时间戳。

接口与限制见 [Qwen3-ASR 官方模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 和 [Qwen3-ForcedAligner 官方模型卡](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)。

## 从候选时间戳到 SRT

1. 冻结原字幕，画面字单独核时。根据 VAD、波形和原时间线划定带上下文的对白窗，用已确认字幕正文作为对齐输入，按 cue ID 映射首尾时间。原始 ASR 只用于独立复核语音内容、异常与漏匹配。遇到重复、叠说、边界越窗、缺失或无法可靠映射时，保留原文与 ID，记录待复核项并结合声音判断。
2. 候选 SRT 只更新对白时间码。核对条数、顺序、正文、换行、画面字、真实首尾与重叠，运行技能现有验证器和接缝扫描。QC 记录 Qwen 实际覆盖、模型版本、未解决项和用到的复听证据。
3. 当前候选独立于 V26。正式接入需验证 Qwen 输出到 SRT 的映射与各项交付验收，并在授权样本上完成回归验证。报告按实际模型和实际完成的检查填写。
