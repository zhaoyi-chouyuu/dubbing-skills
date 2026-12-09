# Qwen 本地试跑与找句证据

## 本地模型与调用

- 在运行推理的环境中选择可读的模型根目录。组合目录为 `Qwen3-ASR-1.7B` 和 `Qwen3-ForcedAligner-0.6B`。
- 优先在 WSL 的独立 `qwen-asr` 环境使用 Transformers 后端和 CUDA，记录包版本、实际设备与模型指纹。先检查模型目录和 CUDA，再以小批量验证。显存不足时先减批或分开加载模型。使用 CPU 时记录原因。
- 日语用 `language="Japanese"`。用 `Qwen3ASRModel.from_pretrained(本地ASR路径, dtype=torch.bfloat16, device_map="cuda:0", ...)`，需要给原始转写打时间戳时传入本地 `forced_aligner` 路径及相应设备参数，调用 `transcribe(..., return_time_stamps=True)`。
- 给已知台词对齐时，单独用 `Qwen3ForcedAligner.from_pretrained(本地对齐模型路径, dtype=torch.bfloat16, device_map="cuda:0")`，调用 `align(audio=音频窗, text=已知日文, language="Japanese")`，读取 `text/start_time/end_time`。按安全边界划窗，每窗最多 5 分钟，窗口时间戳加原始音频偏移还原。记录窗范围、源文件哈希、文本来源和对应 ID。区分原始 ASR 转写、转写时间戳和用已知文本得到的强制对齐时间戳。

接口与限制见 [Qwen3-ASR 官方模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) 和 [Qwen3-ForcedAligner 官方模型卡](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)。

## 找句与验收衔接

1. 扫描完整角色源录音的波形活动。按安全窗口对演员实际发声作无台词提示的日语 ASR，把原始转写和时间戳还原到演员源时间线。对长条保留窗口偏移与重叠去重依据，短反应声和转写缺口结合波形与复听核实。
2. 在内容与角色已匹配的候选窗口，才对该句最终台本文字做强制对齐。以源录音为准核对完整句首、尾音、呼吸和接缝，逐条记录源片段、台本 cue ID、ASR、对齐和波形证据。强制对齐成功本身无法证明演员确实念了输入文字。
3. 试跑候选放独立工作目录。现有复听链会检查 Whisper 缓存的模型、权重和源音频哈希。Qwen 正式接入需要支持相应的模型指纹、源音频绑定、原始转写与按时间窗复算证据，并通过复听、波形全覆盖、渲染复测和放行入口的回归验证。始终用实际模型标识记录证据。
