# ASR 疑点、短叹气和感叹词的原音复听

本流程只用于本剪辑 skill 的原音听辨。ASR 与台本、字幕表意一致的普通对白沿用逐句匹配。ASR 无词、实词不同、有增删、疑似错读人名或否定词、人工标疑，以及**每个短叹气、感叹词和非语言反应**，使用 Antigravity 的 `gemini-4-hydrogen-low --effort low`。程序忽略空格、标点、全半角及等读平片假名差异；其余文字差异保守送复听。同句有多个反应时，依照 [目标登记与成品复测](output-verification.md) 登记各自 ID。词表只辅助查漏，不能代替听演员整轨和核对反应清单。

以下为当前 Whisper 正式验收路径。选择 [Qwen 试跑](qwen-models.md) 时保留实际模型标识，仍按听审要求独立保存与核对原音证据。现有缓存验收入口只识别 Whisper 的证据格式。

1. **用固定模型转写演员整轨。** 日语 ASR 使用 Whisper large-v3-turbo 的本地 faster-whisper 转换权重；优先 CUDA FP16。先运行 `transcribe-source --audio actor.wav --cache-dir asr-cache`，获得整轨日语原始转写与词时间戳。命令不开 VAD，不给台本文字提示；检测设备、模型指纹和使用 CPU 的原因均写入缓存。按波形与内容确定每个事件的源焦点后，使用同一命令加 `--spans spans.tsv --observations observations.tsv`，读取已有缓存导出逐条 ASR。spans.tsv 每行包含 cue_id、source_start、source_end 和可选 review_reason，窗口用演员录音时间；相对路径均以相应表格目录为基准。对齐不可靠、ASR 低置信或词跨界会进入复听。

   **保存原始候选。** 在已准备的 `targets.tsv` 对应范围内建 `observations.tsv`。每个原子 cue 或反应各一行，连读也保留独立 ID。逐条记录 cue_id、source_path、source_start、source_end、raw_asr 和 review_reason；导出命令同时绑定 ASR 模型、缓存路径和哈希。路径可相对于表，起止是演员源轨秒数。引用导出的原始 ASR；没有词时导出为空。语义、读音、归属或异常波形可疑时在 `review_reason` 写明，即使 ASR 字面相同也会复听。强制对齐可辅助定位，原始 ASR 必须来自上述模型。不得用台本文字覆盖 ASR 来消除差异。
2. **在建计划时执行。** `plan-reel --audio actor.wav --cue-tsv targets.tsv --role 角色 --source-match-tsv matches.tsv --asr-observations observations.tsv --plan role-plan.tsv`。批量工作表使用 `asr_observations` 列。也可先执行 `review-source-audio --targets targets.tsv --role 角色 --observations observations.tsv --out-dir listening`，再给建计划传 `--native-review listening/source-review.json`。分角色时观测表恰好覆盖该角色，目标表沿用全集团队共用的同一份。普通一致对白无需调用模型。首次或换机确认本机已登录的 `agy models` 列出上述模型。若 CLI 不在 PATH，`DUBBING_AGY` 可指向已安装的 agy 可执行文件。Windows 与 WSL 可执行文件通过挂载盘工作目录互通。
3. **先听，再比。** 程序从演员源录音提取无降噪、无门限、无淡化的 WAV，默认保留焦点前后各 2 秒，遇文件边界自然缩短。含人名、连读或多次录制时可用 `--context-seconds` 扩展上下文。第一轮是新建只读会话，模型只获匿名 WAV 和需关注的相对时段，逐字听写并描述短声和不确定处。保留 `blind.json` 后才开第二个新会话，给同一 WAV、盲听记录、原始 ASR 和目标文本，判定差异。两轮均核对实际模型、原生 `read_file` 完成的文件、会话和成功结束状态。原片对位仍按既有时间依据单独处理。
4. **按实际声音处理。** `asr_error` 保留演员实际念出的首尾和短词；`actor_variant` 记录实录、台本差异并核对角色、所选录次与完整表演，不改台本或拼字纠正演员；`reaction_confirmed` 保留核实的完整反应。需要查其他录次时先查清再接受源匹配。盲听不清、反应无法确认、焦点可能来自相邻句、模型不可用或没有原生读音回执时，保留源录音与带上下文的 `input/context.wav`，记 `unclear` 或 `pending`。无法定位焦点时先留整条演员原音和疑点记录，再串听确认范围。不得据此删除、当 NG 豁免或放行。换用范围更充分的上下文或核实正确录次后重新复核。
5. **复用与放行。** 同一素材和配置复用已有的有效盲听、比对记录。缺项、原 ASR 或源录音变动、听审结果过期都会阻止放行。旧计划需要关联新表后重建计划，可复用先前有效的 ASR、波形和源匹配。最终还要在成品 WAV 上逐句复测。模型判断演员念了什么，波形与成品实测负责具体的起止和截断检查。
