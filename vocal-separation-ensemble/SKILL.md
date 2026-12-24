---
name: vocal-separation-ensemble
description: "Separate BGM or vocal stems from local audio or video. Use BS-Roformer for BGM and MelBand Roformer for vocals; when the requested stem is unspecified, output BGM with BS-Roformer."
---

# Vocal Separation

Use this skill for local vocal separation in dubbing workflows. Choose the model by the requested deliverable:

- **BGM / vocal-removed output:** use **BS-Roformer**.
- **Vocal stem:** use **MelBand Roformer**.
- If the user does not specify a stem or deliverable, treat the request as BGM output and use **BS-Roformer**.

The wrapper batches inputs in one process, loads the selected model once, and emits the requested stem.

## macOS 运行

在 Mac 上用本节的命令，代替下文的 PowerShell、WSL 和 `E:\` 路径；流程、关卡和验收规则不变。只用 CPU。每个新终端、每次命令前先载入环境（运行目录不在这里时，改 `DUBBING_RUNTIME`）：

```bash
source "${DUBBING_RUNTIME:-$HOME/Documents/ChatGPT/dubbing-runtime}/env.sh"
```

```bash
dubbing separate "$input" --out-dir "$out"                               # BGM（BS-Roformer）
dubbing separate "$input" --out-dir "$out" --stem vocals                 # 人声（MelBand）
```

- 可以传多个文件或一个目录，目录只扫第一层。音频得到 `*_BGM.wav` 或 `*_Vocals.wav`，视频得到换好音轨的同名 MP4。
- 改分辨率用 `--scale 1440:2560`，覆盖已有成品用 `--overwrite`，保留中间文件用 `--keep-work`。`--stem ensemble` 只在用户明确要双模型时用。
- 外置硬盘不支持硬链接时，直接输出到上面会失败。先输出到本机目录，再复制过去。
- 只是给字幕对时间，不需要先分离人声。

## BGM / Vocal-removed Output (Default)

Run the PowerShell wrapper for one or more audio/video files, or a folder containing them:

~~~powershell
.\scripts\run.ps1 -Input "F:\project\01_original" -OutDir "F:\project\03_BGM_video"
~~~

- Audio input produces <source>_BGM.wav.
- Video input produces <source>.mp4 with the original video and BS-Roformer's instrumental stem as the new audio track.
- Input folders are scanned non-recursively for common audio/video formats.
- Sources are never changed. Existing outputs are refused unless -Overwrite is supplied.
- The wrapper creates temporary WAVs only while processing and removes them after a successful run. Use -KeepWork to retain them for review.

By default, the video stream is copied unchanged for speed. If the destination folder uses a required resolution, opt in to re-encoding:

~~~powershell
.\scripts\run.ps1 -Input "F:\project\01_original\episode.mp4" -OutDir "F:\project\03_BGM_video" -Scale "1440:2560"
~~~

For CUDA systems, -UseAutocast is an optional speed setting; use it only after confirming that the output quality is acceptable for the project.

## Vocal Stem Instead

To output the vocal stem rather than BGM, pass `-Stem Vocals`; this selects MelBand Roformer. This applies to either audio or video input; video output retains the source video and replaces its audio with the vocal stem.

## Advanced Dual-Model Ensemble

scripts\auto_ensemble_separator.py remains available for an explicitly requested BS-Roformer + MelBand vocal ensemble. It is for clean vocal-reference preparation, not the normal BGM-video path. Do not use it by default, and do not invoke it once per file for a batch.

## Local Runtime

- WSL distribution: Ubuntu
- Audio-separator 可通过 -AudioSeparatorWsl 或 AUDIO_SEP_BIN 指向 WSL 中可执行的绝对路径；模型根目录用 -AiModelsRootWsl 指定。
- MelBand model: /mnt/e/AI_Models/UVR/models/roformer/vocal_melband/vocals_mel_band_roformer.ckpt
- WSL FFmpeg is used to extract audio from video and mux finished BGM video.

Before delivering video output, verify that each file has both video and audio streams and that its duration is close to the source.
