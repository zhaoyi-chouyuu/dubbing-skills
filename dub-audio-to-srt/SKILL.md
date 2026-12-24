---
name: dub-audio-to-srt
description: Make the final Japanese SRT for a finished dub from the Japanese script plus the dub audio (wav, mp4 or mix). Use when the user hands over 配音完成的音频 and wants 日语字幕 / SRT, or asks to 重新对时间 after dubbing. Splits the lines, aligns once with Cohere, drops punctuation and reaction sounds, lays out the lines and delivers the SRT directly. For retiming an SRT whose cue count must stay the same, use subtitle-align-skill-gpu instead.
---

# 配音音频 → 日语成品 SRT

输入：带标点的日语台本 SRT（时间可以不准），加上配好的日语音频。输出：一份能直接导入的 SRT。

用户要的是 SRT，拿到就用。按下面四步走完就交付，中间不加步骤。

## 不要做的事

- **不加 `--cross-check`，不等 MFA 重对（用 `--no-rescue`）。** Cohere 直接对完就够。
- **不为了对齐先做人声分离。** 直接用给的音频对；手头已经有分离好的人声就用人声。听写大面积对不上，再考虑分离。
- **不改台词。** 声音和台本不一样时，写在回复里告诉用户。
- **不说自己听过。** 除非真有能听音频的工具，否则只说「自动检查标出来的」。

## 步骤

`SK` 是本 skill 的目录，`W` 是一个新的工作目录。

**1. 拆台词**

```bash
python3 $SK/scripts/dub_srt.py split 台本.srt --work $W
```

台本是 xlsx 或 PDF 时，先按最新版导出成 SRT，每句台词一条，保留标点，念不出来的字（舞台说明、画面字）去掉。

看一遍 `$W/pieces.tsv`。`drop` 列写 `x` 的是反应音（ああ、ええ、へへへっ 等）：会参与对齐，但不上字幕。标错了就改。要改拆法也在这里改，改完运行 `split --from-tsv --work $W`。

**2. 用 Cohere 对一次**

用 `subtitle-align-skill-gpu` 的新版，参数以它的 `--help` 为准：

```bash
# Windows / WSL，有显卡
~/miniconda/envs/cohere-asr/bin/python <subtitle-align-skill-gpu>/new/align_new.py \
  --audio 配音.wav --srt $W/align_input.srt --out $W/aligned.srt --engine cohere --no-rescue

# Mac，没有显卡：用 Nano
source ~/Documents/ChatGPT/dubbing-runtime/env.sh
dubbing align --audio 配音.wav --srt $W/align_input.srt --out $W/aligned.srt --engine cohere-nano --no-rescue
```

退出码 1 表示有条目要复核，不是失败，接着做下一步。6 分钟的音频在 Mac 上约 1 分钟。超过 5 分钟没有结果就停下来查原因，并告诉用户。

外置硬盘写入报硬链接错误时，先输出到本机，再复制过去。

**3. 生成成品**

```bash
python3 $SK/scripts/dub_srt.py build --work $W --aligned $W/aligned.srt \
  --qc $W/qc_reports/aligned_QC.json --out 剧名_0001_日本語.srt --screen horizontal
```

竖屏短剧用 `--screen vertical`（默认，每行 12 字），横屏用 `horizontal`（每行 16 字），都是最多两行、共 24 字。项目另有规定时加 `--line 11` 这样的参数。

- 「格式问题，要改」：在 `pieces.tsv` 的文字里加 `/` 指定断行，加 `--force` 重跑这一步。只加 `/` 不用重新对齐。
- 「自动断行」：扫一眼语义，断得不对同样用 `/` 改。

**4. 交付**

把 SRT 附在回复里，说清三件事：一共几条、时间来自配音音频、哪几条要用户听（用成品编号和时间，照抄「时间要听一下」的列表）。连续好几条都标了 `ASR_MISMATCH` 或 `MOVED_FAR`，说明可能整段错位，要单独提醒，并提出只为这一段去掉 `--no-rescue` 重跑。

用户在等的时候先发 SRT，放进硬盘、整理报告这些都放到后面。

## 脚本处理的格式

- 标点全部去掉，句中的换成一个半角空格；`（…）` 里的说明不上字幕。
- 同一句台词里，停顿不到 0.9 秒的拼成一条，更长的拆开。
- 每条至少 0.5 秒，相邻两条至少隔 33 毫秒。
- UTF-8 BOM、LF 换行。已有的成品不会被覆盖，除非加 `--force`。
- 台词和对齐结果有一个字不一样就停下，不写成品。

## 测试

```bash
python3 scripts/test_dub_srt.py
```

第 1、3 步用《悪女の変身》（6 分钟，121 段 → 103 条）核对过。配音对齐由 `subtitle-align-skill-gpu` 负责，它的验证情况见该 skill。
