---
name: shortdrama-translation-subtitle
description: Translates short-drama SRT series from any source language, including English, Chinese, Korean and Spanish, into Japanese viewing or dubbing subtitles on the original timeline. Uses a series character card, optional pitch and timing hints, and original footage to verify speaker-dependent meaning during translation and again in the final deliverables.
---

# Multilingual short-drama subtitles into Japanese

Deliver one Japanese SRT per source episode, the series character card and a concise QC summary. Use viewing mode by default. Select dubbing mode for spoken-length constraints or AI dubbing prompts. Both modes support text-only drafts. Record outstanding footage checks in QC when the original video is unavailable.

Run the examples from this installed skill directory in PowerShell. Set `$src`, `$jp` and `$work` to absolute paths for the read-only source SRTs, separate Japanese outputs and project QC directory. The source-input scripts also accept the legacy alias `--eng`.

Follow the sibling [subtitle standards](../shortdrama-text-standards/SKILL.md) for all Japanese formatting and localization. For Chinese dramas, apply its kanji, renaming, name-reading and idiom rules. For non-CJK names, lock the katakana spelling and name separator from the established pronunciation.

```powershell
$skill = (Get-Location).Path
$std = Join-Path (Split-Path -Parent $skill) 'shortdrama-text-standards'
$py = (Get-Command python).Source
$media = @()
# When supplied, add the applicable pairs, e.g.
# $media += @('--vocals', $wavDir)
# $media += @('--video', $videoDir)
```

## Step 0. Discover inputs and select the mode

Run [srt_utils.py](scripts/srt_utils.py) on the selected source track. The final episode number joins files across prefixes, padding and optional suffixes such as `_ENG`, `_CHS`, `_KOR`, `_ES` and `_Vocals`. If several languages cover the same episode, select one track per episode. Inspect unmatched media, duplicate IDs and missing episodes. A missing WAV can fall back to an MP4 soundtrack. Missing media permits text-only processing for that episode.

```powershell
& $py scripts/srt_utils.py --src $src @media --out "$work/inventory.json"
```

## Step 1. Lock the cast and glossary once for the series

Skim every source episode, including introductions, address changes and late reveals. Fill in [the character card](references/character-card-template.md) as `character_card.md` in the project. Lock each recurring speaker's first person, second person by target, family/title address, register boundaries and proper-name spellings. Mark unknowns and cite evidence. Carry the same card across batches, dating revisions to the relevant cue.

## Step 2. Prepare speaker and duration hints

Run [extract_audio_hints.py](scripts/extract_audio_hints.py) once against the source timeline. Reuse its JSON and annotated text while revising Japanese. Regenerate when the source audio, text or timeline changes.

```powershell
& $py scripts/extract_audio_hints.py --src $src @media --out "$work/audio_hints.json" --annotated "$work/annotated.txt"
```

Each annotated row gives `[EP-IDX | srt_dur | voc_dur | F0 band:Hz | CUT] <source text>`. Durations are milliseconds. CUT means the previous cue ended at least 1,500 ms earlier. Active duration sums energy-active 10 ms windows. Silence yields zero active duration and unknown pitch. Missing media yields unknown measurements. A mixed soundtrack can include music in both measurements.

If the default Numba cache is unwritable, set `$env:NUMBA_CACHE_DIR = Join-Path $work 'numba-cache'` before starting audio extraction and reuse that directory on later runs.

WAV measurement requires NumPy, librosa and soundfile. MP4 audio also needs FFmpeg on PATH or imageio-ffmpeg. The requested librosa pYIN implementation runs on CPU at 75–360 Hz. The M, MID and F labels are review signals. A yelling man can reach 230–320 Hz, and phone filters, music, overlapping voices and octave errors can shift the estimate. Verify identity from the scene and character card.

## Step 3. Translate consecutive episodes in context

Translate 3–5 consecutive episodes together, using the previous ending and next opening at batch boundaries. For shorter series, read the whole available run. Review interruptions, subject carryover, off-screen replies and scene changes in sequence. Save each translation under its source basename in the Japanese output directory.

For each exchange, ask whether another plausible speaker would change what the audience understands about who did something, received an offer, owns something or is related to whom. Apply this test even to a fluent, pronoun-free line with no automated flags. For every such cue, play the original scene with sound, including the lead-in and response, before settling the Japanese wording. Establish who speaks, whom they address and whom or what action they mean. Follow the voice across cuts and check mouth movement, especially when the camera shows a listener.

Keep one entry per such cue in the project's existing QC notes. Record the source episode, time and line, the roles relevant to its meaning, the scene evidence and the Japanese wording. When the original is missing or the scene leaves the roles unclear, flag the specific uncertainty and retain the source ambiguity where possible. Leave the footage check open until there is evidence.

- Copy every cue index and timestamp line exactly, including number padding and punctuation. Preserve cue order and count. Edit only subtitle text.
- English fragments and subject omission in Chinese, Korean, Spanish or Thai can leave the agent unclear. Add a Japanese first- or second-person pronoun only when the speaker and referent are verified. Otherwise preserve the omission and flag any ambiguity that changes the meaning.
- Enforce the sibling standard. The hard delivery limits here are 11 characters per line, two lines, 22 characters per cue and 20 CPS, counting punctuation and spaces. Remove duplicate identical lines within a cue. Preserve intentional repetition in separate cues.
- Use halfwidth `?`, `!`, `...`, `｢｣`, space and digits. Remove sentence-final periods. Preserve fullwidth name separator `・` and long-vowel mark `ー`. Check semantic line breaks, names, actions and plot details after shortening.
- In dubbing mode, read the Japanese aloud against active vocal duration first and the fixed subtitle window second. Preserve names, relationships, register and meaning when tightening.

## Step 4. Cross-audit and inspect flagged speakers

Run [audit_speaker_tone.py](scripts/audit_speaker_tone.py). `hard` identifies structural/format defects. `review` identifies possible pronoun additions, pitch/register conflicts, ambiguous short cues or father-address drift. Low F0 is below 155 Hz, high F0 above 185 Hz. Without an address map, the auditor surfaces variation across the series for checking. For speaker-specific locks, pass `--address-map` as shown in the card. Read [speaker pitfalls](references/speaker-pitfalls.md) for difficult cases.

```powershell
& $py scripts/audit_speaker_tone.py --src $src --jpn $jp --src-lang auto --hints "$work/audio_hints.json" --out "$work/audit.json" --fail-on-hard
```

`--src-lang auto|en|zh|ko|other` controls source pronoun matching. Auto detects scripts per cue and assumes English for plain Latin text. Set `other` for Spanish, French, Indonesian and other Latin-script sources. Pin `en`, `zh` or `ko` for a known track whose cues mix scripts.

In `other` mode, inspect short cues with explicit Japanese pronouns. Audio pitch hints, Japanese register/F0 checks, father-address checks, video contact sheets, pyopenjtalk timing and JPN_TXT export work for every source language.

Run [render_suspect_sheets.py](scripts/render_suspect_sheets.py) to supplement the scene checks with frames for script-flagged cues. Apply the Step 3 original-scene check to any additional speaker-dependent lines identified during this audit and add them to the QC notes. Supply the video directory if available. It prefers hardware decoding where the OpenCV backend supports it. Rendering needs OpenCV, Pillow and fonts covering both captions. Use `--font` to select a font for both.

```powershell
& $py scripts/render_suspect_sheets.py --audit "$work/audit.json" --video $videoDir --out "$work/sheets"
```

Inspect every 3×3 sheet listed in the current manifest **before changing speaker-dependent wording**. For ambiguous two-shots rerun with repeatable `--strip 1-7` selections or `--strips`; inspect the 15%, 50% and 85% frames alongside audible delivery and adjacent dialogue. The typical 30–50 suspects per 1,700 cues is a workload example. Review every flagged cue even when counts differ. Without video, omit `--video` to inventory unavailable evidence. Keep occluded/off-screen identities unresolved unless independent evidence establishes them. Patch justified changes, update the card, rerun the audit and inspect newly flagged cues. Retain evidence-backed exceptions in QC.

## Step 5. Verify and deliver

Run both sibling scripts directly on the complete Japanese folder after the final patch.

```powershell
& $py "$std/scripts/audit_subtitles.py" $jp --report "$work/compliance.csv" --fail-on-error
& $py "$std/scripts/audit_kana_marks.py" $jp
```

Review the CSV and kana hits. The sibling format script can report a valid final three-dot ASCII ellipsis as `SENTENCE_FINAL_DOT`. Confirm the exact punctuation in that cue, keep valid `...` and record the exception. Correct single periods, malformed ellipses and other violations. Re-run affected audits after each correction.

For optional dubbing measurement, run [check_dub_timing.py](scripts/check_dub_timing.py) in a Python environment containing NumPy, pyopenjtalk, its dictionary and voice. It uses the CPU Open JTalk/HTS engine. Inside WSL use mounted Linux paths for the skill, Japanese directory, hints and output. From the skill directory in a WSL shell run:

```sh
python scripts/check_dub_timing.py --jpn "$jp" --hints "$work/audio_hints.json" --out "$work/timing.json"
```

Read normalized pronunciation, mora, active-vocal comparison and synthesized duration (10 ms RMS speech span plus 100 ms). `over_SRT` means synthesis exceeds the fixed window. `TIGHT_OVER` also requires the following gap to be smaller than the overrun plus 150 ms and both adjacent gaps together smaller than the overrun plus 250 ms. The final cue has zero known trailing slack. Check close-ups and tightly packed replies first. Rephrase and remeasure or record a justified residual. Keep SRT timestamps fixed.

For requested dubbing TXT, run [export_jpn_txt.py](scripts/export_jpn_txt.py) against a dedicated prompt directory and verify it. The export retains the timestamp and text lines, with LF endings, UTF-8 without BOM, and no cue numbers or blank separators.

```powershell
& $py scripts/export_jpn_txt.py --jpn $jp --out "$work/JPN_TXT"
& $py scripts/export_jpn_txt.py --jpn $jp --out "$work/JPN_TXT" --verify
```

After the last edit, retime or export, reopen the actual files selected for delivery. Read the final dialogue in context to catch any newly speaker-dependent wording introduced during finishing. For every such line and every entry already in QC, compare the wording in each delivered SRT and TXT with the original scene. When a finished video is part of the delivery, play that passage and check the on-screen subtitles and audible dub as applicable. Locate each exchange by episode, scene time and neighboring dialogue across cuts, split or merged cues and renumbering.

Record the final file, time or cue span and outcome alongside each entry. If a final version changes the speaker, addressee or referent, correct the affected wording, regenerate affected deliverables within the task scope and reopen them to verify. Identify any unavailable final asset or unresolved attribution in QC. Count a cue as verified only after its actual deliverables and original footage have been checked.

Report mode, episode/cue coverage, timeline parity, format blockers, review dispositions by EP-IDX, missing evidence and unresolved speakers. In dubbing mode include timing coverage and remaining overruns. Identify the delivered SRT directory, card, QC summary and any requested TXT.
