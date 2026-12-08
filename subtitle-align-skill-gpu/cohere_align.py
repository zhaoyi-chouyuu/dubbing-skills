#!/usr/bin/env python3
"""已知正确文本的字幕时间轴对齐（新版）。默认 Cohere Transcribe 2 (2B)，可选 Nano 或 MFA。

只改时间码；正文、编号、顺序、换行原样保留。旧时间码不参与对齐（整段文本对整段音频）。

单集:  python cohere_align.py --audio 01.wav --srt 01.srt --out out/01.srt
批量:  python cohere_align.py --manifest jobs.json      # [{"audio":..,"srt":..,"out":..}, ...]
引擎:  --engine cohere（默认，在 cohere-asr 环境运行） | nano（同上） | mfa（CPU，调用 mfa 环境）
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
MODELS = {"cohere": "/mnt/e/AI_Models/cohere-transcribe-2.0",
          "nano": "/mnt/e/AI_Models/cohere-transcribe-2.0-nano"}
MFA_BIN = os.path.expanduser("~/miniconda/envs/mfa/bin")
MFA_NAMES = {"ja": ("japanese_mfa", "japanese_mfa"), "en": ("english_mfa", "english_mfa")}
MIN_DUR, MIN_GAP = 0.4, 0.033
STAMP = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"
TIMELINE = re.compile(STAMP + r"\s*-->\s*" + STAMP)


def read_srt(path):
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp932"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeError:
            continue
    else:
        raise ValueError(f"无法识别编码: {path}")
    cues = []
    for block in re.split(r"\n[ \t]*\n\s*", text.replace("\r", "").strip("\n")):
        lines = block.split("\n")
        m = TIMELINE.fullmatch(lines[1].strip()) if len(lines) >= 3 else None
        if not m or any(TIMELINE.search(x) for x in lines[2:]):
            raise ValueError(f"SRT 结构损坏，请先修复（第 {len(cues) + 1} 块）: {block[:60]!r}")
        v = [int(x) for x in m.groups()]
        cues.append({"index": lines[0].strip(), "lines": lines[2:],
                     "start": v[0] * 3600 + v[1] * 60 + v[2] + v[3] / 1000,
                     "end": v[4] * 3600 + v[5] * 60 + v[6] + v[7] / 1000})
    return cues


def stamp(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if unicodedata.category(c)[0] in "LN")


def spoken(lines, lang):
    """送去对齐的文字：去掉标签、整段括号注记、※ 之后的注记、行首对话横杠。正文本身不改。"""
    out = []
    for line in lines:
        line = re.sub(r"<[^>]+>|\{[^}]*\}", "", line)
        line = re.sub(r"（[^（）]*）|\([^()]*\)|【[^【】]*】", "", line.split("※")[0])
        out.append(re.sub(r"^\s*[-－–—]\s*", "", line).strip())
    return ("" if lang in ("ja", "zh") else " ").join(x for x in out if x)


def load_audio(path):
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "a.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", str(SR),
                        "-c:a", "pcm_s16le", wav], check=True)
        return sf.read(wav, dtype="float32")[0]


class Cohere:
    def __init__(self, model_dir):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        if not torch.cuda.is_available():
            raise SystemExit("CUDA 不可用；确认显卡，或改用 --engine mfa")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()

    def align(self, audio, text, lang):
        inputs = self.processor.apply_transcription_request(audio, language=lang).to(
            self.model.device, dtype=self.model.dtype)
        with self.torch.inference_mode():
            enc = self.model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                                           output_hidden_states=True)
            logits = self.model.get_alignment_logits(enc, inputs["input_features"], inputs["attention_mask"])
        res = self.processor.align_word_timestamps(
            text, logits, inputs["attention_mask"], language=lang, audio_chunk_index=inputs.get("audio_chunk_index"))
        res = res[0] if isinstance(res, list) else res
        if res.get("alignment_error"):
            print("  对齐器提示:", res["alignment_error"])
        return [(c["text"], float(c["timestamp"][0]), float(c["timestamp"][1])) for c in res["chunks"]]


class Mfa:
    def align(self, audio, text, lang):
        if lang not in MFA_NAMES:
            raise ValueError(f"MFA 未配置语言 {lang}")
        acoustic, dictionary = MFA_NAMES[lang]
        env = {**os.environ, "PATH": MFA_BIN + os.pathsep + os.environ["PATH"]}
        with tempfile.TemporaryDirectory() as tmp:
            corpus, out = Path(tmp, "corpus"), Path(tmp, "out")
            corpus.mkdir()
            sf.write(corpus / "a.wav", audio, SR, subtype="PCM_16")
            (corpus / "a.txt").write_text(text, encoding="utf-8")
            run = subprocess.run([f"{MFA_BIN}/mfa", "align", str(corpus), dictionary, acoustic, str(out),
                                  "--output_format", "json", "--clean", "--single_speaker",
                                  "--beam", "100", "--retry_beam", "400"], env=env, capture_output=True, text=True)
            found = list(out.rglob("a.json"))
            if not found:
                raise RuntimeError("MFA 对齐失败:\n" + run.stderr[-2000:])
            data = json.loads(found[0].read_text(encoding="utf-8"))
        return [(w, s, e) for s, e, w in data["tiers"]["words"]["entries"] if w not in ("<eps>", "")]


def map_to_cues(texts, tokens):
    """字符级匹配把词时间映射回字幕条。返回每条 (start, end, 首尾是否直接匹配, 匹配率)。"""
    ref, owner = "", []
    for n, t in enumerate(texts):
        ref += norm(t)
        owner += [n] * len(norm(t))
    hyp, times = "", []
    for word, s, e in tokens:
        w = "\0" if word == "<unk>" else norm(word)  # 词典外的词保留时间，不参与文字匹配
        hyp += w
        times += [(s, e)] * len(w)
    at = [None] * len(ref)
    direct = [False] * len(ref)
    for op, a, b, c, d in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(b - a):
                at[a + k], direct[a + k] = times[c + k], True
        elif op == "replace" and "\0" in hyp[c:d]:  # <unk> 按位置分给未匹配的原文字符
            for k in range(b - a):
                at[a + k] = times[c + k * (d - c) // (b - a)]
    result = []
    for n in range(len(texts)):
        ids = [i for i, o in enumerate(owner) if o == n]
        hit = [at[i] for i in ids if at[i]]
        if not hit:
            result.append(None)
            continue
        edges = bool(at[ids[0]] and at[ids[-1]])
        result.append((min(s for s, _ in hit), max(e for _, e in hit), edges, sum(direct[i] for i in ids) / len(ids)))
    return result


def process(engine, job, args):
    t0 = time.time()
    if os.path.abspath(job["out"]) == os.path.abspath(job["srt"]):
        raise ValueError("输出不能覆盖原字幕")
    cues = read_srt(job["srt"])
    audio = load_audio(job["audio"])
    total = len(audio) / SR
    texts = [spoken(c["lines"], args.language) for c in cues]
    sep = "" if args.language in ("ja", "zh") else " "
    spans = map_to_cues(texts, engine.align(audio, sep.join(t for t in texts if t), args.language))

    flags = [[] for _ in cues]
    times = []
    for n, (cue, span) in enumerate(zip(cues, spans)):
        if "※" in "".join(cue["lines"]):
            flags[n].append("NOTE_※未送入对齐")
        if span is None:
            flags[n].append("KEPT_ORIGINAL_未对齐(画面字/注记/匹配失败)")
            times.append([cue["start"], cue["end"]])
            continue
        start, end, edges, ratio = span
        if not edges or ratio < 0.6:
            flags[n].append(f"LOW_MATCH_{ratio:.0%}")
        start, end = max(0.0, start - args.pad_in), min(total, end + args.pad_out)
        per_char = (span[1] - span[0]) / max(1, len(norm(texts[n])))
        limit = 0.6 if args.language in ("ja", "zh") else 0.3
        if len(norm(texts[n])) > 1 and (per_char > limit or per_char < 0.03):
            flags[n].append(f"RATE_{per_char:.2f}s/字")
        seg = audio[int(span[0] * SR):int(span[1] * SR) + 1]
        if len(seg) == 0 or 10 * np.log10(np.mean(seg ** 2) + 1e-12) < -50:
            flags[n].append("SILENT_区间内几乎无声")
        if len(cue["lines"]) > 1 and all(x.lstrip().startswith(("-", "－")) for x in cue["lines"]):
            flags[n].append("DUAL_双人条目需复听")
        times.append([start, max(end, start + MIN_DUR)])

    # 只收出点来保证间隔与不重叠，入点不动
    order = sorted((n for n in range(len(cues)) if spans[n]), key=lambda n: times[n][0])
    for a, b in zip(order, order[1:]):
        if times[a][1] > times[b][0] - MIN_GAP:
            times[a][1] = max(times[a][0] + 0.001, times[b][0] - MIN_GAP)
            if times[a][1] - times[a][0] < MIN_DUR - 0.002:
                flags[a].append("SHORT_与下一条过近(可能抢话/叠说)")
    for n in range(len(cues)):
        if not spans[n] and any(spans[m] and times[m][0] < times[n][1] and times[n][0] < times[m][1] for m in order):
            flags[n].append("OVERLAP_保留的原时间与对白重叠")

    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(f"{c['index']}\n{stamp(s)} --> {stamp(e)}\n" + "\n".join(c["lines"])
                       for c, (s, e) in zip(cues, times))
    out.write_bytes((body + "\n").encode("utf-8-sig"))
    review = [{"id": c["index"], "time": f"{stamp(s)} --> {stamp(e)}", "text": " / ".join(c["lines"]), "flags": f}
              for c, (s, e), f in zip(cues, times, flags) if f]
    report = {"audio": job["audio"], "srt": job["srt"], "out": job["out"], "engine": args.engine,
              "cues": len(cues), "aligned": sum(s is not None for s in spans), "review_count": len(review),
              "seconds": round(time.time() - t0, 1), "review": review}
    qc = out.parent / "qc_reports"
    qc.mkdir(exist_ok=True)
    (qc / (out.stem + "_QC.json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{out.name}: {report['aligned']}/{len(cues)} 条对齐，待复核 {len(review)}，{report['seconds']}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio")
    p.add_argument("--srt")
    p.add_argument("--out")
    p.add_argument("--manifest")
    p.add_argument("--engine", choices=["cohere", "nano", "mfa"], default="cohere")
    p.add_argument("--language", default="ja")
    p.add_argument("--pad-in", type=float, default=0.0, help="入点提前秒数")
    p.add_argument("--pad-out", type=float, default=0.0, help="出点延后秒数")
    args = p.parse_args()
    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
    elif args.audio and args.srt and args.out:
        jobs = [{"audio": args.audio, "srt": args.srt, "out": args.out}]
    else:
        p.error("给 --manifest，或同时给 --audio --srt --out")
    engine = Mfa() if args.engine == "mfa" else Cohere(MODELS[args.engine])
    failed = []
    for job in jobs:
        try:
            process(engine, job, args)
        except Exception as exc:
            failed.append(job["srt"])
            print(f"FAILED {job['srt']}: {exc}", file=sys.stderr, flush=True)
    print(f"完成 {len(jobs) - len(failed)}/{len(jobs)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
