#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新版字幕对齐：Cohere Transcribe 2.0（默认）/ MFA（轻量备选）。只改时间码，不改文字。

单集：
  python align_new.py --audio ep01.wav --srt 01.srt --out output/剧名/剧名_01_cohere.srt
台词+独白两条轨：多给一个 --audio，会自动混合。
整部剧（按 E:\\短剧配音字幕对齐 的目录规范自动配对音频和字幕，模型只加载一次，可断点续跑）：
  python align_new.py --show 剧名 [--episodes 1-12] [--base /mnt/e/短剧配音字幕对齐]

常用选项：
  --engine cohere | cohere-nano | mfa      默认 cohere（2B）；显存紧张用 cohere-nano；没 GPU 或要轻量时用 mfa
  --cross-check mfa | cohere-nano          再用第二个对齐器跑一遍，两边差太多的条目标出来复核
  --qc-asr                                 用 Cohere 自己再听写一遍，检查字幕文字和声音是否对得上、有没有漏句
  --lang ja                                字幕语言（ja/en/zh/ko/...）
  --screen-ids 3,15                        画面字等不念出来的条目：不进对齐，保留原时间（批量模式写成 集:编号，如 16:1）
  --protected 清单.json                    保护清单（kind=screen 不进对齐；kind=overlap 的相邻两条允许重叠）

输出：成品 SRT（UTF-8 BOM + LF）、qc_reports/<名字>_QC.json 和 _QC.md，并自动跑 tools/ 下的两个验收脚本。
退出码：0 全部通过；1 有待复核条目或验收未过；2 输入/环境错误或有集失败。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
sys.path.insert(0, str(HERE))
import core  # noqa: E402
import engines  # noqa: E402

VERSION = "new-1.0 (2026-12-08)"
DEFAULT_BASE = "/mnt/e/短剧配音字幕对齐"
# 每种对齐器：整段对齐的音频上限、分块时的软跨度（遇到 1.5 秒以上停顿就切）、硬跨度（秒）
ENGINE_LIMITS = {"cohere": (600, 60, 180), "cohere-nano": (600, 60, 180), "mfa": (240, 30, 90)}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".mov", ".mkv", ".aac"}
_INTERJECTION_RE = re.compile(r"[あいうえおぁぃぅぇぉっーんはひふへほわやゃゅょアイウエオァィゥェォッーンハヒフヘホワ]+")


# ---------------------------------------------------------------- 参数

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("输入")
    src.add_argument("--audio", action="append", help="音频或视频，可重复（多轨会混合）")
    src.add_argument("--srt", help="文字正确、时间待修的 SRT")
    src.add_argument("--out", help="输出 SRT 路径（不能和输入相同）")
    src.add_argument("--show", help="按目录规范批量处理整部剧")
    src.add_argument("--base", default=DEFAULT_BASE, help=f"批量模式的素材根目录（默认 {DEFAULT_BASE}）")
    src.add_argument("--episodes", help="批量模式只跑这些集，如 1-10,15")
    src.add_argument("--force", action="store_true", help="批量模式下已完成的集也重跑")
    src.add_argument("--suffix", help="批量输出文件名后缀，默认按对齐器：cohere / cohere-nano / mfa")
    eng = ap.add_argument_group("对齐器")
    eng.add_argument("--engine", default="cohere", choices=list(ENGINE_LIMITS))
    eng.add_argument("--cross-check", choices=list(ENGINE_LIMITS), help="第二个对齐器，用来交叉检查")
    eng.add_argument("--cross-threshold", type=int, default=150, help="交叉检查差异阈值（毫秒，默认 150）")
    eng.add_argument("--qc-asr", action="store_true", help="用 Cohere 听写做文字一致性和漏句检查")
    eng.add_argument("--lang", default="ja")
    eng.add_argument("--device", default="cuda")
    eng.add_argument("--max-full-sec", type=float,
                     help="超过这个时长改为分块对齐（默认 Cohere 600 秒、MFA 240 秒）")
    eng.add_argument("--mfa-extra-dict", help="MFA 补充词典（每行：词<TAB>音素），用来补人名等缺词")
    txt = ap.add_argument_group("文字")
    txt.add_argument("--screen-ids", help="不念出来的条目（画面字等）。单集：3,15 或 3-5；批量：16:1,20:3-5")
    txt.add_argument("--protected", help="保护清单 JSON（只用于单集）：kind=screen 不进对齐；overlap 允许重叠")
    txt.add_argument("--brackets", default="auto", choices=["auto", "keep", "drop"],
                     help="括号内容念不念：auto（默认，整条括号=独白照念，句中短注记不念）/ keep / drop")
    rule = ap.add_argument_group("交付规则（毫秒）")
    rule.add_argument("--min-dur", type=int, default=400)
    rule.add_argument("--min-gap", type=int, default=33)
    rule.add_argument("--lead-in", type=int, default=0, help="入点提前量，默认 0（贴着声音）")
    rule.add_argument("--lead-out", type=int, default=100, help="出点延后量，默认 100")
    ap.add_argument("--report-dir", help="QC 报告目录（默认：输出 SRT 同目录下的 qc_reports/）")
    ap.add_argument("--keep-temp", action="store_true")
    a = ap.parse_args(argv)
    if not a.show and not (a.audio and a.srt and a.out):
        ap.error("单集模式需要 --audio --srt --out；批量模式用 --show")
    if a.show and a.protected:
        ap.error("--protected 只用于单集模式：先批量跑，再对需要保护的那一集单独重跑")
    if a.cross_check and a.cross_check == a.engine:
        ap.error("--cross-check 要选和 --engine 不同的对齐器")
    return a


def parse_id_list(spec: str | None) -> set[int]:
    out: set[int] = set()
    for part in (spec or "").replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            x, y = part.split("-", 1)
            out.update(range(int(x), int(y) + 1))
        else:
            out.add(int(part))
    return out


def screen_ids_for(a, job) -> set[int]:
    """单集：直接是编号；批量：集:编号，只取这一集的。"""
    if not a.screen_ids:
        return set()
    if not a.show:
        return parse_id_list(a.screen_ids)
    ep = int(job["episode"])
    out: set[int] = set()
    for part in a.screen_ids.replace("，", ",").replace("；", ";").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("批量模式的 --screen-ids 要写成 集:编号，例如 16:1,20:3-5")
        e, ids = part.split(":", 1)
        if int(e) == ep:
            out |= parse_id_list(ids)
    return out


# ---------------------------------------------------------------- 批量配对

_TECH_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:khz|hz|bit|ch|k)(?![a-z])", re.I)


def episode_number(name: str) -> int | None:
    """取文件名里最后一个数字当集数，先去掉 48000Hz、24bit 这类技术参数。"""
    stem = _TECH_RE.sub(" ", Path(name).stem)
    nums = re.findall(r"\d+", stem)
    return int(nums[-1]) if nums else None


def build_jobs(a) -> list[dict]:
    base = Path(a.base)
    show = a.show
    vdir = base / "vocal_merged" / show
    if not vdir.is_dir() or not any(p.suffix.lower() in AUDIO_EXT for p in vdir.iterdir()):
        vdir = base / "vocal" / show
    sdir = base / "subtitle(no alignment)" / show
    odir = base / "output" / show
    if not vdir.is_dir() or not sdir.is_dir():
        raise SystemExit(f"找不到素材目录：{vdir} 或 {sdir}")
    audios: dict[int, list[Path]] = {}
    for p in sorted(vdir.iterdir()):
        if p.suffix.lower() in AUDIO_EXT:
            n = episode_number(p.name)
            if n is not None:
                audios.setdefault(n, []).append(p)
    srts: dict[int, list[Path]] = {}
    for p in sorted(sdir.glob("*.srt")):
        n = episode_number(p.name)
        if n is not None:
            srts.setdefault(n, []).append(p)
    wanted = parse_id_list(a.episodes) if a.episodes else None
    suffix = a.suffix or a.engine
    jobs, problems = [], []
    for n in sorted(set(audios) | set(srts)):
        if wanted is not None and n not in wanted:
            continue
        if n not in audios or n not in srts:
            problems.append(f"第{n}集缺{'音频' if n not in audios else '字幕'}")
            continue
        if len(srts[n]) > 1:
            problems.append(f"第{n}集有多个字幕：{[p.name for p in srts[n]]}")
            continue
        if len(audios[n]) > 2:
            problems.append(f"第{n}集有{len(audios[n])}个音频，超过台词+独白两条，请先确认")
            continue
        jobs.append({"episode": f"{n:02d}", "audio": [str(p) for p in audios[n]], "srt": str(srts[n][0]),
                     "out": str(odir / f"{show}_{n:02d}_{suffix}.srt")})
    if problems:
        raise SystemExit("素材配对有问题，先补齐再跑：\n  " + "\n  ".join(problems))
    if not jobs:
        raise SystemExit("没有找到要处理的集（检查 --episodes 和目录）")
    return jobs


# ---------------------------------------------------------------- 单集

def protections_from(path: str | None) -> dict[int, dict]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return {int(item["id"]): item for item in data.get("cues", [])}


def run_episode(job: dict, a, engine, cross_engine=None, asr_engine=None) -> dict:
    t0 = time.time()
    out_path = Path(job["out"]).resolve()
    if any(out_path == Path(p).resolve() for p in [job["srt"], *job["audio"]]):
        raise ValueError("输出路径和输入相同：新版从不覆盖原文件，请换一个输出路径")
    cues, problems = core.read_srt(job["srt"])
    if problems:
        raise ValueError("源字幕结构有问题（先修好再对齐，不能跳过坏块）：" + "；".join(problems[:5]))
    if not cues:
        raise ValueError("源字幕是空的")
    prot = protections_from(a.protected)
    excluded = {c.idx for c in cues if c.idx in screen_ids_for(a, job)}
    excluded |= {i for i, p in prot.items() if p.get("kind") == "screen"}
    overlap_ids = {i for i, p in prot.items() if p.get("kind") == "overlap"}

    work = Path(tempfile.mkdtemp(prefix="align_new_"))
    try:
        y, sr = core.load_audio_16k(job["audio"], work)
        audio_ms = int(len(y) * 1000 / sr)
        en = core.analyze_energy(y, sr)

        dialog = [k for k, c in enumerate(cues) if c.idx not in excluded]
        spoken = {k: core.spoken_text(cues[k].lines, a.lang, a.brackets) for k in dialog}
        no_text = {k for k in dialog if not core.comparable(spoken[k])}
        dialog = [k for k in dialog if k not in no_text]
        if not dialog:
            raise ValueError("没有需要对齐的台词（全部是画面字或没有可念的文字）")
        original = [(c.start, c.end) for c in cues]
        offset_ms, offset_gain = core.estimate_offset(en, [original[k] for k in dialog])
        use_offset = offset_ms if offset_gain > 0.05 else 0
        warnings: list[str] = []
        last_end = max(original[k][1] for k in dialog) + use_offset
        trust_old = audio_ms * 0.5 <= last_end <= audio_ms * 1.5
        if not trust_old:
            warnings.append("旧字幕的时间和音频长度对不上（可能是空轴或别的版本），不按旧轴分块，整段对齐")

        per_cue, stats, blocks = align_with(a.engine, engine, y, sr, spoken, dialog, original, use_offset,
                                            audio_ms, trust_old, a)
        warnings += stats["warnings"]
        cross = None
        if cross_engine is not None:
            cross, cstats, _ = align_with(a.cross_check, cross_engine, y, sr, spoken, dialog, original, use_offset,
                                          audio_ms, trust_old, a)
            warnings += [f"交叉检查：{w}" for w in cstats["warnings"]]

        raw = [(per_cue.get(k, {}).get("start"), per_cue.get(k, {}).get("end")) for k in dialog]
        shifted = [(original[k][0] + use_offset, original[k][1] + use_offset) for k in dialog]
        filled, estimated_pos = core.estimate_missing(raw, shifted, a.min_gap)
        rules = core.Rules(a.min_dur, a.min_gap, a.lead_in, a.lead_out)
        allow = {i for i, k in enumerate(dialog[:-1])
                 if cues[k].idx in overlap_ids and cues[dialog[i + 1]].idx in overlap_ids}
        final, notes = core.apply_rules(filled, rules, audio_ms, allow_overlap=allow)

        out_cues = [core.Cue(c.idx, c.start, c.end, list(c.lines)) for c in cues]
        for i, k in enumerate(dialog):
            out_cues[k].start, out_cues[k].end = final[i]
        kept = [k for k in range(len(cues)) if k not in set(dialog)]      # 画面字、没有可念文字的条目
        if use_offset:
            for k in kept:   # 旧字幕整体偏了，画面字也跟着平移，否则会和对白错位
                out_cues[k].start = max(0, out_cues[k].start + use_offset)
                out_cues[k].end = max(out_cues[k].start + 1, out_cues[k].end + use_offset)
        core.write_srt(job["out"], out_cues)

        asr = transcribe_windows(asr_engine, y, sr, en, a.lang) if asr_engine is not None else None

        # 验收脚本用的源字幕副本：只转成 UTF-8（BOM）+ LF，不重新解析，保证文字比对是独立的
        src_text, _ = core.decode_bytes(Path(job["srt"]).read_bytes())
        src_copy = work / "source_utf8.srt"
        src_copy.write_text(src_text.replace("\r\n", "\n").replace("\r", "\n"), encoding="utf-8-sig", newline="\n")
        # 允许重叠的相邻对：保护清单里的真实叠说，以及画面字和对白同时出现
        kept_idx = {cues[k].idx for k in kept}
        allowed_pairs = {(cues[dialog[i]].idx, cues[dialog[i + 1]].idx) for i in allow}
        allowed_pairs |= {(x.idx, y.idx) for x, y in zip(out_cues, out_cues[1:])
                          if x.idx in kept_idx or y.idx in kept_idx}
        validators = run_validators(str(src_copy), job["out"], a, allowed_pairs)

        report = build_report(job, a, cues, out_cues, dialog, excluded, no_text, prot, per_cue, estimated_pos,
                              notes, cross, asr, en, stats, warnings, validators, use_offset, offset_gain,
                              audio_ms, engine, cross_engine, blocks, time.time() - t0)
    finally:
        if a.keep_temp:
            print(f"  临时文件保留在 {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    return report


def plan_blocks(dialog, original, offset_ms, audio_ms, full_max_sec, soft_sec, hard_sec, ctx=2, pad=4000):
    """短音频整段一次对齐；长音频按旧轴（校正整体偏移后）切块。

    每块额外带上前后各 ctx 条做上下文（一起送进对齐器，但结果只取本块的条目），
    这样窗口边缘的邻句声音有文字可对，不会把本块的入出点拉偏。
    """
    if audio_ms <= full_max_sec * 1000 or len(dialog) < 2:
        return [{"own": list(dialog), "ctx": list(dialog), "start": 0, "end": audio_ms, "mode": "full"}]
    groups, cur = [], [0]
    for j in range(1, len(dialog)):
        gap = original[dialog[j]][0] - original[dialog[j - 1]][1]
        span = original[dialog[j]][1] - original[dialog[cur[0]]][0]
        if (gap >= 1500 and span >= soft_sec * 1000) or span >= hard_sec * 1000:
            groups.append(cur)
            cur = []
        cur.append(j)
    groups.append(cur)
    out = []
    for g in groups:
        ctx_cues = dialog[max(0, g[0] - ctx): min(len(dialog), g[-1] + 1 + ctx)]
        s = max(0, min(original[k][0] for k in ctx_cues) + offset_ms - pad)
        e = min(audio_ms, max(original[k][1] for k in ctx_cues) + offset_ms + pad)
        out.append({"own": [dialog[j] for j in g], "ctx": ctx_cues, "start": s, "end": e, "mode": "blocks"})
    return out


def align_with(name, engine, y, sr, spoken, dialog, original, offset_ms, audio_ms, trust_old, a):
    full_max, soft, hard = ENGINE_LIMITS.get(name, ENGINE_LIMITS["cohere"])
    if a.max_full_sec is not None:
        full_max = a.max_full_sec
    if not trust_old:
        full_max = float("inf")
    blocks = plan_blocks(dialog, original, offset_ms, audio_ms, full_max, soft, hard)
    try:
        per_cue, stats = align_blocks(engine, y, sr, spoken, blocks, a.lang)
    except Exception as e:  # noqa: BLE001
        if not (engines.is_oom(e) and blocks[0]["mode"] == "full" and trust_old and len(dialog) > 1):
            raise
        engine.free()
        blocks = plan_blocks(dialog, original, offset_ms, audio_ms, 0, soft, hard)
        per_cue, stats = align_blocks(engine, y, sr, spoken, blocks, a.lang)
        stats["warnings"].append("整段对齐显存不足，已自动改为分块对齐")
    return per_cue, stats, blocks


def align_blocks(engine, y, sr, spoken, blocks, lang):
    per_cue: dict[int, dict] = {}
    stats = {"pieces": 0, "edge_cues": [], "warnings": [], "block_errors": []}
    for b in blocks:
        at = core.build_align_text([(k, spoken[k]) for k in b["ctx"]], lang)
        if not at.target:
            continue
        seg = y[int(b["start"] * sr / 1000): int(b["end"] * sr / 1000)]
        where = f"{core.fmt_ts(b['start'])}–{core.fmt_ts(b['end'])}"
        try:
            pieces = engine.align(seg, sr, at.text, lang)
        except Exception as e:  # noqa: BLE001 —— 显存不足交给上层改分块；其他错误只影响这一块
            if engines.is_oom(e):
                raise
            stats["block_errors"].append(f"{where}：{type(e).__name__}: {str(e)[-300:]}")
            continue
        if getattr(engine, "last_error", None):
            stats["warnings"].append(f"{where} 对齐器提示：{engine.last_error}")
        off = b["start"] / 1000.0
        pieces = [core.Piece(p.text, p.start + off, p.end + off, p.wildcard) for p in pieces]
        stats["pieces"] += len(pieces)
        pc, _ = core.map_pieces(at, pieces)
        own = set(b["own"])
        for k, v in pc.items():
            if k not in own:
                continue
            per_cue[k] = v
            if b["mode"] == "blocks" and v["start"] is not None and (
                    (v["start"] - b["start"] < 150 and b["start"] > 0) or (b["end"] - v["end"] < 150 and b["end"] < len(y) * 1000 // sr)):
                stats["edge_cues"].append(k)
    stats["matched_chars"] = sum(v["covered"] for v in per_cue.values())
    stats["timed_chars"] = sum(v["timed"] for v in per_cue.values())
    stats["total_chars"] = sum(len(core.comparable(spoken[k])) for b in blocks for k in b["own"])
    stats["warnings"] += [f"这一段没对上：{x}" for x in stats["block_errors"]]
    return per_cue, stats


def transcribe_windows(engine, y, sr, en, lang, max_ms=120_000) -> list:
    """听写 QC：长音频按 2 分钟左右、在最安静处切开，逐段听写，控制显存。"""
    n_ms = int(len(y) * 1000 / sr)
    cuts = [0]
    while n_ms - cuts[-1] > max_ms:
        target = cuts[-1] + max_ms
        lo, hi = (target - 10_000) // 10, target // 10
        seg = en.db[lo:hi]
        cuts.append((lo + int(np.argmin(seg))) * 10 if len(seg) else target)
    cuts.append(n_ms)
    out = []
    for s, e in zip(cuts, cuts[1:]):
        for p in engine.transcribe(y[s * sr // 1000: e * sr // 1000], sr, lang):
            out.append(core.Piece(p.text, p.start + s / 1000, p.end + s / 1000))
    return out


# ---------------------------------------------------------------- QC

def build_report(job, a, cues, out_cues, dialog, excluded, no_text, prot, per_cue, estimated_pos, notes, cross,
                 asr, en, stats, warnings, validators, offset_ms, offset_gain, audio_ms, engine, cross_engine,
                 blocks, seconds):
    items, review_ids = [], []
    pos_in_dialog = {k: i for i, k in enumerate(dialog)}
    asr_by_cue = assign_asr(asr, out_cues, dialog) if asr else {}
    pending = set(validators.get("pending_ids", []))
    for k, c in enumerate(out_cues):
        flags, info = [], []
        if c.idx in excluded or k in no_text:
            why = "画面字/不念" if c.idx in excluded else "没有可念的文字"
            info.append(f"{why}：未参与对齐，" + (f"按旧字幕整体偏移平移 {offset_ms:+}ms" if offset_ms else "保留原时间"))
        else:
            i = pos_in_dialog[k]
            pc = per_cue.get(k, {})
            total = max(1, pc.get("total", 1))
            timed = pc.get("timed", 0) / total
            if i in estimated_pos:
                flags.append("FAILED_ALIGN：没对上，时间是按前后条估计的，必须人工打轴")
            elif timed < 0.8 or not pc.get("edges", False):
                flags.append(f"PARTIAL_ALIGN：只有 {timed:.0%} 的字拿到时间"
                             + ("" if pc.get("edges") else "，首字或末字没对上"))
            if pc.get("covered", 0) < pc.get("timed", 0):
                info.append(f"词典缺词：{pc['timed'] - pc['covered']} 个字按位置估计（MFA 的 <unk>）")
            if pc.get("internal_gap", 0) > 1.5:
                flags.append(f"INTERNAL_GAP：句内有 {pc['internal_gap']:.1f}s 空档，可能文字和声音不一致或跨到别的句子")
            for n in notes.get(i, []):
                (flags if ("推后" in n and _ms_in(n) > 200) else info).append(n)
            if pc.get("start") is not None and a.lang in core.CJK_LANGS:
                chars = len(core.comparable(core.spoken_text(c.lines, a.lang, a.brackets)))
                dur = (pc["end"] - pc["start"]) / 1000
                cps = chars / dur if dur > 0 else 99.0
                if chars >= 4 and cps > 15:
                    flags.append(f"DENSITY_HIGH：{cps:.1f} 字/秒，对齐出的区间可能太短")
                elif chars >= 2 and dur > 2.0 and cps < 1.5:
                    flags.append(f"DENSITY_LOW：{cps:.1f} 字/秒，可能拖进了别的声音")
            peak = core.span_peak_db(en, c.start, c.end)
            if peak < en.thresh:
                flags.append(f"SILENT：这段几乎没声音（峰值 {peak:.0f}dB，阈值 {en.thresh:.0f}dB）")
            if len(c.lines) >= 2 and all(ln.lstrip().startswith(("-", "－")) for ln in c.lines):
                info.append("双人排版：按两人先后说处理")
            if c.idx in prot:
                info.append(f"保护清单：{prot[c.idx].get('kind')}")
            if cross is not None:
                cc = cross.get(k, {})
                if cc.get("start") is not None and pc.get("start") is not None:
                    ds, de = cc["start"] - pc["start"], cc["end"] - pc["end"]
                    info.append(f"交叉检查差异：入点{ds:+}ms 出点{de:+}ms")
                    if max(abs(ds), abs(de)) > a.cross_threshold:
                        flags.append(f"CROSS_DIFF：两个对齐器差 入点{ds:+}ms/出点{de:+}ms，请听")
                elif pc.get("start") is not None:
                    flags.append("CROSS_FAIL：第二个对齐器没对上这一条")
            if asr is not None:
                heard = asr_by_cue.get(k, "")
                want = core.comparable(core.spoken_text(c.lines, a.lang, a.brackets))
                ratio = (difflib.SequenceMatcher(None, want, core.comparable(heard), autojunk=False).ratio()
                         if want else 1.0)
                info.append(f"听写：{heard}（相似度 {ratio:.2f}）")
                if ratio < 0.5:
                    flags.append(f"ASR_MISMATCH：听写结果和字幕差别大（{ratio:.2f}），确认文字或时间")
            if k in stats.get("edge_cues", []):
                flags.append("WINDOW_EDGE：分块对齐时贴着窗口边缘，真实位置可能在窗口外")
        if c.idx in pending:
            info.append("check_delivery 提示复核（双人排版/相邻同文/重叠）；新版按全文顺序对齐，不做去重")
        if flags:
            review_ids.append(c.idx)
        items.append({"id": c.idx, "text": " / ".join(c.lines), "original": [cues[k].start, cues[k].end],
                      "aligned": [c.start, c.end], "flags": flags, "info": info})

    uncovered = [[s, e] for s, e in core.speech_regions(en, merge_ms=300, min_ms=500)
                 if not any(c.start - 150 <= e and s <= c.end + 150 for c in out_cues)]
    heard_outside = asr_outside(asr, out_cues, a.lang) if asr else []
    significant = [x for x in heard_outside if x["significant"]]

    status = "passed"
    if review_ids or significant or not validators["ok"] or stats.get("block_errors"):
        status = "needs_review"
    agg_total = max(1, stats.get("total_chars", 0))
    return {
        "version": VERSION, "time": _dt.datetime.now().isoformat(timespec="seconds"),
        "status": status, "audio": job["audio"], "srt": job["srt"], "out": job["out"],
        "engine": engine.describe(), "cross_check": cross_engine.describe() if cross_engine else None,
        "settings": {"lang": a.lang, "brackets": a.brackets, "min_dur": a.min_dur, "min_gap": a.min_gap,
                     "lead_in": a.lead_in, "lead_out": a.lead_out},
        "audio_ms": audio_ms, "seconds": round(seconds, 1),
        "blocks": [{"mode": b["mode"], "start": b["start"], "end": b["end"], "cues": len(b["own"])} for b in blocks],
        "old_srt_offset_ms": offset_ms, "offset_confidence": offset_gain,
        "energy": {"floor_db": round(en.floor, 1), "speech_threshold_db": round(en.thresh, 1)},
        "mapping": {"pieces": stats.get("pieces", 0), "matched_chars": stats.get("matched_chars", 0),
                    "timed_chars": stats.get("timed_chars", 0), "total_chars": stats.get("total_chars", 0),
                    "timed_ratio": round(stats.get("timed_chars", 0) / agg_total, 3)},
        "warnings": warnings,
        "counts": {"cues": len(cues), "aligned": len(dialog) - len(estimated_pos), "estimated": len(estimated_pos),
                   "excluded": len(excluded), "no_spoken_text": len(no_text), "need_review": len(review_ids)},
        "review_ids": review_ids, "uncovered_speech_ms": uncovered, "asr_outside_cues": heard_outside,
        "validators": validators, "cues": items,
    }


def _ms_in(note: str) -> int:
    m = re.search(r"(\d+)ms", note)
    return int(m.group(1)) if m else 0


def assign_asr(asr, out_cues, dialog, margin=200):
    """每个听写单位归到离它中点最近的那条字幕（在区间内的优先），超过 margin 毫秒的不归。"""
    by: dict[int, str] = {}
    for p in asr:
        mid = int((p.start + p.end) * 500)
        best, best_d = None, margin + 1
        for k in dialog:
            c = out_cues[k]
            d = 0 if c.start <= mid <= c.end else min(abs(mid - c.start), abs(mid - c.end))
            if d < best_d or (d == best_d == 0 and best is not None and c.start > out_cues[best].start):
                best, best_d = k, d
        if best is not None:
            by[best] = by.get(best, "") + p.text
    return by


def asr_outside(asr, out_cues, lang):
    """听写到、但不落在任何字幕（±300ms）里的内容，相邻的拼成一句。纯语气词只作参考。"""
    phrases: list[dict] = []
    for p in asr:
        mid = int((p.start + p.end) * 500)
        if any(c.start - 300 <= mid <= c.end + 300 for c in out_cues) or not core.comparable(p.text):
            continue
        s, e = int(p.start * 1000), int(p.end * 1000)
        if phrases and s - phrases[-1]["ms"][1] < 500:
            phrases[-1]["ms"][1] = e
            phrases[-1]["text"] += p.text if lang in core.CJK_LANGS else f" {p.text.strip()}"
        else:
            phrases.append({"ms": [s, e], "text": p.text.strip()})
    for x in phrases:
        comp = core.comparable(x["text"])
        if lang in core.CJK_LANGS:
            x["significant"] = len(comp) >= 4 and not _INTERJECTION_RE.fullmatch(comp)
        else:
            x["significant"] = len(x["text"].split()) >= 2
    return phrases


def run_validators(src, out, a, allowed_pairs: set[tuple[int, int]]) -> dict:
    """跑 tools/ 下的两个验收脚本。

    新版文字是冻结的、不做去重，所以：validate_srt 的 DUP（块内重复行）说明源字幕本身就有，只记信息；
    保护清单里的真实叠说造成的 GAP 不算失败。其他任何门不过都算验收未过。
    """
    res = {"ok": True, "pending_ids": [], "notes": []}
    p = subprocess.run([sys.executable, str(TOOLS / "validate_srt.py"), src, out,
                        "--min-dur", str(a.min_dur / 1000), "--min-gap", str(a.min_gap / 1000)],
                       capture_output=True, text=True, cwd=str(TOOLS))
    failed = re.findall(r"^\s+(\w+)\s+\[FAIL\]", p.stdout, re.M)
    res["validate_srt"] = {"exit": p.returncode, "failed_gates": failed, "output": (p.stdout + p.stderr)[-3000:]}
    for gate in failed:
        if gate == "DUP":
            res["notes"].append("validate_srt DUP：源字幕里就有块内重复行（真实重复），文字未改")
        elif gate == "GAP" and allowed_pairs and _only_allowed_overlaps(out, allowed_pairs, a.min_gap):
            res["notes"].append("validate_srt GAP：只有保护清单里的真实叠说重叠")
        else:
            res["ok"] = False
    if p.returncode not in (0, 1) or (p.returncode == 1 and not failed):
        res["ok"] = False

    p = subprocess.run([sys.executable, str(TOOLS / "check_delivery.py"), src, out],
                       capture_output=True, text=True, cwd=str(TOOLS))
    entry = {"exit": p.returncode, "output": (p.stdout + p.stderr)[-3000:]}
    try:
        data = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        data = None
    if data is None or p.returncode == 2:
        res["ok"] = False
    else:
        hard = [f for f in data.get("failures", [])
                if not (f.get("gate") == "GAP" and tuple(f.get("ids", [])) in allowed_pairs)]
        entry["failures"] = hard
        if hard:
            res["ok"] = False
        res["pending_ids"] = data.get("pending_ids", [])
    res["check_delivery"] = entry
    return res


def _only_allowed_overlaps(out, allowed_pairs, min_gap) -> bool:
    cues, _ = core.read_srt(out)
    bad = {(x.idx, y.idx) for x, y in zip(cues, cues[1:]) if y.start - x.end < min_gap}
    return bad <= allowed_pairs


def write_reports(report: dict, a) -> tuple[Path, Path]:
    out = Path(report["out"])
    rdir = Path(a.report_dir) if a.report_dir else out.parent / "qc_reports"
    jpath, mpath = rdir / f"{out.stem}_QC.json", rdir / f"{out.stem}_QC.md"
    core.write_json(jpath, report)
    c, st, v = report["counts"], report["settings"], report["validators"]
    lines = [f"# {out.name} 对齐 QC", "",
             f"- 结论：**{'通过' if report['status'] == 'passed' else '需要复核'}**",
             f"- 对齐器：{report['engine']}" + (f"；交叉检查：{report['cross_check']}" if report["cross_check"] else ""),
             f"- 条目：共 {c['cues']}，对齐 {c['aligned']}，估计 {c['estimated']}，"
             f"画面字/不念 {c['excluded'] + c['no_spoken_text']}，需复核 {c['need_review']}",
             f"- 规则：最短 {st['min_dur']}ms，间隔 {st['min_gap']}ms，入点余量 {st['lead_in']}ms，出点余量 {st['lead_out']}ms",
             f"- 文字匹配：{report['mapping']['timed_ratio']:.1%} 的字拿到时间",
             f"- 旧字幕整体偏移估计：{report['old_srt_offset_ms']}ms（正数=声音比旧字幕晚）",
             f"- 验收脚本：validate_srt 退出码 {v['validate_srt']['exit']}，"
             f"check_delivery 退出码 {v['check_delivery']['exit']}，{'通过' if v['ok'] else '未通过'}",
             f"- 用时 {report['seconds']}s，音频 {report['audio_ms'] / 1000:.1f}s", ""]
    if report["warnings"] or v["notes"]:
        lines += ["## 提示", ""] + [f"- {w}" for w in report["warnings"] + v["notes"]] + [""]
    if not v["ok"]:
        lines += ["## 验收脚本输出", "", "```", v["validate_srt"]["output"][-1500:],
                  v["check_delivery"]["output"][-1500:], "```", ""]
    review = [it for it in report["cues"] if it["flags"]]
    if review:
        lines += ["## 需要复核的条目", "", "| # | 时间 | 文字 | 问题 |", "|---|---|---|---|"]
        for it in review:
            lines.append(f"| {it['id']} | {core.fmt_ts(it['aligned'][0])} | {it['text'][:24].replace('|', '/')} | "
                         + "<br>".join(f.replace("|", "/") for f in it["flags"]) + " |")
        lines.append("")
    heard = report["asr_outside_cues"]
    if heard:
        lines += ["## 听写到但不在任何字幕里的内容（标★的可能漏句）", ""]
        lines += [f"- {'★ ' if x['significant'] else ''}{core.fmt_ts(x['ms'][0])} {x['text']}" for x in heard] + [""]
    if report["uncovered_speech_ms"]:
        lines += ["## 参考：有声音但没有字幕覆盖的地方（被删的语气词、呼吸、背景音也会出现在这里）", ""]
        lines += [f"- {core.fmt_ts(s)} → {core.fmt_ts(e)}" for s, e in report["uncovered_speech_ms"]] + [""]
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text("\n".join(lines), encoding="utf-8")
    return jpath, mpath


# ---------------------------------------------------------------- 主流程

def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        jobs = build_jobs(a) if a.show else [{"episode": "-", "audio": a.audio, "srt": a.srt, "out": a.out}]
    except SystemExit as e:
        print(e)
        return 2
    try:
        engine = engines.make(a.engine, a)
        cross = engines.make(a.cross_check, a) if a.cross_check else None
        asr = None
        if a.qc_asr:
            asr = engine if engine.can_transcribe else engines.make("cohere-nano", a)
    except engines.EngineError as e:
        print(f"环境问题：{e}")
        return 2
    print(f"对齐器：{engine.describe()}")

    progress_path = Path(jobs[0]["out"]).parent / ".progress_new.json" if a.show else None
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path and progress_path.exists() else {}
    worst, tally = 0, {"passed": 0, "needs_review": 0, "failed": 0, "skipped": 0}
    for job in jobs:
        key = job["episode"]
        if a.show and not a.force and progress.get(key, {}).get("status") in {"passed", "needs_review"} \
                and Path(job["out"]).exists():
            print(f"[跳过] 第{key}集已完成（{progress[key]['status']}），要重跑加 --force")
            tally["skipped"] += 1
            continue
        print(f"[对齐] 第{key}集：{', '.join(Path(x).name for x in job['audio'])} + {Path(job['srt']).name}")
        try:
            rep = run_episode(job, a, engine, cross, asr)
            jpath, mpath = write_reports(rep, a)
            c = rep["counts"]
            print(f"  → {rep['out']}\n  → {rep['status']}：对齐 {c['aligned']}/{c['cues']}，估计 {c['estimated']}，"
                  f"需复核 {c['need_review']}；QC：{mpath}")
            status = rep["status"]
            worst = max(worst, 0 if status == "passed" else 1)
        except Exception as e:  # noqa: BLE001 —— 单集失败不影响其他集，记进进度
            status = "failed"
            worst = 2
            hint = "；显存不足：关掉占显卡的程序，或改用 --engine cohere-nano" if engines.is_oom(e) else ""
            print(f"  [失败] {type(e).__name__}: {e}{hint}")
            rep = {"error": f"{type(e).__name__}: {e}"}
            engine.free()
        tally[status] += 1
        if progress_path:
            progress[key] = {"status": status, "out": job["out"], "engine": a.engine,
                             "time": _dt.datetime.now().isoformat(timespec="seconds"),
                             **({"error": rep["error"]} if "error" in rep else {})}
            core.write_json(progress_path, progress)
    if len(jobs) > 1:
        print(f"合计：通过 {tally['passed']}，需复核 {tally['needs_review']}，失败 {tally['failed']}，"
              f"跳过 {tally['skipped']}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
