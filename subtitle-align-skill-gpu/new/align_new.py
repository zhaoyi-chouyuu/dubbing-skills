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
  --no-qc-asr                              关掉听写检查（Cohere 默认开：查文字和声音是否一致、漏句、源字幕顺序）
  --no-rescue                              关掉 MFA 候补（默认开：Cohere 连续几条和听写对不上时，用 MFA 只重对这一段，听写裁定）
  --lang ja                                字幕语言（ja/en/zh/ko/...）
  --screen-ids 3,15                        画面字等不念出来的条目：不进对齐，保留原时间（批量模式写成 集:编号，如 16:1）
  --protected 清单.json                    保护清单（kind=screen 不进对齐；kind=overlap 的相邻两条允许重叠）
  --order auto | file | time               源字幕的文件顺序和旧轴时间顺序相反时按哪个对齐（默认 auto：用听写判断）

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

VERSION = "new-1.4 (2026-12-09)"
IS_MAC = sys.platform == "darwin"
DEFAULT_BASE = str(Path.cwd()) if IS_MAC else "/mnt/e/短剧配音字幕对齐"
# 每种对齐器：整段对齐的音频上限、分块时的软跨度（遇到 1.5 秒以上停顿就切）、硬跨度（秒）
ENGINE_LIMITS = {"cohere": (600, 60, 180), "cohere-nano": (600, 60, 180), "mfa": (240, 30, 90)}
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".mp4", ".mov", ".mkv", ".aac"}
MOVED_FAR_MS = 2000
SNAP_REVIEW_MS = 300         # 按能量挪边界超过这么多毫秒的，标出来复核
RESCUE_MIN_CHARS = 8          # 整段错位才重对：可疑的几条合计至少这么多字（按读音）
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
    eng.add_argument("--qc-asr", action=argparse.BooleanOptionalAction, default=None,
                     help="听写检查：Cohere 默认开；MFA 默认关（MFA 开的话会额外加载 Nano）")
    eng.add_argument("--rescue", action=argparse.BooleanOptionalAction, default=True,
                     help="Cohere 连续几条和听写对不上（整段错位）时，自动用 MFA 只重对这一段，"
                          "听写更一致才换（默认开；需要听写检查和 mfa 环境）")
    eng.add_argument("--lang", default="ja")
    eng.add_argument("--device", default="cpu" if IS_MAC else "cuda")
    eng.add_argument("--max-full-sec", type=float,
                     help="超过这个时长改为分块对齐（默认 Cohere 600 秒、MFA 240 秒）")
    eng.add_argument("--mfa-extra-dict", help="MFA 补充词典（每行：词<TAB>音素），用来补人名等缺词")
    txt = ap.add_argument_group("文字")
    txt.add_argument("--screen-ids", help="不念出来的条目（画面字等）。单集：3,15 或 3-5；批量：16:1,20:3-5")
    txt.add_argument("--protected", help="保护清单 JSON（只用于单集）：kind=screen 不进对齐；overlap 允许重叠")
    txt.add_argument("--brackets", default="auto", choices=["auto", "keep", "drop"],
                     help="括号内容念不念：auto（默认，整条括号=独白照念，句中短注记不念）/ keep / drop")
    txt.add_argument("--order", default="auto", choices=["auto", "file", "time"],
                     help="源字幕文件顺序和旧轴时间顺序相反时：auto（默认，用听写判断）/ file / time")
    rule = ap.add_argument_group("交付规则（毫秒）")
    rule.add_argument("--min-dur", type=int, default=400)
    rule.add_argument("--min-gap", type=int, default=33)
    rule.add_argument("--lead-in", type=int, default=0, help="入点提前量，默认 0（贴着声音）")
    rule.add_argument("--lead-out", type=int, default=0,
                      help="出点延后量，默认 0（贴着声音结束）；交付要求出点多留一点时再加，如 100")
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
_LEAD_RE = re.compile(r"^\s*(?:#|第|ep(?:isode)?\.?|e)?\s*(\d{1,3})(?!\d)", re.I)
_MARK_RE = re.compile(r"第\s*(\d{1,3})\s*[话話集回]|(?<![a-z])(?:ep|episode)\s*[_\-. ]?\s*(\d{1,3})(?!\d)"
                      r"|#\s*(\d{1,3})(?!\d)", re.I)


def _numbers(stem: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", _TECH_RE.sub(" ", stem))]


def _lead(stem):
    m = _LEAD_RE.match(stem)
    return int(m.group(1)) if m else None


def _mark(stem):
    m = _MARK_RE.search(stem)
    return int(next(g for g in m.groups() if g)) if m else None


# 同一个目录里所有文件用同一条规则：选第一条能给每个文件都取到集数的规则。
# 字幕文件名后半常是台词（「15メートル」「2028年」），所以开头的编号优先。
EP_RULES = [("开头的编号", _lead), ("第N话 / EP / # 标记", _mark),
            ("第一个数字", lambda s: (_numbers(s) or [None])[0]), ("最后一个数字", lambda s: (_numbers(s) or [None])[-1])]


def number_files(paths: list[Path]) -> tuple[dict[int, list[Path]], str]:
    for label, rule in EP_RULES:
        nums = [rule(p.stem) for p in paths]
        if paths and all(n is not None for n in nums):
            groups: dict[int, list[Path]] = {}
            for p, n in zip(paths, nums):
                groups.setdefault(n, []).append(p)
            return groups, label
    return {}, ""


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
    audios, alabel = number_files(sorted(p for p in vdir.iterdir() if p.suffix.lower() in AUDIO_EXT))
    srts, slabel = number_files(sorted(sdir.glob("*.srt")))
    if not audios or not srts:
        raise SystemExit(f"认不出集数：{'音频' if not audios else '字幕'}文件名里找不到统一的集数编号，"
                         "请在文件名开头加上集数（如 01_xxx）")
    print(f"集数识别：音频按「{alabel}」，字幕按「{slabel}」")
    wanted = parse_id_list(a.episodes) if a.episodes else None
    suffix = a.suffix or a.engine
    jobs, problems = [], []
    for n in sorted(set(audios) | set(srts)):
        if wanted is not None and n not in wanted:
            continue
        if n not in audios or n not in srts:
            problems.append(f"第{n}集缺{'音频' if n not in audios else '字幕'}："
                            f"{[p.name for p in (srts.get(n) or audios.get(n))]}")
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


class LazyEngine:
    """用到时才加载的对齐器（自动重对用的 MFA）：大多数集用不上，不必每次都启动。加载失败只记一次原因。"""

    def __init__(self, name: str, a, engine=None):
        self.name, self.a, self.engine, self.error = name, a, engine, None

    def get(self):
        if self.engine is None and self.error is None:
            try:
                self.engine = engines.make(self.name, self.a)
            except engines.EngineError as e:
                self.error = str(e)
        return self.engine


def run_episode(job: dict, a, engine, cross_engine=None, asr_engine=None, rescue: LazyEngine | None = None) -> dict:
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

        asr = None
        if asr_engine is not None:
            try:
                asr = transcribe_windows(asr_engine, y, sr, en, a.lang)
            except Exception as e:  # noqa: BLE001 —— 听写只是检查，失败不影响对齐
                if not engines.is_oom(e):
                    raise
                asr_engine.free()
                warnings.append("听写检查显存不足，这一集跳过了听写")
        seq, order_info = resolve_order(a, cues, dialog, original, use_offset, spoken, asr, trust_old)

        per_cue, stats, blocks, respelled = align_with(a.engine, engine, y, sr, spoken, seq, original, use_offset,
                                                       audio_ms, trust_old, a)
        warnings += stats["warnings"]
        edge_notes = refine_edges(per_cue, seq, en, audio_ms)
        cross, cross_notes, cross_respelled = None, {}, {}
        if cross_engine is not None:
            cross, cstats, _, cross_respelled = align_with(a.cross_check, cross_engine, y, sr, spoken, seq, original,
                                                           use_offset, audio_ms, trust_old, a)
            cross_notes = refine_edges(cross, seq, en, audio_ms)
            warnings += [f"交叉检查：{w}" for w in cstats["warnings"]]

        # Cohere 某段和听写对不上（多为整段对错位）时，用 MFA 重对这一段，听写更一致才换
        rescue_log: list[dict] = []
        if asr is not None and rescue is not None:
            def mfa_results(regions):
                if cross is not None and a.cross_check == "mfa":
                    return cross, cross_notes
                eng = rescue.get()
                if eng is None:
                    warnings.append(f"Cohere 有一段和听写对不上，但 MFA 不可用，没法自动重对：{rescue.error}")
                    return None
                try:
                    blocks_ = rescue_blocks(regions, seq, per_cue, audio_ms)
                    if any(b["end"] - b["start"] > ENGINE_LIMITS["mfa"][0] * 1000 for b in blocks_):
                        alt, astats, _, _ = align_with("mfa", eng, y, sr, spoken, seq, original, use_offset,
                                                       audio_ms, trust_old, a)       # 窗口太长：整集按常规分块
                    else:
                        alt, astats = align_blocks(eng, y, sr, {k: spoken[k] for k in seq}, blocks_, a.lang)
                except Exception as e:  # noqa: BLE001 —— 重对只是补救，失败就保留 Cohere 的结果
                    warnings.append(f"MFA 重对失败，保留 Cohere 的结果：{type(e).__name__}: {str(e)[-200:]}")
                    return None
                warnings.extend(f"MFA 重对：{w}" for w in astats["warnings"])
                return alt, refine_edges(alt, seq, en, audio_ms)
            rescue_log = rescue_misaligned(a, per_cue, seq, spoken, original, use_offset, asr, trust_old, mfa_results)
            for r in rescue_log:
                ids = "、".join(f"#{cues[k].idx}" for k in r["keys"])
                r["ids"] = [cues[k].idx for k in r["keys"]]
                if r["accepted"]:
                    warnings.append(f"{ids}：Cohere 这段和听写对不上，已改用 MFA 的结果"
                                    f"（听写相似度 {r['cohere']:.2f}→{r['mfa']:.2f}）")
                    for k in r["keys"]:
                        if per_cue.get(k, {}).get("rescued"):
                            edge_notes[k] = list(r["notes"].get(k, []))
                else:
                    warnings.append(f"{ids}：Cohere 这段和听写对不上，MFA 也没有更好（{r['cohere']:.2f} / "
                                    f"{r['mfa']:.2f}），保留 Cohere 的结果，请听")
        rescued = {k for k in seq if per_cue.get(k, {}).get("rescued")}

        # 边界落在明显静音里时挪到起声/收声处（换过读音、按能量估计过的边界查得更严）
        loose_s, loose_e = loose_edges(a, cues, seq, per_cue,
                                       spoken, {k: v for k, v in respelled.items() if k not in rescued})
        for k, v in snap_edges(per_cue, seq, en, loose_s, loose_e).items():
            edge_notes.setdefault(k, []).extend(v)
        if cross is not None:     # 交叉检查的结果同样处理，差异才可比
            snap_edges(cross, seq, en, *loose_edges(a, cues, seq, cross, spoken, cross_respelled))

        raw = [(per_cue.get(k, {}).get("start"), per_cue.get(k, {}).get("end")) for k in seq]
        shifted = [(original[k][0] + use_offset, original[k][1] + use_offset) for k in seq]
        filled, estimated_pos = core.estimate_missing(raw, shifted, a.min_gap)
        rules = core.Rules(a.min_dur, a.min_gap, a.lead_in, a.lead_out)
        allow = {i for i in range(len(seq) - 1)
                 if cues[seq[i]].idx in overlap_ids and cues[seq[i + 1]].idx in overlap_ids}
        final, notes = core.apply_rules(filled, rules, audio_ms, allow_overlap=allow)

        out_cues = [core.Cue(c.idx, c.start, c.end, list(c.lines)) for c in cues]
        for i, k in enumerate(seq):
            out_cues[k].start, out_cues[k].end = final[i]
        in_seq = set(seq)
        kept = [k for k in range(len(cues)) if k not in in_seq]      # 画面字、没有可念文字的条目
        if use_offset:
            for k in kept:   # 旧字幕整体偏了，画面字也跟着平移，否则会和对白错位
                out_cues[k].start = max(0, out_cues[k].start + use_offset)
                out_cues[k].end = max(out_cues[k].start + 1, out_cues[k].end + use_offset)
        core.write_srt(job["out"], out_cues)

        # 验收脚本用的源字幕副本：文字逐字不变，只换掉序号和时间码，源字幕旧轴乱序也能读
        src_text, _ = core.decode_bytes(Path(job["srt"]).read_bytes())
        src_copy = work / "source_for_validators.srt"
        src_copy.write_text(core.neutral_timing_copy(src_text), encoding="utf-8-sig", newline="\n")
        # 允许重叠的相邻对：保护清单里的真实叠说，以及画面字和对白同时出现
        kept_idx = {cues[k].idx for k in kept}
        allowed_pairs = {(x.idx, y_.idx) for x, y_ in zip(out_cues, out_cues[1:])
                         if x.idx in kept_idx or y_.idx in kept_idx
                         or (x.idx in overlap_ids and y_.idx in overlap_ids)}
        validators = run_validators(str(src_copy), job["out"], a, allowed_pairs)

        ep = dict(job=job, cues=cues, out_cues=out_cues, seq=seq, excluded=excluded, no_text=no_text, prot=prot,
                  per_cue=per_cue, estimated_pos=estimated_pos, notes=notes, edge_notes=edge_notes, cross=cross,
                  asr=asr, en=en, stats=stats, warnings=warnings, validators=validators, offset_ms=use_offset,
                  offset_gain=offset_gain, trust_old=trust_old, audio_ms=audio_ms, order_info=order_info,
                  respelled=respelled, blocks=blocks, rescue_log=rescue_log, rescue_on=rescue is not None,
                  spoken=spoken, seconds=time.time() - t0)
        report = build_report(ep, a, engine, cross_engine)
    finally:
        if a.keep_temp:
            print(f"  临时文件保留在 {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    return report


def resolve_order(a, cues, dialog, original, offset_ms, spoken, asr, trust_old):
    """源字幕的文件顺序和旧轴时间顺序相反时，决定按哪个顺序对齐（输出仍按文件顺序，文字不动）。

    auto：用听写比对两种顺序，哪种和听到的更像就用哪种；判断不了按文件顺序，并标出来。
    """
    seq, info = list(dialog), {}
    if not trust_old:
        return seq, info
    for i, j in core.order_segments([original[k][0] for k in dialog]):
        part = dialog[i:j + 1]
        by_time = sorted(part, key=lambda k: (original[k][0], k))
        if a.order in ("time", "file"):
            decision, why = a.order, f"按 --order {a.order}"
        elif asr is None:
            decision, why = "unclear", "没有听写结果，无法判断"
        else:
            lo = min(original[k][0] for k in part) + offset_ms - 1000
            hi = max(original[k][1] for k in part) + offset_ms + 1000
            key = core.reading_keyer(a.lang)
            heard = key("".join(p.text for p in asr if lo <= (p.start + p.end) * 500 <= hi))

            def score(order):
                text = key("".join(spoken[k] for k in order))
                return difflib.SequenceMatcher(None, text, heard, autojunk=False).ratio()

            r_file, r_time = score(part), score(by_time)
            decision = "time" if r_time >= r_file + 0.1 else "file" if r_file >= r_time + 0.1 else "unclear"
            why = f"听写比对：按旧轴时间顺序 {r_time:.2f}，按文件顺序 {r_file:.2f}"
        if decision == "time":
            seq[i:j + 1] = by_time
        ids = [cues[k].idx for k in part]
        for k in part:
            info[k] = {"decision": decision, "ids": ids, "why": why}
    return seq, info


def plan_blocks(seq, original, offset_ms, audio_ms, full_max_sec, soft_sec, hard_sec, ctx=2, pad=4000):
    """短音频整段一次对齐；长音频按旧轴（校正整体偏移后）切块。

    每块额外带上前后各 ctx 条做上下文（一起送进对齐器，但结果只取本块的条目），
    这样窗口边缘的邻句声音有文字可对，不会把本块的入出点拉偏。
    """
    if audio_ms <= full_max_sec * 1000 or len(seq) < 2:
        return [{"own": list(seq), "ctx": list(seq), "start": 0, "end": audio_ms, "mode": "full"}]
    groups, cur = [], [0]
    for j in range(1, len(seq)):
        gap = original[seq[j]][0] - original[seq[j - 1]][1]
        span = original[seq[j]][1] - original[seq[cur[0]]][0]
        if (gap >= 1500 and span >= soft_sec * 1000) or span >= hard_sec * 1000:
            groups.append(cur)
            cur = []
        cur.append(j)
    groups.append(cur)
    out = []
    for g in groups:
        ctx_cues = seq[max(0, g[0] - ctx): min(len(seq), g[-1] + 1 + ctx)]
        s = max(0, min(original[k][0] for k in ctx_cues) + offset_ms - pad)
        e = min(audio_ms, max(original[k][1] for k in ctx_cues) + offset_ms + pad)
        out.append({"own": [seq[j] for j in g], "ctx": ctx_cues, "start": s, "end": e, "mode": "blocks"})
    return out


def align_with(name, engine, y, sr, spoken, seq, original, offset_ms, audio_ms, trust_old, a):
    """用一个对齐器对齐整集。Cohere 不认识的罕用字先换成读音（只给对齐器看）。"""
    texts, respelled, unreadable = {}, {}, set()
    for k in seq:
        t = spoken[k]
        if hasattr(engine, "respell"):
            t, changes, left = engine.respell(t, a.lang)
            if changes:
                respelled[k] = changes
            unreadable |= left
        texts[k] = t
    full_max, soft, hard = ENGINE_LIMITS.get(name, ENGINE_LIMITS["cohere"])
    if a.max_full_sec is not None:
        full_max = a.max_full_sec
    if not trust_old:
        full_max = float("inf")
    blocks = plan_blocks(seq, original, offset_ms, audio_ms, full_max, soft, hard)
    try:
        per_cue, stats = align_blocks(engine, y, sr, texts, blocks, a.lang)
    except Exception as e:  # noqa: BLE001
        if not (engines.is_oom(e) and blocks[0]["mode"] == "full" and trust_old and len(seq) > 1):
            raise
        engine.free()
        blocks = plan_blocks(seq, original, offset_ms, audio_ms, 0, soft, hard)
        per_cue, stats = align_blocks(engine, y, sr, texts, blocks, a.lang)
        stats["warnings"].append("整段对齐显存不足，已自动改为分块对齐")
    if respelled:
        ex = next(iter(respelled.values()))[0]
        stats["warnings"].append(f"{sum(len(v) for v in respelled.values())} 处罕用字按读音对齐"
                                 f"（如 {ex[0]}→{ex[1]}），字幕文字没改")
    if unreadable:
        why = "没有读音可换" if getattr(engine, "reader", None) else "没装 pykakasi，没法换成读音"
        stats["warnings"].append(f"对齐器不认识「{''.join(sorted(unreadable))}」（{why}），"
                                 "这些字在句首或句尾时按声音能量估计边界")
    return per_cue, stats, blocks, respelled


def align_blocks(engine, y, sr, texts, blocks, lang):
    per_cue: dict[int, dict] = {}
    stats = {"pieces": 0, "edge_cues": [], "warnings": [], "block_errors": []}
    for b in blocks:
        at = core.build_align_text([(k, texts[k]) for k in b["ctx"]], lang)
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
                    (v["start"] - b["start"] < 150 and b["start"] > 0)
                    or (b["end"] - v["end"] < 150 and b["end"] < len(y) * 1000 // sr)):
                stats["edge_cues"].append(k)
    stats["matched_chars"] = sum(v["covered"] for v in per_cue.values())
    stats["timed_chars"] = sum(v["timed"] for v in per_cue.values())
    stats["total_chars"] = sum(len(core.comparable(texts[k])) for b in blocks for k in b["own"])
    stats["warnings"] += [f"这一段没对上：{x}" for x in stats["block_errors"]]
    return per_cue, stats


def refine_edges(per_cue, seq, en, audio_ms) -> dict[int, list[str]]:
    """句首或句尾的字没拿到时间时（多为分词器不认识的罕用字），沿着声音能量把入点往前、出点往后补。

    每个缺的字最多补 0.4 秒，不越过相邻条已对齐的声音。补过的条目标 edge_estimated，进 QC 复核。
    """
    notes: dict[int, list[str]] = {}
    for i, k in enumerate(seq):
        pc = per_cue.get(k)
        if not pc or pc.get("start") is None:
            continue
        head, tail = pc.get("missing_head", 0), pc.get("missing_tail", 0)
        if head:
            prev = next((per_cue[q]["end"] for q in reversed(seq[:i]) if per_cue.get(q, {}).get("end") is not None),
                        None)
            limit = max(pc["start"] - 400 * head, prev + 30 if prev is not None else 0)
            new = core.voiced_onset_before(en, pc["start"], limit)
            if new < pc["start"]:
                notes.setdefault(k, []).append(f"开头 {head} 个字对齐器没给时间，入点按声音能量提前了 {pc['start'] - new}ms")
                pc["start"] = new
            pc["edge_estimated"] = True
        if tail:
            nxt = next((per_cue[q]["start"] for q in seq[i + 1:] if per_cue.get(q, {}).get("start") is not None),
                       None)
            limit = min(pc["end"] + 400 * tail, nxt - 30 if nxt is not None else audio_ms)
            new = core.voiced_offset_after(en, pc["end"], limit)
            if new > pc["end"]:
                notes.setdefault(k, []).append(f"结尾 {tail} 个字对齐器没给时间，出点按声音能量延后了 {new - pc['end']}ms")
                pc["end"] = new
            pc["edge_estimated"] = True
    return notes


def loose_edges(a, cues, seq, per_cue, spoken, respelled) -> tuple[set[int], set[int]]:
    """入点 / 出点不可靠的位置（seq 里的序号）：开头 / 结尾的字换过读音，或对齐器没给时间、按能量估计过。
    字幕里写明了开头 / 结尾有停顿的（「あ、そうか」）不算，那段停顿是真的。"""
    ls, le = set(), set()
    for i, k in enumerate(seq):
        pc = per_cue.get(k) or {}
        if pc.get("start") is None:
            continue
        comp = core.comparable(spoken[k])
        words = [w for w in (core.comparable(o) for o, _ in respelled.get(k, [])) if w]
        head = pc.get("missing_head", 0) > 0 or any(comp.startswith(w) for w in words)
        tail = pc.get("missing_tail", 0) > 0 or any(comp.endswith(w) for w in words)
        if head or tail:
            head_pause, tail_pause = core.edge_pauses(cues[k].lines, a.lang, a.brackets)
            if head and not head_pause:
                ls.add(i)
            if tail and not tail_pause:
                le.add(i)
    return ls, le


def snap_edges(per_cue, seq, en, loose_s, loose_e) -> dict[int, list[str]]:
    """core.snap_to_speech 的结果写回 per_cue，返回按条目的说明。"""
    spans = [(per_cue.get(k, {}).get("start"), per_cue.get(k, {}).get("end")) for k in seq]
    out, notes = core.snap_to_speech(spans, en, loose_s, loose_e)
    res: dict[int, list[str]] = {}
    for i, k in enumerate(seq):
        if out[i][0] is not None and k in per_cue:
            moved = max(abs(out[i][0] - per_cue[k]["start"]), abs(out[i][1] - per_cue[k]["end"]))
            if moved:
                per_cue[k]["snap_moved"] = max(per_cue[k].get("snap_moved", 0), moved)
            per_cue[k]["start"], per_cue[k]["end"] = out[i]
        if i in notes:
            res[k] = notes[i]
    return res


def _spans(per_cue, seq) -> dict[int, tuple[int, int]]:
    return {k: (per_cue[k]["start"], per_cue[k]["end"]) for k in seq if per_cue.get(k, {}).get("start") is not None}


def cue_similarity(asr, spans, spoken, lang) -> dict[int, float]:
    """每条字幕和落在它时间里的听写有多像（0–1）。日语按读音比，「嘘」和「うそ」算一样。"""
    key = core.reading_keyer(lang)
    heard = assign_asr(asr, spans)
    out = {}
    for k in spans:
        want = key(spoken[k])
        out[k] = (difflib.SequenceMatcher(None, want, key(heard.get(k, "")), autojunk=False).ratio()
                  if want else 1.0)
    return out


def rescue_blocks(regions, seq, per_cue, audio_ms, pad=500) -> list[dict]:
    """MFA 只重对出问题的那一段：窗口从前一条（Cohere 对得好的）的入点到后一条的出点，
    这两条也一起送进去当上下文和锚点。"""
    out = []
    for i0, i1 in regions:
        lo, hi = max(0, i0 - 1), min(len(seq) - 1, i1 + 1)
        prev = per_cue.get(seq[lo], {}).get("start") if lo < i0 else None
        nxt = per_cue.get(seq[hi], {}).get("end") if hi > i1 else None
        start = max(0, prev - pad) if prev is not None else 0
        end = min(audio_ms, nxt + pad) if nxt is not None else audio_ms
        if out and start <= out[-1]["end"]:          # 窗口重叠就合成一次，少启动一次 MFA
            last = out[-1]
            last["own"] = last["ctx"] = last["own"] + [k for k in seq[lo:hi + 1] if k not in last["own"]]
            last["end"] = max(last["end"], end)
        else:
            out.append({"own": seq[lo:hi + 1], "ctx": seq[lo:hi + 1], "start": start, "end": end, "mode": "rescue"})
    return out


def rescue_misaligned(a, per_cue, seq, spoken, original, offset_ms, asr, trust_old, get_alt) -> list[dict]:
    """Cohere 某一段和听写对不上（多为整段对错位）时，换成 MFA 这一段的结果，由听写裁定。

    可疑条目：听写相似度 < 0.5；比旧轴移动超过 2 秒、相似度又不到 0.8；或者没对上。
    相邻的可疑条目（中间最多隔 1 条）合成一段。只有像整段错位的段才重对：至少 2 条可疑、合计至少
    RESCUE_MIN_CHARS 个字；或者有一条比旧轴移动超过 2 秒、相似度不到 0.5。单独一条对不上的
    （多为画面字、语气词、文字和声音不一致）只标记，不跑 MFA。
    MFA 在这一段和听写的相似度（按字数加权）比 Cohere 高 0.2 以上、且至少 0.6，才换成 MFA 的结果；
    换上来的这段和相邻条时间交叉超过 0.3 秒时，相邻条也一起换。
    get_alt(段落列表) 返回 (MFA 的 per_cue, 能量补边界的说明) 或 None；段落是 seq 里的 [起, 止] 序号。
    """
    spans = _spans(per_cue, seq)
    ratio = cue_similarity(asr, spans, spoken, a.lang)
    key = core.reading_keyer(a.lang)
    sus, far = [], set()
    for i, k in enumerate(seq):
        if k not in spans:
            sus.append(i)
            continue
        moved = spans[k][0] - (original[k][0] + offset_ms)
        if trust_old and abs(moved) > MOVED_FAR_MS and ratio[k] < 0.5:
            far.add(i)
        if ratio[k] < 0.5 or (trust_old and abs(moved) > MOVED_FAR_MS and ratio[k] < 0.8):
            sus.append(i)
    groups: list[list[int]] = []
    for i in sus:
        if groups and i - groups[-1][-1] <= 2:
            groups[-1].append(i)
        else:
            groups.append([i])
    regions = [[g[0], g[-1]] for g in groups
               if (len(g) >= 2 and sum(len(key(spoken[seq[i]])) for i in g) >= RESCUE_MIN_CHARS)
               or any(i in far for i in g)]
    if not regions:
        return []
    got = get_alt(regions)
    if got is None:
        return []
    alt, alt_notes = got
    has_alt = lambda k: alt.get(k, {}).get("start") is not None  # noqa: E731
    log = []
    for i0, i1 in regions:
        keys = seq[i0:i1 + 1]
        mix = {k: v for k, v in spans.items() if k not in keys}
        mix.update({k: (alt[k]["start"], alt[k]["end"]) for k in keys if has_alt(k)})
        r_alt = cue_similarity(asr, mix, spoken, a.lang)
        w = {k: max(1, len(key(spoken[k]))) for k in keys}
        p = sum(w[k] * ratio.get(k, 0.0) for k in keys) / sum(w.values())
        q = sum(w[k] * r_alt.get(k, 0.0) for k in keys) / sum(w.values())
        entry = {"keys": list(keys), "accepted": q >= p + 0.2 and q >= 0.6, "cohere": round(p, 2), "mfa": round(q, 2)}
        log.append(entry)
        if not entry["accepted"]:
            continue
        for k in keys:
            if has_alt(k):
                per_cue[k] = dict(alt[k], rescued=(round(ratio.get(k, 0.0), 2), round(r_alt.get(k, 0.0), 2)))
        lo, hi = i0, i1
        for _ in range(3):        # 前面的相邻条伸进了换上来的这段
            j = lo - 1
            if j < 0 or not has_alt(seq[j]) or not has_alt(seq[lo]) or seq[j] not in spans \
                    or spans[seq[j]][1] <= alt[seq[lo]]["start"] + 300:
                break
            per_cue[seq[j]] = dict(alt[seq[j]], rescued="neighbor")
            entry["keys"].insert(0, seq[j])
            lo = j
        for _ in range(3):        # 后面的相邻条伸进了换上来的这段
            j = hi + 1
            if j >= len(seq) or not has_alt(seq[j]) or not has_alt(seq[hi]) or seq[j] not in spans \
                    or spans[seq[j]][0] >= alt[seq[hi]]["end"] - 300:
                break
            per_cue[seq[j]] = dict(alt[seq[j]], rescued="neighbor")
            entry["keys"].append(seq[j])
            hi = j
        entry["notes"] = {k: alt_notes[k] for k in entry["keys"] if k in alt_notes}
    return log


def transcribe_windows(engine, y, sr, en, lang, max_ms=120_000) -> list:
    """听写：长音频按 2 分钟左右、在最安静处切开，逐段听写，控制显存。"""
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

def build_report(ep: dict, a, engine, cross_engine) -> dict:
    cues, out_cues, seq, en = ep["cues"], ep["out_cues"], ep["seq"], ep["en"]
    per_cue, cross, asr, stats = ep["per_cue"], ep["cross"], ep["asr"], ep["stats"]
    cjk = a.lang in core.CJK_LANGS
    items, review_ids = [], []
    pos = {k: i for i, k in enumerate(seq)}
    asr_by_cue = assign_asr(asr, {k: (out_cues[k].start, out_cues[k].end) for k in seq}) if asr else {}
    key = core.reading_keyer(a.lang)
    pending = set(ep["validators"].get("pending_ids", []))
    for k, c in enumerate(out_cues):
        flags, info = [], []
        if c.idx in ep["excluded"] or k in ep["no_text"]:
            why = "画面字/不念" if c.idx in ep["excluded"] else "没有可念的文字"
            info.append(f"{why}：未参与对齐，"
                        + (f"按旧字幕整体偏移平移 {ep['offset_ms']:+}ms" if ep["offset_ms"] else "保留原时间"))
        else:
            i = pos[k]
            pc = per_cue.get(k, {})
            total = max(1, pc.get("total", 1))
            timed = pc.get("timed", 0) / total
            if i in ep["estimated_pos"]:
                flags.append("FAILED_ALIGN：没对上，时间是按前后条估计的，必须人工打轴")
            elif timed < 0.8:
                flags.append(f"PARTIAL_ALIGN：只有 {timed:.0%} 的字拿到时间")
            elif pc.get("edge_estimated"):
                flags.append("EDGE_ESTIMATED：句首或句尾的字对齐器没给时间（多为不认识的罕用字），已按声音能量估计，请听")
            elif not pc.get("edges", True):
                flags.append("PARTIAL_ALIGN：首字或末字没对上")
            if pc.get("covered", 0) < pc.get("timed", 0):
                info.append(f"{pc['timed'] - pc['covered']} 个字没有直接对上（MFA 词典缺词或对齐器拆字），按位置估计")
            middle = pc.get("total", 0) - pc.get("timed", 0) - pc.get("missing_head", 0) - pc.get("missing_tail", 0)
            if pc.get("start") is not None and middle > 0:
                info.append(f"句中有 {middle} 个字对齐器没给时间，不影响入点和出点")
            rescued = pc.get("rescued")
            if rescued == "neighbor":
                info.append("和相邻那段一起改用了 MFA 的结果（Cohere 的时间和那段交叉）")
            elif rescued:
                info.append(f"Cohere 这段和听写对不上，已改用 MFA 的结果（听写相似度 {rescued[0]:.2f}→{rescued[1]:.2f}）")
            elif k in ep["respelled"]:
                info.append("按读音对齐：" + "、".join(f"{o}→{r}" for o, r in ep["respelled"][k]))
            info += ep["edge_notes"].get(k, [])
            if pc.get("snap_moved", 0) > SNAP_REVIEW_MS:
                flags.append(f"EDGE_MOVED：按声音能量把边界挪了 {pc['snap_moved']}ms，挪得多时偶尔会挪错，请听")
            if pc.get("internal_gap", 0) > 1.5:
                flags.append(f"INTERNAL_GAP：句内有 {pc['internal_gap']:.1f}s 空档，可能文字和声音不一致或跨到别的句子")
            for n in ep["notes"].get(i, []):
                (flags if ("推后" in n and _ms_in(n) > 200) else info).append(n)
            if pc.get("start") is not None:
                chars = len(core.comparable(core.spoken_text(c.lines, a.lang, a.brackets)))
                dur = (pc["end"] - pc["start"]) / 1000
                cps = chars / dur if dur > 0 else 99.0
                hi_cps, hi_min, lo_cps, lo_min, unit = (15, 4, 1.5, 2, "字") if cjk else (25, 10, 4, 4, "个字母")
                if chars >= hi_min and cps > hi_cps:
                    flags.append(f"DENSITY_HIGH：{cps:.1f} {unit}/秒，对齐出的区间可能太短")
                elif chars >= lo_min and dur > 2.0 and cps < lo_cps:
                    flags.append(f"DENSITY_LOW：{cps:.1f} {unit}/秒，可能拖进了别的声音")
            peak = core.span_peak_db(en, c.start, c.end)
            if peak < en.thresh:
                flags.append(f"SILENT：这段几乎没声音（峰值 {peak:.0f}dB，阈值 {en.thresh:.0f}dB）")
            if len(c.lines) >= 2 and all(ln.lstrip().startswith(("-", "－")) for ln in c.lines):
                info.append("双人排版：按两人先后说处理")
            if c.idx in ep["prot"]:
                info.append(f"保护清单：{ep['prot'][c.idx].get('kind')}")
            oi = ep["order_info"].get(k)
            if oi:
                ids = "、".join(f"#{x}" for x in oi["ids"])
                if oi["decision"] == "time":
                    flags.append(f"ORDER_MISMATCH：源字幕 {ids} 的文件顺序和旧轴时间顺序相反。{oi['why']}，已按声音顺序对齐；"
                                 "条目顺序没动，所以验收的顺序检查会不过，请用户确认是否调整条目顺序")
                elif oi["decision"] == "unclear":
                    flags.append(f"ORDER_MISMATCH：源字幕 {ids} 的文件顺序和旧轴时间顺序相反，{oi['why']}，暂按文件顺序对齐，请听；"
                                 "如果旧轴的顺序才对，用 --order time 重跑这一集")
                else:
                    info.append(f"源字幕 {ids} 的旧轴时间顺序有颠倒，{oi['why']}，按文件顺序对齐")
            if cross is not None:
                cc = cross.get(k, {})
                if cc.get("start") is not None and pc.get("start") is not None:
                    ds, de = cc["start"] - pc["start"], cc["end"] - pc["end"]
                    info.append(f"交叉检查差异：入点{ds:+}ms 出点{de:+}ms")
                    if max(abs(ds), abs(de)) > a.cross_threshold:
                        flags.append(f"CROSS_DIFF：两个对齐器差 入点{ds:+}ms/出点{de:+}ms，请听")
                elif pc.get("start") is not None:
                    flags.append("CROSS_FAIL：第二个对齐器没对上这一条")
            ratio = None
            if asr is not None:
                heard = asr_by_cue.get(k, "")
                want = key(ep["spoken"][k])          # 日语按读音比：「嘘」和「うそ」、「カイ」和「かい」算一样
                ratio = (difflib.SequenceMatcher(None, want, key(heard), autojunk=False).ratio()
                         if want else 1.0)
                info.append(f"听写：{heard}（相似度 {ratio:.2f}）")
                if ratio < 0.5:
                    flags.append(f"ASR_MISMATCH：听写结果和字幕差别大（{ratio:.2f}），可能是画面字没排除、"
                                 "文字和声音不一致，或者时间错位")
            if ep["trust_old"] and i not in ep["estimated_pos"]:
                moved = c.start - (cues[k].start + ep["offset_ms"])
                if abs(moved) > MOVED_FAR_MS:
                    if ratio is not None and ratio >= 0.8:
                        info.append(f"比旧轴移动了 {moved / 1000:+.1f}s，听写确认是这句")
                    else:
                        flags.append(f"MOVED_FAR：比旧轴（已校正整体偏移）移动了 {moved / 1000:+.1f}s，请听确认")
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
    validators = ep["validators"]

    status = "passed"
    if review_ids or significant or not validators["ok"] or stats.get("block_errors"):
        status = "needs_review"
    agg_total = max(1, stats.get("total_chars", 0))
    orders = {}
    for oi in ep["order_info"].values():
        orders[tuple(oi["ids"])] = {"ids": oi["ids"], "decision": oi["decision"], "why": oi["why"]}
    return {
        "version": VERSION, "time": _dt.datetime.now().isoformat(timespec="seconds"),
        "status": status, "audio": ep["job"]["audio"], "srt": ep["job"]["srt"], "out": ep["job"]["out"],
        "engine": engine.describe(), "cross_check": cross_engine.describe() if cross_engine else None,
        "qc_asr": asr is not None, "rescue_on": ep["rescue_on"],
        "rescue": [{"ids": r["ids"], "accepted": r["accepted"], "cohere": r["cohere"], "mfa": r["mfa"]}
                   for r in ep["rescue_log"]],
        "settings": {"lang": a.lang, "brackets": a.brackets, "order": a.order, "min_dur": a.min_dur,
                     "min_gap": a.min_gap, "lead_in": a.lead_in, "lead_out": a.lead_out},
        "audio_ms": ep["audio_ms"], "seconds": round(ep["seconds"], 1),
        "blocks": [{"mode": b["mode"], "start": b["start"], "end": b["end"], "cues": len(b["own"])}
                   for b in ep["blocks"]],
        "old_srt_offset_ms": ep["offset_ms"], "offset_confidence": ep["offset_gain"],
        "energy": {"floor_db": round(en.floor, 1), "speech_threshold_db": round(en.thresh, 1)},
        "mapping": {"pieces": stats.get("pieces", 0), "matched_chars": stats.get("matched_chars", 0),
                    "timed_chars": stats.get("timed_chars", 0), "total_chars": stats.get("total_chars", 0),
                    "timed_ratio": round(stats.get("timed_chars", 0) / agg_total, 3)},
        "source_order_issues": list(orders.values()),
        "warnings": ep["warnings"],
        "counts": {"cues": len(cues), "aligned": len(seq) - len(ep["estimated_pos"]),
                   "estimated": len(ep["estimated_pos"]), "excluded": len(ep["excluded"]),
                   "no_spoken_text": len(ep["no_text"]), "need_review": len(review_ids)},
        "review_ids": review_ids, "uncovered_speech_ms": uncovered, "asr_outside_cues": heard_outside,
        "validators": validators, "cues": items,
    }


def _ms_in(note: str) -> int:
    m = re.search(r"(\d+)ms", note)
    return int(m.group(1)) if m else 0


def assign_asr(asr, spans: dict[int, tuple[int, int]], margin=200) -> dict[int, str]:
    """每个听写单位归到离它中点最近的那条字幕（spans[k] = (入点, 出点) 毫秒；在区间内的优先，
    同在两条区间内的归后一条），超过 margin 毫秒的不归。"""
    by: dict[int, str] = {}
    for p in asr:
        mid = int((p.start + p.end) * 500)
        best, best_d, best_s = None, margin + 1, 0
        for k, (s, e) in spans.items():
            d = 0 if s <= mid <= e else min(abs(mid - s), abs(mid - e))
            if d < best_d or (d == best_d == 0 and best is not None and s > best_s):
                best, best_d, best_s = k, d, s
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
    保护清单里的真实叠说、画面字和对白同时出现造成的 GAP 不算失败。其他任何门不过都算验收未过。
    """
    src, out = str(Path(src).resolve()), str(Path(out).resolve())  # 验收脚本在 tools/ 目录里运行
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
            res["notes"].append("validate_srt GAP：只有保护清单里的真实叠说、或画面字和对白同时出现造成的重叠")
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
             f"- 对齐器：{report['engine']}" + (f"；交叉检查：{report['cross_check']}" if report["cross_check"] else "")
             + f"；听写检查：{'开' if report['qc_asr'] else '关'}"
             + (f"；整段错位改用 MFA 重对：{sum(len(r['ids']) for r in report['rescue'] if r['accepted'])} 条"
                if report["rescue_on"] else ""),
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
        want_asr = a.qc_asr if a.qc_asr is not None else engine.can_transcribe
        asr = None
        if want_asr:
            asr = engine if engine.can_transcribe else engines.make("cohere-nano", a)
    except engines.EngineError as e:
        print(f"环境问题：{e}")
        return 2
    # 自动重对用 MFA：有可疑段落时才加载；交叉检查本来就是 MFA 时直接用它的结果
    rescue = LazyEngine("mfa", a) if (asr is not None and a.rescue and a.engine != "mfa") else None
    print(f"对齐器：{engine.describe()}；听写检查：{'开（' + asr.describe().split(' |')[0] + '）' if asr else '关'}"
          f"；整段错位时用 MFA 重对：{'开' if rescue else '关'}")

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
            rep = run_episode(job, a, engine, cross, asr, rescue)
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
