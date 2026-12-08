# -*- coding: utf-8 -*-
"""新版字幕对齐（Cohere / MFA）的纯逻辑部分：SRT 读写、对齐文本、结果映射、时间规则、能量检查。

这里不加载任何模型，只依赖 numpy / soundfile，可以离线测试（见 tests/test_core.py）。
时间在内部一律用整数毫秒，避免浮点取整后出现 32ms 间隔这类问题。
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TS_RE = re.compile(
    r"^\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})")

# ---------------------------------------------------------------- SRT 读写

@dataclass
class Cue:
    idx: int                 # 原始顺序（1 起），输出按此重新编号
    start: int               # 毫秒
    end: int                 # 毫秒
    lines: list[str]         # 原文各行，原样保留（只去掉 \r）


def decode_bytes(raw: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "utf-16"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise ValueError("无法识别字幕编码（试过 utf-8 / cp932 / shift_jis / utf-16）")


def _ms(h, m, s, frac) -> int:
    frac = (frac + "00")[:3]
    return ((int(h) * 60 + int(m)) * 60 + int(s)) * 1000 + int(frac)


def read_srt(path) -> tuple[list[Cue], list[str]]:
    """读 SRT，返回 (cues, problems)。坏块写进 problems，不静默丢弃正文。"""
    text, _ = decode_bytes(Path(path).read_bytes())
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    problems: list[str] = []
    cues: list[Cue] = []
    blocks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", text.strip("\n"))
    for bi, block in enumerate(blocks, 1):
        lines = block.split("\n")
        ts_pos = next((i for i, ln in enumerate(lines) if TS_RE.match(ln)), None)
        if ts_pos is None:
            problems.append(f"第{bi}块找不到时间码：{lines[0][:40]!r}")
            continue
        if ts_pos > 1:
            problems.append(f"第{bi}块时间码前有多余行（可能是上一条正文粘连）：{lines[:ts_pos]!r}")
        m = TS_RE.match(lines[ts_pos])
        body = lines[ts_pos + 1:]
        if not body or not any(ln.strip() for ln in body):
            problems.append(f"第{bi}块正文为空")
        start = _ms(*m.group(1, 2, 3, 4))
        end = _ms(*m.group(5, 6, 7, 8))
        cues.append(Cue(len(cues) + 1, start, end, body))
    return cues, problems


def fmt_ts(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, x = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{x:03d}"


def write_srt(path, cues: list[Cue]) -> None:
    """UTF-8 BOM + LF，与传统版交付格式一致（check_delivery.py 会检查）。"""
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{fmt_ts(c.start)} --> {fmt_ts(c.end)}\n" + "\n".join(c.lines) + "\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="\n") as f:
        f.write("\n".join(out))


# ---------------------------------------------------------------- 对齐用文本

CJK_LANGS = {"ja", "zh", "ko"}
_TAG_RE = re.compile(r"<[^>]*>|\{\\[^}]*\}")              # <i>…</i>、{\an8}
_DASH_RE = re.compile(r"^\s*[-－‐‑–—―]\s*")                 # 行首说话人横杠
_PAREN_RE = re.compile(r"[（(]([^（）()]*)[）)]")
_LENTICULAR_RE = re.compile(r"【[^【】]*】|〔[^〔〕]*〕")       # 【】〔〕：标签、注记，不念


def _paren(m: re.Match, mode: str, whole: bool) -> str:
    inner = m.group(1)
    if mode == "keep":
        return inner
    if mode == "drop":
        return ""
    # auto：整条都在括号里（常见于独白）→ 念；句中短注记如（笑）（小声）→ 不念
    return inner if whole or len(inner) > 8 else ""


def spoken_text(lines: list[str], lang: str, brackets: str = "auto") -> str:
    """把一条字幕变成送进对齐器的“念出来的文字”，字幕本身不改。

    - 去掉行首横杠、HTML/ASS 标签；※ 及其后的注记、【】〔〕里的标签不念。
    - （）()：brackets=auto 时，整条都包在括号里的当独白照念，句中 8 字以内的当注记去掉；
      keep 全部照念；drop 全部去掉。
    - 标点符号最后在 comparable() 里统一忽略，这里不必逐个删除。
    """
    body = [_DASH_RE.sub("", _TAG_RE.sub("", ln.split("※")[0])).strip() for ln in lines]
    body = [_LENTICULAR_RE.sub("", ln) for ln in body]
    joined = "".join(body)
    whole = bool(re.fullmatch(r"\s*[（(][^（）()]*[）)]\s*", joined)) or (
        len(body) > 1 and joined.startswith(("（", "(")) and joined.endswith(("）", ")")))
    out = []
    for ln in body:
        ln = _PAREN_RE.sub(lambda m: _paren(m, brackets, whole), ln)
        ln = ln.replace("（", "").replace("）", "").replace("(", "").replace(")", "") if whole else ln
        ln = ln.strip()
        if ln:
            out.append(ln)
    return ("" if lang in CJK_LANGS else " ").join(out)


def comparable(s: str) -> str:
    """匹配用的比较形式：NFKC、小写，只留字母和数字（标点、空白、▁ 都忽略）。ー、々 属于字母，会保留。"""
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in "LN")


@dataclass
class AlignText:
    text: str                       # 送进对齐器的整段文字
    target: str                     # 比较形式（comparable），映射时在这里匹配
    cue_of_char: list[int]          # target 里每个字符属于第几条（cue 在 cues 中的位置）
    cue_ranges: dict[int, tuple[int, int]] = field(default_factory=dict)  # 位置 -> [a, b)


def build_align_text(spoken: list[tuple[int, str]], lang: str = "ja") -> AlignText:
    """spoken: [(cue 在列表中的位置, 念出来的文字)]，没有可念文字的条目不参与。

    日语/中文直接相连（对齐器自己分 token），其他语言用空格相连。
    """
    pieces, comps, cue_of_char, ranges = [], [], [], {}
    for pos, s in spoken:
        c = comparable(s)
        if not c:
            continue
        a = len(cue_of_char)
        cue_of_char.extend([pos] * len(c))
        ranges[pos] = (a, len(cue_of_char))
        pieces.append(s)
        comps.append(c)
    sep = "" if lang in CJK_LANGS else " "
    return AlignText(sep.join(pieces), "".join(comps), cue_of_char, ranges)


# ---------------------------------------------------------------- 对齐结果映射回字幕条

@dataclass
class Piece:
    """对齐器给出的一个单位（词 / token / 字），时间单位为秒。"""
    text: str
    start: float
    end: float
    wildcard: bool = False          # MFA 的 <unk>：不知道是哪几个字，只知道位置


def map_pieces(at: AlignText, pieces: list[Piece]):
    """把对齐单位映射回每条字幕。

    原文和对齐结果都转成 comparable() 形式，用 difflib 做字符级匹配：
    相同的字直接拿时间；<unk> 这类通配单位按位置分给对不上的原文字。
    返回 (per_cue, stats)，per_cue[pos] = dict(start, end, covered, total, edges, internal_gap)，
    start/end 为毫秒；covered 是直接匹配上的字数，timed 是拿到时间的字数（含按通配单位估计的），
    edges 表示首字和末字都拿到了时间。
    """
    ref = at.target
    hyp_chars: list[str] = []
    hyp_times: list[tuple[float, float]] = []
    for p in pieces:
        t = "\0" if p.wildcard else comparable(p.text)
        hyp_chars.extend(t)
        hyp_times.extend([(p.start, p.end)] * len(t))
    hyp = "".join(hyp_chars)
    at_time: list[tuple[float, float] | None] = [None] * len(ref)
    direct = [False] * len(ref)
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    for op, a, b, c, d in sm.get_opcodes():
        if op == "equal":
            for k in range(b - a):
                at_time[a + k], direct[a + k] = hyp_times[c + k], True
        elif op == "replace" and "\0" in hyp[c:d]:
            for k in range(b - a):
                at_time[a + k] = hyp_times[c + k * (d - c) // (b - a)]
    per_cue: dict[int, dict] = {}
    for pos, (a, b) in at.cue_ranges.items():
        hits = [at_time[i] for i in range(a, b) if at_time[i] is not None]
        covered = sum(direct[a:b])
        if not hits:
            per_cue[pos] = dict(start=None, end=None, covered=0, timed=0, total=b - a, edges=False,
                                internal_gap=0.0)
            continue
        uniq = sorted(set(hits))
        gap = max((uniq[k + 1][0] - uniq[k][1] for k in range(len(uniq) - 1)), default=0.0)
        per_cue[pos] = dict(start=int(round(min(h[0] for h in hits) * 1000)),
                            end=int(round(max(h[1] for h in hits) * 1000)),
                            covered=covered, timed=len(hits), total=b - a,
                            edges=at_time[a] is not None and at_time[b - 1] is not None,
                            internal_gap=round(max(gap, 0.0), 3))
    stats = dict(pieces=len(pieces), matched_chars=sum(direct), total_chars=len(ref),
                 unmatched_pieces_chars=len(hyp) - sum(direct))
    return per_cue, stats


# ---------------------------------------------------------------- 时间规则

@dataclass
class Rules:
    min_dur: int = 400        # 最短时长（与传统版一致）
    min_gap: int = 33         # 顺序对白最小间隔
    lead_in: int = 0          # 入点提前量（默认贴着声音）
    lead_out: int = 100       # 出点延后量（传统版实际约 +0.05~0.10s）


def apply_rules(raw: list[tuple[int, int]], rules: Rules, audio_ms: int,
                allow_overlap: set[int] | None = None) -> tuple[list[tuple[int, int]], dict[int, list[str]]]:
    """把贴着声音的原始入出点变成可交付的时间轴。

    raw[i] = (start_ms, end_ms)，已按顺序排列，且都已有值（失败条目先用 estimate_missing 补位）。
    allow_overlap: 允许与下一条重叠的位置 i（真实叠说保护项），这对之间不强制间隔。
    返回 (结果, notes)。notes[i] 记录被推动、压缩等改动，进 QC。
    """
    n = len(raw)
    allow_overlap = allow_overlap or set()
    notes: dict[int, list[str]] = {i: [] for i in range(n)}
    gap, md = rules.min_gap, rules.min_dur
    rs = [s for s, _ in raw]
    re_ = [e for _, e in raw]
    s = list(rs)
    e = list(re_)
    # 1) 余量：不越过相邻条原始声音
    for i in range(n):
        lo = re_[i - 1] + gap if i > 0 else 0
        s[i] = max(rs[i] - rules.lead_in, min(lo, rs[i]))
        hi = rs[i + 1] - gap if i + 1 < n else audio_ms
        e[i] = min(re_[i] + rules.lead_out, max(hi, re_[i]))
    # 2) 顺序推进：先修重叠，再保最短时长
    for i in range(n):
        if i > 0 and (i - 1) not in allow_overlap and s[i] < e[i - 1] + gap:
            e[i - 1] = min(e[i - 1], max(s[i] - gap, s[i - 1] + md))
            if s[i] < e[i - 1] + gap:
                shift = e[i - 1] + gap - s[i]
                s[i] = e[i - 1] + gap
                notes[i].append(f"入点被前一条推后{shift}ms")
                if e[i] < s[i]:
                    e[i] = s[i]
        if e[i] - s[i] < md:
            room_after = (s[i + 1] - gap) if (i + 1 < n and i not in allow_overlap) else 10**12
            old_s, old_e = s[i], e[i]
            e[i] = min(s[i] + md, max(e[i], room_after))
            if e[i] - s[i] < md:
                room_before = (e[i - 1] + gap) if (i > 0 and (i - 1) not in allow_overlap) else 0
                s[i] = max(e[i] - md, min(s[i], room_before))
            if e[i] - s[i] < md:
                e[i] = s[i] + md          # 下一轮会把下一条入点推后
            if (old_s, old_e) != (s[i], e[i]):
                notes[i].append(f"补足最短时长：{old_s}-{old_e} → {s[i]}-{e[i]}ms")
    return list(zip(s, e)), notes


def estimate_missing(raw: list[tuple[int | None, int | None]], original: list[tuple[int, int]],
                     gap: int = 33) -> tuple[list[tuple[int, int]], set[int]]:
    """对齐失败的条目不伪造“已匹配”：夹在前后已对齐条目之间，按原轴时长放置，并标记为估计值。"""
    n = len(raw)
    out: list[tuple[int, int]] = []
    estimated: set[int] = set()
    for i in range(n):
        s, e = raw[i]
        if s is not None and e is not None and e > s:
            out.append((s, e))
            continue
        estimated.add(i)
        prev_end = out[-1][1] if out else None
        nxt = next(((raw[k][0], k) for k in range(i + 1, n) if raw[k][0] is not None), (None, None))
        o_s, o_e = original[i]
        dur = max(o_e - o_s, 400)
        lo = prev_end + gap if prev_end is not None else max(0, o_s)
        hi = nxt[0] - gap if nxt[0] is not None else lo + dur
        if hi - lo <= 0:
            out.append((lo, lo + 400))
            continue
        start = min(max(o_s, lo), hi - min(dur, hi - lo))
        out.append((start, min(start + dur, hi)))
    return out, estimated


# ---------------------------------------------------------------- 音频与能量

def load_audio_16k(paths: list[str], workdir: Path) -> tuple[np.ndarray, int]:
    """用 ffmpeg 把一个或多个音频/视频转成 16kHz 单声道；多条轨（台词+独白）取平均混合。"""
    import soundfile as sf
    workdir.mkdir(parents=True, exist_ok=True)
    tracks = []
    for k, p in enumerate(paths):
        out = workdir / f"track{k}_16k.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(p), "-vn", "-ac", "1",
                        "-ar", "16000", "-c:a", "pcm_s16le", str(out)], check=True)
        y, sr = sf.read(str(out), dtype="float32")
        tracks.append(y)
    n = max(len(t) for t in tracks)
    mix = np.zeros(n, dtype=np.float32)
    for t in tracks:
        mix[: len(t)] += t
    mix /= len(tracks)
    return mix, 16000


def frame_db(y: np.ndarray, sr: int, hop_ms: int = 10, win_ms: int = 25) -> np.ndarray:
    hop, win = sr * hop_ms // 1000, sr * win_ms // 1000
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9)


@dataclass
class Energy:
    db: np.ndarray            # 每 10ms 一帧
    floor: float              # 底噪（10 分位）
    thresh: float             # 判为有声的阈值


def analyze_energy(y: np.ndarray, sr: int, above_floor_db: float = 18.0) -> Energy:
    db = frame_db(y, sr)
    floor = float(np.percentile(db, 10))
    peak = float(np.percentile(db, 99))
    thresh = min(floor + above_floor_db, peak - 12.0) if peak - floor > 20 else floor + (peak - floor) / 2
    return Energy(db, floor, thresh)


def speech_regions(en: Energy, merge_ms: int = 300, min_ms: int = 150) -> list[tuple[int, int]]:
    voiced = en.db > en.thresh
    regions, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i
        elif not v and start is not None:
            regions.append([start * 10, i * 10]); start = None
    if start is not None:
        regions.append([start * 10, len(voiced) * 10])
    merged: list[list[int]] = []
    for r in regions:
        if merged and r[0] - merged[-1][1] <= merge_ms:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(a, b) for a, b in merged if b - a >= min_ms]


def span_peak_db(en: Energy, s_ms: int, e_ms: int) -> float:
    a, b = max(0, s_ms // 10), max(s_ms // 10 + 1, e_ms // 10)
    seg = en.db[a:b]
    return float(seg.max()) if len(seg) else float("-inf")


def estimate_offset(en: Energy, cues: list[tuple[int, int]], max_shift_ms: int = 20000) -> tuple[int, float]:
    """估计旧字幕整体偏移：有声帧与旧字幕覆盖帧做互相关。返回 (偏移毫秒, 改善比例)。

    偏移为正表示真实声音比旧字幕晚。只用来提示和给长音频分块，不直接改时间。
    """
    n = len(en.db)
    speech = (en.db > en.thresh).astype(np.float32)
    cover = np.zeros(n, dtype=np.float32)
    for s, e in cues:
        cover[max(0, s // 10): max(0, min(n, e // 10))] = 1.0
    if speech.sum() == 0 or cover.sum() == 0:
        return 0, 0.0
    speech -= speech.mean(); cover -= cover.mean()
    size = 1 << int(np.ceil(np.log2(2 * n)))
    corr = np.fft.irfft(np.fft.rfft(speech, size) * np.conj(np.fft.rfft(cover, size)), size)
    k = max_shift_ms // 10
    lags = np.concatenate([np.arange(0, k + 1), np.arange(-k, 0)])
    vals = np.concatenate([corr[: k + 1], corr[size - k:]])
    best = int(lags[int(np.argmax(vals))])
    zero = float(corr[0])
    gain = (float(vals.max()) - zero) / (abs(zero) + 1e-9)
    return best * 10, round(gain, 3)


# ---------------------------------------------------------------- 杂项

def write_json(path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
