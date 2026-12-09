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


def _hyp_chars(p: Piece) -> str:
    """一个对齐单位在比较形式下的字。通配单位、只有乱码（\ufffd）或空白的单位记为一个 \0。"""
    if p.wildcard:
        return "\0"
    norm = unicodedata.normalize("NFKC", p.text).lower()
    out, prev_bad = [], False
    for ch in norm:
        if ch == "\ufffd":
            if not prev_bad:
                out.append("\0")
            prev_bad = True
        elif unicodedata.category(ch)[0] in "LN":
            out.append(ch)
            prev_bad = False
    if not out and not norm.strip():
        return "\0"            # 空单位（如被拆成字节的罕用字）：位置信息仍然有用
    return "".join(out)


def map_pieces(at: AlignText, pieces: list[Piece]):
    """把对齐单位映射回每条字幕。

    原文和对齐结果都转成 comparable() 形式，用 difflib 做字符级匹配：相同的字直接拿时间；
    替换段（含 <unk>、乱码、空单位这类通配）按位置比例分时间，所以多个通配单位合起来对应一个字时，
    这个字拿到的是从第一个到最后一个单位的完整区间。
    返回 (per_cue, stats)，per_cue[pos] = dict(start, end, covered, timed, total, edges,
    missing_head, missing_tail, internal_gap)：start/end 为毫秒；covered 是直接匹配上的字数，
    timed 是拿到时间的字数；missing_head / missing_tail 是开头 / 结尾连续没拿到时间的字数。
    """
    ref = at.target
    hyp_chars: list[str] = []
    hyp_times: list[tuple[float, float]] = []
    for p in pieces:
        t = _hyp_chars(p)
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
        elif op == "replace":
            n_ref, n_hyp = b - a, d - c
            if "\0" not in hyp[c:d] and (n_hyp > 3 * n_ref + 4 or n_ref > 3 * n_hyp + 4):
                continue            # 大段对不上：不硬分时间
            for k in range(n_ref):
                lo = c + (k * n_hyp) // n_ref
                hi = max(lo, c + ((k + 1) * n_hyp) // n_ref - 1)
                at_time[a + k] = (hyp_times[lo][0], hyp_times[hi][1])
    per_cue: dict[int, dict] = {}
    for pos, (a, b) in at.cue_ranges.items():
        hits = [at_time[i] for i in range(a, b) if at_time[i] is not None]
        covered = sum(direct[a:b])
        head = next((i - a for i in range(a, b) if at_time[i] is not None), b - a)
        tail = next((b - 1 - i for i in range(b - 1, a - 1, -1) if at_time[i] is not None), b - a)
        if not hits:
            per_cue[pos] = dict(start=None, end=None, covered=0, timed=0, total=b - a, edges=False,
                                missing_head=b - a, missing_tail=b - a, internal_gap=0.0)
            continue
        uniq = sorted(set(hits))
        gap = max((uniq[k + 1][0] - uniq[k][1] for k in range(len(uniq) - 1)), default=0.0)
        per_cue[pos] = dict(start=int(round(min(h[0] for h in hits) * 1000)),
                            end=int(round(max(h[1] for h in hits) * 1000)),
                            covered=covered, timed=len(hits), total=b - a,
                            edges=head == 0 and tail == 0, missing_head=head, missing_tail=tail,
                            internal_gap=round(max(gap, 0.0), 3))
    stats = dict(pieces=len(pieces), matched_chars=sum(direct), total_chars=len(ref),
                 unmatched_pieces_chars=len(hyp) - sum(direct))
    return per_cue, stats


def respell_text(text: str, bad: set[str], reader) -> tuple[str, list[tuple[str, str]]]:
    """对齐器分词器不认识的字（bad），连同所在的词换成平假名读音，只给对齐器看，字幕本身不改。

    reader(text) 返回 [(原文片段, 读音)]，片段拼起来必须等于原文，否则不替换。
    返回 (送去对齐的文字, [(原词, 读音)])。
    """
    if not bad or reader is None or not any(ch in bad for ch in text):
        return text, []
    try:
        segs = reader(text)
    except Exception:  # noqa: BLE001 —— 读音只是辅助，失败就照原文对齐
        return text, []
    if "".join(o for o, _ in segs) != text:
        return text, []
    out, changes = [], []
    for orig, kana in segs:
        if any(ch in bad for ch in orig) and kana and not any(ch in bad for ch in kana):
            out.append(kana)
            changes.append((orig, kana))
        else:
            out.append(orig)
    return "".join(out), changes


def kakasi_reader():
    """pykakasi 的读音函数；没装 pykakasi 时返回 None。"""
    try:
        import pykakasi
    except ImportError:
        return None
    kks = pykakasi.kakasi()
    return lambda text: [(item["orig"], item["hira"]) for item in kks.convert(text)]


_KATA_TO_HIRA = {chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)}


def to_hiragana(s: str) -> str:
    return "".join(_KATA_TO_HIRA.get(ch, ch) for ch in s)


_KEYERS: dict[str, object] = {}


def reading_keyer(lang: str):
    """比较听写和字幕用的形式。日语先转成平假名读音（有 pykakasi 时），这样「嘘」和「うそ」、
    「カイ」和「かい」算同一句；其他语言同 comparable()。"""
    if lang in _KEYERS:
        return _KEYERS[lang]
    reader = kakasi_reader() if lang == "ja" else None
    cache: dict[str, str] = {}

    def key(text: str) -> str:
        if text not in cache:
            t = text
            if reader is not None:
                try:
                    t = "".join(h for _, h in reader(text))
                except Exception:  # noqa: BLE001
                    t = text
            cache[text] = to_hiragana(comparable(t)) if lang == "ja" else comparable(t)
        return cache[text]

    _KEYERS[lang] = key
    return key


# ---------------------------------------------------------------- 时间规则

@dataclass
class Rules:
    min_dur: int = 400        # 最短时长（与传统版一致）
    min_gap: int = 33         # 顺序对白最小间隔
    lead_in: int = 0          # 入点提前量（默认贴着声音）
    lead_out: int = 0         # 出点延后量：默认贴着声音结束（2026-12-09 实测 0 最准）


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


def voiced_onset_before(en: Energy, t_ms: int, limit_ms: int, max_dip_ms: int = 60) -> int:
    """从 t_ms 往前沿着有声帧找这段声音的起点，最远到 limit_ms；遇到 max_dip_ms 以上的无声就停。"""
    voiced = en.db > en.thresh
    onset, dip = t_ms, 0
    i = min(len(voiced), t_ms // 10) - 1
    lo = max(0, limit_ms // 10)
    while i >= lo:
        if voiced[i]:
            onset, dip = i * 10, 0
        else:
            dip += 10
            if dip >= max_dip_ms:
                break
        i -= 1
    return onset


def voiced_offset_after(en: Energy, t_ms: int, limit_ms: int, max_dip_ms: int = 60) -> int:
    """从 t_ms 往后沿着有声帧找这段声音的终点，最远到 limit_ms。"""
    voiced = en.db > en.thresh
    offset, dip = t_ms, 0
    i = max(0, t_ms // 10)
    hi = min(len(voiced), limit_ms // 10)
    while i < hi:
        if voiced[i]:
            offset, dip = (i + 1) * 10, 0
        else:
            dip += 10
            if dip >= max_dip_ms:
                break
        i += 1
    return offset


def silence_runs(en: Energy, a_ms: int, b_ms: int, min_ms: int, thresh: float | None = None) -> list[tuple[int, int]]:
    """[a_ms, b_ms) 里连续无声至少 min_ms 的段（毫秒，左闭右开）。thresh 默认用整集的有声阈值。"""
    voiced = en.db > (en.thresh if thresh is None else thresh)
    lo, hi = max(0, a_ms // 10), min(len(voiced), max(0, b_ms) // 10)
    runs, start = [], None
    for i in range(lo, hi):
        if not voiced[i]:
            if start is None:
                start = i
        else:
            if start is not None and (i - start) * 10 >= min_ms:
                runs.append((start * 10, i * 10))
            start = None
    if start is not None and (hi - start) * 10 >= min_ms:
        runs.append((start * 10, hi * 10))
    return runs


def cue_quiet_threshold(en: Energy, s_ms: int, e_ms: int, rel_db: float = 30.0) -> float:
    """这一句里比它本身的音量（95 分位）低 rel_db 以上的帧当作静音。

    整集阈值按底噪定：很干净的干音底噪极低，句间轻微的残响也会被算成有声音。
    换读音、按能量估计过的边界用这个更严的门槛找静音。"""
    seg = en.db[max(0, s_ms // 10): max(s_ms // 10 + 1, e_ms // 10)]
    if not len(seg):
        return en.thresh
    return max(en.thresh, float(np.percentile(seg, 95)) - rel_db)


def snap_to_speech(spans: list, en: Energy, loose_start: set[int], loose_end: set[int],
                   min_sil: int = 150, min_sil_any: int = 200, max_edge: int = 300, rel_db: float = 30.0):
    """对齐边界落在明显的静音里时，挪到声音的起止处。

    spans[i] = (start, end) 毫秒或 (None, None)，按说话顺序。只在两种情况下动：
    - 入点就在一段至少 min_sil_any 的静音里（任何条目，按整集阈值判断静音）；
    - 入点不可靠（loose_start：开头的字换过读音、或对齐器没给时间）：按这一句自己的音量判断静音
      （cue_quiet_threshold），入点之后只有不到 max_edge 的声音、接着是至少 min_sil 的静音时，
      这点声音多半是前一条的尾音，入点挪到静音之后的起声处；前一条和这段声音连着的话，
      它的出点改到这段声音结束处（静音开始处）。
    出点对称处理。字幕里写明开头/结尾有停顿的（如「あ、そうか」）由调用方从 loose 里排除。
    返回 (新 spans, notes)，notes[i] 是说明。
    """
    out = [tuple(x) for x in spans]
    notes: dict[int, list[str]] = {}
    n = len(out)

    def prev_of(i):
        return next((j for j in range(i - 1, -1, -1) if out[j][1] is not None), None)

    def next_of(i):
        return next((j for j in range(i + 1, n) if out[j][0] is not None), None)

    for i in range(n):
        s, e = out[i]
        if s is None or e is None or e - s < 300:
            continue
        quiet = cue_quiet_threshold(en, s, e, rel_db)
        # 入点
        moved = None
        runs = silence_runs(en, s, e - 100, min_sil_any)
        if runs and runs[0][0] - s <= 20 and runs[0][1] < e - 100:
            moved = (runs[0], "入点落在静音里")
        elif i in loose_start:
            runs = silence_runs(en, s, e - 100, min_sil, quiet)
            if runs and runs[0][0] - s <= max_edge and runs[0][1] < e - 100:
                r0, r1 = runs[0]
                lead = max(0, r0 - s)
                moved = (runs[0], "入点落在静音里" if lead <= 20 else f"入点后只有 {lead}ms 声音、接着 {r1 - r0}ms 静音")
                p = prev_of(i)
                # 前一条和这段声音连着（中间没有 60ms 以上的静音）：这段声音是它的尾音
                if lead > 20 and p is not None and out[p][1] >= s - 150 and r0 - out[p][0] >= 200 \
                        and out[p][1] != r0 and not silence_runs(en, min(out[p][1], r0), r0, 60, quiet):
                    notes.setdefault(p, []).append(f"后一条开头那段声音其实是这一条的尾音，出点 {out[p][1]}→{r0}ms")
                    out[p] = (out[p][0], r0)
        if moved:
            (r0, r1), what = moved
            notes.setdefault(i, []).append(f"{what}，入点挪到起声处 {s}→{r1}ms")
            s = r1
            out[i] = (s, e)
        # 出点
        moved = None
        runs = silence_runs(en, s + 100, e, min_sil_any)
        if runs and e - runs[-1][1] <= 20 and runs[-1][0] > s + 100:
            moved = (runs[-1], "出点落在静音里")
        elif i in loose_end:
            runs = silence_runs(en, s + 100, e, min_sil, quiet)
            if runs and e - runs[-1][1] <= max_edge and runs[-1][0] > s + 100:
                r0, r1 = runs[-1]
                trail = max(0, e - r1)
                moved = (runs[-1], "出点落在静音里" if trail <= 20 else f"出点前只有 {trail}ms 声音、之前是 {r1 - r0}ms 静音")
                q = next_of(i)
                if trail > 20 and q is not None and out[q][0] <= e + 150 and out[q][1] - r1 >= 200 \
                        and out[q][0] != r1 and not silence_runs(en, r1, max(out[q][0], r1), 60, quiet):
                    notes.setdefault(q, []).append(f"前一条结尾那段声音其实是这一条的开头，入点 {out[q][0]}→{r1}ms")
                    out[q] = (r1, out[q][1])
        if moved:
            (r0, r1), what = moved
            notes.setdefault(i, []).append(f"{what}，出点挪到收声处 {e}→{r0}ms")
            out[i] = (s, r0)
    return out, notes


_PAUSE_CJK = set("、，,。．.…‥！!？?・〜~―—─ 　")
_PAUSE_LATIN = set(",.;:!?…—–")


def edge_pauses(lines: list[str], lang: str, brackets: str = "auto", n_cjk: int = 4) -> tuple[bool, bool]:
    """字幕里写明了开头 / 结尾有停顿：开头一个短词后面跟着标点（「あ、そうか」「Oh, I see」），
    或者双人排版时第一行 / 最后一行只有一个短词。返回 (开头有停顿, 结尾有停顿)。"""
    cjk = lang in CJK_LANGS
    pause = _PAUSE_CJK if cjk else _PAUSE_LATIN
    parts = [spoken_text([ln], lang, brackets) for ln in lines]
    parts = [x for x in parts if comparable(x)]
    if not parts:
        return False, False

    def short(x: str) -> bool:
        return len(comparable(x)) <= n_cjk if cjk else len(x.split()) <= 1

    def pause_after_first_word(x: str) -> bool:
        letters = words = 0
        in_word = False
        for idx, ch in enumerate(x):
            if unicodedata.category(ch)[0] in "LN":
                letters += 1
                if not in_word:
                    words += 1
                in_word = True
                if (cjk and letters > n_cjk) or (not cjk and words > 1):
                    return False
            else:
                in_word = False
                if ch in pause and letters:
                    return bool(comparable(x[idx:]))
        return False

    head = pause_after_first_word(parts[0]) or (len(parts) > 1 and short(parts[0]))
    tail = pause_after_first_word(parts[-1][::-1]) or (len(parts) > 1 and short(parts[-1]))
    return head, tail


# ---------------------------------------------------------------- 源字幕顺序

def order_segments(starts: list[int], tol: int = 300) -> list[tuple[int, int]]:
    """找出文件顺序和旧轴时间顺序不一致的区段，返回下标闭区间 [(i, j)]。

    只有颠倒幅度至少 tol 毫秒的区段才算，旧轴的小误差造成的轻微颠倒不算。
    """
    n = len(starts)
    order = sorted(range(n), key=lambda i: (starts[i], i))
    segs, seg_start, seen_max = [], None, -1
    for pos in range(n):
        seen_max = max(seen_max, order[pos])
        if order[pos] != pos and seg_start is None:
            seg_start = pos
        if seg_start is not None and seen_max == pos:
            segs.append((seg_start, pos))
            seg_start = None
    out = []
    for i, j in segs:
        worst = max(starts[p] - min(starts[p + 1: j + 1]) for p in range(i, j))
        if worst >= tol:
            out.append((i, j))
    return out


def neutral_timing_copy(text: str) -> str:
    """验收脚本用的源字幕副本：文字逐字不变，序号重排成 1..N，时间码换成递增的占位值。

    验收只拿源字幕比对条数和文字；源字幕自己的时间乱序（旧轴常见）不应让验收脚本读不进去。
    """
    out, n = [], 0
    for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if TS_RE.match(ln):
            n += 1
            if out and out[-1].strip().isdigit():
                out[-1] = str(n)
            out.append(f"{fmt_ts(n * 2000)} --> {fmt_ts(n * 2000 + 1000)}")
        else:
            out.append(ln)
    return "\n".join(out)


# ---------------------------------------------------------------- 杂项

def write_json(path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
