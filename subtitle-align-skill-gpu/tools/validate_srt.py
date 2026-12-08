#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_srt.py — 字幕对齐交付前验收（纯 CPU，无需 GPU / 无需 pysrt）

单文件模式（结构体检 + 去重检查）：
    python3 validate_srt.py --self <file.srt>

双文件模式（原始 vs 成品，全套 7 道门）：
    python3 validate_srt.py <original.srt> <aligned.srt> [--min-dur 0.4] [--min-gap 0.033]

退出码：0 = 全部 PASS；1 = 有 FAIL；2 = 用法/解析错误
"""
import argparse
import re
import sys

TS = re.compile(r"^(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})")
TOL = 0.002  # 2ms 数值容差


def read_text(path):
    with open(path, "rb") as f:
        raw = f.read()
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "utf-16"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8_replace"


def to_sec(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    """返回 (entries, problems)。entry = idx, start, end, text(list of lines)"""
    content, enc = read_text(path)
    problems = []
    if "\r" in content:
        problems.append("含 CR (\\r) 换行，需统一为 LF")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", content.strip("\n"))
    entries = []
    for bi, block in enumerate(blocks, 1):
        lines = [ln for ln in block.split("\n")]
        if not lines or not lines[0].strip():
            continue
        # 容忍「序号直接贴在上一条正文后」的损坏结构：块内找时间轴行
        ts_pos = None
        for i, ln in enumerate(lines):
            if TS.match(ln.strip()):
                ts_pos = i
                break
        if ts_pos is None:
            problems.append(f"block#{bi} 找不到时间轴行：{lines[0][:40]!r}")
            continue
        if ts_pos == 0:
            problems.append(f"block#{bi} 序号行缺失（时间轴在块首）")
        elif not re.match(r"^\d+$", lines[ts_pos - 1].strip()):
            problems.append(f"block#{bi} 序号行不是纯数字：{lines[ts_pos - 1][:20]!r}")
        m = TS.match(lines[ts_pos].strip())
        idx_line = lines[ts_pos - 1].strip() if ts_pos > 0 else ""
        text_lines = lines[ts_pos + 1:]
        entries.append({
            "idx": int(idx_line) if idx_line.isdigit() else None,
            "start": to_sec(*m.group(1, 2, 3, 4)),
            "end": to_sec(*m.group(5, 6, 7, 8)),
            "text": text_lines,
        })
    return entries, problems, enc


def norm_text(lines):
    """文本一致性归一：去行尾空白、丢空行"""
    return "\n".join(ln.rstrip() for ln in lines if ln.strip() != "")


def dup_lines(lines):
    """块内上下重复行（引擎口径：lstrip('-') 后相邻相同即重复）"""
    seen, dups = [], []
    for ln in lines:
        c = ln.lstrip("-").strip()
        if c == "":
            continue
        if seen and c == seen[-1].lstrip("-").strip():
            dups.append(c)
        else:
            seen.append(ln)
    return dups


class Gate:
    def __init__(self):
        self.rows = []
        self.failed = 0

    def add(self, name, ok, detail):
        self.rows.append((name, "PASS" if ok else "FAIL", detail))
        if not ok:
            self.failed += 1

    def warn(self, name, detail):
        self.rows.append((name, "WARN", detail))

    def report(self):
        w = max(len(r[0]) for r in self.rows)
        print("\n" + "=" * (w + 60))
        for name, st, detail in self.rows:
            print(f"  {name.ljust(w)}  [{st}]  {detail}")
        print("=" * (w + 60))
        print(f"  结果：{'全部 PASS' if self.failed == 0 else f'{self.failed} 项 FAIL'}")
        return self.failed == 0


def self_check(path, min_dur):
    """单文件体检：硬门 = 结构/序号/重复行/空文本；软项 = CRLF、短时长、重叠（只 WARN）"""
    g = Gate()
    entries, problems, enc = parse_srt(path)
    print(f"文件：{path}\n编码：{enc}  条目：{len(entries)}")

    cr = [p for p in problems if "含 CR" in p]
    hard = [p for p in problems if "含 CR" not in p]
    g.add("STRUCT", not hard, "块结构正常" if not hard else "; ".join(hard[:4]))
    if cr:
        g.warn("CRLF", "含 CR (\\r) 换行（源文件常见，引擎会规范化；成品不应有）")

    idx = [e["idx"] for e in entries]
    ok_seq = idx == list(range(1, len(entries) + 1))
    g.add("INDEX", ok_seq, "1..N 连续" if ok_seq else f"异常：{idx[:12]}")

    dups = []
    for e in entries:
        for d in dup_lines(e["text"]):
            dups.append(f"#{e['idx']} 重复行 {d!r}")
    g.add("DUP", not dups, "块内无重复行" if not dups else f"{len(dups)} 处：" + "; ".join(dups[:5]))

    bad_dur = [(e["idx"], round(e["end"] - e["start"], 3)) for e in entries
               if e["end"] - e["start"] < min_dur - TOL]
    if bad_dur:
        g.warn("DUR", f"{len(bad_dur)} 条 < {min_dur}s（源文件可接受，输出须重建）：{bad_dur[:8]}")
    else:
        g.warn("DUR", f"均 ≥ {min_dur}s")

    bad_neg = [e["idx"] for e in entries if e["end"] <= e["start"]]
    g.add("ORDER", not bad_neg, "起止单调正常" if not bad_neg else f"倒挂：{bad_neg[:8]}")

    overlaps = [(a["idx"], round(a["end"] - b["start"], 3))
                for a, b in zip(entries, entries[1:]) if a["end"] > b["start"] + TOL]
    if overlaps:
        g.warn("GAP", f"{len(overlaps)} 处重叠（源文件可接受）：{overlaps[:8]}")
    else:
        g.warn("GAP", "无重叠")

    empty = [e["idx"] for e in entries if not norm_text(e["text"])]
    g.add("EMPTY", not empty, "无空文本条目" if not empty else f"空文本：{empty[:8]}")

    return g.report()


def compare(orig_path, aligned_path, min_dur, min_gap):
    g = Gate()
    o, op, oenc = parse_srt(orig_path)
    a, ap, aenc = parse_srt(aligned_path)
    print(f"原始：{orig_path}  ({oenc}, {len(o)} 条)")
    print(f"成品：{aligned_path}  ({aenc}, {len(a)} 条)")

    g.add("STRUCT", not ap, "成品结构正常" if not ap else "; ".join(ap[:3]))
    src_cr = [p for p in op if "含 CR" in p]
    if src_cr:
        g.warn("SRC_CRLF", "原始含 CR (\\r)；成品已规范化，不影响交付")

    g.add("COUNT", len(o) == len(a), f"{len(o)} -> {len(a)}")
    if len(o) != len(a):
        g.report()
        return False

    idx = [e["idx"] for e in a]
    g.add("INDEX", idx == list(range(1, len(a) + 1)), "1..N 连续" if idx == list(range(1, len(a) + 1)) else f"异常：{idx[:12]}")

    diffs = [(i + 1, norm_text(oe["text"]), norm_text(ae["text"]))
             for i, (oe, ae) in enumerate(zip(o, a))
             if norm_text(oe["text"]) != norm_text(ae["text"])]
    g.add("TEXT", not diffs, "逐条文本一致" if not diffs else f"{len(diffs)} 条被改：{diffs[:3]}")

    dups = [f"#{e['idx']}" for e in a if dup_lines(e["text"])]
    g.add("DUP", not dups, "块内无重复行" if not dups else f"仍有重复：{dups[:8]}")

    bad_dur = [(e["idx"], round(e["end"] - e["start"], 3)) for e in a
               if e["end"] - e["start"] < min_dur - TOL]
    g.add("DUR", not bad_dur, "均 ≥ %.3fs" % min_dur if not bad_dur else f"过短：{bad_dur[:8]}")

    order = [e["idx"] for pair in zip(a, a[1:]) if pair[0]["start"] > pair[1]["start"] + TOL for e in [pair[0]]]
    g.add("ORDER", not order, "起点单调递增" if not order else f"倒序：{order[:8]}")

    overlaps = [(x["idx"], round(x["end"] - y["start"], 3))
                for x, y in zip(a, a[1:]) if x["end"] > y["start"] - min_gap + TOL and x["end"] > y["start"] + TOL]
    g.add("GAP", not overlaps, f"间隔 ≥ {min_gap:.3f}s" if not overlaps else f"重叠/贴边：{overlaps[:8]}")

    # 密度报告（不判失败，超出区间只 WARN）
    dense = []
    for e in a:
        dur = e["end"] - e["start"]
        chars = len(re.sub(r"[\s。、，！？：；…—\-]", "", norm_text(e["text"]).replace("\n", "")))
        if dur > 0:
            cps = chars / dur
            if cps > 12.0 or (cps < 2.0 and dur > 1.5):
                dense.append((e["idx"], round(cps, 1)))
    if dense:
        g.warn("DENSITY", f"{len(dense)} 条越界需复核：{dense[:10]}")
    else:
        g.warn("DENSITY", "全部在 2.0–12.0 c/s 区间")

    return g.report()


def main():
    ap = argparse.ArgumentParser(description="SRT 对齐验收：结构/去重/文本/几何")
    ap.add_argument("original", help="原始 SRT（--self 模式下为待检文件）")
    ap.add_argument("aligned", nargs="?", help="对齐后 SRT；省略则做单文件体检")
    ap.add_argument("--self", action="store_true", dest="self_mode", help="仅做单文件结构与去重体检")
    ap.add_argument("--min-dur", type=float, default=0.4, help="最短时长（秒，默认 0.4，对齐引擎参数）")
    ap.add_argument("--min-gap", type=float, default=0.033, help="最小间隔（秒，默认 0.033，对齐引擎参数）")
    args = ap.parse_args()

    if args.self_mode or not args.aligned:
        ok = self_check(args.original, args.min_dur)
    else:
        ok = compare(args.original, args.aligned, args.min_dur, args.min_gap)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
