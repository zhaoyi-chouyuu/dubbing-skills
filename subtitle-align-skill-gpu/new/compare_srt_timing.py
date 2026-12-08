#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""比较两份字幕的时间轴（文字相同、条数相同），用于新版和传统版 A/B、或和人工定稿对比。

用法：
    python compare_srt_timing.py 参考.srt 待测.srt [--json 结果.json] [--top 10]

输出入点/出点误差的平均值、中位数、90 分位、最大值，以及 >50ms、>100ms、>200ms 的条数，
并列出偏差最大的几条，方便去听。只读，不改任何文件。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402


def stats(values):
    import statistics
    if not values:
        return {}
    a = sorted(abs(v) for v in values)
    p90 = a[min(len(a) - 1, int(round(0.9 * (len(a) - 1))))]
    return {"mean_abs_ms": round(sum(a) / len(a), 1), "median_abs_ms": statistics.median(a),
            "p90_abs_ms": p90, "max_abs_ms": a[-1], "mean_signed_ms": round(sum(values) / len(values), 1),
            "over_50ms": sum(v > 50 for v in a), "over_100ms": sum(v > 100 for v in a),
            "over_200ms": sum(v > 200 for v in a), "n": len(a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--json")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    ref, p1 = core.read_srt(args.reference)
    cand, p2 = core.read_srt(args.candidate)
    if p1 or p2:
        print("解析问题：", p1 + p2)
    if len(ref) != len(cand):
        print(f"条数不同：{len(ref)} vs {len(cand)}，无法逐条比较")
        return 2
    text_diff = [r.idx for r, c in zip(ref, cand) if r.lines != c.lines]
    ds = [c.start - r.start for r, c in zip(ref, cand)]
    de = [c.end - r.end for r, c in zip(ref, cand)]
    worst = sorted(range(len(ref)), key=lambda i: -max(abs(ds[i]), abs(de[i])))[: args.top]
    result = {"reference": args.reference, "candidate": args.candidate, "cues": len(ref),
              "text_differs": text_diff, "start": stats(ds), "end": stats(de),
              "worst": [{"id": ref[i].idx, "text": " / ".join(ref[i].lines), "ref": [ref[i].start, ref[i].end],
                         "cand": [cand[i].start, cand[i].end], "d_start_ms": ds[i], "d_end_ms": de[i]}
                        for i in worst]}
    print(f"共 {len(ref)} 条；文字不同的条目：{text_diff or '无'}")
    for k, label in (("start", "入点"), ("end", "出点")):
        s = result[k]
        print(f"{label}：平均 {s['mean_abs_ms']}ms，中位 {s['median_abs_ms']}ms，90分位 {s['p90_abs_ms']}ms，"
              f"最大 {s['max_abs_ms']}ms；>50ms {s['over_50ms']} 条，>100ms {s['over_100ms']} 条，"
              f">200ms {s['over_200ms']} 条（带符号平均 {s['mean_signed_ms']}ms，正数=待测更晚）")
    print("偏差最大的条目：")
    for w in result["worst"]:
        print(f"  #{w['id']} 入点{w['d_start_ms']:+}ms 出点{w['d_end_ms']:+}ms  {w['text'][:30]}")
    if args.json:
        core.write_json(args.json, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
