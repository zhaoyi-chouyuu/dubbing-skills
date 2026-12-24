#!/usr/bin/env python3
"""台本字幕 + 配音音频的对齐结果 → 日语成品 SRT。只用标准库。

  dub_srt.py split 台本.srt --work 工作目录
      把每句台词按标点拆成小段，写出 pieces.tsv（可手改）和 align_input.srt（拿去对齐）。
  dub_srt.py split --from-tsv --work 工作目录
      改过 pieces.tsv 以后，按它重写 align_input.srt。
  dub_srt.py build --work 工作目录 --aligned 对齐结果.srt --out 成品.srt [--qc 对齐_QC.json]
      套上对齐后的时间，拼回整句、去标点、排行，写出成品 SRT，并列出需要听的条目。

退出码：0 完成；1 成品已写出，但有超宽、过短等格式问题；2 输入有错，没有写成品。
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

MIN_DUR, MIN_GAP = 500, 33          # 毫秒
JOIN_PAUSE = 900                    # 同一句里停顿短于这个就拼回一条
LIMITS = {"horizontal": (32, 48), "vertical": (24, 48)}  # CPP：全角 2，半角 1
SENTENCE_END = re.compile(r"[^。！？!?…]*[。！？!?…]+[」』）)]*|[^。！？!?…]+$")
REACTION = re.compile(
    r"あ+[っー]*|え+[っー]*|ん+[っー]*|お+[っー]*|おう|わ[あーっ]+|うわ[あーっ]*|は[っぁあー]+|ひ[っぃー]+"
    r"|ふ[っぅー]+|(?:[はへふひほ][っぁぇぅぃぉー]*){2,}|(?:[ハヘフヒホ][ッァェゥィォー]*){2,}|きゃ[あぁーっ]*")
KEEP = {"はい", "へえ", "ほら", "はは", "ふふん"}
TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{3})\s*-->\s*(\d+):(\d\d):(\d\d)[,.](\d{3})")


def fail(msg):
    print(f"错误：{msg}", file=sys.stderr)
    sys.exit(2)


def ts(v):
    return f"{v // 3600000:02}:{v // 60000 % 60:02}:{v // 1000 % 60:02},{v % 1000:03}"


def width(s):
    return sum(1 if ord(c) < 128 else 2 for c in s)


def bare(s):
    """去掉标点、空白和排版记号，只留念出来的字。"""
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PZC")


def clean(s):
    """标点换成半角空格，连续空格并成一个。长音符「ー」不是标点，会保留。"""
    s = "".join(" " if unicodedata.category(c)[0] in "PZC" else c for c in s)
    return re.sub(" +", " ", s).strip()


def read_srt(path):
    raw = Path(path).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.split("\n")
        k = next((i for i, x in enumerate(lines) if TIME.search(x)), None)
        if k is None:
            fail(f"{path} 有一段没有时间码：{block[:40]!r}")
        n = [int(x) for x in TIME.search(lines[k]).groups()]
        t = [((n[i] * 60 + n[i + 1]) * 60 + n[i + 2]) * 1000 + n[i + 3] for i in (0, 4)]
        cues.append((t[0], t[1], "\n".join(lines[k + 1:]).strip()))
    if not cues:
        fail(f"{path} 里没有字幕")
    return cues


def split_line(text):
    parts = []
    for sent in SENTENCE_END.findall(text):
        cur = ""
        for bit in re.findall(r"[^、，]*[、，]|[^、，]+$", sent):
            cur += bit
            # 短的称呼、口吃（こ、公爵…）不单独拆；反应音要拆，才能只删它
            if bit[-1] in "、，" and (len(bare(cur)) >= 5 or is_reaction(cur)):
                parts.append(cur)
                cur = ""
        if cur:
            parts.append(cur)
    out = []
    for p in parts:
        prev = bare(out[-1]) if out else ""
        if out and (not bare(p) or (len(prev) == 1 and bare(p).startswith(prev))):
            out[-1] += p          # 单独的标点、口吃（お……お手が）并回前一段
        else:
            out.append(p)
    return out


def is_reaction(text):
    b = bare(text)
    return bool(b) and b not in KEEP and bool(REACTION.fullmatch(b))


def write_input(pieces, path):
    path.write_text("".join(
        f"{i}\n{ts(p['b'])} --> {ts(p['e'])}\n{p['text'].replace('/', '')}\n\n"
        for i, p in enumerate(pieces, 1)), encoding="utf-8", newline="\n")


def read_pieces(path):
    if not path.is_file():
        fail(f"找不到 {path}，先跑 split")
    pieces = []
    for n, row in enumerate(path.read_text(encoding="utf-8-sig").splitlines()[1:], 2):
        if not row.strip():
            continue
        cols = row.split("\t")
        if len(cols) != 5 or cols[3] not in ("", "x"):
            fail(f"{path} 第 {n} 行应为 5 列（line、begin、end、drop、text），drop 只能空着或写 x")
        pieces.append(dict(line=int(cols[0]), b=int(cols[1]), e=int(cols[2]), drop=cols[3] == "x", text=cols[4]))
    return pieces


def cmd_split(a):
    work = Path(a.work)
    tsv = work / "pieces.tsv"
    if a.from_tsv:
        pieces = read_pieces(tsv)
    else:
        if not a.script:
            fail("要给台本 SRT，或者用 --from-tsv")
        if tsv.exists() and not a.force:
            fail(f"{tsv} 已存在。改过它就用 --from-tsv，要重新拆就加 --force")
        pieces = []
        for n, (b, e, text) in enumerate(read_srt(a.script), 1):
            text = re.sub(r"（[^（）]*）|\([^()]*\)", "", text)          # （哭）之类的说明不念
            text = re.sub(r"[\s/]+", "", text)
            if not bare(text):
                continue
            parts, total, x = split_line(text), len(bare(text)), b
            for i, p in enumerate(parts):
                y = e if i == len(parts) - 1 else x + (e - b) * len(bare(p)) // total
                pieces.append(dict(line=n, b=x, e=y, drop=is_reaction(p), text=p))
                x = y
        work.mkdir(parents=True, exist_ok=True)
        tsv.write_text("line\tbegin\tend\tdrop\ttext\n" + "".join(
            f"{p['line']}\t{p['b']}\t{p['e']}\t{'x' if p['drop'] else ''}\t{p['text']}\n" for p in pieces),
            encoding="utf-8", newline="\n")
    write_input(pieces, work / "align_input.srt")
    print(f"{len(pieces)} 段 → {work / 'align_input.srt'}")
    print("不上字幕的反应音：" + ("、".join(f"#{i} {p['text']}" for i, p in enumerate(pieces, 1) if p["drop"]) or "无"))


def layout(parts, limit):
    """一行放得下就一行；放不下先用手工的 /，再在停顿处、助词后找最均衡的断点。返回（文字，是否要人看断行）。"""
    joined = " ".join(parts)
    if "/" in joined:
        return "\n".join(clean(x) for x in joined.split("/")), False
    one = clean(joined)
    if width(one) <= limit:
        return one, False
    spaces = [(one[:m.start()], one[m.end():]) for m in re.finditer(" ", one)]
    particles = [(one[:m.end()], one[m.end():]) for m in re.finditer(r"[をにがはでとのてもら](?=[^ぁ-んー ])", one)]
    for cands, review in ((spaces, False), (particles, True)):
        ok = [c for c in cands if max(map(width, c)) <= limit]
        if ok:
            return "\n".join(min(ok, key=lambda c: max(map(width, c)))), review
    return one, True


def fits(parts, line_max, cue_max):
    text, review = layout(parts, line_max)
    rows = text.split("\n")
    return not review and len(rows) <= 2 and max(map(width, rows)) <= line_max and sum(map(width, rows)) <= cue_max


def cmd_build(a):
    line_max, cue_max = LIMITS[a.screen]
    if a.line:
        line_max = a.line * 2
    pieces, aligned = read_pieces(Path(a.work) / "pieces.tsv"), read_srt(a.aligned)
    if len(pieces) != len(aligned):
        fail(f"段数对不上：pieces.tsv {len(pieces)} 段，对齐结果 {len(aligned)} 条")
    for i, (p, c) in enumerate(zip(pieces, aligned), 1):
        if bare(p["text"]) != bare(c[2]):
            fail(f"第 {i} 段文字对不上：{p['text']!r} / {c[2]!r}。改过 pieces.tsv 要重新对齐")
    if Path(a.out).exists() and not a.force:
        fail(f"{a.out} 已存在，不覆盖；确认是自己的旧成品再加 --force")
    qc = {}
    if a.qc:
        qc = {int(x["id"]): x["flags"] for x in json.loads(Path(a.qc).read_text(encoding="utf-8"))["cues"] if x["flags"]}

    cues = []
    for i, (p, (b, e, _)) in enumerate(zip(pieces, aligned), 1):
        if p["drop"]:
            continue
        c = cues[-1] if cues else None
        if (c and c["line"] == p["line"] and b - c["e"] < JOIN_PAUSE
                and fits(c["t"] + [p["text"]], line_max, cue_max)):
            c["t"].append(p["text"])
            c["e"] = e
            c["ids"].append(i)
        else:
            cues.append(dict(line=p["line"], t=[p["text"]], b=b, e=e, ids=[i]))
    if not cues:
        fail("没有可以输出的字幕")

    for i, c in enumerate(cues):
        c["raw"] = c["e"] - c["b"]
        c["e"] = max(c["e"], c["b"] + MIN_DUR)
        if i + 1 < len(cues):
            c["e"] = min(c["e"], cues[i + 1]["b"] - MIN_GAP)

    out, bad, breaks, listen = [], [], [], []
    for i, c in enumerate(cues, 1):
        text, review = layout(c["t"], line_max)
        rows, dur = text.split("\n"), c["e"] - c["b"]
        where = f"{i}（{ts(max(c['b'], 0))[3:8]}）{text.replace(chr(10), ' / ')}"
        if len(rows) > 2 or max(map(width, rows)) > line_max or sum(map(width, rows)) > cue_max:
            bad.append(f"{where}：超出行宽或行数，在 pieces.tsv 里用 / 指定断行")
        elif review:
            breaks.append(where)
        if dur < MIN_DUR:
            bad.append(f"{where}：只有 {dur}ms，前后太挤或时间错位")
        elif len(bare(text)) * 1000 / dur > 14:
            bad.append(f"{where}：每秒 {len(bare(text)) * 1000 / dur:.0f} 字，太快")
        why = [f.split("：")[0] for k in c["ids"] for f in qc.get(k, [])]
        if c["raw"] < 300:
            why.append(f"声音只对到 {c['raw']}ms")
        if why:
            listen.append(f"{where}：{'、'.join(dict.fromkeys(why))}")
        out.append(f"{i}\n{ts(c['b'])} --> {ts(max(c['e'], c['b'] + 1))}\n{text}\n\n")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(out), encoding="utf-8-sig", newline="\n")

    print(f"{len(cues)} 条 → {a.out}")
    for title, items in (("格式问题，要改", bad), ("自动断行，看一下断得对不对，不对就在 pieces.tsv 里用 / 指定", breaks),
                         ("时间要听一下", listen)):
        print(f"\n{title}：{len(items)} 条")
        print("".join(f"  {x}\n" for x in items), end="")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="拆台词，生成对齐用的 SRT")
    s.add_argument("script", nargs="?", help="带标点的日语台本 SRT（时间可以不准）")
    s.add_argument("--work", required=True)
    s.add_argument("--from-tsv", action="store_true", help="按改过的 pieces.tsv 重写 align_input.srt")
    s.add_argument("--force", action="store_true", help="重新拆，覆盖已有的 pieces.tsv")
    b = sub.add_parser("build", help="套时间，生成成品 SRT")
    b.add_argument("--work", required=True)
    b.add_argument("--aligned", required=True, help="align_input.srt 对齐后的结果")
    b.add_argument("--out", required=True)
    b.add_argument("--qc", help="对齐工具写的 _QC.json")
    b.add_argument("--screen", choices=LIMITS, default="vertical", help="竖屏每行 12 字，横屏每行 16 字（默认竖屏）")
    b.add_argument("--line", type=int, help="每行最多几个全角字，项目另有规定时用，如 11")
    b.add_argument("--force", action="store_true", help="覆盖已有的成品")
    a = ap.parse_args()
    return cmd_split(a) if a.cmd == "split" else cmd_build(a)


if __name__ == "__main__":
    sys.exit(main())
