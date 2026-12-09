"""Discover episodes by numeric suffix and validate UTF-8 SRT structure."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import unicodedata


def cli(main):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from None


@dataclass(frozen=True)
class Cue:
    index: str
    timestamp: str
    start: int
    end: int
    lines: tuple[str, ...]

    @property
    def text(self):
        return "\n".join(self.lines)

    @property
    def duration(self):
        return self.end - self.start


CLOCK = r"([0-9]{2,}):([0-5][0-9]):([0-5][0-9])[,.]([0-9]{3})"
TIMELINE = re.compile(rf"[ \t]*{CLOCK}[ \t]*-->[ \t]*{CLOCK}[ \t]*")
EPISODE_SUFFIX = re.compile(
    r"(?:[._ -]+(?:vocals?|eng|jpn|chs|cht|chn|kor|ko|kr|spa|es|fra|fr|deu|de|tha|th|"
    r"vie|vi|ind|id|por|pt|rus|ru|ara|ar|zh(?:[_-](?:cn|tw|hk|hans|hant))?|"
    r"cn|en|ja|jp|中文|中字|简中|繁中|韩语|韩字|英字|双语))+$",
    re.I,
)


def millis(groups):
    h, m, s, ms = map(int, groups)
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def read_srt(path):
    raw = path.read_text(encoding="utf-8-sig").strip("\n")
    cues, seen = [], set()
    for n, block in enumerate(re.split(r"\n(?:[ \t]*\n)+", raw), 1):
        lines = block.split("\n")
        match = TIMELINE.fullmatch(lines[1]) if len(lines) >= 3 else None
        if (not match or not re.fullmatch(r"[0-9]+", lines[0])
                or not all(s.strip() for s in lines[2:]) or any(TIMELINE.fullmatch(s) for s in lines[2:])):
            raise ValueError(f"{path}, block {n}: invalid SRT index, timestamp or empty text")
        start, end = millis(match.groups()[:4]), millis(match.groups()[4:])
        if end <= start or int(lines[0]) in seen:
            raise ValueError(f"{path}, cue {lines[0]}: duplicate index or nonpositive duration")
        seen.add(int(lines[0]))
        cues.append(Cue(lines[0], lines[1], start, end, tuple(lines[2:])))
    return cues


def discover(root, extension, *, required=True):
    if root is None:
        return {}
    root = Path(root)
    if not root.exists():
        raise ValueError(f"Input path does not exist: {root}")
    paths = sorted(root.rglob("*")) if root.is_dir() else [root]
    found = {}
    for p in paths:
        if not p.is_file() or p.suffix.lower() != extension or p.name.startswith("._"):
            continue
        stem = EPISODE_SUFFIX.sub("", p.stem)
        match = re.search(r"([0-9]+)$", stem)
        if not match:
            raise ValueError(f"No trailing episode number in {p.name}")
        ep = int(match[1])
        if ep in found:
            raise ValueError(f"Duplicate episode {ep}: {found[ep]} and {p}")
        found[ep] = p
    if required and not found:
        raise ValueError(f"No {extension} files in {root}")
    return dict(sorted(found.items()))


def format_flags(cue):
    flags = []
    count = sum(map(len, cue.lines))
    if len(set(cue.lines)) < len(cue.lines):
        flags.append("DUP_LINE")
    if any(len(line) >= 12 for line in cue.lines):
        flags.append("LINE_WIDTH")
    if len(cue.lines) > 2:
        flags.append("LINE_COUNT")
    if count > 22:
        flags.append("CUE_WIDTH")
    if count * 1000 > 20 * cue.duration:
        flags.append("CPS")
    if any(c in "　…―—、。『』「」" or (unicodedata.east_asian_width(c) in ("W", "F")
           and unicodedata.category(c).startswith("P") and c != "・") for c in cue.text):
        flags.append("FULLWIDTH_PUNCT")
    if re.search(r"[０-９]", cue.text):
        flags.append("FULLWIDTH_DIGIT")
    if "ｰ" in cue.text:
        flags.append("KANA_MARK")
    if any(line.endswith(".") and not re.search(r"(?<!\.)\.\.\.$", line) for line in cue.lines):
        flags.append("FINAL_DOT")
    if any(len(m[0]) != 3 for m in re.finditer(r"\.{2,}", cue.text)):
        flags.append("ELLIPSIS")
    if "," in cue.text or re.search(r"[!?]{2,}", cue.text):
        flags.append("ASCII_PUNCT")
    return flags


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, obj):
    write_bytes(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_hints(path):
    rows = read_json(path)["cues"] if path else []
    result = {}
    for row in rows:
        key = (int(row["ep"]), int(row["idx"]))
        if key in result:
            raise ValueError(f"Duplicate audio hint for {key}")
        result[key] = row
    return result


def hint_for(hints, ep, cue):
    row = hints.get((ep, int(cue.index)), {})
    if row and row.get("timestamp") != cue.timestamp:
        raise ValueError(f"Stale audio hint at {ep}-{cue.index}: regenerate against this timeline")
    return row


def media_args(parser):
    parser.add_argument("--src", "--eng", dest="src", required=True, type=Path,
                        help="Source SRT file or series directory (any language)")
    parser.add_argument("--vocals", type=Path, help="Optional WAV file or directory")
    parser.add_argument("--video", type=Path, help="Optional MP4 file or directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    media_args(parser)
    parser.add_argument("--out", type=Path, help="Write inventory JSON (default: stdout)")
    args = parser.parse_args()
    files = discover(args.src, ".srt")
    vocals = discover(args.vocals, ".wav", required=False)
    videos = discover(args.video, ".mp4", required=False)
    rows = [dict(ep=ep, src=str(p), cues=len(read_srt(p)),
                 vocals=str(vocals[ep]) if ep in vocals else None,
                 video=str(videos[ep]) if ep in videos else None) for ep, p in files.items()]
    inventory = dict(episodes=rows, unmatched_vocals=sorted(vocals.keys() - files.keys()),
                     unmatched_videos=sorted(videos.keys() - files.keys()))
    if args.out:
        write_json(args.out, inventory)
    else:
        print(json.dumps(inventory, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli(main)
