"""Measure Japanese speech timing with pyopenjtalk in a native or WSL Python environment."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import sys

from srt_utils import cli, discover, hint_for, load_hints, read_srt, write_json


def normalize(text):
    text = text.replace("\n", "").replace("・", "").replace("｢", "").replace("｣", "").replace("...", "")
    text = text.translate(str.maketrans(" !?", "、！？"))
    return re.sub(r"描([くけか])", r"か\1", text).replace("描い", "かい")


@lru_cache(maxsize=2048)
def measure(text):
    import numpy as np
    import pyopenjtalk
    if not re.search(r"\w|ー", text):
        return "", 0, 0
    try:
        kana = pyopenjtalk.g2p(text, kana=True)
        wave, rate = pyopenjtalk.tts(text)
    except Exception as exc:
        raise RuntimeError(f"pyopenjtalk failed for {text!r}. Check its installed dictionary and voice: {exc}") from exc
    samples = np.asarray(wave, dtype=np.float32)
    if len(samples) and np.max(np.abs(samples)) > 1:
        samples /= 32768
    hop = rate // 100
    frames = samples[:len(samples) // hop * hop].reshape(-1, hop)
    active = np.flatnonzero(np.mean(frames ** 2, axis=1) >= 0.01 ** 2)
    if not len(active):
        raise ValueError(f"No measurable synthesized speech for {text!r}")
    spoken_ms = int(active[-1] - active[0] + 1) * 10
    mora = sum(c not in "ァィゥェォャュョヮヵヶ" for c in re.findall("[ァ-ヴー]", kana))
    return kana, mora, spoken_ms + 100


def tight_over(over, before, after):
    return over > 0 and after < over + 150 and before + after < over + 250


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jpn", required=True, type=Path)
    parser.add_argument("--hints", type=Path, help="Per-cue audio hints to compare with vocal duration")
    parser.add_argument("--out", required=True, type=Path, help="Per-cue timing and totals JSON")
    args = parser.parse_args()
    try:
        import pyopenjtalk
        import numpy
    except ImportError as exc:
        raise RuntimeError("Use Python with numpy, pyopenjtalk and its Japanese dictionary installed "
                           "(e.g. inside WSL).") from exc
    print("CPU measurement: pyopenjtalk uses the Open JTalk/HTS CPU engine.", file=sys.stderr)
    hints = load_hints(args.hints)
    rows = []
    for ep, path in discover(args.jpn, ".srt").items():
        cues = read_srt(path)
        for i, cue in enumerate(cues):
            before = max(0, cue.start - (cues[i - 1].end if i else 0))
            after = max(0, cues[i + 1].start - cue.end) if i + 1 < len(cues) else 0
            voc = hint_for(hints, ep, cue).get("voc_dur_ms")
            norm = normalize(cue.text)
            kana, mora, measured = measure(norm)
            over = measured - cue.duration
            rows.append(dict(ep=ep, idx=cue.index, timestamp=cue.timestamp, jpn=cue.text,
                             normalized=norm, kana=kana, mora=mora, measured_ms=measured,
                             srt_dur_ms=cue.duration, voc_dur_ms=voc, over_SRT_ms=over,
                             over_SRT=over > 0, over_voc_ms=measured - voc if voc else None,
                             mora_per_vocal_second=round(mora * 1000 / voc, 2) if voc else None,
                             gap_before_ms=before, gap_after_ms=after,
                             TIGHT_OVER=tight_over(over, before, after)))
    counts = {name: sum(row[name] for row in rows) for name in ("over_SRT", "TIGHT_OVER")}
    write_json(args.out, dict(counts=counts, cues=rows))
    print(f"{len(rows)} cues, over_SRT={counts['over_SRT']}, TIGHT_OVER={counts['TIGHT_OVER']}")


if __name__ == "__main__":
    cli(main)
