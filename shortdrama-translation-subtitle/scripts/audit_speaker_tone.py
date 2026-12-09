"""Compare source and Japanese timelines and flag address, pronoun and register decisions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import unicodedata

from srt_utils import (cli, discover, format_flags, hint_for, load_hints, read_json,
                       read_srt, write_json)

FIRST_EN = re.compile(r"\b(i|me|my|mine|myself|we|us|our|ours|ourselves)\b", re.I)
SECOND_EN = re.compile(r"\b(you|your|yours|yourself|yourselves)\b", re.I)
LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
HAN = re.compile(r"[\u4e00-\u9fff]")
HANGUL = re.compile(r"[\uac00-\ud7a3]")
OTHER_SCRIPT = re.compile(r"[\u0e00-\u0e7f\u0400-\u04ff\u0600-\u06ff\u0900-\u097f]")
ALNUM_TOKEN = re.compile(r"[A-Za-z0-9]+")
FIRST_ZH = re.compile(r"(?<![忘无無自])(?:我[们們]?|咱[们們]?|本人|老子|在下|小女子)")
SECOND_ZH = re.compile(r"[你妳您][们們]?")
KO_PARTICLE = r"(?:은|는|이|가|의|를|을|도|만|에게서?|한테서?|와|과|랑|하고|께서)?"
FIRST_KO = re.compile(r"(?<!\w)(?:나|내|난|날|저|제|전|절|우리|저희)" + KO_PARTICLE + r"(?!\w)")
SECOND_KO = re.compile(r"(?<!\w)(?:너|네|넌|널|당신|그대|자네|너희)" + KO_PARTICLE + r"(?!\w)")
WATASHI = r"私(?!道|服|物|書|立|営|有|語|見|用|費|設|生活|鉄|塾|学|室|信|事)"
KIMI = r"(?<![一-龯ァ-ヶー])君(?!主|臨|子)"
FIRST = rf"{WATASHI}|俺|僕(?!人)|あたし|わたし|わたくし"
SECOND = rf"お前|おまえ|あんた|あなた|貴方|{KIMI}"
SOFT = re.compile(rf"{WATASHI}|あたし|あんた|かしら|のよ|のね|わよ|わね|でしょ|わ(?=[!?…。.\s｣]|$)|の[?？]")
ROUGH = re.compile(rf"俺|僕|お前|おまえ|{KIMI}|"
                   r"だろ|(?:見え|通ら|でき|知ら|なら|分から|わから|言え|調べ|働け|出られ)ん|"
                   r"(?:しろ|見ろ|聞け|来い|出るな|するな|流せ|ほらな|聞いたな|待て|黙れ|やめろ|ぞ|ぜ|だ)"
                   r"(?=[!?？！.\s｣]|$)|か[?？]|(?:^|[\s-])(?:いや|ああ)(?=[!?？！.\s]|$)")
FATHER = re.compile(r"お父さん|父さん|パパ|親父|おやじ")


def detect_lang(text):
    text = unicodedata.normalize("NFC", text)
    han_count = len(HAN.findall(text))
    hangul_count = len(HANGUL.findall(text))
    if hangul_count and hangul_count >= han_count:
        return "ko"
    latin_words = LATIN_WORD.findall(text)
    if han_count and han_count >= len(latin_words):
        return "zh"
    if not latin_words or OTHER_SCRIPT.search(text):
        return "other"
    if any(not ch.isascii() and "LATIN" in unicodedata.name(ch, "") for ch in text):
        return "other"
    return "en"


def speaker_flags(src, jp, f0, lang):
    # Quoted lines can belong to a different character. Keep pronoun fidelity
    # checks over the complete text, but compare register only outside quotes.
    spoken = re.sub(r"｢[^｣]*｣", "", jp)
    if lang == "en":
        first, second = FIRST_EN, SECOND_EN
        short = len(LATIN_WORD.findall(src)) <= 5
    elif lang == "zh":
        first, second = FIRST_ZH, SECOND_ZH
        short = len(HAN.findall(src)) + len(ALNUM_TOKEN.findall(src)) <= 8
    elif lang == "ko":
        first, second = FIRST_KO, SECOND_KO
        src = unicodedata.normalize("NFC", src)
        short = len(src.split()) <= 5
    else:
        first = second = None
        words = src.split()
        short = (len(words) <= 5 if len(words) > 1 else
                 sum(ch.isalnum() or unicodedata.category(ch).startswith("M") for ch in src) <= 10)
    flags = []
    for label, pronoun, japanese in (("1P", first, FIRST), ("2P", second, SECOND)):
        if pronoun and not pronoun.search(src) and re.search(japanese, jp):
            flags.append("ADDED_" + label)
    jp_pronoun = re.search(FIRST, jp) or re.search(SECOND, jp)
    if short and (flags or (lang == "other" and jp_pronoun)):
        flags.append("SHORT_PRONOUN")
    if f0 is not None:
        if f0 < 155 and SOFT.search(spoken):
            flags.append("LOW_F0_SOFT")
        if f0 > 185 and ROUGH.search(spoken):
            flags.append("HIGH_F0_ROUGH")
    elif short and (flags or SOFT.search(spoken) or ROUGH.search(spoken)
                    or (first and not first.search(src) and not second.search(src))):
        flags.append("AMBIGUOUS_SHORT")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", "--eng", dest="src", required=True, type=Path,
                        help="Source SRT file or series directory (any language)")
    parser.add_argument("--src-lang", choices=("auto", "en", "zh", "ko", "other"), default="auto",
                        help="Auto checks each cue and assumes English for plain Latin text. "
                        "Use other for Spanish, French, Indonesian and other Latin-script languages "
                        "to skip English pronoun matching.")
    parser.add_argument("--jpn", required=True, type=Path)
    parser.add_argument("--hints", type=Path, help="Optional extract_audio_hints JSON")
    parser.add_argument("--address-map", type=Path, help='Optional JSON keyed by "EP-IDX" with '
                        'speaker, target and optional expected father form')
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fail-on-hard", action="store_true", help="Exit 1 for timeline/format failures")
    args = parser.parse_args()
    src, jpn = discover(args.src, ".srt"), discover(args.jpn, ".srt")
    hints = load_hints(args.hints)
    address = read_json(args.address_map) if args.address_map else {}
    families = defaultdict(list)
    rows, episodes = [], []
    compared = 0
    for ep in sorted(src.keys() | jpn.keys()):
        if ep not in src or ep not in jpn:
            episodes.append(dict(ep=ep, hard=["EXTRA_EPISODE" if ep not in src else "MISSING_EPISODE"]))
            continue
        source_cues = read_srt(src[ep])
        jp = read_srt(jpn[ep])
        by_index = {int(c.index): c for c in jp}
        source_ids = {int(c.index) for c in source_cues}
        expected = [int(c.index) for c in source_cues if int(c.index) in by_index]
        actual = [int(c.index) for c in jp if int(c.index) in source_ids]
        if actual != expected:
            episodes.append(dict(ep=ep, hard=["INDEX_ORDER"]))
        for source in source_cues:
            index = int(source.index)
            target = by_index.get(index)
            hint = hint_for(hints, ep, source)
            if hint and hint.get("src", hint.get("eng", source.text)) != source.text:
                raise ValueError(f"Stale source text in hints at {ep}-{index}")
            lang = detect_lang(source.text) if args.src_lang == "auto" else args.src_lang
            f0 = hint.get("f0_hz")
            hard, review = [], []
            row = dict(ep=ep, idx=source.index, timestamp=source.timestamp, start_ms=source.start,
                       end_ms=source.end, f0_hz=f0, src=source.text, src_lang=lang, jpn=target.text if target else "",
                       hard=hard, review=review)
            rows.append(row)
            if not target:
                hard.append("MISSING_INDEX")
                continue
            compared += 1
            if target.index != source.index:
                hard.append("INDEX_SPELLING")
            if target.timestamp != source.timestamp:
                hard.append("TIMESTAMP")
            hard.extend(format_flags(target))
            flat = "".join(target.lines)
            review.extend(speaker_flags(source.text, flat, f0, lang))
            forms = set(FATHER.findall(flat))
            if forms:
                lock = address.get(f"{ep}-{index}", {})
                group = (lock.get("speaker"), lock.get("target"))
                families[group].append((forms, row))
                if lock.get("expected") and forms != {lock["expected"]}:
                    review.append("FATHER_LOCK")
        for c in jp:
            if int(c.index) not in source_ids:
                rows.append(dict(ep=ep, idx=c.index, timestamp=c.timestamp, start_ms=c.start,
                                 end_ms=c.end, f0_hz=None, src="", src_lang=None, jpn=c.text,
                                 hard=["EXTRA_INDEX", *format_flags(c)], review=[]))
    for entries in families.values():
        if len(set().union(*(forms for forms, _ in entries))) > 1:
            for _, row in entries:
                row["review"].append("FATHER_DRIFT")
    suspects = [r for r in rows if r["hard"] or r["review"]]
    counts = Counter(code for row in [*suspects, *episodes]
                     for code in row["hard"] + row.get("review", []))
    write_json(args.out, dict(episode_issues=episodes, suspects=suspects, counts=dict(counts),
                              episodes_src=len(src), episodes_jp=len(jpn), cues_compared=compared))
    print(f"{len(suspects)} flagged cues, {len(episodes)} episode issues. {dict(counts)}")
    return int(args.fail_on_hard and (bool(episodes) or any(row["hard"] for row in rows)))


if __name__ == "__main__":
    cli(main)
