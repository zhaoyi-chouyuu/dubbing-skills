# -*- coding: utf-8 -*-
"""新版纯逻辑的离线测试：不需要 GPU、模型或网络。

运行：python new/tests/test_core.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

SRT = """1
00:00:01,000 --> 00:00:02,500
- 五年ぶりね
- ええ

2
00:00:03,000 --> 00:00:04,000
（母親似だって
言われるの）

3
00:00:05,000 --> 00:00:05,200
うん

"""


def test_roundtrip_keeps_text_exactly():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.srt"
        p.write_text(SRT.replace("\n", "\r\n"), encoding="cp932")
        cues, problems = core.read_srt(p)
        assert not problems, problems
        assert [c.lines for c in cues] == [["- 五年ぶりね", "- ええ"], ["（母親似だって", "言われるの）"], ["うん"]]
        out = Path(d) / "b.srt"
        core.write_srt(out, cues)
        raw = out.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
        again, _ = core.read_srt(out)
        assert [(c.start, c.end, c.lines) for c in again] == [(c.start, c.end, c.lines) for c in cues]


def test_spoken_text():
    sp = core.spoken_text
    assert core.comparable(sp(["- 五年ぶりね", "- ええ"], "ja")) == "五年ぶりねええ"
    # 整条在括号里 = 独白，照念；句中短注记不念
    assert core.comparable(sp(["（母親似だって", "言われるの）"], "ja")) == "母親似だって言われるの"
    assert core.comparable(sp(["（笑）そうね"], "ja")) == "そうね"
    assert core.comparable(sp(["そうね（小声で）"], "ja")) == "そうね"
    assert core.comparable(sp(["（笑）そうね"], "ja", brackets="keep")) == "笑そうね"
    # ※ 之后、【】里的是注记
    assert core.comparable(sp(["神様…", "※漁師"], "ja")) == "神様"
    assert core.comparable(sp(["【テロップ】カイ！"], "ja")) == "カイ"
    assert core.comparable(sp(["わーっ！？", "ちょっと〜"], "ja")) == "わーっちょっと"
    assert sp(["<i>Oh, Coach Hart's", "gonna be mad!</i>"], "en") == "Oh, Coach Hart's gonna be mad!"
    assert core.comparable("Coach Hart's") == "coachharts"
    assert core.comparable("ー々ｶﾞ１") == "ー々ガ1"


def _at():
    spoken = [(0, "五年ぶりね"), (1, "母親似だって"), (2, "うん")]
    return core.build_align_text(spoken)


def test_map_token_pieces():
    at = _at()
    pieces = [core.Piece(t, s, e) for t, s, e in [
        ("五", 1.0, 1.2), ("年", 1.2, 1.4), ("ぶり", 1.4, 1.7), ("ね", 1.7, 1.9),
        ("▁母", 3.0, 3.2), ("親", 3.2, 3.4), ("似", 3.4, 3.5), ("だって", 3.5, 3.9),
        ("うん", 5.0, 5.3)]]
    per, stats = core.map_pieces(at, pieces)
    assert per[0]["start"] == 1000 and per[0]["end"] == 1900
    assert per[1]["start"] == 3000 and per[1]["end"] == 3900
    assert per[2]["start"] == 5000 and per[2]["end"] == 5300
    assert stats["matched_chars"] == stats["total_chars"]
    assert all(per[k]["edges"] for k in per)


def test_map_wildcard_and_missing():
    at = _at()
    pieces = [core.Piece("<unk>", 1.0, 1.4, wildcard=True), core.Piece("ぶりね", 1.4, 1.9),
              core.Piece("<unk>", 3.0, 3.4, wildcard=True), core.Piece("だって", 3.5, 3.9)]
    per, stats = core.map_pieces(at, pieces)
    assert per[0]["start"] == 1000 and per[0]["end"] == 1900
    assert per[1]["start"] == 3000 and per[1]["end"] == 3900
    assert per[2]["start"] is None          # うん 没有任何单位 → 失败，交给 estimate_missing
    # 通配单位分到的字不算“直接匹配”，但首尾都拿到了时间
    assert per[1]["covered"] == 3 and per[1]["total"] == 6 and per[1]["edges"]


def test_map_global_alignment_skips_missing_middle():
    at = core.build_align_text([(0, "はい"), (1, "そう" * 40), (2, "はい")])
    pieces = [core.Piece("はい", 1.0, 1.3), core.Piece("はい", 9.0, 9.3)]
    per, _ = core.map_pieces(at, pieces)
    assert per[0]["start"] == 1000 and per[2]["start"] == 9000
    assert per[1]["start"] is None          # 中间没对上的一条交给 estimate_missing


def test_map_tolerates_punctuation_and_spaces():
    at = core.build_align_text([(0, "Oh, Coach Hart's"), (1, "gonna be mad!")], lang="en")
    assert at.text == "Oh, Coach Hart's gonna be mad!"
    pieces = [core.Piece(w, s, e) for w, s, e in [("Oh,", 1, 1.2), ("Coach", 1.3, 1.6), ("Hart's", 1.6, 2.0),
                                                   ("gonna", 2.1, 2.3), ("be", 2.3, 2.4), ("mad!", 2.4, 2.8)]]
    per, st = core.map_pieces(at, pieces)
    assert (per[0]["start"], per[0]["end"], per[1]["start"], per[1]["end"]) == (1000, 2000, 2100, 2800)
    assert per[0]["edges"] and per[1]["edges"] and st["matched_chars"] == st["total_chars"]


def test_rules_gap_min_duration_and_margins():
    r = core.Rules(min_dur=400, min_gap=33, lead_in=0, lead_out=100)
    raw = [(1000, 1900), (1950, 2100), (2150, 3000)]
    out, notes = core.apply_rules(raw, r, audio_ms=10000)
    for (s, e) in out:
        assert e - s >= 400
    for (s1, e1), (s2, e2) in zip(out, out[1:]):
        assert s2 - e1 >= 33
        assert s1 < s2
    # 第一条出点因为后一条太近，只能停在 1950-33
    assert out[0][1] == 1917
    assert any(notes[i] for i in notes)


def test_rules_overlap_protected_pair():
    r = core.Rules()
    raw = [(1000, 2000), (1500, 2500)]
    out, _ = core.apply_rules(raw, r, 10000, allow_overlap={0})
    assert out[0][1] > out[1][0]   # 保护的叠说不强行拉开


def test_estimate_missing():
    raw = [(1000, 1900), (None, None), (5000, 5300)]
    orig = [(1000, 2500), (3000, 4000), (5000, 5200)]
    out, est = core.estimate_missing(raw, orig)
    assert est == {1}
    s, e = out[1]
    assert 1900 + 33 <= s < e <= 5000 - 33


def test_energy_and_offset():
    sr = 16000
    y = np.random.default_rng(0).normal(0, 1e-4, sr * 20).astype(np.float32)
    true = [(2000, 3500), (6000, 8000), (12000, 13000)]
    for s, e in true:
        n = (e - s) * sr // 1000
        y[s * sr // 1000: s * sr // 1000 + n] += 0.2 * np.sin(np.arange(n) * 2 * np.pi * 220 / sr)
    en = core.analyze_energy(y, sr)
    regs = core.speech_regions(en)
    assert len(regs) == 3
    for (a, b), (s, e) in zip(regs, true):
        assert abs(a - s) <= 30 and abs(b - e) <= 30
    shifted = [(s - 1500, e - 1500) for s, e in true]
    off, gain = core.estimate_offset(en, shifted, max_shift_ms=5000)
    assert abs(off - 1500) <= 20, off



def test_map_byte_split_char_becomes_wildcard():
    """Cohere 把罕用字拆成字节时，返回的是乱码或空单位：按位置把它们的时间给那个字。"""
    at = core.build_align_text([(0, "呪いは"), (1, "解ける")], "ja")
    pieces = [core.Piece("\ufffd", 1.0, 1.1), core.Piece("", 1.1, 1.3), core.Piece("い", 1.3, 1.45),
              core.Piece("は", 1.45, 1.6), core.Piece("解", 2.0, 2.2), core.Piece("け", 2.2, 2.3),
              core.Piece("る", 2.3, 2.5)]
    pc, _ = core.map_pieces(at, pieces)
    assert (pc[0]["start"], pc[0]["end"]) == (1000, 1600), pc[0]
    assert pc[0]["edges"] and pc[0]["missing_head"] == 0 and pc[0]["covered"] == 2 and pc[0]["timed"] == 3


def test_map_reports_missing_head_and_tail():
    at = core.build_align_text([(0, "呪いは"), (1, "解ける嘘")], "ja")
    pieces = [core.Piece(ch, t, t + 0.1) for ch, t in [("い", 1.3), ("は", 1.4), ("解", 2.0), ("け", 2.1), ("る", 2.2)]]
    pc, _ = core.map_pieces(at, pieces)
    assert pc[0]["start"] == 1300 and pc[0]["missing_head"] == 1 and pc[0]["missing_tail"] == 0
    assert pc[1]["end"] == 2300 and pc[1]["missing_tail"] == 1 and not pc[1]["edges"]


def test_respell_only_words_with_unknown_chars():
    reader = lambda t: [("呪い", "のろい"), ("は", "は"), ("解け", "とけ"), ("る", "る")]  # noqa: E731
    assert core.respell_text("呪いは解ける", {"呪"}, reader) == ("のろいは解ける", [("呪い", "のろい")])
    assert core.respell_text("呪いは解ける", set(), reader)[0] == "呪いは解ける"
    assert core.respell_text("呪いは解ける", {"呪"}, None)[0] == "呪いは解ける"
    assert core.respell_text("呪いは解ける", {"呪"}, lambda t: [("呪", "x")])[0] == "呪いは解ける", "拼不回原文就不换"
    if core.kakasi_reader():
        new, changes = core.respell_text("嘘をつくな！", {"嘘"}, core.kakasi_reader())
        assert new == "うそをつくな！" and changes == [("嘘", "うそ")], (new, changes)


def test_voiced_edges_from_energy():
    db = np.full(300, -80.0)
    db[100:180] = -20.0          # 1.00–1.80 秒有声
    db[183:220] = -20.0          # 30ms 的小停顿后继续
    en = core.Energy(db, -80.0, -50.0)
    assert core.voiced_onset_before(en, 1300, 900) == 1000
    assert core.voiced_onset_before(en, 1300, 1200) == 1200, "不越过下限"
    assert core.voiced_offset_after(en, 1500, 2600) == 2200, "跨过 30ms 小停顿"
    assert core.voiced_offset_after(en, 2400, 2600) == 2400, "后面没声音就不动"


def test_order_segments():
    assert core.order_segments([0, 5000, 3000, 8000]) == [(1, 2)]
    assert core.order_segments([0, 1000, 900, 3000]) == [], "100ms 的颠倒当作旧轴误差"
    assert core.order_segments([5000, 1000, 2000, 9000]) == [(0, 2)]
    assert core.order_segments([0, 1000, 2000]) == []


def test_neutral_timing_copy_keeps_text():
    src = "3\r\n00:00:05,000 --> 00:00:06,000\r\nデューク\r\n\r\n7\r\n00:00:01,000 --> 00:00:02,000\r\n- はい\r\n- うん  \r\n"
    out = core.neutral_timing_copy(src)
    lines = out.split("\n")
    assert lines[0] == "1" and lines[4] == "2"
    assert lines[1] == "00:00:02,000 --> 00:00:03,000" and lines[5] == "00:00:04,000 --> 00:00:05,000"
    assert lines[2] == "デューク" and lines[6:8] == ["- はい", "- うん  "], "文字逐字不变（含行尾空格）"


def _energy(voiced_ms):
    db = np.full(400, -80.0)
    for a, b in voiced_ms:
        db[a // 10: b // 10] = -20.0
    return core.Energy(db, -80.0, -50.0)


def test_snap_loose_start_off_previous_tail():
    # 前一条 0–1.0s，静音 1.0–1.25s，这一条 1.25–2.5s；对齐器把前一条尾巴算给了这一条（第 2 集 #11 的情况）
    en = _energy([(0, 1000), (1250, 2500)])
    spans = [(0, 880), (880, 2500)]
    out, notes = core.snap_to_speech(spans, en, {1}, set())
    assert out == [(0, 1000), (1250, 2500)], out
    assert 0 in notes and 1 in notes
    out, _ = core.snap_to_speech(spans, en, set(), set())
    assert out == spans, "入点不在静音里、也不是换读音的条目：不动"


def test_snap_start_sitting_in_silence():
    en = _energy([(0, 1000), (1250, 2500)])
    out, notes = core.snap_to_speech([(0, 1000), (1050, 2500)], en, set(), set())
    assert out == [(0, 1000), (1250, 2500)], out
    out, _ = core.snap_to_speech([(0, 1000), (1080, 2500)], en, set(), set())
    assert out[1] == (1080, 2500), "静音不到 200ms：当作对齐误差，不动"


def test_snap_keeps_real_pause_after_interjection():
    # 「あ、そうか」：あ 1.0–1.2s，停 0.3s，そうか 1.5–2.5s
    en = _energy([(0, 800), (1000, 1200), (1500, 2500)])
    spans = [(0, 800), (1000, 2500)]
    out, _ = core.snap_to_speech(spans, en, set(), set())
    assert out == spans, out


def test_snap_loose_end_into_next_head():
    en = _energy([(0, 1000), (1200, 2000)])
    out, notes = core.snap_to_speech([(0, 1300), (1300, 2000)], en, set(), {0})
    assert out == [(0, 1000), (1200, 2000)], out


def test_snap_loose_start_ignores_faint_reverb_on_clean_vocal():
    # 很干净的干音：底噪 -90dB，整集阈值 -72dB；句间残响 -60dB 会被整集阈值当成有声（第 2 集 #11 第三轮的情况）
    db = np.full(400, -90.0)
    db[0:100] = -20.0            # 前一条 0–1.0s
    db[100:125] = -60.0          # 1.0–1.25s 轻微残响
    db[125:250] = -20.0          # 这一条 1.25–2.5s
    en = core.Energy(db, -90.0, -72.0)
    spans = [(0, 880), (880, 2500)]
    out, notes = core.snap_to_speech(spans, en, {1}, set())
    assert out == [(0, 1000), (1250, 2500)], out
    out, _ = core.snap_to_speech(spans, en, set(), set())
    assert out == spans, "不是换读音的条目：仍按整集阈值，不动"
    out, _ = core.snap_to_speech([(0, 600), (880, 2500)], en, {1}, set())
    assert out == [(0, 600), (1250, 2500)], "前一条的出点离这一条远：不把这段声音算给它"

def test_edge_pauses():
    assert core.edge_pauses(["あ、そういうことか"], "ja") == (True, False)
    assert core.edge_pauses(["呪いは解ける"], "ja") == (False, False)
    assert core.edge_pauses(["そういうことか、あ"], "ja") == (False, True)
    assert core.edge_pauses(["あ、そうか"], "ja") == (True, True), "两边都是 4 字以内的短词"
    assert core.edge_pauses(["- うん", "- じゃあ行こうか"], "ja") == (True, False)
    assert core.edge_pauses(["Oh, I see."], "en") == (True, False)
    assert core.edge_pauses(["I see, okay."], "en") == (False, True)
    assert core.edge_pauses(["Hello there."], "en") == (False, False)


def test_reading_key():
    key = core.reading_keyer("ja")
    assert key("カイ") == key("かい") and key("「はい」") == "はい"
    if core.kakasi_reader() is not None:
        assert key("嘘だ") == key("うそだ")
    assert core.reading_keyer("en")("Hello, World") == "helloworld"

if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc))
    sys.exit(1 if fails else 0)
