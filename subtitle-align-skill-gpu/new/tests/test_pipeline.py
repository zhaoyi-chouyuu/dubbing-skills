# -*- coding: utf-8 -*-
"""新版完整流程的离线测试：合成音频 + 模拟对齐器，不需要 GPU 和模型。

    python3 new/tests/test_pipeline.py
需要 numpy、soundfile 和 ffmpeg。
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import align_new  # noqa: E402
import core  # noqa: E402
from core import Piece  # noqa: E402

SR = 44100
# 真实发声位置（秒）。第 3 条是画面字，不出声。
TRUTH = [("こんにちは", 1.00, 2.00), ("はい", 2.40, 2.80), ("そうですね", 5.00, 6.50), ("うん", 6.52, 6.70),
         ("ありがとう", 9.00, 10.00)]
SRT = """1
00:00:01,300 --> 00:00:02,200
こんにちは。

2
00:00:02,700 --> 00:00:03,000
はい

3
00:00:03,300 --> 00:00:04,300
【呪いが解ける日】

4
00:00:05,300 --> 00:00:06,700
- そうですね
- うん

5
00:00:06,900 --> 00:00:07,100
うん

6
00:00:09,300 --> 00:00:10,400
ありがとう！
"""
# 第 4 条是双人排版「そうですね／うん」，第 5 条又一个「うん」：真实重复，不能被去重
TRUTH_CUES = [("こんにちは", 1.00, 2.00), ("はい", 2.40, 2.80), ("そうですね", 5.00, 6.10), ("うん", 6.12, 6.50),
              ("うん", 6.52, 6.70), ("ありがとう", 9.00, 10.00)]


def make_audio(path, extra=()):
    t = np.arange(int(SR * 12.0)) / SR
    y = np.random.default_rng(0).normal(0, 1e-4, len(t))
    for _, s, e in list(TRUTH_CUES) + list(extra):
        m = (t >= s) & (t < e)
        y[m] += 0.2 * np.sin(2 * np.pi * 220 * t[m]) + 0.1 * np.sin(2 * np.pi * 440 * t[m])
    sf.write(path, y.astype(np.float32), SR)


class FakeEngine:
    """按 TRUTH_CUES 在文本里顺序找到每一句，逐字均匀给时间，模拟真实对齐器的输出。"""
    can_transcribe = True

    def __init__(self, shift=0.0, drop=(), unk=(), extra_heard=()):
        self.shift, self.drop, self.unk, self.extra = shift, set(drop), set(unk), list(extra_heard)
        self.last_error = None
        self.calls = []

    def describe(self):
        return "fake"

    def free(self):
        pass

    def align(self, audio, sr, text, lang):
        self.calls.append(text)
        pieces, pos = [], 0
        for n, (t, s, e) in enumerate(TRUTH_CUES):
            j = text.find(t, pos)
            if j < 0:
                continue
            pos = j + len(t)
            if n in self.drop:
                continue
            if n in self.unk:
                pieces.append(Piece("<unk>", s + self.shift, e + self.shift, wildcard=True))
                continue
            step = (e - s) / len(t)
            for i, ch in enumerate(t):
                pieces.append(Piece(ch, s + i * step + self.shift, s + (i + 1) * step + self.shift))
        return pieces

    def transcribe(self, audio, sr, lang):
        return [Piece(t, s, e) for t, s, e in TRUTH_CUES + self.extra]


def run(tmp, *extra_args, engine=None, cross=None, asr=None, audio_extra=()):
    tmp = Path(tmp)
    wav, srt, out = tmp / "ep01.wav", tmp / "ep01.srt", tmp / "out" / "ep01_new.srt"
    make_audio(wav, audio_extra)
    srt.write_bytes(SRT.replace("\n", "\r\n").encode("cp932"))      # 源字幕故意用 Shift-JIS + CRLF
    a = align_new.parse_args(["--audio", str(wav), "--srt", str(srt), "--out", str(out), *extra_args])
    job = {"episode": "-", "audio": a.audio, "srt": a.srt, "out": a.out}
    rep = align_new.run_episode(job, a, engine or FakeEngine(), cross, asr)
    align_new.write_reports(rep, a)
    cues, problems = core.read_srt(out)
    assert not problems
    return rep, cues, out


def test_full_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        rep, cues, out = run(tmp, "--screen-ids", "3")
        raw = out.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw
        src, _ = core.read_srt(Path(tmp) / "ep01.srt")
        assert [c.lines for c in cues] == [c.lines for c in src], "文字和换行必须原样"
        got = [(c.start, c.end) for c in cues]
        assert got[0] == (1000, 2100), got
        assert got[1] == (2400, 2900), got
        off = rep["old_srt_offset_ms"]
        assert -400 <= off <= -250, off                        # 旧字幕整体晚了 300ms
        assert got[2] == (3300 + off, 4300 + off), "画面字跟着整体偏移平移"
        assert got[3][0] == 5000 and got[3][1] == 6487, got     # 出点收到下一条入点前 33ms
        assert got[4] == (6520, 6920), got                     # 补足 400ms
        assert got[5] == (9000, 10100), got
        assert rep["validators"]["ok"], rep["validators"]
        assert rep["status"] == "passed", [(c["id"], c["flags"]) for c in rep["cues"] if c["flags"]]
        assert rep["counts"]["excluded"] == 1 and rep["counts"]["estimated"] == 0
        assert rep["mapping"]["timed_ratio"] == 1.0
        md = (out.parent / "qc_reports" / "ep01_new_QC.md").read_text(encoding="utf-8")
        assert "结论：**通过**" in md
        info4 = next(c for c in rep["cues"] if c["id"] == 4)["info"]
        assert any("双人排版" in x for x in info4)


def test_failed_and_unknown_words():
    with tempfile.TemporaryDirectory() as tmp:
        rep, cues, _ = run(tmp, "--screen-ids", "3", engine=FakeEngine(drop={1}, unk={5}))
        by = {c["id"]: c for c in rep["cues"]}
        assert any(f.startswith("FAILED_ALIGN") for f in by[2]["flags"]), by[2]
        assert 2100 <= cues[1].start and cues[1].end <= 5000 - 33, (cues[1].start, cues[1].end)
        assert any("词典缺词" in x for x in by[6]["info"]) and not by[6]["flags"], by[6]
        assert (cues[5].start, cues[5].end) == (9000, 10100)
        assert rep["status"] == "needs_review" and rep["counts"]["estimated"] == 1
        assert rep["validators"]["ok"], "估计出来的时间也必须满足交付几何"


def test_cross_check_and_asr():
    with tempfile.TemporaryDirectory() as tmp:
        extra = [("まだ終わってない", 11.0, 11.8)]
        rep, _, out = run(tmp, "--screen-ids", "3", "--cross-check", "mfa", "--qc-asr",
                          cross=FakeEngine(shift=0.25), audio_extra=extra,
                          asr=FakeEngine(extra_heard=extra))
        flagged = [c for c in rep["cues"] if any(f.startswith("CROSS_DIFF") for f in c["flags"])]
        assert len(flagged) == 5, [c["flags"] for c in rep["cues"]]
        heard = rep["asr_outside_cues"]
        assert heard and heard[0]["significant"] and "まだ" in heard[0]["text"], heard
        assert any("听写：こんにちは" in x for x in rep["cues"][0]["info"])
        md = (out.parent / "qc_reports" / "ep01_new_QC.md").read_text(encoding="utf-8")
        assert "★" in md and "CROSS_DIFF" in md


def test_screen_text_not_sent_and_overlap_allowed():
    with tempfile.TemporaryDirectory() as tmp:
        eng = FakeEngine()
        rep, cues, _ = run(tmp, "--screen-ids", "3", engine=eng)
        assert all("呪い" not in t for t in eng.calls)
        # 画面字和对白重叠时，验收不因 GAP 失败
        tmp2 = Path(tmp) / "b"
        tmp2.mkdir()
        global SRT
        saved = SRT
        try:
            SRT = SRT.replace("00:00:03,300 --> 00:00:04,300", "00:00:02,750 --> 00:00:05,500")
            rep2, cues2, _ = run(tmp2, "--screen-ids", "3")
        finally:
            SRT = saved
        off = rep2["old_srt_offset_ms"]
        assert (cues2[2].start, cues2[2].end) == (2750 + off, 5500 + off), (cues2[2].start, cues2[2].end, off)
        assert rep2["validators"]["ok"], rep2["validators"]


def test_plan_blocks_with_context():
    dialog = list(range(12))
    original = [(i * 30_000, i * 30_000 + 2000) for i in range(12)]   # 每 30 秒一句，共 6 分钟
    blocks = align_new.plan_blocks(dialog, original, 0, 360_000, 240, 30, 90)
    assert all(b["mode"] == "blocks" for b in blocks) and len(blocks) > 1
    assert sorted(k for b in blocks for k in b["own"]) == dialog, "每条只属于一个块"
    for b in blocks:
        assert set(b["own"]) <= set(b["ctx"])
        assert b["start"] <= min(original[k][0] for k in b["ctx"]) and b["end"] >= max(original[k][1] for k in b["ctx"])
    full = align_new.plan_blocks(dialog, original, 0, 360_000, 600, 60, 180)
    assert len(full) == 1 and full[0]["mode"] == "full"


def test_block_mode_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        class WindowFake(FakeEngine):
            """分块时对齐器只收到窗口里的音频，返回窗口内的相对时间。"""
            def align(self, audio, sr, text, lang):
                start = self.window_start.pop(0)
                return [Piece(p.text, p.start - start, p.end - start, p.wildcard)
                        for p in super().align(audio, sr, text, lang)]
        eng = WindowFake()
        orig_plan = align_new.plan_blocks

        def spy(*args, **kw):
            blocks = orig_plan(*args, **kw)
            eng.window_start = [b["start"] / 1000 for b in blocks]
            return blocks
        align_new.plan_blocks = spy
        try:
            rep, cues, _ = run(tmp, "--screen-ids", "3", "--max-full-sec", "5", engine=eng)
        finally:
            align_new.plan_blocks = orig_plan
        assert rep["blocks"][0]["mode"] == "blocks"
        got = [(c.start, c.end) for c in cues]
        assert got[0] == (1000, 2100) and got[5] == (9000, 10100), got
        assert rep["validators"]["ok"]


def test_never_overwrite_source():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        wav, srt = tmp / "a.wav", tmp / "a.srt"
        make_audio(wav)
        srt.write_text(SRT, encoding="utf-8")
        a = align_new.parse_args(["--audio", str(wav), "--srt", str(srt), "--out", str(srt)])
        try:
            align_new.run_episode({"episode": "-", "audio": a.audio, "srt": a.srt, "out": a.out}, a, FakeEngine())
        except ValueError as e:
            assert "覆盖" in str(e)
        else:
            raise AssertionError("必须拒绝覆盖源字幕")
        assert srt.read_text(encoding="utf-8") == SRT


def test_batch_pairing():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "vocal" / "剧").mkdir(parents=True)
        (base / "subtitle(no alignment)" / "剧").mkdir(parents=True)
        for n in (1, 2):
            (base / "vocal" / "剧" / f"SGR_{n:02d}-48000Hz_24bit.wav").write_bytes(b"")
            (base / "subtitle(no alignment)" / "剧" / f"#{n}_セリフ.srt").write_text("", encoding="utf-8")
        a = align_new.parse_args(["--show", "剧", "--base", str(base), "--screen-ids", "2:1"])
        jobs = align_new.build_jobs(a)
        assert [j["episode"] for j in jobs] == ["01", "02"]
        assert Path(jobs[1]["out"]).parts[-3:] == ("output", "剧", "剧_02_cohere.srt")
        assert align_new.screen_ids_for(a, jobs[1]) == {1} and align_new.screen_ids_for(a, jobs[0]) == set()


def test_batch_main_resume():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        vd, sd = base / "vocal_merged" / "剧", base / "subtitle(no alignment)" / "剧"
        vd.mkdir(parents=True)
        sd.mkdir(parents=True)
        for n in (1, 2):
            make_audio(vd / f"剧_{n:02d}-48000Hz_24bit.wav")
            (sd / f"#{n}_セリフ.srt").write_text(SRT, encoding="utf-8")
        import engines
        saved = engines.make
        engines.make = lambda name, a: FakeEngine()
        try:
            args = ["--show", "剧", "--base", str(base), "--screen-ids", "1:3,2:3"]
            assert align_new.main(args) == 0
            prog = json.loads((base / "output" / "剧" / ".progress_new.json").read_text(encoding="utf-8"))
            assert {k: v["status"] for k, v in prog.items()} == {"01": "passed", "02": "passed"}
            assert (base / "output" / "剧" / "qc_reports" / "剧_02_cohere_QC.md").exists()
            assert align_new.main(args) == 0          # 第二次全部跳过
            assert align_new.main(args + ["--episodes", "2", "--force"]) == 0
        finally:
            engines.make = saved
        assert sorted(p.name for p in sd.iterdir()) == ["#1_セリフ.srt", "#2_セリフ.srt"], "源目录不能多出或被改文件"
        assert (sd / "#1_セリフ.srt").read_text(encoding="utf-8") == SRT

if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if failed else 0)
