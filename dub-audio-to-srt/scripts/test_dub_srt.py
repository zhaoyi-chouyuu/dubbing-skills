#!/usr/bin/env python3
"""离线测试：python3 test_dub_srt.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).with_name("dub_srt.py")
SCRIPT = """1
00:00:01,000 --> 00:00:04,000
ああ、助かった。

2
00:00:05,000 --> 00:00:09,000
知ってるさ。だが、聞いた話じゃ、罪だとか！

3
00:00:10,000 --> 00:00:12,000
お……お手が……（泣く）

4
00:00:13,000 --> 00:00:15,000
（ため息）
"""


def srt(rows):
    return "".join(f"{i}\n00:00:{b:06.3f} --> 00:00:{e:06.3f}\n{t}\n\n".replace(".", ",")
                   for i, (b, e, t) in enumerate(rows, 1))


class Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "s.srt").write_text(SCRIPT, encoding="utf-8")
        self.assertEqual(self.run_tool("split", self.d / "s.srt", "--work", self.d).returncode, 0)

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, encoding="utf-8")

    def build(self, rows, *extra):
        (self.d / "a.srt").write_text(srt(rows), encoding="utf-8")
        return self.run_tool("build", "--work", self.d, "--aligned", self.d / "a.srt", "--out", self.d / "o.srt", *extra)

    ROWS = [(1, 1.5, "ああ、"), (1.6, 2.5, "助かった。"), (5, 5.8, "知ってるさ。"), (6, 7, "だが、聞いた話じゃ、"),
            (8.5, 8.6, "罪だとか！"), (10, 11, "お……お手が……")]

    def test_split(self):
        rows = [x.split("\t") for x in (self.d / "pieces.tsv").read_text(encoding="utf-8").splitlines()[1:]]
        self.assertEqual([r[4] for r in rows], [t for _, _, t in self.ROWS])
        self.assertEqual([r[3] for r in rows], ["x", "", "", "", "", ""])

    def test_build(self):
        (self.d / "qc.json").write_text(json.dumps({"cues": [{"id": 6, "flags": ["ASR_MISMATCH：说明"]}]}), encoding="utf-8")
        r = self.build(self.ROWS, "--qc", self.d / "qc.json", "--screen", "horizontal")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        raw = (self.d / "o.srt").read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw)
        blocks = raw.decode("utf-8-sig").strip().split("\n\n")
        self.assertEqual([b.split("\n", 2)[2] for b in blocks],
                         ["助かった", "知ってるさ だが 聞いた話じゃ", "罪だとか", "お お手が"])
        self.assertIn("00:00:05,000 --> 00:00:07,000", blocks[1])       # 短停顿拼回
        self.assertIn("00:00:08,500 --> 00:00:09,000", blocks[2])       # 长停顿拆开，补到 0.5 秒
        self.assertIn("ASR_MISMATCH", r.stdout)
        self.assertIn("只对到 100ms", r.stdout)

    def test_gap_and_no_overwrite(self):
        rows = list(self.ROWS)
        rows[1] = (1.6, 5.2, "助かった。")
        self.assertEqual(self.build(rows).returncode, 0)
        self.assertIn("--> 00:00:04,967", (self.d / "o.srt").read_text(encoding="utf-8-sig"))
        self.assertEqual(self.build(rows).returncode, 2)

    def test_text_change_is_refused(self):
        rows = list(self.ROWS)
        rows[1] = (1.6, 2.5, "助かったよ。")
        self.assertEqual(self.build(rows).returncode, 2)
        self.assertFalse((self.d / "o.srt").exists())

    def test_manual_break(self):
        p = self.d / "pieces.tsv"
        p.write_text(p.read_text(encoding="utf-8").replace("だが、聞いた", "だが、/聞いた"), encoding="utf-8")
        self.assertEqual(self.run_tool("split", "--from-tsv", "--work", self.d).returncode, 0)
        self.assertNotIn("/", (self.d / "align_input.srt").read_text(encoding="utf-8"))
        self.build(self.ROWS)
        self.assertIn("だが\n聞いた話じゃ", (self.d / "o.srt").read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    unittest.main()
