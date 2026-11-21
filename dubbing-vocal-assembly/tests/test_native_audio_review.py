"""Signal-routing and evidence regressions. Model decisions here are explicit test doubles."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import assemble_stems as audio
import assembly_delivery as delivery
import native_audio_review as native
import whisper_source as whisper
from whisper_fixtures import write_test_observations


class NativeReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path.cwd() / ("listen_test_" + uuid.uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.actor = self.root / "actor.wav"
        self.sr = 16000
        self.samples = np.random.default_rng(13).normal(0, .005, self.sr*6)
        sf.write(self.actor, self.samples, self.sr, subtype="PCM_24")
        self.targets = self.root / "targets.tsv"
        self.obs = self.root / "asr.tsv"
        self.out = self.root / "review"
        self.key = "01"

    def make(self, target, raw, kind="dialogue", flag=""):
        delivery.write_table(self.targets,[dict(cue_id=self.key, role="Actor", text=target, kind=kind, start="0", end="1")])
        write_test_observations(self.obs,[dict(cue_id=self.key, source_path=self.actor.name,source_start=2.5,
                                           source_end=2.6,raw_asr=raw,review_reason=flag)])

    def run_review(self):
        args = audio.build_parser().parse_args(["review-source-audio","--targets",str(self.targets),
                "--observations",str(self.obs),"--out-dir",str(self.out)])
        with contextlib.redirect_stdout(io.StringIO()):
            rc = args.func(args)
        return rc, json.loads((self.out/"source-review.json").read_text(encoding="utf8"))["events"][self.key]

    def row(self):
        p=self.out/"source-review.json"
        return dict(cue_id=self.key, role="Actor", source_path=str(self.actor), source_active_start=2.5,
                    source_active_end=2.6, native_review=str(p), native_review_sha256=native.digest(p))

    def test_clean_dialogue_skips_model(self):
        self.make("待って。","待って")
        with patch.object(native,"call_audio",side_effect=AssertionError("unexpected model call")):
            self.assertEqual(self.run_review()[1]["outcome"],"asr_matches")

    def test_raw_asr_cannot_be_replaced_by_script(self):
        self.make("明日戻る","今日戻る")
        rows = delivery.read_table(self.obs)
        rows[0]["raw_asr"] = "明日戻る"
        self.obs.unlink()
        delivery.write_table(self.obs,rows)
        with self.assertRaisesRegex(ValueError,"raw ASR was edited"):
            self.run_review()

    def test_word_crossing_span_stays_uncertain(self):
        segments = [dict(start=1,end=2,text="えっ",words=[dict(start=1,end=2,word="えっ",probability=.3)])]
        raw,flags = whisper.project(segments,1.2,1.7)
        self.assertEqual(raw,"えっ")
        self.assertIn("boundary",flags)
        self.assertIn("confidence",flags)

    def test_other_asr_model_cannot_satisfy_review(self):
        self.make("待って","待って")
        rows=delivery.read_table(self.obs)
        rows[0]["asr_model"]="whisper-medium"
        self.obs.unlink()
        delivery.write_table(self.obs,rows)
        with self.assertRaisesRegex(ValueError,"large-v3-turbo"):
            self.run_review()

    def test_blind_context_actor_variant_and_reuse(self):
        self.make("明日戻る","今日戻る")
        calls = []
        def answer(prompt, wav):
            calls.append(prompt)
            clip, rate = sf.read(wav)
            ref, _ = sf.read(self.actor)
            np.testing.assert_allclose(clip,ref[rate//2:round(4.6*rate)],atol=2**-22)
            if len(calls)==1:
                self.assertNotIn("明日戻る",prompt)
                self.assertNotIn("今日戻る",prompt)
                self.assertEqual(wav.name,"context.wav")
                result=dict(heard="今日戻る",clear=True,reaction="absent",sounds="none")
            else:
                self.assertIn("明日戻る",prompt)
                self.assertIn("今日戻る",prompt)
                result=dict(outcome="actor_variant",reason="actor said 今日, target says 明日")
            return dict(result=result, conversation_id=str(len(calls)),model=native.MODEL,effort="low",
                        native_read=dict(tool="read_file",state="DONE",path=str(wav)))
        with patch.object(native,"call_audio",side_effect=answer):
            rc,entry = self.run_review()
            self.assertEqual((rc,entry["outcome"]),(0,"actor_variant"))
            self.assertEqual(self.run_review()[0],0)
        self.assertEqual(len(calls),2)
        native.validate(self.row(),targets_hash=native.digest(self.targets))
        Path(entry["clip"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"stale clip"):
            native.validate(self.row())

    def test_unclear_reaction_keeps_wav_and_blocks_render(self):
        self.make("えっ","えっ","reaction")
        heard=dict(result=dict(heard="[breath?]",clear=False,reaction="uncertain",sounds="unclear"),
                   model=native.MODEL, effort="low",conversation_id="fake",native_read=dict(tool="read_file",
                   state="DONE",path="context.wav"))
        with patch.object(native,"call_audio",return_value=heard) as model:
            rc,entry=self.run_review()
        self.assertEqual(rc,2)
        self.assertEqual(model.call_count,1)
        self.assertEqual(entry["outcome"],"unclear")
        self.assertTrue(Path(entry["clip"]).is_file())
        plan=self.root/"plan.tsv"
        delivery.write_table(plan,[dict(self.row(),status="planned")])
        with self.assertRaisesRegex(ValueError,"retain original"):
            audio.render_plan(type("Args",(),dict(plan=plan,coverage_source=self.targets))())


    def test_unavailable_keeps_original_and_context(self):
        self.make("待って","待って",flag="prefix suspect")
        with patch.object(native,"call_audio",side_effect=OSError("CLI unavailable")):
            rc,entry=self.run_review()
        self.assertEqual((rc,entry["outcome"]),(2,"pending"))
        self.assertTrue(self.actor.is_file() and Path(entry["clip"]).is_file())

    def test_text_only_wrong_model_and_wrong_path_never_count(self):
        wav=str(self.actor)
        init=dict(event="init",conversation_id="a",init=dict(model=native.MODEL,cwd=str(self.root)))
        done=dict(event="result",result=dict(status="SUCCESS",conversation_id="a",response='{"heard":"x"}'))
        tool=dict(event="step_update",step_update=dict(conversation_id="a",step_type="tool",state="DONE",
                  tool_name="read_file",tool_info=dict(parameters=dict(Path=wav))))
        def parse(events):
            return native.read_receipt("\n".join(json.dumps(e) for e in events),wav)
        with self.assertRaisesRegex(ValueError,"missing exact"):
            parse([init,done])
        self.assertEqual(parse([init,tool,done])["model"],native.MODEL)
        init["init"]["model"]="other"
        with self.assertRaisesRegex(ValueError,"missing exact"):
            parse([init,tool,done])
        init["init"]["model"]=native.MODEL
        tool["step_update"]["tool_info"]["parameters"]["Path"]="different.wav"
        with self.assertRaisesRegex(ValueError,"unexpected"):
            parse([init,tool,done])
