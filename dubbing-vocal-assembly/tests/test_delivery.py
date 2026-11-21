"""End-to-end WAV regressions. Listening marks in these fixtures are synthetic ground truth."""
import contextlib
import csv
import io
import json
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import assemble_stems as a
import assembly_delivery as d
import native_audio_review as native
from whisper_fixtures import write_test_observations


class DeliveryTest(unittest.TestCase):
    rate = 48000

    def setUp(self):
        self.dir = Path.cwd() / ("assembly_test_" + uuid.uuid4().hex)
        self.dir.mkdir()
        self.addCleanup(shutil.rmtree, self.dir)
        self.script = self.dir / "script.tsv"
        self.notes = self.dir / "notes.tsv"
        self.targets = self.dir / "targets.tsv"
        self.source = self.dir / "actor.wav"
        self.plan = self.dir / "plan.tsv"
        self.output = self.dir / "mix.wav"
        self.qc = Path(str(self.output) + ".qc.json")
        self.form = self.dir / "listened.tsv"
        self.report = self.dir / "release.json"
        self.original = self.dir / "original.wav"
        self.signal = np.zeros(self.rate * 4)
        rng = np.random.default_rng(84)
        self.signal[14400:24000] = rng.uniform(-.08, .08, 9600)
        # 40 ms reaction followed by silence; its first 20 ms are very quiet.
        self.signal[40800:42720] = rng.uniform(-.004, .004, 1920)
        self.signal[41760:42720] *= 8
        sf.write(self.source, self.signal, self.rate, subtype="PCM_24")
        reference = np.zeros(self.rate)
        reference[26400:28320] = self.signal[40800:42720]
        sf.write(self.original, reference, self.rate)
        d.write_table(self.script, [dict(cue_id="L1", role="A", start="0", end=".20", text="test")])

    def cli(self, *cmd):
        args = a.build_parser().parse_args([str(c) for c in cmd])
        with contextlib.redirect_stdout(io.StringIO()):
            return args.func(args)

    def prepare(self, group=False, original=True, reaction_start=".55", other_role=False):
        rows = []
        for key, kind in [("L1", "dialogue"), ("R1", "reaction")]:
            rows.append(dict(cue_id=key, role="B" if other_role and key=="R1" else "A",
                             kind=kind, text="sigh", original_start=reaction_start,
                             original_end=str(float(reaction_start)+.04), reviewed_by="fixture",
                             reference_evidence="reference reaction", reaction_ids="R1" if key=="L1" else "",
                             semantic_unit="unit" if group else ""))
        d.write_table(self.notes, rows)
        cmd = ["prepare-targets", "--script", self.script, "--annotations", self.notes, "--episode", "01",
               "--output", self.targets]
        if original:
            cmd.extend(["--original", self.original])
        return self.cli(*cmd)

    def source_review(self, sources=None):
        observations = self.dir / "observations.tsv"
        sources = sources or [self.source, self.source]
        write_test_observations(observations, [dict(cue_id=key, source_path=str(path), source_start=start,
                     source_end=end, raw_asr=raw) for key,path,start,end,raw in
                     zip(("L1","R1"),sources,(".30",".85"),(".50",".89"),("test",""))])
        blind = {"heard":"[breath]", "sounds":"brief sigh", "clear":True, "reaction":"nonverbal"}
        comparison = {"outcome":"reaction_confirmed", "reason":"fixture has the marked sigh"}
        receipts = [dict(model=native.MODEL, effort="low", native_read=dict(tool="read_file", state="DONE",
                    path="context.wav"), conversation_id=f"fixture{i}", result=r) for i,r in enumerate((blind,comparison))]
        with patch.object(native, "call_audio", side_effect=receipts):
            self.assertEqual(self.cli("review-source-audio","--observations",observations,"--targets",self.targets,
                             "--out-dir",self.dir/"review"),0)
        return self.dir / "review" / "source-review.json"

    def render(self, group=False):
        review = self.source_review()
        matches = self.dir / "matches.tsv"
        cmd = ["match-template", "--cue-tsv", self.targets, "--output", matches]
        flags = ["--group-semantic-units"] if group else []
        self.cli(*cmd, *flags)
        rows = d.read_table(matches)
        for row in rows:
            x, y = {"L1": (".30", ".50"), "R1": (".85", ".89"), "L1,R1": (".30", ".89")}[row["cue_id"]]
            row.update(status="accepted", source_active_start=x, source_active_end=y,
                       reviewed_by="fixture", source_transcript="test audio", match_method="manual_review",
                       match_confidence="1", source_evidence="synthetic source",
                       content_start_evidence="known source head", content_end_evidence="known source tail",
                       asr_alignment_evidence="synthetic ASR fixture", waveform_evidence="known waveform boundaries")
        matches.unlink()
        d.write_table(matches, rows)
        self.assertEqual(self.cli("plan-reel", "--audio", self.source, "--cue-tsv", self.targets,
                                  "--source-match-tsv", matches, "--native-review", review, "--plan", self.plan, *flags), 0)
        self.cli("render-plan", "--plan", self.plan, "--coverage-source", self.targets, "--output", self.output,
                 "--episode-duration", "1")
        self.assertEqual(json.loads(self.qc.read_text(encoding="utf8"))["status"], "pending_output_review")

    def listen(self):
        self.cli("output-review-template", "--qc", self.qc, "--targets", self.targets, "--output", self.form)
        rows = d.read_table(self.form)
        for row, marks in zip(rows, [(".30", ".50", "0", ".20"), (".85", ".89", ".55", ".59")]):
            row.update(zip(("source_start","source_end","heard_start","heard_end"), marks))
            row.update(heard_head="fixture head", heard_tail="fixture tail", reaction_check="known fixture events",
                       reviewed_by="fixture only", verdict="pass")
        self.form.unlink()
        d.write_table(self.form, rows)

    def verify(self):
        rc = self.cli("verify-output", "--qc", self.qc, "--targets", self.targets, "--review", self.form,
                      "--episode-duration", "1", "--report", self.report)
        return rc, json.loads(self.report.read_text(encoding="utf8"))

    def test_actual_wav_starts_at_zero_and_reaction_hits_original(self):
        self.prepare()
        self.render()
        self.listen()
        rc, report = self.verify()
        self.assertEqual(rc, 0, report)
        self.assertEqual([c["measured_output_voice_start"] for c in report["cues"]], [0, .55])
        self.assertEqual(report["cues"][1]["measured_output_voice_end"], .59)
        rows = d.read_table(self.form)[:1]
        self.form.unlink()
        d.write_table(self.form, rows)
        self.assertEqual(self.verify()[1]["status"], "not_ready")

    def test_grouped_reaction_requires_its_own_measurement(self):
        self.prepare(True)
        self.render(True)
        self.listen()
        rc, report = self.verify()
        self.assertEqual(rc, 0, report)
        self.assertEqual(len(report["cues"]), 2)

    def test_changed_wav_and_cut_reaction_fail(self):
        self.prepare()
        self.render()
        self.listen()
        samples, rate = sf.read(self.output, always_2d=True)
        samples[round(.55*rate):round(.57*rate)] = 0
        sf.write(self.output, samples, rate, subtype="PCM_24")
        self.assertIn("hash", self.verify()[1]["error"])
        # Simulate a faulty renderer with a matching receipt. The waveform, not the hash, must reject it.
        q = json.loads(self.qc.read_text(encoding="utf8"))
        q["output_sha256"] = a.sha256_file(self.output)
        self.qc.write_text(json.dumps(q), encoding="utf8")
        self.form.unlink()
        self.listen()
        self.assertIn("actual WAV differs", self.verify()[1]["error"])

    def test_missing_original(self):
        with self.assertRaisesRegex(ValueError, "needs original"):
            self.prepare(original=False)

    def test_original_video_is_decoded_at_reaction(self):
        video = self.dir / "episode.mp4"
        subprocess.run([a.find_ffmpeg(None), "-v", "error", "-f", "lavfi", "-i",
                        "color=size=64x64:rate=25:duration=1", "-i", str(self.original),
                        "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(video)], check=True)
        self.original = video
        self.prepare()
        self.assertEqual(d.read_table(self.targets)[1]["original_sha256"], a.sha256_file(video))
        with self.assertRaisesRegex(ValueError, "no readable"):
            d.reference_at(video, 20, a.find_ffmpeg(None))

    def test_wrong_internal_anchor_cannot_pass(self):
        self.prepare(True, reaction_start=".57")
        self.render(True)
        self.listen()
        self.assertIn("measured onset", self.verify()[1]["error"])

    def test_separate_role_tracks_are_measured_during_overlap(self):
        self.prepare(reaction_start=".12", other_role=True)
        targets = d.read_table(self.targets)
        # Original-authorised entrance during another role's line. Keep the
        # actors on separate sources, as in the real production workflow.
        paths = []
        for number, (lo, hi) in enumerate([(14400,24000),(40800,42720)]):
            actor = self.dir / f"actor{number}.wav"
            samples = np.zeros_like(self.signal)
            samples[lo:hi] = self.signal[lo:hi]
            sf.write(actor, samples, self.rate, subtype="PCM_24")
            paths.append(actor)
        rows = []
        for t, actor, lo, hi in zip(targets, paths, [.3,.85], [.5,.89]):
            rows.append(dict(cue_id=t["cue_id"], role=t["role"], source_path=str(actor),
                             status="planned", target_start=t["start"], target_end=t["end"],
                             source_cut_start=lo-.1, source_cut_end=hi+.1, source_active_start=lo,
                             source_active_end=hi, hard_sync=t["hard_sync"],
                             timing_policy="normal_push" if not rows else "intentional_overlap",
                             overlap_evidence="fixture original simultaneous performance", reviewed_by="fixture",
                             source_transcript="fixture", source_match_method="manual_review",
                             source_match_confidence=".99", source_evidence="fixture", content_start_evidence="fixture head",
                             content_end_evidence="fixture tail", asr_alignment_evidence="fixture trace",
                             waveform_evidence="fixture source waveform"))
        review = self.source_review(paths)
        for row in rows:
            row.update(native_review=str(review), native_review_sha256=a.sha256_file(review))
        d.write_table(self.plan, rows)
        self.cli("render-plan","--plan",self.plan,"--coverage-source",self.targets,"--output",self.output,
                 "--episode-duration","1")
        self.listen()
        listened = d.read_table(self.form)
        self.assertNotEqual(listened[0]["track"], listened[1]["track"])
        listened[1].update(heard_start=".12", heard_end=".16")
        self.form.unlink()
        d.write_table(self.form,listened)
        rc, report = self.verify()
        self.assertEqual(rc, 0, report)
        self.assertEqual(len(report["tracks"]), 2)

    def test_unassigned_short_weak_and_remote_sound(self):
        src = str(self.source)
        row = dict(cue_id="L1", source_path=src, source_active_start=".30", source_active_end=".50")
        for x,y,amplitude in [(40800,42720,.05),(40800,50400,.003),(40800,42720,.00025),(153600,155520,.04)]:
            samples = np.zeros((self.rate*4,2))
            samples[x:y] = amplitude
            result = a.audit_unassigned_source_activity([row], {src:samples}, self.rate)
            self.assertEqual(result["status"], "needs_review")

    def test_cut_through_quiet_voice_fails(self):
        samples = np.zeros((self.rate,2))
        samples[9600:20000] = .003
        samples[20000:28000] = .08
        result = a.inspect_source_boundaries(samples,self.rate,"L1",.30,.42,.59,.70,40,-60,12,80)
        self.assertEqual(result["status"], "unsafe")
