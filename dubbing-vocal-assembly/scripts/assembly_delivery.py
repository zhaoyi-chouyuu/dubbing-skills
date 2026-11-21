"""Target inventory and independent, sample-level checks of rendered dialogue."""
import csv
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import assemble_stems as audio


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def checked_file(path, digest):
    path = Path(path).resolve()
    require(audio.sha256_file(path) == digest, f"file changed or evidence hash is missing: {path}")
    return path


def unique(rows, key):
    result = {}
    for row in rows:
        name = row[key].strip()
        require(name and name not in result, f"missing or duplicate {key}: {name!r}")
        result[name] = row
    return result


def reference_at(path, start, ffmpeg):
    # A reference timestamp must resolve to an actual frame or audio samples.
    for stream, output_options in (("0:v:0", ["-frames:v", "1", "-vf", "scale=32:32", "-f", "rawvideo"]),
                                   ("0:a:0", ["-t", "0.025", "-ac", "1", "-ar", "8000", "-f", "s16le"])):
        proc = subprocess.run([ffmpeg, "-v", "error", "-ss", str(start), "-i", str(path),
                               "-map", stream, *output_options, "-"], capture_output=True)
        if not proc.returncode and proc.stdout:
            return
    raise ValueError(f"original media has no readable frame/audio at {start}s")


def prepare_targets(args):
    script = Path(args.script).resolve()
    notes = Path(args.annotations).resolve()
    base = unique(audio.parse_coverage_source(script), "cue_id")
    events = unique(read_table(notes), "cue_id")
    require(base.keys() <= events.keys(), f"missing original cues: {sorted(base.keys() - events.keys())}")
    # An explicit per-line inventory also covers reactions embedded in speech
    # or between two cues. A quiet ASR result cannot fill this field.
    referenced = []
    for key, cue in base.items():
        note = events[key]
        children = note.get("reaction_ids", "").strip()
        require(children, f"{key}: inventory untimed reactions, or enter '-' after review")
        if children != "-":
            referenced.extend(audio.expand_cue_ids(children))
        plain = re.sub(r"[\s。.、,!！?？…「」()（）\[\]]", "", cue["text"])
        if re.fullmatch(r"(?:ため息|溜息|溜め息|叹气|嘆息|息をのむ|[あえおはうんっぁぇぉッー]{1,5})", plain):
            require(note.get("kind") == "reaction", f"{key}: classify this standalone reaction as reaction")
    require(len(referenced) == len(set(referenced)) and set(referenced) == events.keys() - base.keys(),
            "each untimed reaction must be inventoried once under its nearest script cue")
    original = Path(args.original).resolve() if args.original else None
    original_hash = audio.sha256_file(original) if original else ""
    script_hash = audio.sha256_file(script)
    notes_hash = audio.sha256_file(notes)
    rows = []
    for key, row in events.items():
        require(audio.expand_cue_ids(key) == [key], f"cue ID cannot describe a list or range: {key}")
        role = row["role"].strip()
        kind = row["kind"].strip()
        require(role and row["reviewed_by"].strip() and kind in {"dialogue", "reaction"}, f"{key}: classify and review the event")
        evidence = row.get("reference_evidence", "").strip()
        if key in base:
            cue = base[key]
            start, end, text = cue["start"], cue["end"], cue["text"]
            require(not cue.get("role") or cue["role"] == role, f"{key}: script role mismatch")
            origin = "script"
        else:
            require(kind == "reaction" and original and evidence, f"{key}: untimed reaction needs original-media evidence")
            start = audio.parse_timecode(row.get("original_start"))
            end = audio.parse_timecode(row.get("original_end"))
            text = row["text"].strip()
            require(text and end > start, f"{key}: incomplete original-media interval")
            reference_at(original, start, audio.find_ffmpeg(args.ffmpeg))
            reference_at(original, max(start, end - .001), audio.find_ffmpeg(args.ffmpeg))
            origin = "original"
        rows.append(dict(cue_id=key, episode=args.episode, role=role, start=start, end=end, text=text,
                         kind=kind, hard_sync=str(kind == "reaction").lower(), anchor=origin,
                         semantic_unit=row.get("semantic_unit", "").strip(), reference_evidence=evidence,
                         reaction_ids=row.get("reaction_ids", ""),
                         reviewed_by=row["reviewed_by"].strip(), script_path=str(script), script_sha256=script_hash,
                         annotations_path=str(notes), annotations_sha256=notes_hash,
                         original_path=str(original or ""), original_sha256=original_hash))
    write_table(args.output, sorted(rows, key=lambda r: r["start"]))
    return 0


def materials(qc_path, targets):
    qc = json.loads(Path(qc_path).read_text(encoding="utf-8-sig"))
    require(qc.get("mode") == "render-plan" and qc.get("status") == "pending_output_review",
            "use the pending render-plan QC from this version")
    wav = checked_file(qc["output"], qc["output_sha256"])
    plan = read_table(checked_file(qc["plan"], qc["plan_sha256"]))
    checked_file(targets, qc["coverage_gate"]["source_sha256"])
    events = unique(read_table(targets), "cue_id")
    first = next(iter(events.values()))
    base = unique(audio.parse_coverage_source(checked_file(first["script_path"], first["script_sha256"])), "cue_id")
    notes = unique(read_table(checked_file(first["annotations_path"], first["annotations_sha256"])), "cue_id")
    require(notes.keys() == events.keys(), "target inventory differs from reviewed annotations")
    require(base.keys() <= events.keys(), "target inventory omitted script cues")
    original = first["original_path"]
    if original:
        checked_file(original, first["original_sha256"])
    units = {}
    for row in plan:
        ids = audio.expand_cue_ids(row["cue_id"])
        for key in ids:
            require(key in events and key not in units, f"unknown or repeated cue {key}")
            event = events[key]
            note = notes[key]
            require(event["role"] == note["role"].strip() and event["kind"] == note["kind"].strip(),
                    f"{key}: reviewed classification or role changed")
            require(event["role"] == row["role"], f"{key}: wrong role")
            require(event["kind"] in {"reaction", "dialogue"} and event["reviewed_by"].strip(), f"{key}: unreviewed event")
            if key in base:
                require(event["anchor"] == "script" and event["text"] == base[key]["text"] and
                        abs(float(event["start"]) - base[key]["start"]) < .000001, f"{key}: script anchor changed")
            else:
                require(event["anchor"] == "original" and event["kind"] == "reaction" and original and
                        event["original_path"] == original and event["original_sha256"] == first["original_sha256"] and
                        event["reference_evidence"].strip(), f"{key}: missing original anchor")
                require(float(event["start"]) == audio.parse_timecode(note["original_start"]) and
                        float(event["end"]) == audio.parse_timecode(note["original_end"]) and
                        event["reference_evidence"] == note["reference_evidence"].strip(),
                        f"{key}: reviewed original anchor changed")
            units[key] = row
        require(abs(float(row["target_start"]) - float(events[ids[0]]["start"])) < .000001,
                f"{row['cue_id']}: planned target disagrees with inventory")
    require(units.keys() == events.keys(), "rendered plan does not cover target inventory")
    return qc, wav, events, units


def track_for(role, qc):
    for track in qc["tracks"]:
        if track["kind"] == "role" and track["role"] == role:
            return track
    for track in qc["tracks"]:
        if track["kind"] == "other":
            return track
    require(not qc["tracks"], f"{role}: missing delivery stem")
    return {"path": qc["output"], "sha256": qc["output_sha256"]}


def review_template(args):
    qc, _, events, units = materials(args.qc, args.targets)
    rows = []
    for key, event in events.items():
        unit = units[key]
        solo = len(audio.expand_cue_ids(unit["cue_id"])) == 1
        track = track_for(event["role"], qc)
        rows.append(dict(cue_id=key, role=event["role"], text=event["text"], target_start=event["start"],
                         track=track["path"], wav_sha256=track["sha256"], source_path=unit["source_path"],
                         source_start=unit["source_active_start"] if solo else "",
                         source_end=unit["source_active_end"] if solo else "",
                         heard_start="", heard_end="", heard_head="", heard_tail="",
                         reaction_check="", reviewed_by="", verdict=""))
    write_table(args.output, rows)
    return 0


def match_errors(window, needle):
    """Use CUDA FFT when available; keep the same squared-error metric on CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            try:
                x = torch.as_tensor(window, device="cuda")
                y = torch.as_tensor(needle, device="cuda")
                n = 1 << (len(x) + len(y) - 2).bit_length()
                corr = torch.fft.irfft(torch.fft.rfft(x, n) * torch.fft.rfft(y.flip([0]), n), n)
                sums = torch.cat((x.new_zeros(1), torch.cumsum(x*x, 0)))
                errors = sums[len(y):] - sums[:-len(y)] + y.dot(y) - 2*corr[len(y)-1:len(x)]
                return errors.cpu().numpy(), "cuda"
            except torch.cuda.OutOfMemoryError:
                reason = "CPU: insufficient CUDA memory"
        else:
            reason = "CPU: CUDA unavailable"
    except (ImportError, OSError):
        reason = "CPU: CUDA runtime unavailable"
    from scipy.signal import correlate
    sums = np.r_[0., np.cumsum(window * window)]
    return (sums[len(needle):] - sums[:-len(needle)] + np.dot(needle, needle)
            - 2*correlate(window, needle, mode="valid")), reason


def measure(wave, source, heard_at, rate, gain, lsb):
    """Search the decoded WAV near an independent listening mark, then check both channels."""
    template = source.astype(np.float64) * gain
    count = len(template)
    require(count >= 1, "empty actor source range")
    require(np.isfinite(template).all(), "invalid source samples")
    peak = np.max(np.abs(template), axis=0)
    channel = int(np.argmax(peak))
    edge = max(1, min(count, round(.005 * rate)))
    require(all(np.max(np.abs(part)) > lsb * 4 for part in (template[:edge], template[-edge:])),
            "cannot establish an audible source head/tail; review the source marks")
    radius = round(.080 * rate)
    left = max(0, heard_at - radius)
    right = min(len(wave), heard_at + radius + count)
    window = wave[left:right, channel].astype(np.float64)
    require(len(window) >= count, "source event does not fit in output")
    needle = template[:, channel]
    errors, device = match_errors(window, needle)
    offset = int(np.argmin(errors))
    # No guessed match to a repeated copy of the same performance.
    near = np.flatnonzero(errors <= errors[offset] + count * (lsb * 2) ** 2)
    require(near[-1] - near[0] <= max(1, round(.002 * rate)), "ambiguous repeated/silent waveform match")
    onset = left + offset
    rendered = wave[onset:onset + count]
    require(np.max(np.abs(rendered - template)) <= lsb * 2 + peak.max() * 2e-6,
            "actual WAV differs from the complete source event (missing, clipped, mixed over or wrong take)")
    return onset, onset + count, device


def verify(args, report):
    qc, wav, events, units = materials(args.qc, args.targets)
    reviews = unique(read_table(args.review), "cue_id")
    require(reviews.keys() == events.keys(), "listen to every cue and every reaction exactly once")
    rate = qc["sample_rate"]
    info = sf.info(wav)
    require(info.format in {"WAV", "WAVEX"} and info.samplerate == rate and info.channels == 2 and
            info.subtype == qc["subtype"], "unexpected output format")
    require(info.frames == round(audio.parse_timecode(args.episode_duration) * rate), "episode length mismatch")
    mix, _ = sf.read(wav, dtype="float32", always_2d=True)
    require(np.max(np.abs(mix)) < 1.0 and np.isfinite(mix).all(), "invalid or clipped mix")
    lsb = 2 ** (1 - int(info.subtype.split("_")[1]))
    waves = {str(wav): mix}
    if qc["tracks"]:
        combined = np.zeros_like(mix, dtype=np.float64)
        for track in qc["tracks"]:
            path = checked_file(track["path"], track["sha256"])
            shape = sf.info(path)
            require((shape.frames, shape.samplerate, shape.subtype, shape.channels) ==
                    (info.frames, rate, info.subtype, info.channels), "incompatible delivery stem")
            samples, _ = sf.read(path, dtype="float32", always_2d=True)
            require(np.max(np.abs(samples)) < 1.0, "clipped delivery stem")
            waves[str(path)] = samples
            combined += samples
        require(np.max(np.abs(combined - mix)) <= lsb * (1 + len(qc["tracks"])) + 1e-6,
                "delivery stems do not reproduce the rendered mix")
    source_cache = {}
    schedule = unique(qc["schedule"], "cue_id")
    from native_audio_review import validate as validate_native
    source_reviews = {}
    for unit in {r["cue_id"]: r for r in units.values()}.values():
        for entry in validate_native(unit, events, qc["coverage_gate"]["source_sha256"]):
            source_reviews[entry["cue_id"]] = entry
    previous_end = None
    tolerance = .002  # residual alignment tolerance, not a scheduling offset
    spans = {}
    for key in sorted(events, key=lambda k: float(events[k]["start"])):
        event, unit, listen = events[key], units[key], reviews[key]
        track = track_for(event["role"], qc)
        require(listen["wav_sha256"] == track["sha256"] and listen["verdict"] == "pass" and
                all(listen[k].strip() for k in ("heard_head", "heard_tail", "reaction_check", "reviewed_by")),
                f"{key}: missing listening or short-reaction review of this WAV")
        source = str(Path(unit["source_path"]).resolve())
        if source not in source_cache:
            checked_file(source, qc["source_sha256"][source])
            source_cache[source] = audio.read_audio(Path(source), rate, audio.find_ffmpeg(args.ffmpeg))
        start, end = (audio.parse_timecode(listen[k]) for k in ("source_start", "source_end"))
        u0, u1 = map(float, (unit["source_active_start"], unit["source_active_end"]))
        require(u0 - .5/rate <= start < end <= u1 + .5/rate, f"{key}: source outside its unit")
        native = source_reviews[key]
        require(abs(start-native["start"]) <= .5/rate and abs(end-native["end"]) <= .5/rate,
                f"{key}: final source interval differs from the reviewed actor event")
        bounds = spans.setdefault(unit["cue_id"], [])
        bounds.append((start, end))
        if len(audio.expand_cue_ids(unit["cue_id"])) == 1:
            require(abs(start-u0) <= .5/rate and abs(end-u1) <= .5/rate, f"{key}: incomplete source")
        heard_start, heard_end = (audio.parse_timecode(listen[k]) for k in ("heard_start", "heard_end"))
        snippet = source_cache[source][round(start*rate):round(end*rate)]
        try:
            i, j, device = measure(waves[track["path"]], snippet, round(heard_start*rate), rate, qc["gain"], lsb)
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
        actual, finish = i/rate, j/rate
        require(max(abs(actual-heard_start), abs(finish-heard_end)) <= .010, f"{key}: listening marks disagree")
        target = float(event["start"])
        group = schedule[unit["cue_id"]]
        eligible = (event["kind"] == "dialogue" and unit.get("hard_sync", "").lower() not in {"true","1","yes"}
                    and group["timing_policy"] == "normal_push" and previous_end is not None)
        allowed = max(target, previous_end + qc["min_gap_ms"]/1000) if eligible else target
        # An internal cue may occur in a continuous performance; its own target still applies.
        if abs(actual-target) <= tolerance:
            allowed = target
        require(abs(actual-allowed) <= tolerance, f"{key}: measured onset {actual:.6f}s vs target {target:.6f}s")
        previous_end = max(previous_end or 0, finish)
        report["cues"].append(dict(cue_id=key, kind=event["kind"], role=event["role"], target_start=target,
                                  native_outcome=native["outcome"], source_discrepancy=native.get("reason", ""),
                                  actor_heard=native.get("heard", ""), actor_reactions=native.get("sounds", ""),
                                  asr_model=native["asr_model"], raw_asr=native["raw_asr"], native_blind_evidence=native.get("blind", ""),
                                  anchor=event["anchor"], reference_evidence=event["reference_evidence"],
                                  measured_output_voice_start=actual, measured_output_voice_end=finish,
                                  delta_ms=(actual-target)*1000, normal_push=allowed>target, device=device,
                                  heard_head=listen["heard_head"], heard_tail=listen["heard_tail"],
                                  reaction_check=listen["reaction_check"], reviewed_by=listen["reviewed_by"], verdict="pass"))
    for unit_id, bounds in spans.items():
        ids = audio.expand_cue_ids(unit_id)
        unit = units[ids[0]]
        require(len(set(bounds)) == len(bounds), f"{unit_id}: multiple events reuse exactly the same source interval")
        require(abs(min(a for a,b in bounds)-float(unit["source_active_start"])) <= .5/rate and
                abs(max(b for a,b in bounds)-float(unit["source_active_end"])) <= .5/rate,
                f"{unit_id}: incomplete coverage of a continuous performance")
        if len(bounds) > 1:
            data = source_cache[str(Path(unit["source_path"]).resolve())]
            covered_until = min(a for a,b in bounds)
            for start, end in sorted(bounds):
                if start > covered_until:
                    gap = data[round(covered_until*rate):round(start*rate)]
                    if len(gap) and audio.detect_energy_regions(gap, rate, -60, 2, 0, 4, 0):
                        raise ValueError(f"{unit_id}: unassigned sound inside the continuous performance")
                covered_until = max(covered_until, end)
    report.update(output_sha256=qc["output_sha256"], targets_sha256=qc["coverage_gate"]["source_sha256"],
                  listen_review_sha256=audio.sha256_file(Path(args.review)), tracks=qc["tracks"])


def verify_output(args):
    report = {"status": "not_ready", "cues": []}
    output = Path(args.report).resolve()
    inputs = [args.qc, args.targets, args.review]
    require(output.suffix == ".json" and output not in [Path(p).resolve() for p in inputs],
            "write the verification report to a separate JSON file")
    try:
        verify(args, report)
        report["status"] = "passed"
    except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError, ImportError, StopIteration) as exc:
        report["error"] = str(exc)
    # Atomic replace prevents a stale pass after an unsuccessful repeat check.
    import tempfile
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, mode="w", encoding="utf-8", delete=False) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        tmp = Path(handle.name)
    tmp.replace(output)
    print(json.dumps({"status": report["status"], "error": report.get("error"), "report": str(output)}, ensure_ascii=False))
    return 0 if report["status"] == "passed" else 2


def add_delivery_commands(sub):
    prep = sub.add_parser("prepare-targets", help="freeze script cues and reviewed untimed original-media reactions")
    for name in ("script", "annotations", "episode", "output"):
        prep.add_argument("--" + name, required=True)
    prep.add_argument("--original")
    prep.add_argument("--ffmpeg")
    prep.set_defaults(func=prepare_targets)
    form = sub.add_parser("output-review-template", help="create per-event listening sheet for actual WAVs")
    final = sub.add_parser("verify-output", help="remeasure actual WAVs against each complete source event")
    for cmd in (form, final):
        cmd.add_argument("--qc", required=True)
        cmd.add_argument("--targets", required=True)
    form.add_argument("--output", required=True)
    form.set_defaults(func=review_template)
    for name in ("review", "episode-duration", "report"):
        final.add_argument("--" + name, required=True)
    final.add_argument("--ffmpeg")
    final.set_defaults(func=verify_output)
