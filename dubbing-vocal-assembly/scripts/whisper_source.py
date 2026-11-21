"""Offline Whisper large-v3-turbo ASR on complete actor recordings, followed by source-span lookup."""
import csv
import json
import os
from pathlib import Path

from native_audio_review import digest, read_manifest, require, save, table, unique

MODEL = "whisper-large-v3-turbo"
REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
SNAPSHOT = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
WEIGHTS = "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
SCHEMA = 1


def model_dir(explicit=None):
    default_hub = Path("E:/AI_Models/huggingface/hub") if os.name == "nt" else Path("/mnt/e/AI_Models/huggingface/hub")
    root = Path(os.environ.get("HF_HUB_CACHE", default_hub))
    where = Path(explicit or os.environ.get("DUBBING_WHISPER_TURBO_DIR") or
                 (root / ("models--"+REPO.replace("/", "--")) / "snapshots" / SNAPSHOT))
    require((where / "model.bin").is_file(), f"large-v3-turbo weights missing: {where}")
    require(digest(where / "model.bin") == WEIGHTS, "unexpected weights: expected installed large-v3-turbo conversion")
    return str(where)


def run_asr(source, weights):
    import ctranslate2
    from faster_whisper import WhisperModel

    def decode(device, compute_type):
        engine = WhisperModel(weights, device=device, compute_type=compute_type, local_files_only=True)
        segments, _ = engine.transcribe(str(source), language="ja", task="transcribe", word_timestamps=True,
                                        vad_filter=False, condition_on_previous_text=False, temperature=0.0)
        return [dict(start=s.start, end=s.end, text=s.text, words=[
            dict(start=w.start, end=w.end, word=w.word, probability=w.probability) for w in s.words or []
        ]) for s in segments]

    if ctranslate2.get_cuda_device_count():
        try:
            return decode("cuda", "float16"), "cuda", ""
        except RuntimeError as exc:
            if not any(s in str(exc).lower() for s in ("out of memory", "cublas_status_alloc_failed")):
                raise
            reason = "insufficient CUDA memory"
    else:
        reason = "CUDA unavailable"
    return decode("cpu", "int8"), "cpu", reason


def project(segments, start, end):
    pieces, flags = [], set()
    for seg in segments:
        if seg["end"] <= start or seg["start"] >= end:
            continue
        if not seg["words"]:
            if seg["text"].strip():
                flags.add("segment has no reliable word times")
            continue
        for word in seg["words"]:
            lo, hi = word["start"], word["end"]
            if hi < start or lo > end:
                continue
            if lo < start - .025 or hi > end + .025:
                flags.add("ASR word crosses event boundary")
            if start <= (lo + hi)/2 < end:
                pieces.append(word["word"])
                if word["probability"] < .55:
                    flags.add("low-confidence word")
    return "".join(pieces).strip(), "; ".join(sorted(flags))


def validate_cache(data, source_sha):
    require(data.get("model") == MODEL and data.get("weights_sha256") == WEIGHTS and data.get("schema") == SCHEMA
            and data.get("language") == "ja" and data["source_sha256"] == source_sha,
            "ASR cache is not Japanese Whisper large-v3-turbo for this source")


def verify_observation(row, source, start, end, base):
    cache = (Path(base) / row.get("asr_cache", "")).resolve()
    require(row.get("asr_model") == MODEL and cache.is_file(), "missing Whisper large-v3-turbo ASR provenance")
    fingerprint = digest(cache)
    require(fingerprint == row.get("asr_cache_sha256"), "ASR cache changed")
    data = read_manifest(str(cache), fingerprint)
    validate_cache(data, digest(source))
    raw, risk = project(data["segments"], start, end)
    require(raw == row["raw_asr"].strip(), "raw ASR was edited or attached to the wrong span")
    return cache, risk


def transcribe(args):
    import assemble_stems as audio
    source = Path(args.audio).resolve()
    out = Path(args.cache_dir).resolve()
    require(bool(args.spans) == bool(args.observations), "supply --spans and --observations together")
    out.mkdir(parents=True, exist_ok=True)
    source_hash = digest(source)
    cache = out / f"{source_hash}.{MODEL}.ja.v{SCHEMA}.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        validate_cache(data, source_hash)
    else:
        segments, device, reason = run_asr(source, model_dir(args.model_dir))
        data = dict(schema=SCHEMA, model=MODEL, language="ja", repo=REPO, revision=SNAPSHOT, weights_sha256=WEIGHTS,
                    source_sha256=source_hash, device=device, cpu_reason=reason, segments=segments)
        save(cache, data)
    if args.spans:
        import soundfile as sf
        duration = sf.info(source).duration
        spans = unique(table(args.spans))
        require(spans, "empty span list")
        dest = Path(args.observations).resolve()
        result = []
        fingerprint = digest(cache)
        for key, span in spans.items():
            start,end = (audio.parse_timecode(span[k]) for k in ("source_start", "source_end"))
            if span.get("source_path"):
                require((Path(args.spans).resolve().parent / span["source_path"]).resolve() == source, "span source disagrees")
            require(0 <= start < end <= duration+.000001, f"{key}: invalid actor range")
            raw, risk = project(data["segments"], start, end)
            result.append(dict(cue_id=key,source_path=str(source),source_start=start,source_end=end,
                               raw_asr=raw,review_reason=span.get("review_reason",""),asr_flags=risk,
                               asr_model=MODEL,asr_cache=str(cache),asr_cache_sha256=fingerprint))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x",newline="",encoding="utf-8-sig") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(result[0]),delimiter="\t")
            writer.writeheader()
            writer.writerows(result)
    print(json.dumps(dict(asr_cache=str(cache), model=MODEL, device=data["device"], cpu_reason=data["cpu_reason"])))
    return 0


def add_command(sub):
    cmd = sub.add_parser("transcribe-source", help="run or reuse Japanese Whisper large-v3-turbo ASR on the complete actor stem")
    cmd.add_argument("--audio", required=True)
    cmd.add_argument("--cache-dir", required=True)
    cmd.add_argument("--model-dir")
    cmd.add_argument("--spans")
    cmd.add_argument("--observations")
    cmd.set_defaults(func=transcribe)
