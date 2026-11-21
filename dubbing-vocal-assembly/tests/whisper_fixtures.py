"""Create labeled, synthetic ASR evidence for downstream tests without running a model."""
from pathlib import Path
import assembly_delivery as delivery
import native_audio_review as native
import whisper_source as whisper


def write_test_observations(path, rows):
    by_source = {}
    for row in rows:
        source = (path.parent / row["source_path"]).resolve()
        segments = by_source.setdefault(source, [])
        raw = row["raw_asr"]
        lo, hi = float(row["source_start"]), float(row["source_end"])
        segments.append(dict(start=lo, end=hi, text=raw, words=[
            dict(start=lo,end=hi,word=raw,probability=1.)] if raw else []))
    for i,(source,segments) in enumerate(by_source.items()):
        cache = path.parent / f"test_asr_{i}.json"
        native.save(cache, dict(schema=whisper.SCHEMA, model=whisper.MODEL, language="ja",
                    weights_sha256=whisper.WEIGHTS, source_sha256=native.digest(source), segments=segments))
        for row in rows:
            if (path.parent/row["source_path"]).resolve() == source:
                row.update(asr_model=whisper.MODEL, asr_cache=str(cache), asr_cache_sha256=native.digest(cache))
    delivery.write_table(path, rows)
