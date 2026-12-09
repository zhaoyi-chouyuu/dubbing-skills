"""Annotate source cues in any language with active duration and median pYIN pitch."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from srt_utils import cli, discover, media_args, read_srt, write_bytes, write_json

RATE = 16000
HOP = 160  # 10 ms


def ffmpeg_path():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("MP4 audio needs ffmpeg on PATH or imageio-ffmpeg") from exc


def load_audio(path):
    try:
        import numpy as np
        import librosa
        # Force the lazy import here so a broken pYIN installation has a useful error.
        from librosa import pyin
    except Exception as exc:
        raise RuntimeError(f"Audio measurement requires working numpy and librosa.pyin: {exc}") from exc
    if path.suffix.lower() == ".wav":
        try:
            import soundfile as sf
            data, rate = sf.read(path, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if rate != RATE:
                mono = librosa.resample(mono, orig_sr=rate, target_sr=RATE)
            return mono
        except Exception as exc:
            raise RuntimeError(f"Cannot read/resample WAV {path} (soundfile/librosa): {exc}") from exc
    proc = subprocess.run([ffmpeg_path(), "-nostdin", "-v", "error", "-i", str(path),
                           "-map", "0:a:0?", "-vn", "-ac", "1", "-ar", str(RATE),
                           "-f", "f32le", "pipe:1"], capture_output=True)
    if proc.returncode:
        message = proc.stderr.decode(errors="replace").strip()
        if "does not contain any stream" in message or "does not contain any audio" in message:
            print(f"{path}: no audio stream, using text-only hints", file=sys.stderr)
            return None
        raise RuntimeError(f"FFmpeg could not decode {path}: {message}")
    return np.frombuffer(proc.stdout, dtype="<f4")


def measure(segment):
    import numpy as np
    import librosa

    if not len(segment):
        return None, None
    padded = np.pad(segment, (0, (-len(segment)) % HOP))
    rms = np.sqrt(np.mean(padded.reshape(-1, HOP) ** 2, axis=1))
    gate = max(0.003, float(rms.max()) * 0.04)
    active = rms >= gate
    lengths = np.minimum(HOP, len(segment) - np.arange(len(rms)) * HOP)
    active_ms = round(float(lengths[active].sum()) * 1000 / RATE)
    if active_ms < 50:
        return active_ms, None
    f0, voiced, _ = librosa.pyin(segment, fmin=75, fmax=360, sr=RATE,
                                 frame_length=1024, hop_length=HOP)
    n = min(len(f0), len(active))
    good = f0[:n][active[:n] & voiced[:n] & np.isfinite(f0[:n])]
    return active_ms, round(float(np.median(good)), 1) if len(good) >= 3 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    media_args(parser)
    parser.add_argument("--out", required=True, type=Path, help="Per-cue JSON")
    parser.add_argument("--annotated", required=True, type=Path, help="UTF-8 prompt-ready source text")
    args = parser.parse_args()
    if args.out.resolve() == args.annotated.resolve():
        parser.error("--out and --annotated need separate files")
    subtitles = discover(args.src, ".srt")
    vocals = discover(args.vocals, ".wav", required=False)
    videos = discover(args.video, ".mp4", required=False)
    rows, lines = [], []
    if vocals or videos:
        print("CPU audio processing: librosa.pyin has no GPU backend.", file=sys.stderr)
    for ep, path in subtitles.items():
        source = vocals.get(ep) or videos.get(ep)
        audio = load_audio(source) if source else None
        prev_end = None
        for cue in read_srt(path):
            gap = None if prev_end is None else cue.start - prev_end
            cut = gap is not None and gap >= 1500
            active, f0 = None, None
            if audio is not None:
                active, f0 = measure(audio[cue.start * RATE // 1000:cue.end * RATE // 1000])
            band = "NA" if f0 is None else "M" if f0 < 155 else "F" if f0 > 185 else "MID"
            rows.append(dict(ep=ep, idx=cue.index, timestamp=cue.timestamp, src=cue.text,
                             srt_dur_ms=cue.duration, voc_dur_ms=active, f0_hz=f0, band=band,
                             gap_before_ms=gap, cut=cut, source=str(source) if audio is not None else None))
            pitch = f"{band}:{f0:g}Hz" if f0 is not None else "NA"
            voice = f"{active}ms" if active is not None else "NA"
            lines.append(f"[{ep:04d}-{cue.index} | {cue.duration}ms | {voice} | {pitch} | "
                         f"{'CUT' if cut else '-'}] {' '.join(cue.lines)}")
            prev_end = cue.end
    write_json(args.out, {"cues": rows})
    write_bytes(args.annotated, ("\n".join(lines) + "\n").encode())
    print(f"{len(rows)} cues, {sum(r['f0_hz'] is not None for r in rows)} with measurable pitch")


if __name__ == "__main__":
    cli(main)
