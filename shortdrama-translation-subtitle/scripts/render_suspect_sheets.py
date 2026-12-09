"""Render 3x3 contact sheets for flagged speaker cues and optional three-frame strips."""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import re
import sys

from srt_utils import cli, discover, read_json, write_json


def font_file(requested, text, japanese=False):
    if requested:
        return requested
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = ["meiryo.ttc", "YuGothM.ttc", "msyh.ttc", "malgun.ttf"]
    if not japanese:
        if re.search(r"[\uac00-\ud7a3]", text):
            names.insert(0, "malgun.ttf")
        elif re.search(r"[\u3040-\u30ff]", text):
            names.insert(0, "NotoSansJP-VF.ttf")
        elif re.search(r"[\u4e00-\u9fff]", text):
            names.insert(0, "msyh.ttc")
        elif re.search(r"[\u0e00-\u0e7f]", text):
            names.insert(0, "LeelawUI.ttf")
        elif re.search(r"[\u0900-\u097f]", text):
            names.insert(0, "Nirmala.ttc")
        else:
            names.insert(0, "segoeui.ttf")
    candidates = [windows_fonts / name for name in names + ["NotoSansCJK-Regular.ttc"]]
    candidates.extend([Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                       Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")])
    for p in candidates:
        if p.is_file():
            return p
    raise ValueError("Supply --font with a CJK TrueType/OpenType font covering the source and Japanese")


def open_video(cv2, path):
    try:
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
    except (cv2.error, AttributeError):
        cap = None
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        cap = cv2.VideoCapture(str(path))
    if cap.isOpened() and not cap.get(getattr(cv2, "CAP_PROP_HW_ACCELERATION", 50)):
        print(f"{path.name}: CPU decode (backend selected no hardware acceleration)", file=sys.stderr)
    return cap


def caption(draw, row, src, src_font, jp_font, width):
    f0 = row["f0_hz"]
    pitch = f"{f0:g} Hz" if f0 is not None else "N/A"
    lines = [(f"{row['ep']:04d}-{row['idx']}  |  pYIN {pitch}", jp_font), (row["timestamp"], jp_font)]
    for label, text, font in (("SRC", src, src_font), ("JP", row["jpn"], jp_font)):
        line = ""
        for ch in f"{label}  " + text.replace("\n", " / "):
            if line and draw.textlength(line + ch, font=font) > width - 16:
                lines.append((line, font))
                line = ""
            line += ch
        lines.append((line, font))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path, help="Speaker audit JSON")
    parser.add_argument("--video", type=Path, help="MP4 directory or file")
    parser.add_argument("--out", required=True, type=Path, help="Output directory with review manifest")
    parser.add_argument("--font", type=Path, help="Font supporting the source text and Japanese")
    parser.add_argument("--strips", action="store_true", help="Add 15/50/85 percent strips for all review cues")
    parser.add_argument("--strip", action="append", default=[], metavar="EP-IDX",
                        help="Add a strip for one review cue, e.g. 1-7 (repeatable)")
    args = parser.parse_args()
    rows = [r for r in read_json(args.audit)["suspects"] if r["review"]]
    videos = discover(args.video, ".mp4", required=False)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"sheets": [], "strips": [], "unresolved": []}
    wanted = set(args.strip)
    available = {f"{r['ep']}-{int(r['idx'])}" for r in rows}
    if wanted - available:
        parser.error(f"--strip requires a flagged review cue: {sorted(wanted - available)}")
    if any(r["ep"] in videos for r in rows):
        try:
            import cv2
            from PIL import Image, ImageDraw, ImageFont, ImageOps
        except ImportError as exc:
            raise RuntimeError("Frame rendering needs opencv-python and Pillow") from exc
        @lru_cache(maxsize=16)
        def load_font(path):
            return ImageFont.truetype(str(path), 17)

        jp_font = load_font(font_file(args.font, "", japanese=True))
    width, height = 400, 340
    tiles = []

    def save_page():
        tile_h = max(tile.height for _, tile in tiles)
        sheet = Image.new("RGB", (width * 3, tile_h * 3), "#10151b")
        for n, (_, tile) in enumerate(tiles):
            sheet.paste(tile, ((n % 3) * width, (n // 3) * tile_h))
        filename = f"sheet-{len(manifest['sheets']) + 1:03d}.jpg"
        sheet.save(args.out / filename, quality=92)
        manifest["sheets"].append(dict(file=filename, cues=[key for key, _ in tiles]))
        tiles.clear()

    cap, current = None, None
    try:
        for row in rows:
            ep = row["ep"]
            key = f"{ep}-{int(row['idx'])}"
            if ep not in videos:
                manifest["unresolved"].append(dict(cue=key, reason="no matched video"))
                continue
            if current != ep:
                if cap is not None:
                    cap.release()
                cap, current = open_video(cv2, videos[ep]), ep
            if not cap.isOpened():
                manifest["unresolved"].append(dict(cue=key, reason="video open failed"))
                continue
            strip = args.strips or key in wanted
            frames = {}
            for fraction in ((0.15, 0.5, 0.85) if strip else (0.5,)):
                t = row["start_ms"] + fraction * (row["end_ms"] - row["start_ms"])
                if not cap.set(cv2.CAP_PROP_POS_MSEC, t):
                    continue
                ok, bgr = cap.read()
                if ok:
                    frames[fraction] = ImageOps.pad(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
                                                     (width, height), color="#10151b")
            if 0.5 not in frames:
                manifest["unresolved"].append(dict(cue=key, reason="midpoint frame unavailable"))
                continue
            src = row.get("src", row.get("eng", ""))
            src_font = load_font(font_file(args.font, src))
            lines = caption(ImageDraw.Draw(frames[0.5]), row, src, src_font, jp_font, width)
            header = 12 + 24 * len(lines)
            tile = Image.new("RGB", (width, height + header), "#19242e")
            draw = ImageDraw.Draw(tile)
            for n, (line, font) in enumerate(lines):
                draw.text((8, 4 + 24 * n), line, font=font, fill="white")
            tile.paste(frames[0.5], (0, header))
            tiles.append((key, tile))
            if strip and len(frames) == 3:
                film = Image.new("RGB", (width * 3, header + height + 26), "#19242e")
                film.paste(tile.crop((0, 0, width, header)), (0, 0))
                for n, (fraction, frame) in enumerate(frames.items()):
                    film.paste(frame, (width * n, header))
                    ImageDraw.Draw(film).text((width * n + 8, header + height), f"{fraction:.0%}",
                                              font=jp_font, fill="white")
                filename = f"strip-{key}.jpg"
                film.save(args.out / filename, quality=92)
                manifest["strips"].append(dict(file=filename, cue=key))
            elif strip:
                manifest["unresolved"].append(dict(cue=key, reason="incomplete three-frame strip"))
            if len(tiles) == 9:
                save_page()
        if tiles:
            save_page()
    finally:
        if cap is not None:
            cap.release()
    write_json(args.out / "manifest.json", manifest)
    print(f"{len(manifest['sheets'])} sheets, {len(manifest['strips'])} strips, "
          f"{len(manifest['unresolved'])} missing evidence")


if __name__ == "__main__":
    cli(main)
