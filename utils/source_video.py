"""A real product video (a YouTube link or a local file) as scene media for an ad.

The user gives a link to a video of their product: gameplay, an app
walkthrough, a trailer. This module

    1. downloads it (``fetch_source_video``),
    2. goes through all of it: a motion reading four times a second, its
       hard cuts, its black bars, and timestamped contact sheets that a
       vision model reads to write a timeline of what is on screen when
       (``analyze_source_video`` + agents/source_video_watcher),
    3. picks, for a scene, the liveliest cut-free stretch of the wanted length
       inside the part of the video the planner chose (``best_window``),
    4. cuts that stretch out, cropped to the picture and at the wanted speed
       (``cut_clip``), ready to be played inside the phone frame.

Everything lives in ``<assets>/source/`` with ``source.json`` as its record.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from utils import ad_compositor as compositor

SOURCE_DIR = "source"
RECORD_NAME = "source.json"
PROFILE_FPS = 4            # motion readings per second
CUT_LEVEL = 26.0           # mean frame difference (0-255) that marks a hard cut
STILL_LEVEL = 0.35         # below this the picture is not moving
MIN_SPEED, MAX_SPEED = 0.75, 4.0  # slowest (a shot a little short for its scene) and fastest playback
MAX_SHEET_FRAMES = 72      # frames shown to the vision model
SHEET_COLUMNS, SHEET_ROWS = 4, 3

VIDEO_LINK = re.compile(
    r"https?://(?:www\.|m\.|music\.)?(?:youtube\.com/(?:watch\?[^\s<>\"')\]]*v=|shorts/|live/|embed/)|youtu\.be/)[\w-]{6,}[^\s<>\"')\]]*",
    re.IGNORECASE,
)


def find_video_link(text: str) -> str:
    """The first YouTube link in a piece of text, or ''."""
    match = VIDEO_LINK.search(text or "")
    return match.group(0).rstrip(".,;") if match else ""


def source_dir(assets_dir: str | Path) -> Path:
    return Path(assets_dir) / SOURCE_DIR


def load_record(assets_dir: str | Path) -> Optional[Dict[str, Any]]:
    """The analysed source video of this ad, or None when there is none (or its file is gone)."""
    path = source_dir(assets_dir) / RECORD_NAME
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or not Path(str(record.get("path") or "")).exists():
        return None
    return record


def save_record(assets_dir: str | Path, record: Dict[str, Any]) -> None:
    folder = source_dir(assets_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RECORD_NAME).write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------

def _probe(path: str | Path) -> Dict[str, Any]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height:stream_side_data=rotation:format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        payload = json.loads(out.stdout or "{}")
        stream = (payload.get("streams") or [{}])[0]
        width, height = int(stream.get("width") or 0), int(stream.get("height") or 0)
        rotation = next((abs(int(item.get("rotation") or 0)) for item in stream.get("side_data_list") or [] if "rotation" in item), 0)
        if rotation in (90, 270):
            width, height = height, width
        return {"codec": str(stream.get("codec_name") or ""), "width": width, "height": height, "seconds": float((payload.get("format") or {}).get("duration") or 0.0)}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"codec": "", "width": 0, "height": 0, "seconds": 0.0}


def _download(url: str, folder: Path, max_height: int, max_seconds: float) -> Tuple[Path, Dict[str, Any]]:
    try:
        import yt_dlp
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError("Downloading a video link needs the 'yt-dlp' package (pip install yt-dlp).") from exc

    def too_long(info: Dict[str, Any], *, incomplete: bool = False) -> Optional[str]:
        seconds = info.get("duration")
        if seconds and float(seconds) > max_seconds:
            return f"the video is {float(seconds) / 60:.0f} minutes long; the limit is {max_seconds / 60:.0f} (ad.source_video_max_minutes)"
        return None

    # Picture only: the ad has its own voice and music. H.264 first, it decodes everywhere.
    wanted = (f"bv*[vcodec^=avc1][height<={max_height}]/b[vcodec^=avc1][height<={max_height}]/"
              f"bv*[height<={max_height}]/b[height<={max_height}]/bv*/b")
    options = {
        "format": wanted,
        "outtmpl": str(folder / "download.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "overwrites": True,
        "match_filter": too_long,
        "retries": 3,
    }
    with yt_dlp.YoutubeDL(options) as client:
        info = client.extract_info(url, download=True)
        if info is None:
            raise RuntimeError("the video could not be read")
        if "entries" in info:
            info = next((entry for entry in info["entries"] if entry), None) or {}
        requested = (info.get("requested_downloads") or [{}])[0].get("filepath") or client.prepare_filename(info)
    path = Path(requested)
    if not path.exists():
        found = sorted(folder.glob("download.*"), key=lambda item: item.stat().st_size, reverse=True)
        if not found:
            raise RuntimeError(too_long(info) or "nothing was downloaded")
        path = found[0]
    meta = {
        "title": str(info.get("title") or ""),
        "channel": str(info.get("channel") or info.get("uploader") or ""),
        "description": str(info.get("description") or "")[:600],
    }
    return path, meta


def fetch_source_video(source: str, assets_dir: str | Path, *, max_height: int = 1080, max_minutes: float = 20.0) -> Dict[str, Any]:
    """Bring a video link (or a local video file) into ``<assets>/source/source_video.mp4``.

    Returns the start of its record: where it came from, title, size, length.
    The same link is not downloaded twice.
    """
    folder = source_dir(assets_dir)
    folder.mkdir(parents=True, exist_ok=True)
    existing = load_record(assets_dir)
    if existing is not None and existing.get("origin") == source:
        return existing
    target = folder / "source_video.mp4"
    local = Path(source)
    meta: Dict[str, Any] = {"title": "", "channel": "", "description": ""}
    if not re.match(r"^https?://", source, re.IGNORECASE):
        if not local.is_file() or compositor.media_type(local) != "video":
            raise RuntimeError(f"'{source}' is neither a video link nor a video file")
        fetched = local
        meta["title"] = local.stem
    else:
        fetched, meta = _download(source, folder, max_height, max_minutes * 60.0)
    info = _probe(fetched)
    if info["seconds"] <= 0 or info["width"] <= 0:
        raise RuntimeError("the downloaded file is not a playable video")
    if info["seconds"] > max_minutes * 60.0:
        raise RuntimeError(f"the video is {info['seconds'] / 60:.0f} minutes long; the limit is {max_minutes:.0f} (ad.source_video_max_minutes)")
    if info["codec"] == "h264" and fetched.suffix.lower() == ".mp4":
        if fetched.resolve() != target.resolve():
            shutil.copy2(fetched, target)
    else:
        # One conversion now, so every later step (and OpenCV) can read it.
        result = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(fetched), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(target)],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"the video could not be converted: {result.stderr[-300:]}")
        info = _probe(target)
    if fetched.parent == folder and fetched.resolve() != target.resolve():
        try:
            fetched.unlink()
        except OSError:
            logging.debug("could not remove %s", fetched)
    record = {"origin": source, "path": str(target), **meta, "width": info["width"], "height": info["height"], "seconds": round(info["seconds"], 2)}
    save_record(assets_dir, record)
    return record


# ---------------------------------------------------------------------------
# going through the whole video
# ---------------------------------------------------------------------------

def _raw_frames(path: str, filters: str, width: int, height: int, channels: int) -> np.ndarray:
    pix = "gray" if channels == 1 else "rgb24"
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-an", "-vf", filters, "-pix_fmt", pix, "-f", "rawvideo", "-"],
        capture_output=True, timeout=1800,
    )
    size = width * height * channels
    data = np.frombuffer(out.stdout, dtype=np.uint8)
    count = len(data) // size
    shape = (count, height, width) if channels == 1 else (count, height, width, channels)
    return data[: count * size].reshape(shape)


def motion_profile(path: str) -> List[float]:
    """How much the picture changes, ``PROFILE_FPS`` times a second, over the whole video.

    Entry ``i`` is the change arriving at time ``i / PROFILE_FPS`` (0-255).
    A value above ``CUT_LEVEL`` is a hard cut.
    """
    frames = _raw_frames(path, f"fps={PROFILE_FPS},scale=64:36", 64, 36, 1).astype(np.int16)
    if len(frames) < 2:
        return [0.0] * len(frames)
    change = np.abs(frames[1:] - frames[:-1]).mean(axis=(1, 2))
    return [0.0] + [round(float(value), 2) for value in change]


def content_box(frames: List[Image.Image], width: int, height: int) -> List[int]:
    """The picture inside any black bars, as [x, y, w, h] in source pixels."""
    if not frames:
        return [0, 0, width, height]
    stack = np.stack([np.asarray(frame.convert("L")) for frame in frames]).max(axis=0)
    rows = np.where(stack.max(axis=1) > 24)[0]
    cols = np.where(stack.max(axis=0) > 24)[0]
    if len(rows) == 0 or len(cols) == 0:
        return [0, 0, width, height]
    sx, sy = width / stack.shape[1], height / stack.shape[0]
    x0, x1 = int(cols[0] * sx), int((cols[-1] + 1) * sx)
    y0, y1 = int(rows[0] * sy), int((rows[-1] + 1) * sy)
    w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    if w < width * 0.3 or h < height * 0.3 or (w >= width * 0.97 and h >= height * 0.97):
        return [0, 0, width, height]
    return [x0 // 2 * 2, y0 // 2 * 2, w, h]


def sample_frames(path: str, seconds: float, width: int, height: int, limit: int = MAX_SHEET_FRAMES) -> Tuple[float, List[Image.Image]]:
    """Evenly spaced small frames across the whole video. Returns (seconds between frames, frames)."""
    step = max(1.0, seconds / limit)
    tile_w = 320 if width >= height else 200
    tile_h = max(2, round(tile_w * height / max(1, width) / 2) * 2)
    frames = _raw_frames(path, f"fps=1/{step:.4f},scale={tile_w}:{tile_h}", tile_w, tile_h, 3)
    return step, [Image.fromarray(frame) for frame in frames[:limit]]


def contact_sheets(frames: List[Image.Image], step: float) -> List[Image.Image]:
    """Frames tiled onto sheets, each tile stamped with its time, for a vision model to read."""
    if not frames:
        return []
    tile_w, tile_h = frames[0].size
    columns = SHEET_COLUMNS if tile_w >= tile_h else SHEET_COLUMNS + 2
    per_sheet = columns * SHEET_ROWS
    font = compositor.load_font("ui", 22)
    sheets: List[Image.Image] = []
    for first in range(0, len(frames), per_sheet):
        batch = frames[first:first + per_sheet]
        rows = (len(batch) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for index, frame in enumerate(batch):
            x, y = (index % columns) * tile_w, (index // columns) * tile_h
            sheet.paste(frame, (x, y))
            label = f"{(first + index) * step:.1f}s"
            draw.rectangle((x, y, x + font.getlength(label) + 12, y + 30), fill=(0, 0, 0))
            draw.text((x + 6, y + 2), label, font=font, fill=(255, 235, 60))
        sheets.append(sheet)
    return sheets


def shots_from_profile(profile: List[float], seconds: float, min_seconds: float = 1.0) -> List[Dict[str, Any]]:
    """The video split at its hard cuts, each stretch with its average motion (the no-vision fallback timeline)."""
    cuts = [0.0] + [index / PROFILE_FPS for index, value in enumerate(profile) if value >= CUT_LEVEL] + [seconds]
    shots: List[Dict[str, Any]] = []
    for start, end in zip(cuts, cuts[1:]):
        if end - start < min_seconds:
            continue
        inner = [value for value in profile[int(start * PROFILE_FPS) + 1:int(end * PROFILE_FPS)] if value < CUT_LEVEL]
        motion = float(np.mean(inner)) if inner else 0.0
        shots.append({"start": round(start, 2), "end": round(end, 2), "shows": "", "kind": "unknown", "clean": True, "energy": int(min(5, max(1, round(motion / 1.2) + 1)))})
    return shots


def analyze_source_video(assets_dir: str | Path) -> Tuple[Dict[str, Any], List[Image.Image]]:
    """Measure the whole video. Returns the updated record and the contact sheets for the vision pass."""
    record = load_record(assets_dir)
    if record is None:
        raise RuntimeError("no source video has been fetched")
    path, seconds, width, height = record["path"], float(record["seconds"]), int(record["width"]), int(record["height"])
    step, frames = sample_frames(path, seconds, width, height)
    record["frame_step"] = round(step, 3)
    record["box"] = content_box(frames, width, height)
    record["orientation"] = "portrait" if record["box"][3] > record["box"][2] else "landscape"
    record["profile"] = motion_profile(path)
    if not record.get("segments"):
        record["segments"] = shots_from_profile(record["profile"], seconds)
        record["watched"] = False
    save_record(assets_dir, record)
    sheets = contact_sheets(frames, step)
    folder = source_dir(assets_dir)
    for index, sheet in enumerate(sheets):
        sheet.save(folder / f"sheet_{index + 1:02d}.jpg", quality=82)
    return record, sheets


def clean_segments(segments: List[Dict[str, Any]], seconds: float) -> List[Dict[str, Any]]:
    """Order, clamp and drop impossible entries of a timeline."""
    kept: List[Dict[str, Any]] = []
    for item in sorted(segments, key=lambda entry: float(entry.get("start") or 0.0)):
        start = min(max(0.0, float(item.get("start") or 0.0)), seconds)
        end = min(max(start, float(item.get("end") or 0.0)), seconds)
        if end - start < 0.4:
            continue
        kept.append({
            "start": round(start, 2), "end": round(end, 2), "shows": str(item.get("shows") or "").strip(),
            "kind": str(item.get("kind") or "other"), "clean": bool(item.get("clean", True)),
            "energy": int(min(5, max(1, int(item.get("energy") or 3)))),
        })
    return kept


def source_context(assets_dir: str | Path) -> str:
    """What the planner is told about the video: its timeline, and how to ask for a part of it."""
    record = load_record(assets_dir)
    if record is None:
        return ""
    box = record.get("box") or [0, 0, record["width"], record["height"]]
    lines = [
        "**REAL PRODUCT VIDEO** (the user gave its link so that the real product is what plays on the phone / app screen in this ad)",
        f"\"{record.get('title') or 'untitled'}\" - {float(record['seconds']):.1f}s, {record.get('orientation', 'landscape')} picture {box[2]}x{box[3]}.",
    ]
    if record.get("watched"):
        lines.append("The whole video was watched. Timeline (seconds from its start; 'clean' = only the product's own screen, no marketing text, device frame or people):")
    else:
        lines.append("It could not be watched by a vision model; this timeline only marks its shots and how much moves in each (energy 1-5):")
    for item in record.get("segments") or []:
        tags = [item["kind"]] + (["clean"] if item.get("clean") else ["not clean"]) + [f"energy {item.get('energy', 3)}"]
        lines.append(f"- {item['start']:g}-{item['end']:g}s [{', '.join(tags)}] {item.get('shows') or ''}".rstrip())
    lines.append(
        "To play a part of it in a scene: `media.source: \"source_video\"`, `source_start` / `source_end` = the stretch of this timeline that shows what the scene describes "
        "(the liveliest cut-free moment of the scene's length is cut from inside that stretch), `source_speed` 1.0-2.0, `device` phone | panel | full. "
        "Follow the source-video skill."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# choosing and cutting a stretch
# ---------------------------------------------------------------------------

def best_window(profile: List[float], seconds: float, low: float, high: float, need: float, used: Optional[List[Tuple[float, float]]] = None) -> Tuple[float, Dict[str, Any]]:
    """Start of the best ``need``-second stretch inside [low, high].

    Best = no hard cut inside it, the most movement, not frozen at its start,
    and not a stretch another scene already shows. When the range is shorter
    than ``need`` it is widened (forward first). Returns (start, facts).
    """
    need = min(max(0.2, need), max(0.2, seconds))
    low = min(max(0.0, low), max(0.0, seconds - need))
    high = min(max(high, low + need), seconds)
    if high - low < need:
        low = max(0.0, high - need)
    values = np.asarray(profile or [0.0], dtype=np.float32)
    span = max(1, int(round(need * PROFILE_FPS)))
    best_start, best_score, best_facts = low, -1e9, {"cuts": 0, "motion": 0.0}
    start = low
    while start <= high - need + 1e-6:
        first = int(round(start * PROFILE_FPS)) + 1  # the change arriving AT the start is the cut we land on, not one inside
        window = values[first:first + span - 1] if span > 1 else values[first:first + 1]
        cuts = int((window >= CUT_LEVEL).sum())
        moving = window[window < CUT_LEVEL]
        motion = float(moving.mean()) if len(moving) else 0.0
        opening = float(moving[:PROFILE_FPS].mean()) if len(moving) else 0.0
        overlap = sum(max(0.0, min(start + need, b) - max(start, a)) for a, b in (used or []))
        score = min(motion, 12.0) - 100.0 * cuts - 20.0 * (overlap / need) - (3.0 if opening < STILL_LEVEL else 0.0)
        if score > best_score + 1e-6:
            best_start, best_score, best_facts = start, score, {"cuts": cuts, "motion": round(motion, 2)}
        start += 1.0 / PROFILE_FPS
    return round(best_start, 2), best_facts


def continuous_shots(profile: List[float], seconds: float) -> List[Tuple[float, float]]:
    """The video as its unbroken shots: (start, end) of every stretch with no hard cut inside it."""
    shots: List[Tuple[float, float]] = []
    start = 0.0
    for index, value in enumerate(profile or []):
        if value >= CUT_LEVEL:
            end = (index - 1) / PROFILE_FPS  # the cut lies somewhere between this reading and the one before
            if end - start >= 0.3:
                shots.append((round(start, 2), round(end, 2)))
            start = index / PROFILE_FPS
    if seconds - start >= 0.3:
        shots.append((round(start, 2), round(seconds, 2)))
    return shots


def pick_shot(profile: List[float], seconds: float, low: float, high: float, length: float, *, fast_forward: bool = True,
              max_speed: float = 3.0, used: Optional[List[Tuple[float, float]]] = None) -> Dict[str, Any]:
    """What a scene of ``length`` seconds plays: one unbroken shot of the video, never across a cut.

    [low, high] is the part of the video the plan chose. It may span several
    shots; the scene stays on ONE of them: the shot that covers most of that
    part, moves most, and is not on screen in another scene.
    - More of the shot inside the part than the scene needs: fast-forwarded
      to fit (up to ``max_speed``), or with ``fast_forward`` off the liveliest
      moment at normal speed.
    - Less than the scene needs: played at normal speed and carried on along
      the same shot, past the edge of the chosen part.
    - The whole shot shorter than the scene: slowed a little (never under
      ``MIN_SPEED``); a shot too short even for that is passed over.
    Returns start, seconds (of source), speed, and ``short`` = True when no
    shot was long enough and the last frame will be held.
    """
    need = max(0.2, length)
    low, high = max(0.0, min(low, seconds)), max(0.0, min(high, seconds))
    if high - low < 0.25:
        high = min(seconds, low + need)
        low = max(0.0, high - need)
    values = np.asarray(profile or [0.0], dtype=np.float32)

    def motion_of(start: float, end: float) -> float:
        window = values[int(round(start * PROFILE_FPS)) + 1:int(round(end * PROFILE_FPS)) + 1]
        window = window[window < CUT_LEVEL]
        return float(window.mean()) if len(window) else 0.0

    best: Optional[Dict[str, Any]] = None
    for shot_start, shot_end in continuous_shots(profile, seconds) or [(0.0, seconds)]:
        inside_start, inside_end = max(shot_start, low), min(shot_end, high)
        inside = inside_end - inside_start
        if inside <= 0.05:
            continue
        shot_length = shot_end - shot_start
        if inside >= need:
            speed = min(max_speed, inside / need) if fast_forward else 1.0
            start, _ = best_window(profile, seconds, inside_start, inside_end, need * speed, used)
            start = min(max(start, inside_start), inside_end - need * speed)
            fits = True
        elif shot_length >= need:
            speed = 1.0  # carry on along the same shot, centred on the chosen part
            start = min(max(shot_start, inside_start - (need - inside) / 2), shot_end - need)
            fits = True
        else:
            speed = max(MIN_SPEED, shot_length / need)
            start = shot_start
            fits = shot_length / need >= MIN_SPEED
        taken = min(need * speed, shot_end - start)
        reused = sum(max(0.0, min(start + taken, b) - max(start, a)) for a, b in (used or [])) / max(taken, 0.1)
        motion = motion_of(start, start + taken)
        score = (10.0 if fits else 0.0) + 3.0 * inside / max(high - low, 0.1) + min(motion, 12.0) / 12.0 - 2.0 * reused + (0.0 if fits else shot_length / need)
        if best is None or score > best["score"] + 1e-6:
            best = {"score": score, "start": round(start, 2), "seconds": round(taken, 3), "speed": round(speed, 3), "short": not fits,
                    "shot": [shot_start, shot_end], "motion": round(motion, 2)}
    if best is None:  # the chosen part lies outside every shot (bad times): fall back to the liveliest moment anywhere
        start, facts = best_window(profile, seconds, 0.0, seconds, min(need, seconds), used)
        best = {"start": start, "seconds": round(min(need, seconds), 3), "speed": 1.0, "short": seconds < need, "shot": [0.0, seconds], "motion": facts["motion"]}
    best.pop("score", None)
    return best


def auto_range(record: Dict[str, Any], need: float, used: Optional[List[Tuple[float, float]]] = None) -> Tuple[float, float]:
    """A stretch to search when the plan named none: the liveliest clean product stretch not shown yet."""
    seconds = float(record["seconds"])
    ranked = sorted(
        (item for item in record.get("segments") or [] if item.get("clean") and item["end"] - item["start"] >= min(need, 1.0)),
        key=lambda item: (item.get("kind") in ("gameplay", "app", "unknown"), int(item.get("energy") or 0), item["end"] - item["start"]),
        reverse=True,
    )
    for item in ranked:
        if not any(min(item["end"], b) - max(item["start"], a) > 0.5 * (item["end"] - item["start"]) for a, b in (used or [])):
            return float(item["start"]), float(item["end"])
    return (float(ranked[0]["start"]), float(ranked[0]["end"])) if ranked else (0.0, seconds)


def cut_clip(record: Dict[str, Any], start: float, need: float, speed: float, out_path: str | Path, fps: int = 30) -> str:
    """Cut ``need`` source seconds from ``start``: cropped to the picture, sped up by ``speed``, silent."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    x, y, w, h = (int(value) for value in (record.get("box") or [0, 0, record["width"], record["height"]]))
    speed = min(MAX_SPEED, max(MIN_SPEED, float(speed or 1.0)))
    filters = [f"crop={w}:{h}:{x}:{y}"]
    if abs(speed - 1.0) > 0.01:
        filters.append(f"setpts=PTS/{speed:.4f}")
    longest = max(w, h)
    if longest > 1280:
        scale = 1280 / longest
        filters.append(f"scale={int(w * scale) // 2 * 2}:{int(h * scale) // 2 * 2}")
    filters.append(f"fps={int(fps)}")
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{need:.3f}", "-i", str(record["path"]), "-an",
         "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", str(out)],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not out.exists():
        raise RuntimeError(f"ffmpeg could not cut the source video: {result.stderr[-300:]}")
    return str(out)
