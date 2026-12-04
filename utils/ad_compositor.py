"""Ad montage compositor.

Turns an edit decision list (EDL: plain dicts, see ``pipelines/ad2video_pipeline``)
plus media files on disk into the finished ad: scene cuts, photo-frame
(polaroid) cards, app/game panels on flat backgrounds, animated entrances and
exits, camera moves, burned-in captions and title, an end card with logo and
call-to-action, and a mixed soundtrack (clip audio, voice, music, synthesized
sound effects).

Everything here is deterministic and offline: frames are composed with
Pillow/numpy and encoded through ffmpeg, so the stage can be tested without
any generation API. Generated media never carries text; all text is drawn
here, which keeps it crisp and exactly as written in the script.
"""

from __future__ import annotations

import logging
import math
import re
import subprocess
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SAMPLE_RATE = 48000
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}

CARD_MOTIONS_IN = {"cut", "fade", "zoom_out_reveal", "slide_left", "slide_right", "slide_up", "slide_down", "whip", "pop", "zoom_through", "flash"}
CARD_MOTIONS_OUT = {"cut", "fade", "spin_out", "whip", "slide_left", "slide_right", "zoom_in", "flash"}
CAMERA_MOVES = {"none", "push_in", "push_in_fast", "pull_out"}
SFX_KINDS = {"whoosh", "click", "pop", "ding", "swell", "shutter", "paper", "shimmer", "tap"}
VOICE_LEVEL = 0.10          # every voice line is brought to this RMS (about -20 dBFS) before mixing
MASTER_LUFS = -14.0         # delivery loudness for social / mobile ad placements
MASTER_PEAK = 0.70          # limiter ceiling (about -3 dB): AAC encoding overshoots a tighter one past 0 dB
CAPTION_POP = 0.20          # seconds a caption takes to pop in
TITLE_Y = 0.16              # persistent title: below the platform's top bar, above the action
CAPTION_ROWS = (0.78, 0.72, 0.84, 0.66, 0.60)  # rows a caption may take on footage, most preferred first
DUCK_DEPTH = 0.58           # music loses this share of its level under the voice (about -7.5 dB)

_FONT_CANDIDATES = {
    "caption": ["ariblk.ttf", "Arial Black.ttf", "impact.ttf", "Impact.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "hand": ["segoesc.ttf", "Inkfree.ttf", "comici.ttf", "Bradley Hand Bold.ttf", "DejaVuSerif-Italic.ttf"],
    "ui": ["seguibl.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
}


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _lerp(a: float, b: float, p: float) -> float:
    return a + (b - a) * p


def ease_out_cubic(p: float) -> float:
    p = _clamp(p)
    return 1.0 - (1.0 - p) ** 3


def ease_in_cubic(p: float) -> float:
    p = _clamp(p)
    return p ** 3


def ease_out_back(p: float) -> float:
    """Overshooting ease used for 'pop' entrances."""
    p = _clamp(p)
    c1, c3 = 1.70158, 2.70158
    return 1.0 + c3 * (p - 1.0) ** 3 + c1 * (p - 1.0) ** 2


def parse_color(value: Any, default: tuple[int, int, int] = (0, 0, 0)) -> tuple[int, int, int]:
    text = str(value or "").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return default
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        return default


@lru_cache(maxsize=64)
def load_font(kind: str, size: int, override: str = "") -> Any:
    names = ([override] if override else []) + _FONT_CANDIDATES.get(kind, _FONT_CANDIDATES["caption"])
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def media_type(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    return "unknown"


def cover(image: Image.Image, width: int, height: int, zoom: float = 1.0) -> Image.Image:
    """Resize + center-crop so the image fills width x height (optionally zoomed in)."""
    zoom = max(1.0, zoom)
    src_w, src_h = image.size
    scale = max(width / src_w, height / src_h) * zoom
    new_w, new_h = max(width, round(src_w * scale)), max(height, round(src_h * scale))
    resized = image.resize((new_w, new_h), Image.BICUBIC)
    left, top = (new_w - width) // 2, (new_h - height) // 2
    return resized.crop((left, top, left + width, top + height))


# ---------------------------------------------------------------------------
# media sources
# ---------------------------------------------------------------------------

class MediaSource:
    """Frame access for an image or a video; a video holds its last frame."""

    def __init__(self, path: str, offset: float = 0.0) -> None:
        self.path = str(path)
        self.offset = max(0.0, float(offset or 0.0))
        self.kind = media_type(path)
        self._image: Optional[Image.Image] = None
        self._capture = None
        self._index = -1
        self._last: Optional[Image.Image] = None
        self._fps = 30.0
        if self.kind == "video":
            import cv2

            self._cv2 = cv2
            self._capture = cv2.VideoCapture(self.path)
            fps = self._capture.get(cv2.CAP_PROP_FPS)
            self._fps = float(fps) if fps and fps > 1 else 30.0
        else:
            self._image = Image.open(self.path).convert("RGBA" if Path(self.path).suffix.lower() == ".png" else "RGB")

    @property
    def is_static(self) -> bool:
        return self._capture is None

    def frame(self, t: float) -> Image.Image:
        if self._capture is None:
            assert self._image is not None
            return self._image
        target = max(0, int(round((t + self.offset) * self._fps)))
        if target < self._index:
            self._capture.set(self._cv2.CAP_PROP_POS_FRAMES, target)
            self._index = target - 1
        while self._index < target:
            ok, data = self._capture.read()
            if not ok:
                break
            self._index += 1
            self._last = Image.fromarray(self._cv2.cvtColor(data, self._cv2.COLOR_BGR2RGB))
        if self._last is None:
            return Image.new("RGB", (16, 16), (0, 0, 0))
        return self._last

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def extract_frame(video_path: str, at_seconds: float, out_path: str) -> str:
    """Save the frame shown at ``at_seconds`` (clamped to the clip) as an image."""
    source = MediaSource(video_path)
    try:
        frame = source.frame(max(0.0, at_seconds))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        frame.convert("RGB").save(out_path)
    finally:
        source.close()
    return out_path


def probe_duration(path: str) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


# ---------------------------------------------------------------------------
# drawn layers: text, photo frame, panel, button
# ---------------------------------------------------------------------------

def _wrap(text: str, font: Any, max_width: int) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        current = ""
        for word in paragraph.split():
            trial = f"{current} {word}".strip()
            if current and font.getlength(trial) > max_width:
                lines.append(current)
                current = word
            else:
                current = trial
        if current:
            lines.append(current)
    return lines or [""]


def render_text_layer(
    text: str,
    *,
    kind: str = "caption",
    size: int = 64,
    fill: tuple[int, int, int] = (255, 210, 30),
    outline: tuple[int, int, int] = (0, 0, 0),
    outline_width: int = 6,
    max_width: int = 900,
    font_override: str = "",
    shadow: bool = True,
) -> Image.Image:
    """Centered, word-wrapped text with a thick outline, as a transparent layer."""
    font = load_font(kind, size, font_override)
    lines = _wrap(text, font, max_width)
    # One unbreakable word wider than the frame: shrink until it fits.
    while size > 18 and max(font.getlength(line) for line in lines) > max_width:
        size = int(size * 0.9)
        font = load_font(kind, size, font_override)
        lines = _wrap(text, font, max_width)
    ascent, descent = font.getmetrics()
    line_height = int((ascent + descent) * 1.06)
    pad = outline_width + 10
    width = int(max(font.getlength(line) for line in lines)) + pad * 2
    height = line_height * len(lines) + pad * 2
    layer = Image.new("RGBA", (max(2, width), max(2, height)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for index, line in enumerate(lines):
        x = (width - font.getlength(line)) / 2
        y = pad + index * line_height
        if shadow:
            draw.text((x + 3, y + 5), line, font=font, fill=(0, 0, 0, 150), stroke_width=outline_width, stroke_fill=(0, 0, 0, 150))
        draw.text((x, y), line, font=font, fill=fill + (255,), stroke_width=outline_width, stroke_fill=outline + (255,))
    return layer


def build_photo_frame(photo_w: int, photo_h: int, label: str = "") -> tuple[Image.Image, tuple[int, int, int, int]]:
    """An instant-photo card (white border, thick bottom strip, handwritten
    label, soft shadow). Returns the card and the box where the picture goes."""
    border = max(8, int(photo_w * 0.055))
    strip = int(photo_h * 0.20)
    margin = 46
    card_w, card_h = photo_w + border * 2, photo_h + border + strip
    canvas = Image.new("RGBA", (card_w + margin * 2, card_h + margin * 2), (0, 0, 0, 0))
    shadow = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(shadow).rectangle((margin + 6, margin + 14, margin + card_w + 6, margin + card_h + 14), fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(16))
    canvas.paste((0, 0, 0, 255), (0, 0), shadow)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((margin, margin, margin + card_w, margin + card_h), fill=(250, 247, 238, 255))
    box = (margin + border, margin + border, photo_w, photo_h)
    draw.rectangle((box[0], box[1], box[0] + photo_w, box[1] + photo_h), fill=(30, 30, 30, 255))
    if label:
        font = load_font("hand", max(24, int(strip * 0.52)))
        text_w = font.getlength(label)
        x = margin + card_w - border - text_w - int(photo_w * 0.04)
        y = margin + border + photo_h + int(strip * 0.14)
        draw.text((x, y), label, font=font, fill=(40, 44, 120, 255))
    return canvas, box


def build_panel_card(panel_w: int, panel_h: int, radius: int = 44) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Rounded panel with a soft shadow. Returns (shadow canvas, rounded mask, box)."""
    margin = 50
    canvas = Image.new("RGBA", (panel_w + margin * 2, panel_h + margin * 2), (0, 0, 0, 0))
    shadow = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle((margin + 4, margin + 16, margin + panel_w + 4, margin + panel_h + 16), radius=radius, fill=130)
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    canvas.paste((0, 0, 0, 255), (0, 0), shadow)
    mask = Image.new("L", (panel_w, panel_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, panel_w - 1, panel_h - 1), radius=radius, fill=255)
    return canvas, mask, (margin, margin, panel_w, panel_h)


def build_phone_card(screen_w: int, screen_h: int) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int], Image.Image]:
    """A phone drawn around a screen of the given size (upright or on its side, whichever the screen is).

    Returns (the phone body with its shadow, rounded mask for the screen, box
    where the picture goes, glass overlay drawn over the picture).
    """
    short = min(screen_w, screen_h)
    bezel = max(8, int(short * 0.035))
    radius = int(short * 0.11)
    margin = 60
    body_w, body_h = screen_w + bezel * 2, screen_h + bezel * 2
    canvas = Image.new("RGBA", (body_w + margin * 2, body_h + margin * 2), (0, 0, 0, 0))
    shadow = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle((margin + 6, margin + 22, margin + body_w + 6, margin + body_h + 22), radius=radius + bezel, fill=165)
    canvas.paste((0, 0, 0, 255), (0, 0), shadow.filter(ImageFilter.GaussianBlur(24)))
    draw = ImageDraw.Draw(canvas)
    upright = screen_h >= screen_w
    button = max(4, bezel // 3)
    if upright:  # side buttons sit on the long edges
        draw.rounded_rectangle((margin + body_w - 2, margin + int(body_h * 0.22), margin + body_w + button, margin + int(body_h * 0.34)), radius=button, fill=(52, 54, 60, 255))
        draw.rounded_rectangle((margin - button, margin + int(body_h * 0.20), margin + 2, margin + int(body_h * 0.27)), radius=button, fill=(52, 54, 60, 255))
    else:
        draw.rounded_rectangle((margin + int(body_w * 0.66), margin - button, margin + int(body_w * 0.78), margin + 2), radius=button, fill=(52, 54, 60, 255))
    draw.rounded_rectangle((margin, margin, margin + body_w, margin + body_h), radius=radius + bezel, fill=(92, 95, 104, 255))  # metal rim
    draw.rounded_rectangle((margin + 3, margin + 3, margin + body_w - 3, margin + body_h - 3), radius=radius + bezel - 3, fill=(12, 12, 14, 255))  # black glass border
    box = (margin + bezel, margin + bezel, screen_w, screen_h)
    mask = Image.new("L", (screen_w, screen_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, screen_w - 1, screen_h - 1), radius=radius, fill=255)
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    dot = max(3, int(short * 0.016))
    cx, cy = (margin + bezel + screen_w // 2, margin + bezel + dot * 3) if upright else (margin + bezel + dot * 3, margin + bezel + screen_h // 2)
    ImageDraw.Draw(overlay).ellipse((cx - dot, cy - dot, cx + dot, cy + dot), fill=(8, 8, 10, 255))  # front camera
    return canvas, mask, box, overlay


def build_button(text: str, width: int = 560, height: int = 150) -> Image.Image:
    """A glossy green call-to-action button with a gold rim."""
    pad = 24
    layer = Image.new("RGBA", (width + pad * 2, height + pad * 2), (0, 0, 0, 0))
    shadow = Image.new("L", layer.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle((pad, pad + 12, pad + width, pad + height + 12), radius=height // 3, fill=140)
    layer.paste((0, 0, 0, 255), (0, 0), shadow.filter(ImageFilter.GaussianBlur(10)))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((pad, pad, pad + width, pad + height), radius=height // 3, fill=(214, 168, 50, 255))
    inset = 9
    gradient = Image.new("RGBA", (width - inset * 2, height - inset * 2))
    grad_draw = ImageDraw.Draw(gradient)
    for y in range(gradient.height):
        p = y / max(1, gradient.height - 1)
        grad_draw.line((0, y, gradient.width, y), fill=(int(_lerp(120, 30, p)), int(_lerp(214, 140, p)), int(_lerp(50, 20, p)), 255))
    mask = Image.new("L", gradient.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, gradient.width - 1, gradient.height - 1), radius=(height - inset * 2) // 3, fill=255)
    layer.paste(gradient, (pad + inset, pad + inset), mask)
    label = render_text_layer(text, kind="ui", size=int(height * 0.44), fill=(255, 255, 255), outline=(20, 90, 20), outline_width=4, max_width=width - 60, shadow=False)
    layer.alpha_composite(label, ((layer.width - label.width) // 2, (layer.height - label.height) // 2 - 2))
    return layer


def prepare_logo(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    """Fit a logo into the end card without distorting it.

    A transparent logo is used as it is. An opaque one (an app icon, a logo on
    a solid tile) gets rounded corners and a soft shadow so it reads as a
    badge rather than a pasted rectangle.
    """
    image = image.convert("RGBA")
    scale = min(max_width / image.width, max_height / image.height)
    image = image.resize((max(2, round(image.width * scale)), max(2, round(image.height * scale))), Image.LANCZOS)
    if image.getchannel("A").getextrema()[0] < 250:
        return image
    radius = int(min(image.size) * 0.20)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius=radius, fill=255)
    pad = 36
    canvas = Image.new("RGBA", (image.width + pad * 2, image.height + pad * 2), (0, 0, 0, 0))
    shadow = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(shadow).rounded_rectangle((pad + 4, pad + 12, pad + image.width + 4, pad + image.height + 12), radius=radius, fill=150)
    canvas.paste((0, 0, 0, 255), (0, 0), shadow.filter(ImageFilter.GaussianBlur(14)))
    canvas.paste(image, (pad, pad), mask)
    return canvas


@lru_cache(maxsize=1)
def _face_detector() -> Any:
    try:
        import cv2

        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        return None if detector.empty() else detector
    except Exception:  # noqa: BLE001 - without a detector, placement falls back to picture detail alone
        return None


def clear_caption_row(frames: list[Image.Image], text_height: float, text_width: float = 0.86, rows: tuple[float, ...] = CAPTION_ROWS) -> float:
    """The row (0..1 down the frame) where a caption covers the least.

    Text belongs on the quiet parts of a shot: a table top, a wall, a
    cardigan. It must not sit on a face, and should avoid the busiest part of
    the picture (a phone screen, a hand of cards, a button). Each candidate
    row is scored on a few frames of the scene: faces count heavily, picture
    detail counts, and rows earlier in ``rows`` win ties.
    """
    import cv2

    if not frames:
        return rows[0]
    width, height = 270, 480
    half = max(0.02, text_height / 2)
    left, right = int(width * (1 - text_width) / 2), int(width * (1 + text_width) / 2)
    detector = _face_detector()
    faces: list[tuple[int, int]] = []
    detail = np.zeros(height, dtype=np.float32)
    for frame in frames:
        gray = np.asarray(frame.convert("L").resize((width, height), Image.BILINEAR))
        edges = np.abs(cv2.Laplacian(gray, cv2.CV_32F))[:, left:right]
        detail += edges.mean(axis=1)
        if detector is not None:
            for (_, top, _, box_height) in detector.detectMultiScale(gray, 1.1, 5, minSize=(34, 34)):
                faces.append((int(top), int(top + box_height)))
    detail /= max(1e-6, float(detail.max()))
    best_row, best_cost = rows[0], float("inf")
    for rank, row in enumerate(rows):
        lo, hi = int((row - half) * height), int((row + half) * height)
        if lo < 0 or hi > height:
            continue
        cost = float(detail[lo:hi].mean()) + rank * 0.03
        cost += 3.0 * sum(1 for top, bottom in faces if top < hi and bottom > lo)
        if cost < best_cost:
            best_row, best_cost = row, cost
    return best_row


def mark_continued_captions(scenes: list[dict[str, Any]]) -> None:
    """Flag a caption that simply carries on from the previous scene, so it holds still across the cut."""
    previous: Optional[dict[str, Any]] = None
    for scene in scenes:
        captions = scene.get("captions") or []
        length = float(scene["end"]) - float(scene["start"])
        if previous is not None and captions:
            last = (previous.get("captions") or [None])[-1]
            first = captions[0]
            held = last is not None and (last.get("end") is None or float(last["end"]) >= float(previous["end"]) - float(previous["start"]) - 0.05)
            if held and float(first.get("start") or 0.0) < 0.05 and str(first.get("text")) == str(last.get("text")):
                first["continues"] = True
        previous = scene if length > 0 else previous


def paste_transformed(canvas: Image.Image, card: Image.Image, cx: float, cy: float, *, scale: float = 1.0, angle: float = 0.0, alpha: float = 1.0, blur: float = 0.0) -> None:
    """Paste an RGBA card centered at (cx, cy) with scale / rotation / fade / blur."""
    if alpha <= 0.003 or scale <= 0.01:
        return
    layer = card
    if abs(scale - 1.0) > 0.002:
        layer = layer.resize((max(2, round(card.width * scale)), max(2, round(card.height * scale))), Image.BICUBIC)
    if abs(angle) > 0.05:
        layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    if blur > 0.6:
        layer = layer.filter(ImageFilter.GaussianBlur(blur))
    if alpha < 0.997:
        layer = layer.copy()
        layer.putalpha(layer.getchannel("A").point(lambda value: int(value * alpha)))
    canvas.paste(layer, (round(cx - layer.width / 2), round(cy - layer.height / 2)), layer)


# ---------------------------------------------------------------------------
# backgrounds
# ---------------------------------------------------------------------------

def _color_background(width: int, height: int, color: tuple[int, int, int]) -> Image.Image:
    """Flat colour with a soft lighter centre, like a studio backdrop."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt(((xs - width / 2) / (width * 0.75)) ** 2 + ((ys - height / 2) / (height * 0.75)) ** 2)
    glow = np.clip(1.0 - dist, 0.0, 1.0)[..., None]
    base = np.array(color, dtype=np.float32)[None, None, :]
    out = base * (0.86 + 0.20 * glow) + 28.0 * glow
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def build_background(spec: Optional[dict[str, Any]], width: int, height: int) -> Optional[Image.Image]:
    """Resolve a static background image. None means 'no separate background'."""
    if not spec:
        return None
    kind = str(spec.get("type") or "").lower()
    if kind == "color":
        return _color_background(width, height, parse_color(spec.get("color"), (246, 184, 0)))
    path = spec.get("path")
    if kind in ("image", "blur") and path and Path(path).exists():
        source = MediaSource(str(path), float(spec.get("at") or 0.0))
        try:
            frame = cover(source.frame(0.0).convert("RGB"), width, height)
        finally:
            source.close()
        if kind == "blur":
            frame = frame.filter(ImageFilter.GaussianBlur(float(spec.get("radius") or 22)))
            dim = float(spec.get("dim") or 0.55)
            frame = Image.eval(frame, lambda value: int(value * dim))
        return frame
    return _color_background(width, height, parse_color(spec.get("color"), (40, 40, 40)))


# ---------------------------------------------------------------------------
# motion
# ---------------------------------------------------------------------------

def card_state(scene: dict[str, Any], t: float, duration: float, width: int, height: int) -> dict[str, float]:
    """Position / scale / rotation / opacity of a scene's card at local time t."""
    tilt = float((scene.get("frame") or {}).get("tilt") or 0.0)
    state = {"dx": 0.0, "dy": 0.0, "scale": 1.0, "angle": tilt, "alpha": 1.0, "blur": 0.0}
    d_in = min(float(scene.get("in_seconds") or 0.32), duration * 0.45)
    d_out = min(float(scene.get("out_seconds") or 0.32), duration * 0.45)
    motion_in = str(scene.get("motion_in") or "cut")
    motion_out = str(scene.get("motion_out") or "cut")
    move = str(scene.get("camera_move") or "none")
    progress = _clamp(t / duration) if duration > 0 else 1.0
    if move == "push_in":
        state["scale"] *= 1.0 + 0.05 * progress
    elif move == "push_in_fast":
        state["scale"] *= 1.0 + 0.30 * ease_in_cubic(progress)
    elif move == "pull_out":
        state["scale"] *= 1.05 - 0.05 * progress

    if d_in > 0 and t < d_in and motion_in != "cut":
        p = t / d_in
        e = ease_out_cubic(p)
        if motion_in == "zoom_out_reveal":
            state["scale"] *= _lerp(float(scene.get("reveal_scale") or 2.4), 1.0, e)
            state["angle"] = tilt * e
        elif motion_in == "slide_left":
            state["dx"] += (1.0 - e) * width
        elif motion_in == "slide_right":
            state["dx"] -= (1.0 - e) * width
        elif motion_in == "slide_up":
            state["dy"] += (1.0 - e) * height
        elif motion_in == "slide_down":
            state["dy"] -= (1.0 - e) * height
        elif motion_in == "whip":
            state["dx"] += (1.0 - e) * width * 1.2
            state["blur"] = (1.0 - p) * 16.0
        elif motion_in == "pop":
            state["scale"] *= 0.3 + 0.7 * ease_out_back(p)
            state["alpha"] = _clamp(p * 3.0)
        elif motion_in == "zoom_through":
            state["scale"] *= _lerp(1.8, 1.0, e)
            state["alpha"] = _clamp(p * 2.5)
        elif motion_in == "fade":
            state["alpha"] = p

    remaining = duration - t
    if d_out > 0 and remaining < d_out and motion_out != "cut":
        p = 1.0 - remaining / d_out
        e = ease_in_cubic(p)
        if motion_out == "spin_out":
            state["angle"] += e * 70.0
            state["scale"] *= 1.0 + e * 0.9
            state["dx"] -= e * width * 0.22
            state["dy"] += e * height * 0.06
            state["blur"] = max(state["blur"], e * 14.0)
        elif motion_out == "whip":
            state["dx"] -= e * width * 1.2
            state["blur"] = max(state["blur"], p * 16.0)
        elif motion_out == "slide_left":
            state["dx"] -= e * width
        elif motion_out == "slide_right":
            state["dx"] += e * width
        elif motion_out == "zoom_in":
            state["scale"] *= 1.0 + e * 1.2
        elif motion_out == "fade":
            state["alpha"] *= 1.0 - p
    return state


def frame_state(scene: dict[str, Any], t: float, duration: float) -> dict[str, Any]:
    """Whole-frame zoom and colour-flash overlay at local time t."""
    state: dict[str, Any] = {"zoom": 1.0, "overlay": None, "overlay_alpha": 0.0, "blur": 0.0}
    d_in = min(float(scene.get("in_seconds") or 0.32), duration * 0.45)
    d_out = min(float(scene.get("out_seconds") or 0.32), duration * 0.45)
    motion_in = str(scene.get("motion_in") or "cut")
    motion_out = str(scene.get("motion_out") or "cut")
    move = str(scene.get("camera_move") or "none")
    progress = _clamp(t / duration) if duration > 0 else 1.0
    if move == "push_in":
        state["zoom"] *= 1.0 + 0.08 * progress
    elif move == "push_in_fast":
        state["zoom"] *= 1.0 + 0.45 * ease_in_cubic(progress)
        state["blur"] = 6.0 * ease_in_cubic(progress) if progress > 0.6 else 0.0
    elif move == "pull_out":
        state["zoom"] *= 1.08 - 0.08 * progress
    if d_in > 0 and t < d_in:
        p = t / d_in
        if motion_in == "zoom_through":
            state["zoom"] *= _lerp(1.7, 1.0, ease_out_cubic(p))
            state["blur"] = max(state["blur"], (1.0 - p) * 10.0)
        elif motion_in == "flash":
            state["overlay"], state["overlay_alpha"] = parse_color(scene.get("flash_color"), (255, 255, 255)), 1.0 - p
        elif motion_in == "fade":
            state["overlay"], state["overlay_alpha"] = (0, 0, 0), 1.0 - p
    remaining = duration - t
    if d_out > 0 and remaining < d_out:
        p = 1.0 - remaining / d_out
        if motion_out == "flash":
            state["overlay"], state["overlay_alpha"] = parse_color(scene.get("flash_color"), (244, 182, 174)), ease_in_cubic(p)
        elif motion_out == "fade":
            state["overlay"], state["overlay_alpha"] = (0, 0, 0), p
        elif motion_out == "zoom_in":
            state["zoom"] *= 1.0 + ease_in_cubic(p) * 0.9
            state["blur"] = max(state["blur"], p * 8.0)
    return state


# ---------------------------------------------------------------------------
# scene renderer
# ---------------------------------------------------------------------------

class SceneRenderer:
    """Renders one EDL scene; holds its media and cached layers while active."""

    def __init__(self, scene: dict[str, Any], edl: dict[str, Any]) -> None:
        self.scene = scene
        self.edl = edl
        self.width = int(edl["width"])
        self.height = int(edl["height"])
        self.duration = max(1e-3, float(scene["end"]) - float(scene["start"]))
        self.kind = str(scene.get("kind") or "live")
        media = scene.get("media") or {}
        path = media.get("path")
        self.media: Optional[MediaSource] = MediaSource(str(path), float(media.get("offset") or 0.0)) if path and Path(path).exists() else None
        self.background = build_background(scene.get("background"), self.width, self.height)
        self._card_base: Optional[Image.Image] = None
        self._card_box: Optional[tuple[int, int, int, int]] = None
        self._card_mask: Optional[Image.Image] = None
        self._card_overlay: Optional[Image.Image] = None
        self._static_card: Optional[Image.Image] = None
        self._logo: Optional[Image.Image] = None
        self._button: Optional[Image.Image] = None
        self._captions: dict[int, Image.Image] = {}
        self._stack: dict[str, float] = {}
        self._clear_row: Optional[float] = None
        self._stack_captions: dict[int, float] = {}
        if self.kind == "photo":
            self._prepare_photo()
        elif self.kind == "insert" and self.background is not None:
            self._prepare_panel()
        elif self.kind == "end_card":
            self._prepare_end_card()

    # -- preparation -------------------------------------------------------

    def _media_size(self) -> tuple[int, int]:
        if self.media is None:
            return self.width, self.height
        return self.media.frame(0.0).size

    def _prepare_photo(self) -> None:
        frame_cfg = self.scene.get("frame") or {}
        photo_w = int(self.width * float(frame_cfg.get("width") or 0.70))
        aspect = float(frame_cfg.get("aspect") or 1.0)  # height / width of the picture window
        photo_h = int(photo_w * aspect)
        self._card_base, self._card_box = build_photo_frame(photo_w, photo_h, str(frame_cfg.get("label") or ""))

    def _prepare_panel(self) -> None:
        src_w, src_h = self._media_size()
        frame_cfg = self.scene.get("frame") or {}
        if str(frame_cfg.get("style") or "") == "phone":
            # The screen keeps the clip's own shape, so nothing of the real product is cropped away.
            aspect = src_h / max(1, src_w)
            screen_w = int(self.width * float(frame_cfg.get("width") or (0.62 if aspect >= 1 else 0.86)))
            screen_h = int(screen_w * aspect)
            if screen_h > self.height * 0.66:
                screen_h = int(self.height * 0.66)
                screen_w = int(screen_h / aspect)
            self._card_base, self._card_mask, self._card_box, self._card_overlay = build_phone_card(screen_w, screen_h)
            return
        panel_w = int(self.width * float(frame_cfg.get("width") or 0.78))
        panel_h = min(int(self.height * 0.74), int(panel_w * src_h / max(1, src_w)))
        self._card_base, self._card_mask, self._card_box = build_panel_card(panel_w, panel_h)

    def _prepare_end_card(self) -> None:
        logo = self.scene.get("logo") or {}
        logo_path = logo.get("path")
        if logo_path and Path(logo_path).exists():
            self._logo = prepare_logo(Image.open(logo_path), int(self.width * 0.66), int(self.height * 0.24))
        elif logo.get("text"):
            self._logo = render_text_layer(str(logo["text"]), kind="caption", size=int(self.width * 0.125), fill=(255, 205, 64), outline=(40, 22, 4), outline_width=10, max_width=int(self.width * 0.84))
        cta = self.scene.get("cta") or {}
        cta_path = cta.get("path")
        if cta_path and Path(cta_path).exists():
            image = Image.open(cta_path).convert("RGBA")
            target_w = int(self.width * 0.52)
            self._button = image.resize((target_w, max(2, round(image.height * target_w / image.width))), Image.LANCZOS)
        elif cta.get("text"):
            self._button = build_button(str(cta["text"]), width=int(self.width * 0.52), height=int(self.width * 0.14))
        self._layout_end_card()

    def _layout_end_card(self) -> None:
        """Stack logo, lines of text and button down the middle so nothing overlaps."""
        captions = list(enumerate(self.scene.get("captions") or []))
        items: list[tuple[str, int, int]] = []  # (kind, caption index, height)
        if self._logo is not None:
            items.append(("logo", -1, self._logo.height))
        for index, caption in captions:
            items.append(("caption", index, self._caption_layer(index, caption).height))
        if self._button is not None:
            items.append(("button", -1, self._button.height))
        gap = int(self.height * 0.018)
        total = sum(height for _, _, height in items) + gap * max(0, len(items) - 1)
        cursor = self.height * 0.47 - total / 2
        for kind, index, height in items:
            center = (cursor + height / 2) / self.height
            if kind == "caption":
                self._stack_captions[index] = center
            else:
                self._stack[kind] = center
            cursor += height + gap

    # -- per-frame ---------------------------------------------------------

    def _card(self, t: float) -> Optional[Image.Image]:
        if self._card_base is None or self._card_box is None:
            return None
        if self._static_card is not None:
            return self._static_card
        x, y, w, h = self._card_box
        card = self._card_base.copy()
        if self.media is not None:
            picture = cover(self.media.frame(t).convert("RGB"), w, h)
            if self._card_mask is not None:
                card.paste(picture, (x, y), self._card_mask)
            else:
                card.paste(picture, (x, y))
            if self._card_overlay is not None:
                card.alpha_composite(self._card_overlay)
        if self.media is None or self.media.is_static:
            self._static_card = card
        return card

    def _caption_layer(self, index: int, caption: dict[str, Any]) -> Image.Image:
        if index not in self._captions:
            style = dict(self.edl.get("caption_style") or {})
            is_title = str(caption.get("style") or "caption") == "title"
            size = int(style.get("title_size") or self.width * 0.084) if is_title else int(style.get("size") or self.width * 0.058)
            self._captions[index] = render_text_layer(
                str(caption.get("text") or ""),
                kind="caption",
                size=size,
                fill=parse_color(caption.get("color") or style.get("color"), (255, 210, 30)),
                outline=parse_color(style.get("outline"), (0, 0, 0)),
                outline_width=max(3, int(size * 0.10)),
                max_width=int(self.width * 0.86),
                font_override=str(style.get("font") or ""),
            )
        return self._captions[index]

    def _caption_y(self, caption: dict[str, Any], index: int = -1, layer_height: int = 0) -> float:
        position = caption.get("position")
        if isinstance(position, (int, float)):
            return _clamp(float(position), 0.02, 0.98)
        if index in self._stack_captions:
            return self._stack_captions[index]
        if self.kind == "photo" and self._card_base is not None and position in (None, "lower", "bottom"):
            # Sit just under the photo rather than across the faces in it, when there is room.
            center_y = float((self.scene.get("frame") or {}).get("center_y") or 0.47)
            card_bottom = center_y + (self._card_base.height / 2 - 46) / self.height
            below = card_bottom + 0.012 + layer_height / 2 / self.height
            if below + layer_height / 2 / self.height <= 0.88:
                return below
        if position in (None, "lower", "bottom"):
            if self._card_base is not None:
                return 0.80  # on a phone / panel: across its lower edge, clear of the buttons in the middle
            if self.media is not None and self.kind in ("live", "insert"):
                return self._footage_row()
        named = {"top": 0.085, "upper": 0.22, "center": 0.50, "lower": 0.78, "bottom": 0.86}
        if position in named:
            return named[str(position)]
        return {"photo": 0.80, "insert": 0.86 if self.background is not None else 0.60}.get(self.kind, 0.60)

    def _footage_row(self) -> float:
        """One row for all of this scene's captions, chosen so they hide no face and no busy detail."""
        if self._clear_row is None:
            captions = self.scene.get("captions") or []
            tallest = max((self._caption_layer(index, caption).height for index, caption in enumerate(captions)), default=0)
            path = (self.scene.get("media") or {}).get("path")
            frames: list[Image.Image] = []
            try:
                probe = MediaSource(str(path), float((self.scene.get("media") or {}).get("offset") or 0.0))
                try:
                    moments = [0.0] if probe.is_static else [self.duration * share for share in (0.15, 0.5, 0.85)]
                    frames = [cover(probe.frame(moment).convert("RGB"), self.width, self.height) for moment in moments]
                finally:
                    probe.close()
                self._clear_row = clear_caption_row(frames, tallest / self.height)
            except Exception:  # noqa: BLE001 - placement must never stop a render
                logging.debug("caption row analysis failed", exc_info=True)
                self._clear_row = CAPTION_ROWS[0]
        return self._clear_row

    def render(self, t: float) -> Image.Image:
        t = _clamp(t, 0.0, self.duration)
        fstate = frame_state(self.scene, t, self.duration)
        has_card = self._card_base is not None

        if has_card:
            canvas = (self.background or Image.new("RGB", (self.width, self.height), (0, 0, 0))).copy()
            card = self._card(t)
            if card is not None:
                cstate = card_state(self.scene, t, self.duration, self.width, self.height)
                center_y = self.height * float((self.scene.get("frame") or {}).get("center_y") or (0.47 if self.kind == "photo" else 0.50))
                paste_transformed(canvas, card, self.width / 2 + cstate["dx"], center_y + cstate["dy"], scale=cstate["scale"], angle=cstate["angle"], alpha=cstate["alpha"], blur=cstate["blur"])
        elif self.kind == "end_card":
            canvas = (self.background or Image.new("RGB", (self.width, self.height), (24, 18, 12))).copy()
            if fstate["zoom"] > 1.002:
                canvas = cover(canvas, self.width, self.height, fstate["zoom"])
            self._draw_end_card(canvas, t)
        else:
            if self.media is not None:
                canvas = cover(self.media.frame(t).convert("RGB"), self.width, self.height, fstate["zoom"])
            else:
                canvas = (self.background or Image.new("RGB", (self.width, self.height), (0, 0, 0))).copy()
            if fstate["blur"] > 0.6:
                canvas = canvas.filter(ImageFilter.GaussianBlur(fstate["blur"]))

        for index, caption in enumerate(self.scene.get("captions") or []):
            start = float(caption.get("start") or 0.0)
            end = caption.get("end")
            end = self.duration if end is None else float(end)
            if start <= t < end + 1e-6:
                layer = self._caption_layer(index, caption)
                scale, alpha = 1.0, 1.0
                age = t - start
                if age < CAPTION_POP and not caption.get("continues"):
                    # Text lands with a small overshoot instead of just appearing.
                    progress = age / CAPTION_POP
                    scale, alpha = 0.70 + 0.30 * ease_out_back(progress), _clamp(progress * 4.0)
                paste_transformed(canvas, layer, self.width / 2, self.height * self._caption_y(caption, index, layer.height), scale=scale, alpha=alpha)

        if fstate["overlay"] is not None and fstate["overlay_alpha"] > 0.003:
            canvas = Image.blend(canvas, Image.new("RGB", canvas.size, fstate["overlay"]), _clamp(fstate["overlay_alpha"]))
        return canvas

    def _draw_end_card(self, canvas: Image.Image, t: float) -> None:
        logo_at = float(self.scene.get("logo_at") if self.scene.get("logo_at") is not None else 0.15)
        cta_at = float(self.scene.get("cta_at") if self.scene.get("cta_at") is not None else min(1.0, self.duration * 0.3))
        if self._logo is not None and t >= logo_at:
            p = (t - logo_at) / 0.4
            paste_transformed(canvas, self._logo, self.width / 2, self.height * self._stack.get("logo", 0.40), scale=0.3 + 0.7 * ease_out_back(p), alpha=_clamp(p * 3.0))
        if self._button is not None and t >= cta_at:
            p = (t - cta_at) / 0.35
            pulse = 1.0 + 0.03 * math.sin(max(0.0, t - cta_at - 0.35) * 5.0) if p >= 1.0 else 1.0
            paste_transformed(canvas, self._button, self.width / 2, self.height * self._stack.get("button", 0.56), scale=(0.3 + 0.7 * ease_out_back(p)) * pulse, alpha=_clamp(p * 3.0))

    def close(self) -> None:
        if self.media is not None:
            self.media.close()


# ---------------------------------------------------------------------------
# video render
# ---------------------------------------------------------------------------

def _scene_at(scenes: list[dict[str, Any]], t: float) -> Optional[dict[str, Any]]:
    chosen = None
    for scene in scenes:
        if float(scene["start"]) <= t + 1e-6:
            chosen = scene
        else:
            break
    return chosen


def render_frames(edl: dict[str, Any], out_path: str, progress: Optional[Callable[[int, int], None]] = None) -> str:
    """Render the picture track (no audio) to ``out_path``."""
    width, height, fps = int(edl["width"]), int(edl["height"]), int(edl.get("fps") or 30)
    scenes = sorted(edl["scenes"], key=lambda item: float(item["start"]))
    mark_continued_captions(scenes)
    duration = float(edl.get("duration") or (scenes[-1]["end"] if scenes else 0.0))
    total = max(1, int(round(duration * fps)))
    title = edl.get("title") or {}
    title_layer = None
    if title.get("text"):
        style = dict(edl.get("caption_style") or {})
        size = int(style.get("title_size") or width * 0.084)
        title_layer = render_text_layer(
            str(title["text"]), kind="caption", size=size,
            fill=parse_color(title.get("color") or style.get("color"), (255, 210, 30)),
            outline=parse_color(style.get("outline"), (0, 0, 0)), outline_width=max(3, int(size * 0.10)),
            max_width=int(width * 0.86), font_override=str(style.get("font") or ""),
        )
    grain = float(edl.get("grain") or 0.0)
    rng = np.random.default_rng(7)
    grain_frames = [rng.normal(0.0, 255.0 * 0.05 * grain, (height, width, 1)).astype(np.int16) for _ in range(4)] if grain > 0 else []

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    current_id: Any = object()
    renderer: Optional[SceneRenderer] = None
    try:
        for index in range(total):
            t = index / fps
            scene = _scene_at(scenes, t)
            if scene is None:
                frame = Image.new("RGB", (width, height), (0, 0, 0))
            else:
                if scene.get("id") != current_id or renderer is None:
                    if renderer is not None:
                        renderer.close()
                    renderer = SceneRenderer(scene, edl)
                    current_id = scene.get("id")
                frame = renderer.render(t - float(scene["start"]))
                if title_layer is not None and scene.get("show_title", True) and float(title.get("start") or 0.0) <= t < float(title.get("end") if title.get("end") is not None else duration):
                    age = (t - float(title.get("start") or 0.0)) / 0.35
                    paste_transformed(frame, title_layer, width / 2, height * TITLE_Y, scale=0.85 + 0.15 * ease_out_back(age), alpha=_clamp(age * 3.0))
            data = np.asarray(frame.convert("RGB"))
            if grain_frames:
                data = np.clip(data.astype(np.int16) + grain_frames[index % len(grain_frames)], 0, 255).astype(np.uint8)
            assert encoder.stdin is not None
            encoder.stdin.write(data.tobytes())
            if progress is not None and (index % fps == 0 or index == total - 1):
                progress(index + 1, total)
    finally:
        if renderer is not None:
            renderer.close()
        if encoder.stdin is not None:
            try:
                encoder.stdin.close()
            except OSError:
                pass
        stderr = encoder.stderr.read().decode("utf-8", "replace") if encoder.stderr is not None else ""
        code = encoder.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed while encoding the picture track: {stderr[-600:]}")
    return str(out_path)


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------

def clamp_tempo(tempo: Any) -> float:
    """Speed factors outside this range stop sounding like natural speech."""
    return min(1.25, max(0.85, float(tempo or 1.0)))


def decode_audio(path: str, tempo: float = 1.0) -> np.ndarray:
    """Decode any media file's audio to float32 stereo at SAMPLE_RATE (empty if none).

    ``tempo`` > 1 plays it faster without changing pitch (used to fit a voice
    line into its slot).
    """
    tempo = clamp_tempo(tempo)
    speed = ["-af", f"atempo={tempo:.4f}"] if abs(tempo - 1.0) > 0.005 else []
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vn", *speed, "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"],
            capture_output=True, timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return np.zeros((0, 2), dtype=np.float32)
    if out.returncode != 0 or not out.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    data = np.frombuffer(out.stdout, dtype=np.float32)
    return data[: len(data) // 2 * 2].reshape(-1, 2).copy()


def synth_sfx(kind: str) -> np.ndarray:
    """Synthesize a short sound effect (stereo float32)."""
    rng = np.random.default_rng({"whoosh": 1, "click": 2, "pop": 3, "ding": 4, "swell": 5, "shutter": 6, "paper": 7, "shimmer": 8, "tap": 10}.get(kind, 9))
    if kind == "shutter":  # camera shutter: two mechanical clicks a few hundredths apart
        n = int(SAMPLE_RATE * 0.16)
        t = np.arange(n) / SAMPLE_RATE
        mono = np.zeros(n)
        for offset, level in ((0.0, 1.0), (0.075, 0.8)):
            local = np.clip(t - offset, 0.0, None)
            mono += (rng.standard_normal(n) * 0.7 + np.sin(2 * np.pi * 1800 * local)) * np.exp(-local * 110) * (t >= offset) * level * 0.45
    elif kind == "tap":  # soft finger tap on a touch screen
        n = int(SAMPLE_RATE * 0.07)
        t = np.arange(n) / SAMPLE_RATE
        mono = (np.sin(2 * np.pi * (900 * np.exp(-t * 30) + 320) * t) + rng.standard_normal(n) * 0.15) * np.exp(-t * 70) * 0.6
    elif kind == "paper":  # a photo or card flicked onto a table
        n = int(SAMPLE_RATE * 0.14)
        t = np.arange(n) / SAMPLE_RATE
        noise = rng.standard_normal(n)
        mono = (noise - np.convolve(noise, np.ones(24) / 24, mode="same")) * np.exp(-t * 34) * 0.32
        mono += np.sin(2 * np.pi * 150 * t) * np.exp(-np.clip(t - 0.05, 0, None) * 60) * (t >= 0.05) * 0.5
    elif kind == "shimmer":  # sparkly rising arpeggio for a glow / reveal
        n = int(SAMPLE_RATE * 1.0)
        t = np.arange(n) / SAMPLE_RATE
        mono = np.zeros(n)
        for step, freq in enumerate((1568.0, 1975.5, 2349.3, 3136.0, 3951.1)):
            local = np.clip(t - step * 0.07, 0.0, None)
            mono += np.sin(2 * np.pi * freq * local) * np.exp(-local * 6.0) * (t >= step * 0.07) * 0.16
    elif kind == "click":
        n = int(SAMPLE_RATE * 0.045)
        t = np.arange(n) / SAMPLE_RATE
        mono = (rng.standard_normal(n) * 0.5 + np.sin(2 * np.pi * 2400 * t)) * np.exp(-t * 130) * 0.5
    elif kind == "pop":
        n = int(SAMPLE_RATE * 0.12)
        t = np.arange(n) / SAMPLE_RATE
        freq = 520 * np.exp(-t * 14) + 140
        mono = np.sin(2 * np.pi * np.cumsum(freq) / SAMPLE_RATE) * np.exp(-t * 30) * 0.7
    elif kind == "ding":
        n = int(SAMPLE_RATE * 0.9)
        t = np.arange(n) / SAMPLE_RATE
        mono = (np.sin(2 * np.pi * 1318.5 * t) + 0.45 * np.sin(2 * np.pi * 2637 * t) + 0.2 * np.sin(2 * np.pi * 3951 * t)) * np.exp(-t * 5.5) * 0.35
        mono[: int(SAMPLE_RATE * 0.004)] *= np.linspace(0, 1, int(SAMPLE_RATE * 0.004))
    else:  # whoosh / swell: band-swept noise with a bell envelope
        seconds = 0.9 if kind == "swell" else 0.42
        n = int(SAMPLE_RATE * seconds)
        noise = rng.standard_normal(n)
        p = np.linspace(0.0, 1.0, n)
        # One-pole low-pass whose cutoff sweeps up then down gives the 'air' movement.
        coeff = 0.02 + 0.5 * np.sin(np.pi * p) ** 2
        mono = np.zeros(n)
        acc = 0.0
        for i in range(n):
            acc += coeff[i] * (noise[i] - acc)
            mono[i] = acc
        mono = (mono - np.convolve(mono, np.ones(200) / 200, mode="same")) * np.sin(np.pi * p) ** 2
        mono = mono / max(1e-6, float(np.abs(mono).max())) * 0.8
    mono = mono.astype(np.float32)
    return np.stack([mono, mono], axis=1)


def _fade(clip: np.ndarray, fade_in: float, fade_out: float) -> np.ndarray:
    n = len(clip)
    if n == 0:
        return clip
    n_in = min(n // 2, int(fade_in * SAMPLE_RATE))
    n_out = min(n // 2, int(fade_out * SAMPLE_RATE))
    if n_in > 0:
        clip[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    if n_out > 0:
        clip[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]
    return clip


def _envelope(signal: np.ndarray, window_seconds: float = 0.12) -> np.ndarray:
    mono = np.abs(signal).max(axis=1)
    window = max(1, int(window_seconds * SAMPLE_RATE))
    return np.convolve(mono, np.ones(window, dtype=np.float32) / window, mode="same")


def mix_audio(edl: dict[str, Any], out_wav: str) -> str:
    """Mix clip audio, voice, music and effects into one stereo WAV.

    Every voice line is levelled, music dips under the voice (see
    ``duck_envelope``), and the result is mastered to delivery loudness.
    """
    duration = float(edl["duration"])
    total = int(round(duration * SAMPLE_RATE))
    buses = {name: np.zeros((total, 2), dtype=np.float32) for name in ("voice", "music", "other")}

    def place(bus: str, clip: np.ndarray, at: float, gain: float) -> None:
        start = int(round(at * SAMPLE_RATE))
        if start >= total or len(clip) == 0:
            return
        if start < 0:
            clip, start = clip[-start:], 0
        end = min(total, start + len(clip))
        buses[bus][start:end] += clip[: end - start] * gain

    voice_spans: list[tuple[float, float]] = []
    for item in edl.get("audio") or []:
        path = item.get("path")
        if not path or not Path(path).exists():
            continue
        tempo = clamp_tempo(item.get("tempo"))
        clip = decode_audio(str(path), tempo)
        # trim_start / duration are given in the source's own time; a sped-up line is shorter.
        trim_start = int(float(item.get("trim_start") or 0.0) / tempo * SAMPLE_RATE)
        clip = clip[trim_start:]
        at = float(item.get("at") or 0.0)
        want = item.get("duration")
        want_n = int(float(want) / tempo * SAMPLE_RATE) if want is not None else (total - int(at * SAMPLE_RATE) if item.get("loop") else len(clip))
        if len(clip) == 0 or want_n <= 0:
            continue
        if item.get("loop") and len(clip) < want_n:
            # Crossfaded loop so a short music bed can cover the whole ad.
            cross = min(len(clip) // 4, int(0.5 * SAMPLE_RATE))
            pieces, length = [clip.copy()], len(clip)
            while length < want_n:
                nxt = clip.copy()
                if cross > 0:
                    angle = np.linspace(0.0, np.pi / 2, cross, dtype=np.float32)[:, None]
                    pieces[-1][-cross:] = pieces[-1][-cross:] * np.cos(angle) + nxt[:cross] * np.sin(angle)
                    nxt = nxt[cross:]
                pieces.append(nxt)
                length += len(nxt)
            clip = np.concatenate(pieces)
        clip = _fade(clip[:want_n].copy(), float(item.get("fade_in") or 0.01), float(item.get("fade_out") or 0.03))
        role = str(item.get("role") or "other")
        bus = "voice" if role == "voice" or item.get("duck_music") else ("music" if role == "music" else "other")
        gain = float(item.get("gain") if item.get("gain") is not None else 1.0)
        if role == "voice":
            # Lines come from different takes / sources: bring each to the same level.
            level = _speech_rms(clip)
            if level > 1e-4:
                gain *= float(np.clip(VOICE_LEVEL / level, 0.25, 8.0))
            voice_spans.append((at, at + len(clip) / SAMPLE_RATE))
        place(bus, clip, at, gain)

    for effect in edl.get("sfx") or []:
        kind = str(effect.get("kind") or "")
        if kind in SFX_KINDS:
            place("other", synth_sfx(kind), float(effect.get("at") or 0.0), float(effect.get("gain") if effect.get("gain") is not None else 0.5))

    music = buses["music"]
    if np.any(music) and voice_spans:
        music *= (1.0 - DUCK_DEPTH * duck_envelope(total, voice_spans))[:, None]
    mix = master(buses["voice"] + music + buses["other"])
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes((mix * 32767.0).astype(np.int16).tobytes())
    return str(out_wav)


def _speech_rms(clip: np.ndarray) -> float:
    """RMS of the parts of a clip that actually carry sound (pauses do not count)."""
    if len(clip) == 0:
        return 0.0
    mono = clip.mean(axis=1)
    loud = np.abs(mono) > max(1e-4, float(np.abs(mono).max()) * 0.05)
    return float(np.sqrt(np.mean(mono[loud] ** 2))) if np.any(loud) else 0.0


def duck_envelope(total: int, spans: list[tuple[float, float]], *, attack: float = 0.12, release: float = 0.45, hold_gap: float = 0.7) -> np.ndarray:
    """0..1 curve that is 1 while someone speaks.

    Built from where the lines are placed, not from the voice's own level, so
    the music does not pump between words: it dips quickly before a line,
    stays down across short pauses and comes back slowly afterwards.
    """
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] <= hold_gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    env = np.zeros(total, dtype=np.float32)
    for start, end in merged:
        lo, hi = max(0, int((start - attack) * SAMPLE_RATE)), min(total, int((end + release) * SAMPLE_RATE))
        if hi <= lo:
            continue
        t = np.arange(lo, hi, dtype=np.float32) / SAMPLE_RATE
        curve = np.minimum(np.clip((t - (start - attack)) / attack, 0.0, 1.0), np.clip(((end + release) - t) / release, 0.0, 1.0))
        env[lo:hi] = np.maximum(env[lo:hi], curve)
    return env


def measure_loudness(samples: np.ndarray) -> Optional[tuple[float, float]]:
    """(integrated LUFS, peak dBFS) of stereo float32 samples; None if it cannot be measured."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", "-", "-af", "ebur128=peak=true", "-f", "null", "-"],
            input=np.ascontiguousarray(samples, dtype=np.float32).tobytes(), capture_output=True, timeout=300,
        )
        text = out.stderr.decode("utf-8", "replace")
        loudness = re.findall(r"I:\s+(-?[\d.]+) LUFS", text)
        peak = re.findall(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", text)
        if not loudness:
            return None
        return float(loudness[-1]), (float(peak[-1]) if peak and "inf" not in peak[-1] else -99.0)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def master(mix: np.ndarray, target_lufs: float = MASTER_LUFS) -> np.ndarray:
    """Bring the finished mix to delivery loudness behind a limiter.

    Gain, limit, measure again, until the programme sits on the target: ads
    are played back to back with others, and a quiet one simply loses.
    """
    measured = measure_loudness(mix)
    if measured is None or measured[0] < -60.0:
        return np.clip(np.tanh(mix * 0.95) / np.tanh(0.95) * 0.97, -1.0, 1.0)
    level, result = measured[0], mix
    for _ in range(4):
        gained = (mix * (10 ** ((target_lufs - level) / 20.0))).astype(np.float32)
        try:
            out = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-i", "-",
                 "-af", f"alimiter=limit={MASTER_PEAK}:attack=3:release=60:level=0", "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"],
                input=gained.tobytes(), capture_output=True, timeout=300,
            )
        except (OSError, subprocess.SubprocessError):
            break
        if out.returncode != 0 or not out.stdout:
            break
        limited = np.frombuffer(out.stdout, dtype=np.float32)
        limited = limited[: len(limited) // 2 * 2].reshape(-1, 2)
        result = np.zeros_like(mix)
        result[: min(len(limited), len(mix))] = limited[: len(mix)]
        got = measure_loudness(result)
        if got is None or abs(got[0] - target_lufs) < 0.3:
            break
        level += got[0] - target_lufs
    return np.clip(result, -1.0, 1.0)


def speech_bounds(path: str) -> Optional[tuple[float, float]]:
    """(start, end) seconds of the audible part of a recording, or None when it is silent."""
    segments = split_on_silence(path, 1)
    return segments[0] if segments else None


def split_on_silence(path: str, expected: int, *, min_gap: float = 0.35, threshold: float = 0.02) -> list[tuple[float, float]]:
    """Find the spoken segments of a voice take as (start, end) seconds.

    Returns exactly ``expected`` segments when the pauses are clear enough to
    do so (keeping the longest pauses as the cuts); otherwise an empty list,
    and the caller places the take as one piece.
    """
    audio = decode_audio(path)
    if len(audio) == 0 or expected <= 0:
        return []
    env = _envelope(audio, 0.05)
    peak = float(env.max())
    if peak <= 1e-5:
        return []
    active = env > max(threshold * 0.5, peak * threshold * 4)
    idx = np.flatnonzero(active)
    if len(idx) == 0:
        return []
    first, last = int(idx[0]), int(idx[-1])
    gaps: list[tuple[int, int]] = []
    run_start = None
    for i in range(first, last + 1):
        if not active[i]:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            if (i - run_start) / SAMPLE_RATE >= min_gap:
                gaps.append((run_start, i))
            run_start = None
    if len(gaps) < expected - 1:
        return []
    gaps = sorted(sorted(gaps, key=lambda gap: gap[1] - gap[0], reverse=True)[: expected - 1])
    segments, cursor = [], first
    for gap_start, gap_end in gaps:
        segments.append((cursor / SAMPLE_RATE, gap_start / SAMPLE_RATE))
        cursor = gap_end
    segments.append((cursor / SAMPLE_RATE, (last + 1) / SAMPLE_RATE))
    pad = 0.06
    return [(max(0.0, start - pad), end + pad) for start, end in segments]


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------

def validate_edl(edl: dict[str, Any]) -> list[str]:
    """Human-readable problems that would make the render wrong; empty = ok."""
    problems: list[str] = []
    scenes = edl.get("scenes") or []
    if not scenes:
        return ["The edit has no scenes."]
    previous_end = None
    for scene in sorted(scenes, key=lambda item: float(item["start"])):
        label = f"Scene {scene.get('id')}"
        if float(scene["end"]) <= float(scene["start"]):
            problems.append(f"{label}: end is not after start.")
        if previous_end is not None and float(scene["start"]) - previous_end > 0.05:
            problems.append(f"{label}: gap of {float(scene['start']) - previous_end:.2f}s before it.")
        previous_end = float(scene["end"])
        media = scene.get("media") or {}
        if scene.get("kind") != "end_card" and not (media.get("path") and Path(media["path"]).exists()):
            problems.append(f"{label}: media file is missing ({media.get('path')}).")
    return problems


def compose(edl: dict[str, Any], out_path: str, *, progress: Optional[Callable[[str, str], None]] = None) -> str:
    """Render the EDL to the final video with its soundtrack."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    picture = out.with_name(out.stem + ".picture.mp4")
    sound = out.with_name(out.stem + ".mix.wav")

    def frames_progress(done: int, total: int) -> None:
        if progress is not None:
            progress("ad_compose_frames", f"Composing frames {done}/{total}")

    render_frames(edl, str(picture), frames_progress)
    if progress is not None:
        progress("ad_compose_audio", "Mixing soundtrack")
    mix_audio(edl, str(sound))
    result = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(picture), "-i", str(sound), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed while muxing the final ad: {result.stderr[-600:]}")
    for leftover in (picture, sound):
        try:
            leftover.unlink()
        except OSError:
            logging.debug("could not remove %s", leftover)
    return str(out)
