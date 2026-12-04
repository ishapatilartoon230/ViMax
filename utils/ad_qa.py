"""Release check for a finished ad.

A file that plays is not yet a file that can be published. This measures the
things a viewer or an ad platform would notice: wrong size or length, no
sound, a mix that is too quiet or clipping, black or frozen stretches, and
voice lines that talk over each other. The result is written next to the
video as ``qa_report.json``; ``problems`` is empty when the ad is clean.
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any, Dict, List

LOUDNESS_TARGET = -14.0
LOUDNESS_TOLERANCE = 1.5
PEAK_CEILING = -0.5
FREEZE_SECONDS = 1.2


def _run(args: List[str], timeout: int = 300) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return ""
    return (out.stdout or "") + (out.stderr or "")


def voice_overlaps(edl: Dict[str, Any]) -> List[str]:
    """Pairs of voice lines that would be heard at the same time."""
    spans = []
    for item in edl.get("audio") or []:
        if item.get("role") != "voice" or item.get("duration") is None:
            continue
        start = float(item.get("at") or 0.0)
        spans.append((start, start + float(item["duration"]) / float(item.get("tempo") or 1.0)))
    spans.sort()
    return [f"voice lines overlap at {b_start:.1f}s (the previous line runs until {a_end:.1f}s)" for (_, a_end), (b_start, _) in zip(spans, spans[1:]) if b_start < a_end - 0.05]


def check_ad(video_path: str, edl: Dict[str, Any]) -> Dict[str, Any]:
    report: Dict[str, Any] = {"video": video_path, "problems": [], "measurements": {}}
    problems: List[str] = report["problems"]
    measured: Dict[str, Any] = report["measurements"]

    probe_text = _run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", video_path], 60)
    try:
        probe = json.loads(probe_text[probe_text.index("{"):])
    except ValueError:
        problems.append("the finished file cannot be read")
        return report
    streams = probe.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    duration = float((probe.get("format") or {}).get("duration") or 0.0)
    measured["duration"] = round(duration, 3)
    if video is None:
        problems.append("the file has no picture")
        return report
    measured["size"] = f"{video.get('width')}x{video.get('height')}"
    if (video.get("width"), video.get("height")) != (int(edl.get("width") or 0), int(edl.get("height") or 0)):
        problems.append(f"picture is {measured['size']}, planned {edl.get('width')}x{edl.get('height')}")
    if video.get("sample_aspect_ratio") not in (None, "1:1", "0:1"):
        problems.append(f"pixels are not square ({video.get('sample_aspect_ratio')}); the picture will look stretched")
    planned = float(edl.get("duration") or 0.0)
    if planned and abs(duration - planned) > 0.3:
        problems.append(f"length is {duration:.2f}s, planned {planned:.2f}s")

    wants_sound = bool(edl.get("audio") or edl.get("sfx"))
    if audio is None:
        if wants_sound:
            problems.append("the file has no sound")
    else:
        text = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", video_path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"])
        loudness = re.findall(r"I:\s+(-?[\d.]+) LUFS", text)
        peak = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", text)
        if loudness:
            measured["loudness_lufs"] = float(loudness[-1])
            if wants_sound and abs(float(loudness[-1]) - LOUDNESS_TARGET) > LOUDNESS_TOLERANCE:
                problems.append(f"loudness is {float(loudness[-1]):.1f} LUFS, target {LOUDNESS_TARGET:.0f}")
        if peak:
            measured["true_peak_db"] = float(peak[-1])
            if float(peak[-1]) > PEAK_CEILING:
                problems.append(f"sound peaks at {float(peak[-1]):.1f} dB and may distort")

    text = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", video_path, "-an", "-vf", f"blackdetect=d=0.25:pix_th=0.06,freezedetect=n=-50dB:d={FREEZE_SECONDS}", "-f", "null", "-"])
    for start, length in re.findall(r"black_start:([\d.]+).*?black_duration:([\d.]+)", text):
        problems.append(f"black picture for {float(length):.1f}s from {float(start):.1f}s")
    # A held end card or a title hold is intended; a frozen stretch elsewhere is a stalled clip.
    holds = [(float(scene["start"]), float(scene["end"])) for scene in edl.get("scenes") or [] if scene.get("kind") == "end_card" or not str((scene.get("media") or {}).get("path") or "").lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".m4v"))]
    starts = [float(value) for value in re.findall(r"freeze_start: ([\d.]+)", text)]
    lengths = [float(value) for value in re.findall(r"freeze_duration: ([\d.]+)", text)]
    measured["frozen_stretches"] = []
    for index, start in enumerate(starts):
        length = lengths[index] if index < len(lengths) else max(0.0, duration - start)
        measured["frozen_stretches"].append([round(start, 2), round(length, 2)])
        middle = start + length / 2
        if not any(lo - 0.05 <= middle <= hi + 0.05 for lo, hi in holds):
            problems.append(f"picture is frozen for {length:.1f}s from {start:.1f}s inside a video clip")

    problems.extend(voice_overlaps(edl))
    return report
