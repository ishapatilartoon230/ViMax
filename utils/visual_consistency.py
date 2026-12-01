"""Deterministic color-drift measurement and grade restoration for the shot chain.

Measured evidence (2026-11-27, session 20261127-135803-video1, 10 chained
shots): every clip re-rendered the previous clip's pixels and lost 2-9% of
its mean HSV saturation; over ten shots that compounded to a 42% loss
(91 -> 53), turning a vivid warm opening into a milky, washed-out ending.
The chain mechanism itself was pixel-perfect — the decay is cumulative
re-render loss, not one bad shot.

This module is the measurement (``color_drift_report``) and the fix
(``restore_frame_grade``): pure local PIL math, no API calls, no new
dependencies. See PLAN_visual_gates.md Phase 5 (5A + 5R).
"""

from __future__ import annotations

from typing import Any, Dict

from PIL import Image

# 5R acts on small leaks: this much saturation (or brightness) lost within a
# SINGLE clip triggers restoring the hand-off frame's grade.
CHAIN_RESET_DROP = 0.02
# 5A escalation threshold for the (still pending) VLM gate: a single clip
# losing this much at once is a defect, not decay.
CHAIN_SUSPECT_DROP = 0.20
# One restore step never boosts saturation beyond this factor — bigger jumps
# look artificial and amplify noise on already-muted scenes.
CHAIN_GAIN_CAP = 1.25
# Restore only this fraction of the lost brightness gap; a full pull
# overshoots legitimately darker action at a clip's end.
CHAIN_VALUE_FRACTION = 0.5

# Measurement samples at this size — stats are means, full resolution adds
# nothing but time.
_SAMPLE_SIZE = (160, 90)


def _load(path: str) -> Image.Image:
    image = Image.open(path)
    image.load()
    return image


def _frame_stats(small_rgb: Image.Image) -> Dict[str, float]:
    """Mean HSV saturation/value and RGB channel means of a small RGB image."""
    hsv_pixels = list(small_rgb.convert("HSV").getdata())
    rgb_pixels = list(small_rgb.getdata())
    count = max(1, len(hsv_pixels))
    stats: Dict[str, float] = {
        "sat": sum(pixel[1] for pixel in hsv_pixels) / count,
        "val": sum(pixel[2] for pixel in hsv_pixels) / count,
    }
    for index, name in enumerate(("r", "g", "b")):
        stats[name] = sum(pixel[index] for pixel in rgb_pixels) / count
    return stats


def _stats_for(path: str) -> Dict[str, float]:
    return _frame_stats(_load(path).convert("RGB").resize(_SAMPLE_SIZE))


def mean_saturation(path: str) -> float:
    """Mean HSV saturation (0-255) of an image file."""
    return _stats_for(path)["sat"]


def color_drift_report(start_path: str, end_path: str) -> Dict[str, Any]:
    """How much color a clip lost, measured against its OWN start frame.

    Relative by design: an absolute saturation floor would flag legitimately
    muted scenes (night, rain, overcast). Raises on unreadable images —
    callers fail open and hand over the untouched end frame.
    """
    start = _stats_for(start_path)
    end = _stats_for(end_path)
    saturation_drop = (start["sat"] - end["sat"]) / start["sat"] if start["sat"] else 0.0
    value_drop = (start["val"] - end["val"]) / start["val"] if start["val"] else 0.0
    channel_shift = max(abs(end[name] - start[name]) for name in ("r", "g", "b"))
    return {
        "start_sat": start["sat"],
        "end_sat": end["sat"],
        "saturation_drop": saturation_drop,
        "start_val": start["val"],
        "end_val": end["val"],
        "value_drop": value_drop,
        "channel_shift": channel_shift,
        "suspected": saturation_drop > CHAIN_SUSPECT_DROP or channel_shift > 30.0,
    }


def drift_needs_reset(report: Dict[str, Any], threshold: float = CHAIN_RESET_DROP) -> bool:
    """True when a clip leaked enough color to restore the hand-off frame."""
    return bool(
        report.get("saturation_drop", 0.0) > threshold
        or report.get("value_drop", 0.0) > threshold
    )


def regrade_saturation_gain(report: Dict[str, Any], gain_cap: float = CHAIN_GAIN_CAP) -> float:
    """Saturation multiplier that restores a clip's lost grade toward its start.

    Derived from the measured start/end means: gain = start_sat / end_sat,
    capped (bigger jumps look artificial and amplify noise). 1.0 when
    nothing was lost or the clip ended more saturated than it began.
    """
    start_sat = float(report.get("start_sat", 0.0) or 0.0)
    end_sat = float(report.get("end_sat", 0.0) or 0.0)
    if start_sat <= 0 or end_sat <= 0 or end_sat >= start_sat:
        return 1.0
    return min(gain_cap, start_sat / end_sat)


def restore_frame_grade(
    src_path: str,
    reference_path: str,
    dst_path: str,
    *,
    gain_cap: float = CHAIN_GAIN_CAP,
    value_fraction: float = CHAIN_VALUE_FRACTION,
) -> Dict[str, float]:
    """Write src to dst with the grade it lost relative to reference restored.

    Saturation is scaled by ``min(gain_cap, ref_sat / src_sat)``; brightness
    moves ``value_fraction`` of the way back to the reference mean. Against
    the measured 2-9% per-clip leaks the corrections stay tiny (x1.02-1.10)
    and invisible in motion, while the cumulative chain decay becomes
    ~zero-sum. Only decay is corrected — oversaturated/brighter output is
    never pulled back here (that is a defect for the future VLM gate).
    """
    src_stats = _stats_for(src_path)
    ref_stats = _stats_for(reference_path)
    saturation_factor = 1.0
    if src_stats["sat"] > 0 and ref_stats["sat"] > src_stats["sat"]:
        saturation_factor = min(gain_cap, ref_stats["sat"] / src_stats["sat"])
    value_shift = 0.0
    if ref_stats["val"] > src_stats["val"]:
        value_shift = (ref_stats["val"] - src_stats["val"]) * value_fraction

    hsv = _load(src_path).convert("HSV")
    channels = list(hsv.split())
    if saturation_factor != 1.0:
        channels[1] = channels[1].point(lambda value: min(255, int(value * saturation_factor + 0.5)))
    if value_shift:
        channels[2] = channels[2].point(lambda value: max(0, min(255, int(value + value_shift + 0.5))))
    Image.merge("HSV", channels).convert("RGB").save(dst_path)
    return {"saturation_factor": saturation_factor, "value_shift": value_shift}
