"""Dialogue duration fit checks.

A dialogue line cannot be spoken faster than people speak. This module turns
each shot's dialogue (quoted lines in ``audio_desc``) into an estimated speech
duration and compares it with the shot's clip budget, producing a per-shot fit
report with concrete recommended durations.

Used as a mechanical gate: a plan whose dialogue cannot fit its shots must be
shown to the user with a recommendation — never silently rendered and cut.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple

# Energetic UGC-ad delivery, calibrated against Google Flow reference renders
# (2026-12-02): the whole 5-line Bid Whist script spoken inside ONE 10s take,
# continuous speech with no pause longer than ~0.16s — ≈3.5-4.5 words/s.
# The old 2.8 w/s "natural conversational" pace planned 22s scripts as 28s
# and produced the slow, dead-air delivery of video16.
WORDS_PER_SECOND = 3.5
# Indic scripts (Gujarati, Devanagari, Bengali, Tamil, Telugu, ...): words
# carry more syllables than English ones, so the same energy speaks fewer
# words per second. Applied per line by script detection.
INDIC_WORDS_PER_SECOND = 3.0
# Natural beat between consecutive lines (turn-taking). Flow's measured gaps
# between lines run 0.12-0.29s.
SECONDS_BETWEEN_LINES = 0.2
# Emotional delivery room: emphasis and the expression beat around a line.
# Energetic ads keep this small — Flow lands exclamations at full speed.
EMOTION_DELIVERY_FACTOR = 1.1
# Clip-edge tail slack: a budget sitting exactly AT the emotional estimate
# ends the clip on the line's last syllable — natural pacing variance then
# cuts it (video2: shots at +0.0s slack were audibly clipped even though the
# delivered durations matched the plan exactly). A small fixed tail keeps
# the clip edge off the speech; only boundary-tight shots grow.
EMOTION_TAIL_SLACK = 0.3
# A plan is still accepted when its speech estimate runs up to this multiple
# of the shot budget — models pace lines naturally inside the clip (the
# clip_short detector catches a real overrun after render).
OVERAGE_TOLERANCE = 1.15
# Share of the clip reserved for pacing/reaction after the last line.
REQUIRED_HEADROOM = 0.15
# A shot is "over" (hard fail) when speech alone exceeds the budget.
TIGHT_THRESHOLD = 0.85


class DialogueFitError(ValueError):
    """A plan's dialogue cannot fit its shot budgets even after extension.

    Raised by pipeline gates only when mechanically extending the shot to its
    recommended duration was impossible (the total-duration cap blocks it), so
    callers can tell a deterministic refusal apart from a transient failure.
    """

# Straight quotes AND typographic quotes: scripts pasted from Docs/WhatsApp
# (common for Gujarati/Hindi) use “...”; a straight-quote-only parser saw no
# dialogue at all, so every timing gate silently passed.
_QUOTED_LINE_RE = re.compile(r'"([^"]{2,})"|“([^”]{2,})”')
# Indic Unicode blocks: Devanagari U+0900 through Malayalam/Sinhala U+0DFF
# (Gujarati is U+0A80-U+0AFF).
_INDIC_CHAR_RE = re.compile(r"[ऀ-෿]")
_LETTER_RE = re.compile(r"[^\W\d_]", re.UNICODE)


def extract_quoted_lines(text: Any) -> List[str]:
    """Every quoted span (straight or typographic quotes), stripped."""
    lines: List[str] = []
    for straight, curly in _QUOTED_LINE_RE.findall(str(text or "")):
        line = (straight or curly).strip()
        if line:
            lines.append(line)
    return lines


def extract_dialogue_lines(audio_desc: Any) -> List[str]:
    return extract_quoted_lines(audio_desc)


def is_indic_line(line: str) -> bool:
    """True when most of the line's letters are in an Indic script."""
    text = str(line or "")
    indic = len(_INDIC_CHAR_RE.findall(text))
    letters = len(_LETTER_RE.findall(text)) + indic
    return indic > 0 and indic * 2 >= letters


def line_words_per_second(line: str) -> float:
    return INDIC_WORDS_PER_SECOND if is_indic_line(line) else WORDS_PER_SECOND


def estimate_speech_seconds(lines: List[str], words_per_second: float | None = None) -> float:
    """Estimated time to deliver the lines at energetic ad pace, including
    the beats between lines. The rate is chosen per line from its script
    (English vs Indic) unless ``words_per_second`` forces one rate."""
    if not lines:
        return 0.0
    speech = 0.0
    for line in lines:
        rate = words_per_second if words_per_second else line_words_per_second(line)
        speech += len(line.split()) / rate if rate > 0 else 0.0
    pauses = SECONDS_BETWEEN_LINES * (len(lines) - 1)  # natural beat between speakers/lines
    return round(speech + pauses, 2)


def emotional_delivery_seconds(lines: List[str], words_per_second: float | None = None) -> float:
    """Speech time scaled for emotional delivery: the slower expressive pace
    with emphasis and natural beats folded into the margin. This is what a
    shot must budget for its dialogue to land WITH its emotion; zero when
    there is no dialogue."""
    speech = estimate_speech_seconds(lines, words_per_second)
    if speech <= 0:
        return 0.0
    return round(speech * EMOTION_DELIVERY_FACTOR, 1)


def dialogue_fit_for_shot(
    shot: Any,
    default_seconds: float,
    overage_tolerance: float = OVERAGE_TOLERANCE,
    per_shot_cap: float | None = None,
) -> Dict[str, Any]:
    """Fit report for one shot (dict or model with audio_desc/duration_seconds).

    The budget is what the renderer will REALLY generate: the stated
    duration clamped to ``per_shot_cap`` (one generation call never returns a
    longer clip). Comparing against the stated duration instead was the
    video16 bug: a 7.4s-stated, two-speaker shot "fit", was rendered as a
    3.3s clip, and the second speaker's line was silently dropped.

    Status bands: ``fits`` when speech lands inside the planning headroom,
    ``tight`` when it runs up to ``overage_tolerance`` × the budget (accepted
    — models pace lines naturally inside the clip), ``over`` beyond that
    (hard fail: the lines cannot complete).
    """
    if isinstance(shot, dict):
        audio_desc = shot.get("audio_desc", "")
        duration = shot.get("duration_seconds")
    else:
        audio_desc = getattr(shot, "audio_desc", "") or ""
        duration = getattr(shot, "duration_seconds", None)
    stated = float(duration) if isinstance(duration, (int, float)) and duration > 0 else float(default_seconds)
    budget = min(stated, float(per_shot_cap)) if per_shot_cap else stated
    lines = extract_dialogue_lines(audio_desc)
    needed = estimate_speech_seconds(lines)
    emotional = emotional_delivery_seconds(lines)
    tolerance = max(1.0, float(overage_tolerance))
    if not lines or needed <= budget * (1.0 - REQUIRED_HEADROOM):
        status = "fits"
    elif needed <= budget * tolerance:
        status = "tight"
    else:
        status = "over"
    recommended = None
    if lines and budget + 1e-6 < emotional + EMOTION_TAIL_SLACK:
        # The target fits the dialogue WITH its emotional delivery plus a
        # tail so the clip edge never lands on the last syllable, at the
        # script's own 0.1s granularity.
        recommended = round(emotional + EMOTION_TAIL_SLACK, 1)
    return {
        "lines": lines,
        "line_count": len(lines),
        "words": sum(len(line.split()) for line in lines),
        "estimated_speech_seconds": needed,
        "emotional_seconds": emotional,
        "stated_seconds": stated,
        "budget_seconds": budget,
        "capped": budget + 1e-6 < stated,
        "status": status,
        "recommended_seconds": recommended,
    }


def _needs_extension(fit: Dict[str, Any]) -> bool:
    """A shot needs more time when its dialogue WITH emotional delivery (the
    slower expressive pace) plus the clip-edge tail does not fit the budget.

    Raw speech that fits inside the emotional budget is left alone. The
    tolerance band survives only AT the hard clip cap, where
    :func:`extend_over_budget_shots` accepts a tight overshoot — the video
    model paces it (Flow-proven).
    """
    return bool(fit["lines"]) and fit["budget_seconds"] + 1e-6 < fit.get("emotional_seconds", 0.0) + EMOTION_TAIL_SLACK


def dialogue_fit_report(
    shots: List[Any],
    default_seconds: float,
    overage_tolerance: float = OVERAGE_TOLERANCE,
    per_shot_cap: float | None = None,
) -> Dict[str, Any]:
    per_shot = [dialogue_fit_for_shot(shot, default_seconds, overage_tolerance, per_shot_cap) for shot in shots]
    over = [index for index, fit in enumerate(per_shot) if fit["status"] == "over"]
    tight = [index for index, fit in enumerate(per_shot) if fit["status"] == "tight"]
    extension = [index for index, fit in enumerate(per_shot) if _needs_extension(fit)]
    return {
        "per_shot": per_shot,
        "over_shots": over,
        "tight_shots": tight,
        "extension_shots": extension,
        "all_fit": not over,
    }


def dialogue_fit_error_message(report: Dict[str, Any], max_clip_seconds: float | None = None) -> str | None:
    """Actionable error listing each unfittable shot with its recommendation.

    When ``max_clip_seconds`` is given and a shot's recommended duration
    exceeds it, the recommendation becomes splitting the shot: the video
    model cannot generate a longer clip in one take, so extending is not an
    option and a silent cut (the observed failure) is the only alternative.
    """
    if report["all_fit"]:
        return None
    parts = []
    for index in report["over_shots"]:
        fit = report["per_shot"][index]
        lines = " / ".join(f'"{line}"' for line in fit["lines"])
        recommended = fit.get("recommended_seconds")
        if max_clip_seconds is not None and isinstance(recommended, (int, float)) and recommended > max_clip_seconds:
            advice = (
                f"Recommended: split this shot into two shots — one clip can be at most "
                f"{max_clip_seconds:g}s, so extending to {recommended:g}s would silently cut the dialogue."
            )
        else:
            advice = f"Recommended: extend this shot to {recommended}s (or split its lines into separate shots)."
        if fit.get("capped"):
            advice = (
                f"The shot states {fit['stated_seconds']:g}s but one clip can be at most {fit['budget_seconds']:g}s, "
                "so it would be rendered at the cap and its later lines dropped. " + advice
            )
        parts.append(
            f"Shot {index}: {fit['words']} words of dialogue ({lines}) need about {fit['estimated_speech_seconds']:g}s "
            f"but the shot is only {fit['budget_seconds']:g}s — the lines cannot complete and will be cut. "
            + advice
        )
    return "Dialogue cannot fit its shot budgets. " + " ".join(parts)


# A donated-from shot is never shrunk below this — clips under ~2s read as
# glitches, whatever their dialogue content.
MIN_DONOR_SECONDS = 2.0


def _set_duration_seconds(shot: Any, seconds: float) -> None:
    if isinstance(shot, dict):
        shot["duration_seconds"] = seconds
    else:
        setattr(shot, "duration_seconds", seconds)


def _effective_budget(shot: Any, default_seconds: float, per_shot_cap: float) -> float:
    duration = shot.get("duration_seconds") if isinstance(shot, dict) else getattr(shot, "duration_seconds", None)
    if isinstance(duration, (int, float)) and duration > 0:
        return min(float(duration), per_shot_cap)
    return float(default_seconds)


def rebalance_over_budget_shots(
    shots: List[Any],
    default_seconds: float,
    max_total_seconds: float,
    per_shot_cap: float = 60.0,
) -> List[Dict[str, Any]]:
    """Fit over-budget dialogue into the plan, keeping the requested total.

    Like hosted video tools (Flow/Veo), the dialogue must land inside the
    requested time, not stretch it. Two strategies, tried in order:

    1. **Rebalance**: borrow the missing seconds from dialogue-light shots in
       the same plan (never below their own speech time or ``MIN_DONOR_SECONDS``),
       so the plan's total — the duration the user asked for — is unchanged.
    2. **Extend**: grow the total up to ``max_total_seconds`` (see
       :func:`extend_over_budget_shots`).

    All-or-nothing: when neither strategy can fit every line, nothing is
    changed and ``[]`` is returned so the caller's validation raises with the
    split-lines recommendation instead. Returns the applied adjustments;
    donor records carry ``"source": "donor"``.
    """
    report = dialogue_fit_report(shots, default_seconds, per_shot_cap=per_shot_cap)
    if not report["extension_shots"]:
        return []

    targets: Dict[int, float] = {}
    deficit = 0.0
    for index in report["extension_shots"]:
        fit = report["per_shot"][index]
        recommended = float(fit.get("recommended_seconds") or (fit["estimated_speech_seconds"] + 0.5))
        target = min(recommended, per_shot_cap)
        if target <= fit["budget_seconds"]:
            # Cap-bound: an "over" shot beyond the cap still goes through the
            # extend fallback (refusal path); a tight overshoot at the cap is
            # accepted - the model paces it (proven by real Flow renders).
            if fit["status"] == "over":
                return extend_over_budget_shots(shots, default_seconds, max_total_seconds, per_shot_cap)
            continue
        if fit["estimated_speech_seconds"] > target and fit["status"] == "over":
            return extend_over_budget_shots(shots, default_seconds, max_total_seconds, per_shot_cap)
        targets[index] = target
        deficit += target - fit["budget_seconds"]

    donors: List[Tuple[int, float, float]] = []  # (index, budget, spare)
    for index, fit in enumerate(report["per_shot"]):
        if index in targets or _needs_extension(fit):
            continue
        spare = fit["budget_seconds"] - max(fit["estimated_speech_seconds"], MIN_DONOR_SECONDS)
        if spare > 0:
            donors.append((index, fit["budget_seconds"], round(spare, 2)))
    donors.sort(key=lambda item: -item[2])  # richest donor first

    donations: List[Tuple[int, float, float]] = []  # (index, from, to)
    remaining = round(deficit, 2)
    original_values: Dict[int, Any] = {
        index: (shot.get("duration_seconds") if isinstance(shot, dict) else getattr(shot, "duration_seconds", None))
        for index, shot in enumerate(shots)
    }
    for index, budget, spare in donors:
        if remaining <= 1e-6:
            break
        take = min(spare, remaining)
        donations.append((index, budget, round(budget - take, 2)))
        remaining = round(remaining - take, 2)
    if remaining > 1e-6:
        # Donors cannot cover the overage: grow the total within the cap.
        return extend_over_budget_shots(shots, default_seconds, max_total_seconds, per_shot_cap)

    for index, target in targets.items():
        _set_duration_seconds(shots[index], target)
    for index, _from, to in donations:
        _set_duration_seconds(shots[index], to)
    if not dialogue_fit_report(shots, default_seconds, per_shot_cap=per_shot_cap)["all_fit"]:  # safety: undo
        for index, value in original_values.items():
            if value is None:
                shot = shots[index]
                if isinstance(shot, dict):
                    shot.pop("duration_seconds", None)
                else:
                    setattr(shot, "duration_seconds", None)
            else:
                _set_duration_seconds(shots[index], float(value))
        return []

    adjustments: List[Dict[str, Any]] = []
    for index, target in targets.items():
        fit = report["per_shot"][index]
        adjustments.append(
            {
                "shot": index,
                "from_seconds": fit["budget_seconds"],
                "to_seconds": target,
                "estimated_speech_seconds": fit["estimated_speech_seconds"],
                "words": fit["words"],
                "source": "rebalance",
            }
        )
    for index, from_budget, to_budget in donations:
        adjustments.append({"shot": index, "from_seconds": from_budget, "to_seconds": to_budget, "source": "donor"})
    return adjustments


def extend_over_budget_shots(
    shots: List[Any],
    default_seconds: float,
    max_total_seconds: float,
    per_shot_cap: float = 60.0,
) -> List[Dict[str, Any]]:
    """Mechanically extend over-budget shots so their dialogue fits.

    Each unfit shot's explicit ``duration_seconds`` becomes the fit report's
    own recommendation (speech time + headroom, rounded up) — the dialogue
    itself is never cut or compressed. All-or-nothing: when any extension
    cannot clear its shot (recommendation above the per-shot cap) or the
    extensions would push the plan past ``max_total_seconds``, nothing is
    changed and ``[]`` is returned so the caller's validation raises with the
    split-lines recommendation instead. Returns the applied adjustments.
    """
    report = dialogue_fit_report(shots, default_seconds, per_shot_cap=per_shot_cap)
    if not report["extension_shots"]:
        return []
    planned: List[Dict[str, Any]] = []
    for index in report["extension_shots"]:
        fit = report["per_shot"][index]
        recommended = float(fit.get("recommended_seconds") or (fit["estimated_speech_seconds"] + 0.5))
        target = min(recommended, per_shot_cap)
        if target <= fit["budget_seconds"] or fit["estimated_speech_seconds"] > target:
            if fit["status"] == "tight":
                continue  # tight overshoot at the cap: accepted, the model paces it
            return []
        planned.append(
            {
                "shot": index,
                "from_seconds": fit["budget_seconds"],
                "to_seconds": target,
                "estimated_speech_seconds": fit["estimated_speech_seconds"],
                "words": fit["words"],
            }
        )
    projected_total = round(
        sum(_effective_budget(shot, default_seconds, per_shot_cap) for shot in shots)
        + sum(item["to_seconds"] - item["from_seconds"] for item in planned),
        2,
    )
    if projected_total > max_total_seconds + 1e-6:
        return []
    for item in planned:
        _set_duration_seconds(shots[item["shot"]], item["to_seconds"])
    return planned


def extend_storyboard_files(
    storyboard_path: str,
    video_seconds: float,
    max_total_seconds: float,
    per_shot_cap: float = 60.0,
    shots_dir: str | None = None,
) -> List[Dict[str, Any]]:
    """Apply the mechanical extension to a storyboard persisted on disk.

    Render entry points see plans that were planned or bounced earlier: their
    ``storyboard.json`` can still carry the script's own too-fast durations
    (e.g. a review bounce regenerated it from the script) even though
    extension is possible. Loads the storyboard (plain dicts), applies
    :func:`extend_over_budget_shots`, and persists the result — the storyboard
    file itself and, when ``shots_dir`` is given, each existing
    ``shots/<idx>/shot_description.json`` so the decomposed artifacts stay in
    sync with the fitted budgets. Returns the applied adjustments; ``[]`` when
    the file is missing/unreadable or nothing needed changing.
    """
    try:
        with open(storyboard_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    adjustments = extend_over_budget_shots(payload, float(video_seconds), float(max_total_seconds), per_shot_cap=per_shot_cap)
    if not adjustments:
        return []
    try:
        with open(storyboard_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=4)
    except OSError:
        return []
    if shots_dir:
        for item in adjustments:
            shot_path = os.path.join(shots_dir, str(item["shot"]), "shot_description.json")
            if not os.path.exists(shot_path):
                continue
            try:
                with open(shot_path, "r", encoding="utf-8") as f:
                    shot_payload = json.load(f)
                if isinstance(shot_payload, dict):
                    shot_payload["duration_seconds"] = item["to_seconds"]
                    with open(shot_path, "w", encoding="utf-8") as f:
                        json.dump(shot_payload, f, ensure_ascii=False, indent=4)
            except (OSError, json.JSONDecodeError):
                continue
    return adjustments


# --- Long takes -------------------------------------------------------------
#
# Google Flow renders a whole 20s ad as two continuous ~10s takes: one camera,
# no cuts, speech filling the clip. Scripts, however, are written as many short
# "Shot N" beats (video16: 7 beats of 2-4s), and rendering each beat as its own
# generation gives 7 chopped clips, re-anchored every 3s, with dead air at
# every seam. The beats are merged mechanically into continuous takes of up to
# the single-clip cap — the dialogue of every beat is kept verbatim and in
# order; only the number of generation calls changes.

# Stated beat seconds a take may compress (action beats play a little faster;
# dialogue is checked separately and never compressed): 13s of beats -> 10s.
TAKE_COMPRESSION_TOLERANCE = 1.3
# A closing take shorter than this folds into the previous take when the
# combined dialogue still fits; its stated time may compress up to this factor.
MIN_TAIL_TAKE_SECONDS = 6.0
TAIL_FOLD_COMPRESSION = 1.6


def _stated_seconds(shot: Any, default_seconds: float) -> float:
    duration = shot.get("duration_seconds") if isinstance(shot, dict) else getattr(shot, "duration_seconds", None)
    return float(duration) if isinstance(duration, (int, float)) and duration > 0 else float(default_seconds)


def _shot_value(shot: Any, name: str, default: Any = None) -> Any:
    value = shot.get(name, default) if isinstance(shot, dict) else getattr(shot, name, default)
    return default if value is None else value


_SCENE_BREAK_RE = re.compile(
    r"\b(flash[- ]?back|flash[- ]?forward|present[- ]day|(years?|decades?|months?) (later|earlier|ago|before)|"
    r"(a|another|one more|nostalgic|distant|fond|childhood) memory|memory (of|from)|transition(s|ing)? to|cuts? to|meanwhile|"
    r"back in (the )?('?\d{2}|\d{4})s?)\b",
    re.IGNORECASE,
)


def is_scene_break(shot: Any) -> bool:
    """Whether a shot starts a new scene (other place / time / character age).

    A scene break is a hard cut: the shot must not be merged into the previous
    continuous take, and its clip must not start from the previous clip's last
    frame — chaining across a break makes the video model open on the OLD
    scene and morph into the new one a couple of seconds late (video21: the
    present-day grandmother appeared 2s after her cut point).

    The planner's ``new_scene`` flag is authoritative; clear wording in the
    shot's own description ("flashback", "present day", "a memory from...",
    "years later") is the mechanical fallback when the flag was not set.
    """
    if bool(_shot_value(shot, "new_scene", False)):
        return True
    text = str(_shot_value(shot, "visual_desc", ""))
    if text.lstrip().startswith("ONE CONTINUOUS TAKE"):
        return False  # a merged take's beats are continuous by construction
    return bool(_SCENE_BREAK_RE.search(text[:400]))


def plan_long_takes(
    shots: List[Any],
    default_seconds: float,
    take_cap: float,
    compression: float = TAKE_COMPRESSION_TOLERANCE,
) -> List[List[int]]:
    """Group consecutive shots into continuous takes (lists of shot indices).

    Greedy, order-preserving: the next beat joins the current take while the
    take's stated seconds stay within ``take_cap * compression`` AND its
    combined dialogue (energetic pace, beats between lines included) still
    fits inside ``take_cap`` — a merge never creates a take whose lines cannot
    complete.
    """
    groups: List[List[int]] = []
    current: List[int] = []
    current_seconds = 0.0
    current_lines: List[str] = []
    for index, shot in enumerate(shots):
        seconds = _stated_seconds(shot, default_seconds)
        lines = extract_dialogue_lines(_shot_value(shot, "audio_desc", ""))
        if current:
            candidate_seconds = current_seconds + seconds
            candidate_speech = estimate_speech_seconds(current_lines + lines)
            # A scene break always starts a new take: different places or eras
            # cannot be one continuous shot.
            if not is_scene_break(shot) and candidate_seconds <= take_cap * compression + 1e-6 and candidate_speech <= take_cap + 1e-6:
                current.append(index)
                current_seconds = candidate_seconds
                current_lines.extend(lines)
                continue
            groups.append(current)
        current = [index]
        current_seconds = seconds
        current_lines = list(lines)
    if current:
        groups.append(current)
    # A short closing take (an outro beat or two) folds into the previous take
    # instead of becoming its own generation — the planner's per-beat seconds
    # often carry slack, and a 5s tail clip re-anchors the chain for nothing
    # (video16's storyboard: 10s + 10s + 5.8s -> 10s + 10s). Dialogue must still
    # fit the cap; only stated action time is compressed.
    if len(groups) >= 2:
        tail, previous = groups[-1], groups[-2]
        tail_seconds = sum(_stated_seconds(shots[i], default_seconds) for i in tail)
        combined = previous + tail
        combined_seconds = sum(_stated_seconds(shots[i], default_seconds) for i in combined)
        combined_lines = [line for i in combined for line in extract_dialogue_lines(_shot_value(shots[i], "audio_desc", ""))]
        if (
            not is_scene_break(shots[tail[0]])
            and tail_seconds < MIN_TAIL_TAKE_SECONDS
            and combined_seconds <= take_cap * TAIL_FOLD_COMPRESSION + 1e-6
            and estimate_speech_seconds(combined_lines) <= take_cap + 1e-6
        ):
            groups[-2:] = [combined]
    return groups


def _merged_take_payload(members: List[Any], default_seconds: float, take_cap: float) -> Dict[str, Any]:
    stated = [_stated_seconds(shot, default_seconds) for shot in members]
    total = sum(stated) or float(len(members))
    take_seconds = round(min(total, take_cap), 1)
    scale = take_seconds / total
    beats: List[str] = []
    cursor = 0.0
    for number, (shot, seconds) in enumerate(zip(members, stated), start=1):
        end = cursor + seconds * scale
        beats.append(f"Beat {number} ({cursor:.1f}-{end:.1f}s): {str(_shot_value(shot, 'visual_desc', '')).strip()}")
        cursor = end
    visual = (
        f"ONE CONTINUOUS TAKE of {take_seconds:g}s — no cuts, the camera keeps rolling and the framing of Beat 1 "
        "holds for the whole take (shot-size words in later beats describe emphasis, not a cut). The beats flow "
        "back-to-back with no pauses or dead air between them:\n" + "\n".join(beats)
    )
    audio = " ".join(str(_shot_value(shot, "audio_desc", "")).strip() for shot in members if _shot_value(shot, "audio_desc", ""))
    return {
        "is_last": bool(_shot_value(members[-1], "is_last", False)),
        "new_scene": is_scene_break(members[0]),
        "cam_idx": _shot_value(members[0], "cam_idx", 0),
        "visual_desc": visual,
        "audio_desc": audio,
        "duration_seconds": take_seconds,
    }


def merge_shots_into_takes(
    shots: List[Any],
    default_seconds: float,
    take_cap: float,
    compression: float = TAKE_COMPRESSION_TOLERANCE,
) -> Tuple[List[Any], List[List[int]]]:
    """Merge consecutive shots into continuous takes (see :func:`plan_long_takes`).

    Returns ``(new_shots, groups)``. Shots keep their input type (pydantic
    models are rebuilt via ``model_validate``); indices are renumbered from 0.
    A single-member group is the original shot unchanged apart from ``idx``.
    When nothing merges, the input list is returned as-is.
    """
    groups = plan_long_takes(shots, default_seconds, take_cap, compression)
    if all(len(group) == 1 for group in groups):
        return shots, groups
    breaks = [index > 0 and is_scene_break(shots[group[0]]) for index, group in enumerate(groups)]
    merged: List[Any] = []
    for new_idx, group in enumerate(groups):
        members = [shots[i] for i in group]
        first = members[0]
        if len(group) == 1:
            payload = first.model_dump() if hasattr(first, "model_dump") else dict(first)
        else:
            payload = _merged_take_payload(members, default_seconds, take_cap)
        payload["idx"] = new_idx
        payload["is_last"] = new_idx == len(groups) - 1
        payload["new_scene"] = bool(breaks[new_idx])
        merged.append(type(first).model_validate(payload) if hasattr(type(first), "model_validate") else payload)
    return merged, groups
