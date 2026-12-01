# NEXT STEP (planned, not yet implemented): Script2Video visual verification gates + skills hygiene + generation context

Status: plan approved-pending — implement next session. Source analysis done 2026-11-04.

## Problems being solved

1. **No review after the storyboard** — shot descriptions, keyframes, video clips, and the final video are never verified. Keyframes only get candidate *selection*, never *verification*. A bad keyframe poisons the whole chained render.
2. **Skills silently truncated** — `skills/shared.md` (5135 chars), `skills/storyboard.md` (4858), `skills/agent.md` (8389) all exceed the loader cap `MAX_SKILL_CHARS=4000` in `utils/skills.py`; their tails never reach any agent.
3. **Video model has no script understanding** — clip prompts are mechanics only (motion + audio + duration + chain instruction), no story context.
4. Dead commented-out code (e.g. `pipelines/script2video_pipeline.py:560-570`).

## Phase 1 — Visual verification gates (main ask)

- New agent `agents/visual_verifier.py` — `VisualVerifier` (VLM), built on the `BestImageSelector` multimodal pattern (b64 images, robust JSON parser, tenacity retry), returning `ReviewVerdict` from `agents/orchestrator.py`:
  - `verify_frame(frame_path, target_desc, reference_pairs)` — description match, character consistency vs portraits, prop facing, anatomy, no baked text.
  - `verify_clip(frame_paths, motion_desc, audio_desc, previous_end_frame_path, own_last_frame_path)` — all of the above + chain continuity (clip starts at previous clip's real end state; ends near own last_frame).
  - Fail-open: exception/unparseable ⇒ pass (never blocks render).
- **Gate 1 (keyframes)** in `generate_and_select_best_image` (`script2video_pipeline.py:956`): verify selected image; fail ⇒ regenerate with fix instruction (max `review.max_retries`, default 2).
- **Gate 2 (clips)** in `generate_video_for_single_shot` (`script2video_pipeline.py:908`): after save+trim, extract first/mid/last frames (helper `_extract_clip_frames`, modeled on `_ensure_video_end_frame`); fail ⇒ delete clip + regenerate with fix instruction (max 1 bounce — video is expensive).
- **Gate 3 (decomposition, text)**: reuse `_review_with_bounce` on shot descriptions vs script+storyboard in `plan_text_artifacts`.
- Config in `utils/review_config.py`: `frames: bool = True`, `clips: bool = True`, env `VIMAX_REVIEW_FRAMES` / `VIMAX_REVIEW_CLIPS`; reuse `review.model`.
- New skill `skills/visual_verification.md` (~1500 chars) registered in `STAGES`.

## Phase 2 — Skills hygiene

- Trim `shared.md`, `storyboard.md`, `agent.md` to ≤4000 chars content-preserving (their tails are already dropped by the loader, so this restores lost rules).
- Guard test in `tests/test_skills.py`: every shipped skill file ≤ `MAX_SKILL_CHARS`.

## Phase 3 — Script understanding

- Optional `context_desc` on `ShotDescription` (`interfaces/shot_description.py`): 1-2 sentences of story position/emotional state, generated at decomposition, prepended in `_build_video_prompt` as `Story context: ...`. Default None ⇒ backward compatible.

## Phase 4 — Light cleanup (no restructuring)

- Remove dead commented blocks + unused imports in touched files only.

## Tests & verification

- New `tests/test_visual_verifier.py` (verdict parsing, fail-open, gate bounces, config off ⇒ no calls); extend `tests/test_orchestrator_review.py` + `tests/test_skills.py`.
- Run: `pytest tests/test_visual_verifier.py tests/test_orchestrator_review.py tests/test_skills.py tests/test_script2video_pipeline_guards.py tests/test_vimax_adapters.py -q`, then full suite bounded (earlier background full-suite run produced no output — likely hung on a network test, pre-existing).

## Phase 5 — Color-drift chain guard (added 2026-11-27, from final_video.mp4 analysis)

Evidence (MEASURED 2026-11-27 on `.working_dir/20261127-135803-video1/script2video/final_video.mp4`,
21.6s, 10 shots — script + extracted frames kept at that session's `_drift_frames/`):
timeline saturation 91.2 → 52.9 (-42%), brightness 167.7 → 151.2; VLM audit of t=0s
"healthy vivid warm grade, no haze" vs t=20s "decisively muted and milky, blouse faint and
dusty". Per-shot start-vs-end: EVERY shot leaks saturation (2.4 / 1.6 / 3.0 / 4.7 / 6.3 /
9.0 / 7.2 / 7.9 / 8.0 / 5.9 %) and each shot's start sat == previous shot's end sat exactly
(the chain mechanism itself works perfectly). CONCLUSION: no single "guilty" shot — this is
CUMULATIVE re-render decay, like re-saving a JPEG 10 times: each clip re-renders the previous
clip's pixels and loses a little color; the loss accelerates (6-9%/shot) once the image is
muddier. The pasted external analysis ("one shot drifted at 14-15s, later shots inherited")
describes a different failure mode; video1 shows smooth compounding. Both need the same fix
family: measure per-clip drift and stop it accumulating. Root cause per code read stands:
in chained mode the ONLY reference image passed to the video model is the previous clip's end
frame (`generate_video_for_single_shot`, script2video_pipeline.py:1021-1027), and prompt-side
`[Color lock]`/`[Identity lock]` text (:1281, :1584) is not enforcement — nothing measures output.

Implementation order below is deliberate: diagnose first (5D, already proven ad-hoc on
video1), then the free check (5A), then the decay reset (5R — the primary fix for the
measured pattern), then prevention (5B), then the VLM gate (5C, merges into Phase 1 Gate 2).

**STATUS 2026-11-27 (late): 5A + 5R + the 5E config/tests for them are DONE and green
(455 tests, was 437).** New `utils/visual_consistency.py`; pipeline `_chain_hand_off_frame`
between `_ensure_video_end_frame` and the next chain copy; flags `review.chain_drift` +
`render.chain_grade_reset` (env `VIMAX_REVIEW_CHAIN_DRIFT` / `VIMAX_CHAIN_GRADE_RESET`);
tests `tests/test_visual_consistency.py`. Validated on the real video1 frames: restoring
each shot's end frame brings it back to ~1% of its start saturation, and a simulated LIVE
chain using the measured per-clip leaks ends at 86.1 instead of 51.3 — cumulative decay cut
from -44% to -6.1% (residual: shot-1's 1.6% leak is under the 2% threshold, 50% brightness
restore fraction, rounding). Simulation scripts kept in the session's `_drift_frames/`.
5B, 5C, and the 5D standalone tool remain PENDING.

### 5D. Drift diagnostics tool (do first — locates the guilty shot on a real render)

- `tools/inspect_color_drift.py`: per shot dir, print start-frame vs end-frame saturation
  (PIL `convert("HSV")`, mean S channel — no new dependency, cv2 not needed) + verdict;
  for the final concatenated video, sample N frames (reproduces the 0/5/10/15/20/25s table
  from the analysis). Read-only; works on any existing working_dir.

### 5A. Cheap deterministic drift check (no VLM cost) — DONE 2026-11-27

- New `utils/visual_consistency.py`:
  - `mean_saturation(path) -> float`
  - `color_drift_report(start_path, end_path) -> dict`: relative saturation drop, RGB
    channel-mean shifts. RELATIVE to the clip's own start frame — never an absolute
    threshold (muted/night scenes must not false-positive).
  - `suspected = saturation_relative_drop > 0.20 or any channel shift > 30/255`
    (thresholds tunable via review config).
- Call site: `_generate_all_shot_videos` right after `_ensure_video_end_frame`
  (script2video_pipeline.py:979), comparing the clip's chained start frame vs its
  `video_last_frame.png`. Emit a `chain_drift` progress event with the numbers.
  NOTE: the 0.20 "suspected" threshold is for VLM ESCALATION only; 5R below acts on
  much smaller drops (measured leak is 2-9% per shot).

### 5R. Decay-reset chain hand-off (PRIMARY fix) — DONE 2026-11-27

Idea: the end frame is both the next clip's starting pixels AND its reference — so stop
handing over decayed pixels. Before `_chain_first_frame_from_previous_clip` copies the end
frame forward, measure it against THIS clip's start frame and restore the lost grade:

- `utils/visual_consistency.py` gains `restore_frame_grade(src_path, reference_path, dst_path)`:
  PIL HSV — scale the S channel by `min(cap, ref_sat / src_sat)` (cap ~1.25), scale V toward
  the reference mean (partial, ~50% of the gap), write dst. Per-step corrections stay small
  (x1.02-1.10) and visually invisible — unlike one big fix at the end.
- Apply when drop > 0.02 (2%) or brightness drop > 2%. Cumulative decay becomes ~zero-sum
  without touching the video model or the render cost.
- Persist BOTH files per shot: `video_last_frame.png` (real end, untouched — diagnostics)
  and `chain_frame.png` (corrected hand-off used as the next clip's reference/first frame).
- Config: `render.chain_grade_reset: true` (env `VIMAX_CHAIN_GRADE_RESET`), thresholds in
  review config. Legitimate look changes (walk into shadow, sunset) fight the reset — for
  UGC single-scene ads that is acceptable and configurable off; storyboard may later mark
  intentional grade-change shots to skip the reset.
- Fallback safety: wrap in try/except, on any error hand over the untouched end frame
  (current behavior).

### 5B. Portrait-anchored video references (prevention)

- In chained mode append up to 2 FRONT portraits from `character_portraits_registry`
  (visible chars from ff/lf idxs, via `_video_prompt_characters`) after the end frame —
  the Omni tool's 3-image budget allows it (video_generator_omni_google_api.py:75).
- Prompt labels roles explicitly, extending the existing chained block (:1580):
  first image = exact starting pixels; later images = identity/wardrobe reference ONLY.
- Must include: "never composite the white studio background or re-light the scene from
  the portrait references" — portraits are pure-white-background studio shots and naive
  mixing could itself wash out the scene.

### 5C. Gate before chaining (merges into Phase 1 Gate 2)

- Order: 5A cheap check first; only on suspicion spend the `VisualVerifier.verify_clip`
  VLM call, with `color_drift` + `wardrobe_change` added to the verdict fields.
- Fail ⇒ delete `video.mp4` + `video_last_frame.png`, regenerate once with a fix
  instruction naming the measured drift ("restore the saturation and wardrobe of the
  identity reference; the previous attempt drifted to grayscale/checkered shirt").
  Second failure ⇒ keep clip, emit event, continue chain (fail-open, per Phase 1).
- Resume-safety: existing `video.mp4` is skipped (:1002) but the end-frame check still
  runs (free) so a resumed render also diagnoses its chain.

### 5E. Config, cost, tests

- `utils/review_config.py`: `chain_drift: bool = True` (env `VIMAX_REVIEW_CHAIN_DRIFT`),
  `saturation_drop_warn: 0.20`; render config `chain_grade_reset: true`
  (env `VIMAX_CHAIN_GRADE_RESET`), reset thresholds 0.02.
- VLM bounce calls hooked through `utils/usage.py` like all other Gemini calls.
- New `tests/test_visual_consistency.py`: synthetic vivid-vs-gray PIL images → verdict
  math and thresholds; config off ⇒ no checks; bounce deletes clip + end frame; chain
  continues after second failure. 5R tests: end frame 5% desaturated ⇒ chain_frame
  restored toward start (sat within ~1% of start), untouched file preserved; drop under
  threshold ⇒ chain_frame == copy; reset off ⇒ plain copy; restore exception ⇒ plain copy.

## Cost

Defaults: +1 VLM call per selected keyframe, +1 per clip, +1 regeneration only on failure (capped). Switchable via `review.frames` / `review.clips`. Phase 5 adds: 5A + 5R are free (local PIL math, no API); VLM calls only on suspected drift (5C); +1 portrait-anchored video regen cap of 1 per shot.
