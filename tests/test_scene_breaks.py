"""Scene breaks: a new place / era / character age is a hard cut.

Regression for video21: the present-day grandmother appeared ~2s late because
her clip was chained from the last frame of the 1990s memory, so the video
model opened on the young woman and morphed. A scene break must (1) never be
merged into the previous continuous take and (2) start from its own keyframe.
"""

import asyncio
import os

from interfaces.shot_description import ShotBriefDescription
from pipelines.script2video_pipeline import Script2VideoPipeline
from utils.dialogue_fit import is_scene_break, merge_shots_into_takes, plan_long_takes

BEATS = [
    ("A cozy vintage kitchen. Four friends sit around a wooden table, playing Bid Whist.", '[Speaker] Woman: "Remember when we played every Friday?"', 3),
    ("A nostalgic memory of younger friends playing cards at a lively downtown gathering.", '[Speaker] Young Woman: "Back in \'86, nobody could beat me!"', 3),
    ("Another memory from the 1990s. Friends sit around a card table.", '[Speaker] Woman: "And I always got the Big Joker!"', 3),
    ("Transition to the present day. An elderly woman sits at her kitchen table with her phone.", '[Speaker] Elderly Woman: "Now I can play anytime!"', 3),
    ("The elderly woman smiles warmly, looking up from her phone.", '[Speaker] Elderly Woman: "It still feels like the kitchen table!"', 3),
    ("POV close-up downward angle of the smartphone held over the same table.", "", 2),
]


def _shots():
    return [ShotBriefDescription(idx=i, is_last=i == len(BEATS) - 1, cam_idx=0, visual_desc=v, audio_desc=a, duration_seconds=d) for i, (v, a, d) in enumerate(BEATS)]


def test_wording_and_flag_mark_scene_breaks():
    assert [is_scene_break(shot) for shot in _shots()] == [False, True, True, True, False, False]
    plain = ShotBriefDescription(idx=1, is_last=False, cam_idx=0, visual_desc="A medium shot in a lively 1980s gathering space.", audio_desc="", new_scene=True)
    assert is_scene_break(plain), "the planner's new_scene flag is authoritative"
    same = ShotBriefDescription(idx=1, is_last=False, cam_idx=1, visual_desc="A close-up of her hands on the cards at the same table.", audio_desc="")
    assert not is_scene_break(same), "a new angle of the same scene is not a break"


def test_long_takes_never_merge_across_a_scene_break():
    shots = _shots()
    assert plan_long_takes(shots, 8.0, 10.0) == [[0], [1], [2], [3, 4, 5]]
    merged, _ = merge_shots_into_takes(shots, 8.0, 10.0)
    assert [(shot.duration_seconds, shot.new_scene) for shot in merged] == [(3.0, False), (3.0, True), (3.0, True), (8.0, True)]
    # the merged take keeps the break flag even though its text now starts with the take header
    assert is_scene_break(merged[3])


def test_without_breaks_merging_is_unchanged():
    shots = [ShotBriefDescription(idx=i, is_last=i == 2, cam_idx=0, visual_desc=f"She plays card {i} at the table.", audio_desc="", duration_seconds=3) for i in range(3)]
    assert plan_long_takes(shots, 8.0, 10.0) == [[0, 1, 2]]


def test_scene_break_clip_starts_from_its_own_keyframe(tmp_path):
    pipeline = object.__new__(Script2VideoPipeline)
    pipeline.working_dir = str(tmp_path)
    pipeline.frame_events = {}
    calls = {"frames": [], "videos": [], "chained": []}

    class Shot:
        def __init__(self, idx):
            self.idx = idx
            self.ff_desc = f"frame {idx}"
            self.ff_vis_char_idxs = []

    async def fake_frame(**kwargs):
        calls["frames"].append(kwargs["shot_idx"])
        assert "DIFFERENT scene" in kwargs["first_shot_ff_path_and_text_pair"][1]

    async def fake_video(shot_description, progress=None, previous_end_frame_path=None):
        calls["videos"].append((shot_description.idx, previous_end_frame_path))

    pipeline.generate_frame_for_single_shot = fake_frame
    pipeline.generate_video_for_single_shot = fake_video
    pipeline._chain_first_frame_from_previous_clip = lambda idx, path: calls["chained"].append(idx)
    pipeline._ensure_video_end_frame = lambda video_path, idx: os.path.join(str(tmp_path), f"end_{idx}.png")
    pipeline._regrade_delivered_clip = lambda video_path, idx, end: end
    pipeline._chain_hand_off_frame = lambda idx, end, progress=None: end

    asyncio.run(pipeline._generate_all_shot_videos([Shot(0), Shot(1), Shot(2)], scene_break_idxs={1}))

    assert calls["frames"] == [1], "only the scene-break shot gets a fresh keyframe"
    assert calls["chained"] == [2], "the shot after the break chains normally again"
    assert calls["videos"][0] == (0, None)
    assert calls["videos"][1] == (1, None), "the break clip must NOT start from the previous clip's end frame"
    assert calls["videos"][2] == (2, os.path.join(str(tmp_path), "end_1.png"))
