"""ad2video: planner normalization, compositor, and an offline end-to-end render.

No generation API is touched: stand-in generators draw labelled stills and
ffmpeg test clips, so these tests exercise the real planning repairs, media
resolution (asset > freeze/reuse > generation), EDL build, frame composition
and audio mix.
"""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from agents.ad_planner import looks_like_ad_script, normalize_ad_plan
from interfaces.ad_plan import AdPlan
from pipelines.ad2video_pipeline import Ad2VideoPipeline, load_ad_config, scan_assets
from utils import ad_compositor as compositor

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")

SCRIPT = """Spades Bid Whist - "50 Years"
Scene 1 (0.0-1.0 s)
Visual: family playing cards. Text: "BID WHIST" - "FIFTY YEARS OF BID WHIST!"
Narration: "Fifty years I've been playing Bid Whist"
Scene 2 (1.0-1.6 s)
Visual: last frame freezes and becomes a Polaroid, "1975". Text: "CALLING UPTOWN!"
Narration: "calling uptown" SFX: whoosh at 1.2 s
Scene 3 (1.6-2.2 s)
Visual: bid panel on yellow. Text: "CALLING UPTOWN!"
Scene 4 (2.2-3.0 s)
Visual: grandmother with phone. Text: "NOW IT'S RIGHT HERE" Narration: "Now it's right here"
Scene 5 (3.0-4.0 s)
Visual: logo and Play Now button. Narration: "a kitchen-table card game in your pocket."
"""


def _plan_dict() -> dict:
    return {
        "title": "50 Years",
        "product": "Spades Bid Whist",
        "product_facts": ["Bids are 4-7 books with Uptown, Downtown or No Trump"],
        "duration": 4.0,
        "style": "warm 1970s kitchen",
        "voice": "warm elderly woman",
        "narrator": "Grandma",
        "music": "upbeat warm bed",
        "title_text": "BID WHIST",
        "title_start": 0.2,
        "grain": 0.2,
        "characters": [{"name": "Grandma", "description": "grey curly hair, mustard cardigan", "recurring": True}],
        "scenes": [
            {"id": 1, "start": 0.0, "end": 1.0, "kind": "live", "summary": "family plays cards",
             "media": {"source": "generate_video", "prompt": "family playing cards", "motion": "woman slaps a card down", "characters": ["Grandma"]},
             "camera_move": "push_in", "captions": [{"text": "FIFTY YEARS OF BID WHIST!"}],
             "narration": "Fifty years I've been playing Bid Whist"},
            {"id": 2, "start": 1.0, "end": 1.6, "kind": "photo", "summary": "freeze becomes a photo",
             "media": {"source": "freeze", "from_scene": 1}, "frame": {"label": "1975", "tilt": -4},
             "background": "image: top-down wooden table", "motion_in": "zoom_out_reveal", "motion_out": "spin_out",
             "captions": [{"text": "CALLING UPTOWN!"}], "narration": "calling uptown", "sfx": [{"kind": "whoosh", "at": 1.2}]},
            {"id": 3, "start": 1.6, "end": 2.2, "kind": "insert", "summary": "bid panel",
             "media": {"source": "generate_image", "prompt": "green bid panel", "allow_text": True, "exact_text": ["YOUR BID", "UPTOWN"]},
             "background": "color:#F6B800", "motion_in": "slide_left", "captions": [{"text": "CALLING UPTOWN!"}]},
            {"id": 4, "start": 2.2, "end": 3.0, "kind": "live", "summary": "grandma with phone",
             "media": {"source": "generate_video", "prompt": "grandmother looks at phone", "characters": ["Grandma"]},
             "motion_out": "flash", "captions": [{"text": "NOW IT'S RIGHT HERE", "color": "#FFFFFF"}],
             "narration": "Now it's right here", "on_camera": True, "show_title": False},
            {"id": 5, "start": 3.0, "end": 4.0, "kind": "end_card", "summary": "logo and button",
             "media": {"source": "none"}, "motion_in": "zoom_through", "logo_text": "Spades Bid Whist", "cta_text": "Play Now",
             "narration": "a kitchen-table card game in your pocket.", "sfx": [{"kind": "click", "at": 3.6}]},
        ],
    }


class _Saved:
    def __init__(self, writer):
        self._writer = writer

    def save(self, path: str) -> None:
        self._writer(path)


class FakeImageGenerator:
    def __init__(self):
        self.calls = []

    async def generate_single_image(self, prompt, reference_image_paths, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths), **kwargs})
        index = len(self.calls)

        def write(path):
            image = Image.new("RGB", (360, 640), ((index * 60) % 255, 120, 200 - (index * 30) % 200))
            ImageDraw.Draw(image).text((20, 300), f"image {index}", fill=(255, 255, 255))
            image.save(path)

        return _Saved(write)


class FakeVideoGenerator:
    """Writes real (tiny) clips: test pattern + a tone with a pause per line."""

    def __init__(self, fail_on: str = ""):
        self.calls = []
        self.fail_on = fail_on

    async def generate_single_video(self, prompt, reference_image_paths, **kwargs):
        self.calls.append({"prompt": prompt, "refs": list(reference_image_paths), **kwargs})
        if self.fail_on and self.fail_on in prompt:
            raise RuntimeError("generation refused")
        lines = sum(1 for line in prompt.splitlines() if line[:2] in {"1.", "2.", "3.", "4."})

        def write(path):
            seconds = round(lines * 1.3 + 0.4, 2) if lines else 2.0
            if lines:  # a voice take: one 0.5s tone per line, 0.8s of silence between
                expr = "+".join(f"0.5*sin(2*PI*440*t)*between(t\\,{0.2 + i * 1.3:.2f}\\,{0.7 + i * 1.3:.2f})" for i in range(lines))
                audio = f"aevalsrc={expr}:s=48000:d={seconds}"
            else:
                audio = f"sine=frequency=330:sample_rate=48000:duration={seconds}"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc=size=180x320:rate=15:duration={seconds}", "-f", "lavfi", "-i", audio,
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-t", str(seconds), path],
                check=True,
            )

        return _Saved(write)


def _small(plan: dict) -> dict:
    plan = dict(plan)
    plan.update({"width": 270, "height": 480, "fps": 10})
    return plan


def test_detects_ad_scripts():
    assert looks_like_ad_script(SCRIPT)
    assert not looks_like_ad_script("INT. GYM - DAY\nJohn: I'm going to score a basket!\nJane: Good job, John!")


def test_normalize_repairs_timeline_references_and_assets():
    raw = _plan_dict()
    raw["scenes"][1]["start"] = 1.1          # gap after scene 1
    raw["scenes"][2]["media"] = {"source": "asset", "asset": "missing_panel.png"}
    raw["scenes"][3]["media"] = {"source": "reuse", "from_scene": 99}
    raw["scenes"][0]["captions"] = [{"text": "SOMETHING NOT IN THE SCRIPT"}]
    plan = normalize_ad_plan(AdPlan.model_validate(raw), SCRIPT, asset_names=["logo.png"])
    scenes = plan.scenes
    assert all(abs(scenes[i].end - scenes[i + 1].start) < 1e-9 for i in range(len(scenes) - 1)), "timeline must be continuous"
    assert scenes[-1].end == plan.duration
    assert scenes[2].media.source == "generate_image" and scenes[2].media.asset is None
    assert scenes[3].media.source == "generate_video" and scenes[3].media.from_scene is None
    assert scenes[4].show_title is False
    joined = " ".join(plan.notes)
    assert "missing_panel.png" in joined and "SOMETHING NOT IN THE SCRIPT" in joined


def test_card_motion_starts_offscreen_and_settles():
    scene = {"motion_in": "slide_left", "motion_out": "spin_out", "frame": {"tilt": -4}}
    start = compositor.card_state(scene, 0.0, 2.0, 1080, 1920)
    middle = compositor.card_state(scene, 1.0, 2.0, 1080, 1920)
    end = compositor.card_state(scene, 1.99, 2.0, 1080, 1920)
    assert start["dx"] >= 1080 * 0.99
    assert middle == {"dx": 0.0, "dy": 0.0, "scale": 1.0, "angle": -4.0, "alpha": 1.0, "blur": 0.0}
    assert end["angle"] > 40 and end["scale"] > 1.5


def test_sfx_are_audible_and_bounded():
    for kind in compositor.SFX_KINDS:
        sound = compositor.synth_sfx(kind)
        assert sound.shape[1] == 2 and 0.05 < float(np.abs(sound).max()) <= 1.5, kind


def test_end_to_end_render_uses_assets_freeze_and_voice(tmp_path):
    working = tmp_path / "ad2video"
    (working / "assets").mkdir(parents=True)
    Image.new("RGBA", (400, 200), (255, 0, 0, 255)).save(working / "assets" / "logo.png")
    images, videos = FakeImageGenerator(), FakeVideoGenerator()
    pipeline = Ad2VideoPipeline(None, images, videos, working, render_geometry={"max_clip_seconds": 10}, ad_config={"min_clip_seconds": 2})
    plan = normalize_ad_plan(AdPlan.model_validate(_small(_plan_dict())), SCRIPT, [item["name"] for item in scan_assets(working / "assets")])
    pipeline.save_plan(plan)

    estimate = pipeline.estimate(plan)
    assert estimate["video_clips"] == 2 and estimate["voice_takes"] == 2 and estimate["music_takes"] == 1

    events = []
    final = asyncio.run(pipeline.render(progress=lambda stage, message, metadata=None: events.append(stage)))
    assert Path(final).exists()
    assert abs(compositor.probe_duration(final) - 4.0) < 0.25

    edl = json.loads((working / "edl.json").read_text(encoding="utf-8"))
    by_id = {scene["id"]: scene for scene in edl["scenes"]}
    assert by_id[2]["media"]["path"].endswith("end_frame.png"), "scene 2 is the frozen last frame of scene 1"
    assert by_id[2]["background"]["type"] == "image"
    assert by_id[3]["background"] == {"type": "color", "color": "#F6B800"}
    assert by_id[5]["logo"]["path"].endswith("logo.png"), "the user's logo wins over drawn text"
    assert by_id[5]["background"]["type"] == "blur"

    # identity: the recurring character's reference still feeds both of her scenes
    grandma_ref = str(working / "characters" / "grandma.png")
    keyframe_calls = [call for call in images.calls if "opening frame" in call["prompt"]]
    assert len(keyframe_calls) == 2 and all(grandma_ref in call["refs"] for call in keyframe_calls)
    # text policy: footage is text-free, the UI panel names its exact labels
    assert all("No text" in call["prompt"] for call in keyframe_calls)
    panel = next(call for call in images.calls if "green bid panel" in call["prompt"])
    assert '"UPTOWN"' in panel["prompt"] and "No text, letters" not in panel["prompt"]

    voice = [item for item in edl["audio"] if item["role"] == "voice"]
    on_camera = [item for item in voice if item["path"].endswith("clip.mp4")]
    takes = [item for item in voice if "take_" in item["path"]]
    assert len(on_camera) == 1 and on_camera[0]["at"] == 2.2, "the on-camera line plays from its own clip"
    assert len(takes) == 3, "three voice-over lines were separated out of two takes"
    assert takes[1]["at"] >= takes[0]["at"] + takes[0]["duration"], "lines never overlap"
    assert any(item["role"] == "music" and item["loop"] for item in edl["audio"])
    assert {effect["kind"] for effect in edl["sfx"]} == {"whoosh", "click"}

    # resume: a second render regenerates nothing
    before = (len(images.calls), len(videos.calls))
    asyncio.run(pipeline.render())
    assert (len(images.calls), len(videos.calls)) == before


def test_failed_clip_falls_back_to_still_and_render_survives(tmp_path):
    working = tmp_path / "ad2video"
    videos = FakeVideoGenerator(fail_on="grandmother looks at phone")
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), videos, working, ad_config={"min_clip_seconds": 2, "generate_music": False})
    pipeline.save_plan(normalize_ad_plan(AdPlan.model_validate(_small(_plan_dict())), SCRIPT))
    final = asyncio.run(pipeline.render())
    assert Path(final).exists()
    edl = json.loads((working / "edl.json").read_text(encoding="utf-8"))
    assert next(scene for scene in edl["scenes"] if scene["id"] == 4)["media"]["path"].endswith("first_frame.png")
    assert any("Scene 4" in warning for warning in pipeline.warnings)


def test_ad_config_defaults_without_workspace():
    config = load_ad_config(None)
    assert config["generate_voice"] is True and config["video_resolution"] == "720p"


def test_target_audience_reaches_people_scenes_and_voice_but_not_ui(tmp_path):
    working = tmp_path / "ad2video"
    images, videos = FakeImageGenerator(), FakeVideoGenerator()
    raw = _small(_plan_dict())
    raw["target_audience"] = "Black American women 55+, lifelong Bid Whist players"
    raw["audience_direction"] = ["Cast women in their 60s-70s with natural grey hair", "Warm Southern family kitchens"]
    pipeline = Ad2VideoPipeline(None, images, videos, working, ad_config={"min_clip_seconds": 2, "generate_music": False})
    pipeline.save_plan(normalize_ad_plan(AdPlan.model_validate(raw), SCRIPT))
    asyncio.run(pipeline.render())

    keyframes = [call["prompt"] for call in images.calls if "opening frame" in call["prompt"]]
    assert keyframes and all("lifelong Bid Whist players" in prompt and "natural grey hair" in prompt for prompt in keyframes)
    clips = [call["prompt"] for call in videos.calls if "[Action]" in call["prompt"]]
    assert clips and all("[Audience]" in prompt for prompt in clips)
    takes = [call["prompt"] for call in videos.calls if "One continuous steady close-up" in call["prompt"]]
    assert takes and all("Speak the way this audience speaks" in prompt for prompt in takes)
    panel = next(call["prompt"] for call in images.calls if "green bid panel" in call["prompt"])
    assert "[Audience]" not in panel, "a UI panel is a graphic, not casting"


def test_planner_prompt_carries_audience_and_text_rules():
    from agents.ad_planner import AD_PLANNER_HUMAN_PROMPT, AD_PLANNER_SYSTEM_PROMPT

    assert "TARGET AUDIENCE" in AD_PLANNER_SYSTEM_PROMPT and "ON-SCREEN TEXT" in AD_PLANNER_SYSTEM_PROMPT
    filled = AD_PLANNER_HUMAN_PROMPT.format(script="s", user_requirement="r", target_audience="women 55+")
    assert "women 55+" in filled
    # the system prompt must survive str.format with only its two placeholders
    AD_PLANNER_SYSTEM_PROMPT.format(assets="-", format_instructions="{}")
