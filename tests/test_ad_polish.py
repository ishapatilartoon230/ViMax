"""ad2video finishing: brand kit collection, the speech-model voice track, voice scheduling, the mastered mix, end-card layout and the release check.

Everything runs offline: pages and images are served by a stand-in fetcher and
speech by a stand-in model that writes real WAV files.
"""

import asyncio
import io
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agents.ad_planner import AD_PLANNER_SYSTEM_PROMPT, normalize_ad_plan
from interfaces.ad_plan import AdPlan
from pipelines.ad2video_pipeline import Ad2VideoPipeline, scan_assets, schedule_voice
from tests.test_ad2video import SCRIPT, FakeImageGenerator, FakeVideoGenerator, _plan_dict, _small
from tools.tts_gemini_google_api import pick_voice
from utils import ad_compositor as compositor
from utils import ad_qa
from utils.brand_assets import brand_context, brand_screens, collect_brand_assets

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _png(size, color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", size, color).save(buffer, "PNG")
    return buffer.getvalue()


SITE = b"""<html><head><title>Card Night</title>
<meta property="og:site_name" content="Card Night"><meta name="description" content="The family card game.">
<meta name="theme-color" content="#1B7F3B"><link rel="apple-touch-icon" sizes="180x180" href="/touch.png">
<script type="application/ld+json">{"@type":"Organization","logo":"https://cardnight.example/logo.png"}</script></head>
<body><img src="/tiny-logo.png" alt="logo"><a href="https://play.google.com/store/apps/details?id=com.example.cardnight">Get it</a></body></html>"""
PLAY = b"""<html><head><meta property="og:title" content="Card Night - Apps on Google Play"></head><body>
<img src="https://play-lh.googleusercontent.com/icon=s48-rw" alt="Icon image">
<img src="https://play-lh.googleusercontent.com/shotA=w526-h296-rw" alt="Screenshot image">
<img src="https://play-lh.googleusercontent.com/shotB=w526-h296-rw" alt="Screenshot image"></body></html>"""


def _fetch(url: str) -> bytes:
    pages = {
        "https://cardnight.example": SITE,
        "https://play.google.com/store/apps/details?id=com.example.cardnight": PLAY,
        "https://cardnight.example/logo.png": _png((600, 240), (200, 30, 30, 255)),
        "https://cardnight.example/tiny-logo.png": _png((24, 24), (0, 0, 0, 255)),
        "https://play-lh.googleusercontent.com/icon=s512": _png((512, 512), (20, 120, 60, 255)),
        "https://play-lh.googleusercontent.com/shotA=w1080": _png((540, 960), (10, 90, 40, 255)),
        "https://play-lh.googleusercontent.com/shotB=w1080": _png((540, 960), (10, 40, 90, 255)),
    }
    if url not in pages:
        raise OSError(f"404 {url}")
    return pages[url]


def test_brand_kit_from_website_follows_the_store_link(tmp_path):
    record = collect_brand_assets("cardnight.example", tmp_path, fetch=_fetch)
    assert record["name"] == "Card Night"
    assert set(record["files"]) == {"logo.png", "app_icon.png", "brand/screenshot_1.png", "brand/screenshot_2.png"}
    assert Image.open(tmp_path / "logo.png").size == (600, 240), "the published logo wins over the tiny image and the icon"
    assert record["colors"][0] == "#1B7F3B" and len(record["colors"]) >= 2, "theme colour first, then the logo's own colour"
    names = [item["name"] for item in scan_assets(tmp_path)]
    assert "logo.png" in names and "brand.json" not in names
    assert not any("screenshot" in name for name in names), "store screenshots are marketing images: the planner is never offered them as scene media"
    assert [Path(path).name for path in brand_screens(tmp_path)] == ["screenshot_1.png", "screenshot_2.png"]
    context = brand_context(tmp_path)
    assert "Card Night" in context and "look references only" in context
    assert brand_context(tmp_path / "missing") == ""


def test_brand_kit_survives_missing_files(tmp_path):
    def fetch(url: str) -> bytes:
        if url.endswith("logo.png"):
            raise OSError("gone")
        return _fetch(url)

    record = collect_brand_assets("https://cardnight.example", tmp_path, fetch=fetch)
    assert "logo.png" in record["files"], "falls back to the next candidate / store icon"
    assert any("logo.png" in item for item in record["skipped"])


def test_voice_is_picked_from_the_description():
    assert pick_voice("Warm, slightly raspy African American woman in her 70s") == "Gacrux"
    assert pick_voice("energetic young man") == "Puck"
    assert pick_voice("") == "Kore"


def _spans(placed):
    return [(item["at"], item["at"] + item["duration"] / item.get("tempo", 1.0)) for item in placed]


def test_schedule_never_overlaps_and_keeps_lines_with_their_pictures():
    lines = [
        {"path": "a", "at": 0.0, "duration": 2.0},
        {"path": "b", "at": 2.1, "duration": 1.0},        # 1.0s into a 0.84s slot: a touch faster
        {"path": "c", "at": 3.0, "duration": 3.0},        # far too long, and the next line is spoken on camera
        {"path": "cam", "at": 5.0, "duration": 2.5, "fixed": True},
        {"path": "d", "at": 6.0, "duration": 1.0},        # the on-camera line gives way before it
    ]
    placed, notes = schedule_voice(lines, 10.0)
    spans = _spans(placed)
    assert all(later[0] >= earlier[1] - 1e-6 for earlier, later in zip(spans, spans[1:])), spans
    by_path = {item["path"]: item for item in placed}
    assert 1.0 < by_path["b"]["tempo"] <= 1.25
    assert by_path["cam"]["at"] == 5.0 and "tempo" not in by_path["cam"], "a line spoken on camera never moves"
    assert all(item["at"] - planned["at"] <= 0.3 + 1e-6 for item, planned in zip(placed, lines)), "no line drifts away from its scene"
    assert len(notes) == 1 and "3.0s" in notes[0]
    assert ad_qa.voice_overlaps({"audio": [dict(item, role="voice") for item in placed]}) == []
    assert ad_qa.voice_overlaps({"audio": [dict(item, role="voice") for item in lines]})


def test_one_slow_line_does_not_push_the_whole_voice_track_late():
    # The readings of a real run: a slow first line used to delay every line after it.
    lines = [{"path": "1", "at": 0.15, "duration": 3.62}, {"path": "3", "at": 2.85, "duration": 1.26}, {"path": "5", "at": 4.25, "duration": 1.4},
             {"path": "6", "at": 5.0, "duration": 0.88}, {"path": "7", "at": 6.0, "duration": 2.5}, {"path": "11", "at": 12.2, "duration": 2.47}]
    placed, _ = schedule_voice(lines, 15.0)
    assert max(item["at"] - planned["at"] for item, planned in zip(placed, lines)) <= 0.3 + 1e-6
    assert placed[-1]["at"] == 12.2 and "tempo" not in placed[-1]
    spans = _spans(placed)
    assert all(later[0] >= earlier[1] - 1e-6 for earlier, later in zip(spans, spans[1:]))


def test_music_dips_before_a_line_and_holds_across_short_pauses():
    rate = compositor.SAMPLE_RATE
    env = compositor.duck_envelope(rate * 6, [(1.0, 2.0), (2.4, 3.0), (5.0, 5.5)])
    assert env[0] == 0.0 and env[int(1.5 * rate)] == 1.0
    assert env[int(2.2 * rate)] == 1.0, "no pumping in a 0.4s pause"
    assert 0.0 < env[int(0.95 * rate)] < 1.0 and 0.0 < env[int(3.2 * rate)] < 1.0
    assert env[int(4.0 * rate)] == 0.0, "music returns in a long pause"


def test_master_reaches_delivery_loudness():
    t = np.arange(compositor.SAMPLE_RATE * 4) / compositor.SAMPLE_RATE
    quiet = np.stack([np.sin(2 * np.pi * 330 * t) * 0.03] * 2, axis=1).astype(np.float32)
    loudness, peak = compositor.measure_loudness(compositor.master(quiet))
    assert abs(loudness - compositor.MASTER_LUFS) < 0.5 and peak < 0.0


def test_end_card_stack_does_not_overlap_and_logo_keeps_its_shape(tmp_path):
    logo = tmp_path / "logo.png"
    Image.new("RGB", (512, 512), (20, 120, 60)).save(logo)
    edl = {"width": 540, "height": 960, "fps": 10, "caption_style": {}}
    scene = {"id": 1, "start": 0.0, "end": 3.0, "kind": "end_card", "media": {}, "background": {"type": "color", "color": "#221100"},
             "logo": {"path": str(logo), "text": "CARD NIGHT"}, "cta": {"path": None, "text": "INSTALL NOW"},
             "captions": [{"text": "THE KITCHEN TABLE, IN YOUR POCKET.", "position": "lower"}]}
    renderer = compositor.SceneRenderer(scene, edl)
    boxes = [(renderer._stack["logo"], renderer._logo.height), (renderer._stack_captions[0], renderer._caption_layer(0, scene["captions"][0]).height), (renderer._stack["button"], renderer._button.height)]
    edges = [(center * 960 - height / 2, center * 960 + height / 2) for center, height in boxes]
    assert all(lower[0] >= upper[1] for upper, lower in zip(edges, edges[1:])), edges
    assert edges[0][0] > 0 and edges[-1][1] < 960
    assert abs(renderer._logo.width - renderer._logo.height) <= 2, "a square icon stays square"
    assert renderer._logo.getpixel((40, 40))[3] < 255, "an opaque icon gets rounded corners"
    assert renderer.render(2.0).size == (540, 960)


def test_caption_pops_in_and_holds_across_a_cut():
    scenes = [
        {"id": 1, "start": 0.0, "end": 1.0, "captions": [{"text": "UPTOWN!"}]},
        {"id": 2, "start": 1.0, "end": 2.0, "captions": [{"text": "UPTOWN!"}]},
        {"id": 3, "start": 2.0, "end": 3.0, "captions": [{"text": "DOWNTOWN!"}]},
    ]
    compositor.mark_continued_captions(scenes)
    assert "continues" not in scenes[0]["captions"][0]
    assert scenes[1]["captions"][0]["continues"] is True
    assert "continues" not in scenes[2]["captions"][0]


class FakeSpeech:
    """Writes a 24 kHz WAV per line: 0.2s of silence, then tone for 0.3s per word."""

    def __init__(self, fail: bool = False):
        self.calls = []
        self.fail = fail

    async def synthesize(self, text, out_path, *, voice, style=""):
        if self.fail:
            raise ValueError("HTTP 404: model not found")
        self.calls.append({"text": text, "voice": voice, "style": style})
        seconds = 0.3 * len(text.split())
        t = np.arange(int(24000 * seconds)) / 24000
        tone = (np.sin(2 * np.pi * 220 * t) * 0.3 * 32767).astype(np.int16)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(24000)
            handle.writeframes(np.zeros(4800, np.int16).tobytes() + tone.tobytes() + np.zeros(4800, np.int16).tobytes())
        return str(out_path)


def _render(tmp_path, speech):
    working = tmp_path / "ad2video"
    (working / "assets").mkdir(parents=True)
    videos = FakeVideoGenerator()
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), videos, working, render_geometry={"max_clip_seconds": 10}, ad_config={"min_clip_seconds": 2}, tts=speech)
    pipeline.save_plan(normalize_ad_plan(AdPlan.model_validate(_small(_plan_dict())), SCRIPT, []))
    final = asyncio.run(pipeline.render())
    return pipeline, videos, json.loads((working / "edl.json").read_text(encoding="utf-8")), final


def test_speech_model_voices_every_line_in_one_voice(tmp_path):
    speech = FakeSpeech()
    pipeline, videos, edl, final = _render(tmp_path, speech)
    assert len({call["voice"] for call in speech.calls}) == 1 and len({call["text"] for call in speech.calls}) == 3
    assert all("warm elderly woman" in call["style"] for call in speech.calls)
    assert not any("[Dialogue] They say these lines" in call["prompt"] for call in videos.calls), "no video-model voice takes were needed"
    voice = [item for item in edl["audio"] if item["role"] == "voice"]
    assert sum(1 for item in voice if "line_" in item["path"]) == 3
    assert all(item["trim_start"] >= 0.1 for item in voice if "line_" in item["path"]), "leading silence is trimmed off each line"
    assert ad_qa.voice_overlaps(edl) == []
    report = json.loads((Path(final).parent / "qa_report.json").read_text(encoding="utf-8"))
    assert abs(report["measurements"]["loudness_lufs"] - compositor.MASTER_LUFS) <= 1.5
    assert not any("overlap" in problem or "loudness" in problem for problem in report["problems"])


def test_slow_reads_are_recorded_again_faster_and_given_a_time_budget(tmp_path):
    class SlowThenFast(FakeSpeech):
        async def synthesize(self, text, out_path, *, voice, style=""):
            words = text if "Quicker this time" in style else " ".join([text] * 3)  # the first read drags
            await super().synthesize(words, out_path, voice=voice, style=style)

    speech = SlowThenFast()
    _, _, edl, _ = _render(tmp_path, speech)
    assert all("seconds at most" in call["style"] and "Smile while you speak" in call["style"] for call in speech.calls)
    assert any("Keep it moving" in call["style"] for call in speech.calls) and any("Quicker this time" in call["style"] for call in speech.calls)
    assert any(item["path"].endswith("_fast.wav") for item in edl["audio"] if item["role"] == "voice"), "the faster read replaces the slow one"
    assert ad_qa.voice_overlaps(edl) == []


def test_store_screenshots_never_become_scene_media(tmp_path):
    working = tmp_path / "ad2video"
    record = collect_brand_assets("cardnight.example", working / "assets", fetch=_fetch)
    assert "brand/screenshot_1.png" in record["files"]
    images = FakeImageGenerator()
    pipeline = Ad2VideoPipeline(None, images, FakeVideoGenerator(), working, render_geometry={"max_clip_seconds": 10}, ad_config={"min_clip_seconds": 2})
    plan = normalize_ad_plan(AdPlan.model_validate(_small(_plan_dict())), SCRIPT, [item["name"] for item in scan_assets(working / "assets")])
    pipeline.save_plan(plan)
    asyncio.run(pipeline.render())
    edl = json.loads((working / "edl.json").read_text(encoding="utf-8"))
    assert not any("screenshot_" in str((scene.get("media") or {}).get("path")) for scene in edl["scenes"])
    assert not any("screenshot_" in ref for call in images.calls for ref in call["refs"]), "off by default: generated screens look as they did before"
    assert next(scene for scene in edl["scenes"] if scene["kind"] == "end_card")["logo"]["path"].endswith("logo.png")

    guided = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), tmp_path / "other", ad_config={"brand_screens": "reference"})
    collect_brand_assets("cardnight.example", guided.assets_dir, fetch=_fetch)
    panel = next(scene for scene in plan.scenes if scene.kind == "insert")
    assert "Ignore their slogans" in guided._image_prompt(plan, panel, keyframe=False)


def test_speech_model_failure_falls_back_to_video_takes(tmp_path):
    pipeline, videos, edl, _ = _render(tmp_path, FakeSpeech(fail=True))
    assert any("speech model" in warning for warning in pipeline.warnings)
    assert any("take_" in item["path"] for item in edl["audio"] if item["role"] == "voice")
    assert ad_qa.voice_overlaps(edl) == []


def test_entrances_get_a_sound_when_the_script_gave_none(tmp_path):
    plan = _small(_plan_dict())
    for scene in plan["scenes"]:
        scene["sfx"] = []
    plan["scenes"][1]["motion_in"] = "zoom_out_reveal"
    working = tmp_path / "ad2video"
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), working)
    parsed = normalize_ad_plan(AdPlan.model_validate(plan), SCRIPT, [])
    edl = pipeline._build_edl(parsed, {scene.id: None for scene in parsed.scenes}, {}, [])
    assert {"kind": "shutter", "at": parsed.scenes[1].start, "gain": 0.35} in edl["sfx"]
    quiet = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), working, ad_config={"auto_sfx": False})
    assert quiet._build_edl(parsed, {scene.id: None for scene in parsed.scenes}, {}, [])["sfx"] == []


def test_planner_knows_the_new_sounds_and_craft_rules():
    for word in ("`shutter`", "`paper`", "`shimmer`", "`tap`"):
        assert word in AD_PLANNER_SYSTEM_PROMPT
    assert set(compositor.SFX_KINDS) >= {"shutter", "paper", "shimmer", "tap"}


def test_ad_skills_load_whole_and_reach_the_planner(tmp_path):
    from pipelines.ad2video_pipeline import AD_SKILLS, load_ad_skills
    from utils.skills import MAX_SKILL_CHARS, STAGES

    root = Path(__file__).resolve().parent.parent
    block = load_ad_skills(root)
    assert "truncated" not in block
    for name in AD_SKILLS:
        assert name in STAGES
        text = (root / "skills" / f"{name}.md").read_text(encoding="utf-8").strip()
        assert len(text) <= MAX_SKILL_CHARS and text in block, name
    for phrase in ("One narrator, one voice", "what the subject does, then how the surroundings respond, then the camera", "The logo is never generated", "never scene media", "first three seconds", "Never invent prices",
                   "The voice is the clock", "never used to pad a short clip", "never mouth words", "Clear face first"):
        assert phrase in block, phrase
    assert load_ad_skills(tmp_path) == "" and load_ad_skills(None) == ""

    seen = {}

    class Recorder:
        def __or__(self, parser):
            return self

        async def ainvoke(self, messages):
            seen["system"] = messages[0].content
            return AdPlan.model_validate(_small(_plan_dict()))

    pipeline = Ad2VideoPipeline(Recorder(), FakeImageGenerator(), FakeVideoGenerator(), tmp_path / "ad2video", planner_skills=block)
    asyncio.run(pipeline.plan(SCRIPT))
    assert block in seen["system"], "the skills are appended to the planner's instructions"


def test_caption_takes_the_row_that_hides_the_least():
    quiet = Image.new("RGB", (270, 480), (120, 90, 60))
    busy = quiet.copy()
    rng = np.random.default_rng(3)
    noise = Image.fromarray(rng.integers(0, 255, (60, 270, 3), dtype=np.uint8))
    busy.paste(noise, (0, int(0.78 * 480) - 30))   # a phone screen / card fan right where the caption would go
    assert compositor.clear_caption_row([quiet], 0.08) == 0.78, "an empty shot uses the preferred row"
    assert compositor.clear_caption_row([busy], 0.08) != 0.78, "a busy band is avoided"
    assert compositor.clear_caption_row([], 0.08) == 0.78


def test_named_positions_keep_text_off_the_middle_of_the_frame(tmp_path):
    edl = {"width": 270, "height": 480, "fps": 10, "caption_style": {}}
    picture = tmp_path / "ui.png"
    Image.new("RGB", (270, 480), (10, 90, 40)).save(picture)
    panel = {"id": 1, "start": 0.0, "end": 1.0, "kind": "insert", "media": {"path": str(picture)}, "background": {"type": "color", "color": "#FFA500"},
             "captions": [{"text": "UPTOWN!", "position": "lower"}]}
    renderer = compositor.SceneRenderer(panel, edl)
    assert renderer._caption_y(panel["captions"][0], 0, 30) == 0.80
    footage = {"id": 2, "start": 0.0, "end": 1.0, "kind": "live", "media": {"path": str(picture)}, "captions": [{"text": "HELLO", "position": "lower"}, {"text": "AGAIN"}]}
    renderer = compositor.SceneRenderer(footage, edl)
    rows = {renderer._caption_y(caption, index, 30) for index, caption in enumerate(footage["captions"])}
    assert len(rows) == 1 and rows <= set(compositor.CAPTION_ROWS), "one clear row for every caption of a scene"
    assert renderer._caption_y({"text": "X", "position": "center"}, 5, 30) == 0.50, "an explicit position is respected"


def test_on_camera_lines_ask_for_lip_sync_and_voice_over_scenes_keep_mouths_still(tmp_path):
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), tmp_path / "ad2video")
    plan = normalize_ad_plan(AdPlan.model_validate(_plan_dict()), SCRIPT, [])
    speaking = next(scene for scene in plan.scenes if scene.on_camera and scene.narration.strip())
    prompt = pipeline._video_prompt(plan, speaking, 4)
    assert "[Lip sync]" in prompt and "lips form every word" in prompt and "mouth closed" in prompt
    assert "Her voice" not in prompt, "the speaker is named, not assumed to be a woman"
    silent = next(scene for scene in plan.scenes if not scene.on_camera and scene.kind == "live")
    quiet = pipeline._video_prompt(plan, silent, 4)
    assert "[Lip sync]" not in quiet and "mouths words" in quiet, "nobody mouths along to a voice-over"
    assert "one generated clip makes both" in (Path(__file__).resolve().parents[1] / "skills" / "ad_lipsync.md").read_text(encoding="utf-8")


def test_a_narrator_shown_talking_is_spoken_on_camera():
    data = _plan_dict()
    data["narrator"] = data["characters"][0]["name"] if data.get("characters") else "Grandma"
    scene = next(item for item in data["scenes"] if item["kind"] == "live" and item.get("narration"))
    scene["on_camera"] = False
    scene["media"]["characters"] = [data["narrator"]]
    scene["media"]["prompt"] = "She holds a black smartphone in one hand, speaking with a warm smile."
    plan = normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, [])
    fixed = next(item for item in plan.scenes if item.id == scene["id"])
    assert fixed.on_camera and any("spoken on camera" in note for note in plan.notes)
    quiet = next(item for item in data["scenes"] if item["id"] == scene["id"])
    quiet["media"]["prompt"] = "She smiles at the phone in her hand."
    quiet["media"]["motion"] = "She nods."
    quiet["summary"] = "Grandma at the table"
    assert not next(item for item in normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, []).scenes if item.id == scene["id"]).on_camera


def test_phone_panels_keep_their_device_and_held_phones_are_held_naturally(tmp_path):
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), tmp_path / "ad2video")
    plan = normalize_ad_plan(AdPlan.model_validate(_plan_dict()), SCRIPT, [])
    panel = next(scene for scene in plan.scenes if scene.kind == "insert").model_copy(deep=True)
    panel.background = "#FFA500"
    panel.media.from_scene = None
    panel.media.prompt = "Black smartphone centred on an orange gradient, showing the bid screen."
    first = pipeline._image_prompt(plan, panel, keyframe=False)
    assert "whole device visible" in first and "No device" not in first
    panel.media.from_scene = 1
    assert "[Same graphic]" in pipeline._image_prompt(plan, panel, keyframe=False)
    panel.media.from_scene = None
    panel.media.prompt = "The bid screen with UPTOWN lit."
    assert "No device" in pipeline._image_prompt(plan, panel, keyframe=False), "a flat panel is still a flat panel"
    live = next(scene for scene in plan.scenes if scene.kind == "live").model_copy(deep=True)
    live.media.prompt, live.media.motion = "Grandma holds her phone up toward the camera. On the phone screen is the card table.", "She nods."
    shown = pipeline._video_prompt(plan, live, 4)
    assert "shown to the camera" in shown and "never blank or black" in shown and "[Hands]" in pipeline._image_prompt(plan, live, keyframe=True)
    live.media.prompt, live.media.motion = "Grandma holds a black smartphone facing outward and gestures with an open palm toward the camera.", "She speaks to camera."
    held = pipeline._video_prompt(plan, live, 4)
    assert "screen turned toward the person holding it" in held and "shown to the camera" not in held, "a phone she is only holding never shows a blank screen"
    live.media.prompt, live.media.motion = "A family laughs at the table.", "They clap."
    assert "[Hands]" not in pipeline._video_prompt(plan, live, 4)


def test_overall_style_never_names_objects_drawn_around_every_scene():
    data = _plan_dict()
    data["style"] = "Photorealistic, cinematic golden-hour warmth, amber honey tones, authentic vintage Polaroid borders, clean modern phone mockups, 35mm film texture"
    plan = normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, [])
    assert plan.style == "Photorealistic, cinematic golden-hour warmth, amber honey tones, 35mm film texture"
    assert any("removed from it" in note for note in plan.notes)
    data["style"] = "Warm golden light, soft film grain"
    assert normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, []).style == "Warm golden light, soft film grain"
