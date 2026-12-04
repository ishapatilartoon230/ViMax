"""ad2video with the user's own product video (a YouTube link or a file).

Offline: the "downloaded" video is an ffmpeg test clip with black bars, a
still part, a moving part and hard cuts; the vision model is a stand-in.
Covers: link detection, the whole-video analysis, choosing the liveliest
cut-free stretch, the planner's repairs, the phone frame, and a full render.
"""

import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from agents.ad_planner import AD_PLANNER_SYSTEM_PROMPT, normalize_ad_plan
from interfaces.ad_plan import AdPlan
from pipelines.ad2video_pipeline import AD_SKILLS, Ad2VideoPipeline, load_ad_skills
from tests.test_ad2video import SCRIPT, FakeImageGenerator, FakeVideoGenerator, _plan_dict, _small
from utils import ad_compositor as compositor
from utils import source_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")


def _make_video(path: Path) -> Path:
    """0-2s still blue | 2-6s moving test pattern | 6-8s still red, all letterboxed 320x180 inside 320x240."""
    graph = ("color=c=blue:s=320x180:r=20:d=2[a];testsrc2=s=320x180:r=20:d=4[b];color=c=red:s=320x180:r=20:d=2[c];"
             "[a][b][c]concat=n=3:v=1:a=0,pad=320:240:0:30:black[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-filter_complex", graph, "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", "8", str(path)], check=True)
    return path


@pytest.fixture()
def assets(tmp_path):
    folder = tmp_path / "ad2video" / "assets"
    folder.mkdir(parents=True)
    video = _make_video(tmp_path / "gameplay.mp4")
    source_video.fetch_source_video(str(video), folder)
    return folder


def test_finds_youtube_links_in_text():
    assert source_video.find_video_link("use https://www.youtube.com/watch?v=abcdefghijk&t=3s on the phone.") == "https://www.youtube.com/watch?v=abcdefghijk&t=3s"
    assert source_video.find_video_link("see (https://youtu.be/abcdefghijk)") == "https://youtu.be/abcdefghijk"
    assert source_video.find_video_link("https://youtube.com/shorts/abcdefghijk") == "https://youtube.com/shorts/abcdefghijk"
    assert source_video.find_video_link("https://play.google.com/store/apps/details?id=x") == ""


def test_whole_video_is_measured(assets):
    record, sheets = source_video.analyze_source_video(assets)
    assert record["seconds"] == pytest.approx(8.0, abs=0.2)
    x, y, w, h = record["box"]
    assert (x, w) == (0, 320) and abs(y - 30) <= 2 and abs(h - 180) <= 4, "black bars are cropped away"
    assert record["orientation"] == "landscape"
    assert len(record["profile"]) == pytest.approx(8 * source_video.PROFILE_FPS, abs=2)
    cuts = [index / source_video.PROFILE_FPS for index, value in enumerate(record["profile"]) if value >= source_video.CUT_LEVEL]
    assert any(abs(cut - 2.0) <= 0.3 for cut in cuts) and any(abs(cut - 6.0) <= 0.3 for cut in cuts)
    assert len(sheets) == 1 and (assets / "source" / "sheet_01.jpg").exists()
    shots = record["segments"]
    assert [round(shot["start"]) for shot in shots] == [0, 2, 6]
    assert shots[1]["energy"] > shots[0]["energy"], "the moving part is livelier than the still one"
    context = source_video.source_context(assets)
    assert "REAL PRODUCT VIDEO" in context and "source_video" in context and "2-6s" in context.replace(".0", "").replace(".25", "")


def test_best_window_is_lively_cut_free_and_not_reused(assets):
    record, _ = source_video.analyze_source_video(assets)
    profile, seconds = record["profile"], record["seconds"]
    start, facts = source_video.best_window(profile, seconds, 0.0, 8.0, 1.5)
    assert 2.0 <= start and start + 1.5 <= 6.3 and facts["cuts"] == 0 and facts["motion"] > 0.5
    # a range that straddles the cut at 2s: the window stays on the moving side of it
    start, facts = source_video.best_window(profile, seconds, 1.0, 4.0, 1.5)
    assert start >= 2.0 and facts["cuts"] == 0
    again, _ = source_video.best_window(profile, seconds, 0.0, 8.0, 1.5, used=[(start, start + 1.5)])
    assert again >= start + 1.5 - 0.3 or again + 1.5 <= start + 0.3, "a second scene gets a different stretch"
    # a range too short for the scene is widened instead of failing
    start, _ = source_video.best_window(profile, seconds, 3.0, 3.5, 2.0)
    assert 0.0 <= start <= seconds - 2.0
    assert source_video.auto_range(record, 1.0) == (pytest.approx(2.0, abs=0.3), pytest.approx(6.0, abs=0.3))


def test_cut_clip_crops_and_speeds_up(assets, tmp_path):
    record, _ = source_video.analyze_source_video(assets)
    out = source_video.cut_clip(record, 2.5, 2.0, 2.0, tmp_path / "cut.mp4", fps=10)
    assert compositor.probe_duration(out) == pytest.approx(1.0, abs=0.2), "2s of source at 2x plays in 1s"
    frame = Image.open(compositor.extract_frame(out, 0.3, str(tmp_path / "f.png")))
    assert frame.size == (320, record["box"][3])
    assert np.asarray(frame.convert("L"))[:4].mean() > 20, "no black bar left at the top"


def test_planner_repairs_source_video_scenes():
    def plan_with(**media):
        data = _plan_dict()
        data["scenes"][2]["media"] = {"source": "source_video", **media}
        return AdPlan.model_validate(data)

    # no video supplied: the scene is generated instead, and the user is told
    plan = normalize_ad_plan(plan_with(source_start=1.0, source_end=3.0), SCRIPT)
    assert plan.scenes[2].media.source == "generate_image" and any("no product video" in note for note in plan.notes)
    # times are held inside the video and wide enough for the scene at its speed
    plan = normalize_ad_plan(plan_with(source_start=7.9, source_end=99.0, source_speed=5.0, exact_text=["X"], allow_text=True), SCRIPT, source_seconds=8.0)
    media = plan.scenes[2].media
    assert media.source == "source_video" and media.source_speed == 2.0 and media.exact_text == []
    assert 0.0 <= media.source_start and media.source_end <= 8.0 and media.source_end - media.source_start >= 0.6 * 2.0 - 0.01
    assert any("Real product video used in scene(s) 3" in note for note in plan.notes)
    # a video that no scene uses is reported, never silently ignored
    plan = normalize_ad_plan(AdPlan.model_validate(_plan_dict()), SCRIPT, source_seconds=8.0)
    assert any("not used in any scene" in note for note in plan.notes)


def test_phone_frame_matches_the_clip_shape():
    for screen in ((300, 620), (620, 300)):
        card, mask, box, overlay = compositor.build_phone_card(*screen)
        assert box[2:] == screen and mask.size == screen and overlay.size == card.size
        assert card.getpixel((box[0] - 4, card.height // 2))[:3] == (12, 12, 14), "black glass border beside the screen"
        assert card.getpixel((2, 2))[3] == 0, "transparent outside the phone"


def test_skill_and_prompt_tell_the_planner_how_to_use_the_video():
    assert "ad_source_video" in AD_SKILLS
    block = load_ad_skills(Path(__file__).resolve().parent.parent)
    for phrase in ("the screen shown in the ad must be the real product", "Only `clean` stretches", "The video is fitted to the scene, never the scene to the video"):
        assert phrase in block, phrase
    assert 'source: "source_video"' in AD_PLANNER_SYSTEM_PROMPT


class _Watcher:
    """Stand-in vision model: answers with a timeline, as the real one would."""

    def __or__(self, parser):
        class Chain:
            async def ainvoke(_, messages):
                assert sum(1 for part in messages[1].content if part.get("type") == "image_url") == 1, "the contact sheet is shown to the model"
                return parser.parse(json.dumps({"segments": [
                    {"start": 0, "end": 2, "shows": "title card", "kind": "title_text", "clean": False, "energy": 1},
                    {"start": 2, "end": 6, "shows": "cards are played on a green table", "kind": "gameplay", "clean": True, "energy": 5},
                    {"start": 6, "end": 8, "shows": "logo", "kind": "logo", "clean": False, "energy": 1},
                ]}))
        return Chain()


def test_end_to_end_video_plays_inside_a_phone(tmp_path):
    working = tmp_path / "ad2video"
    video = _make_video(tmp_path / "gameplay.mp4")
    images, videos = FakeImageGenerator(), FakeVideoGenerator()
    pipeline = Ad2VideoPipeline(_Watcher(), images, videos, working, ad_config={"min_clip_seconds": 2, "generate_music": False})
    record = asyncio.run(pipeline.collect_source_video(str(video)))
    assert record["watched"] and [item["kind"] for item in record["segments"]] == ["title_text", "gameplay", "logo"]
    assert "cards are played on a green table" in source_video.source_context(pipeline.assets_dir)

    data = _small(_plan_dict())
    data["scenes"][2]["media"] = {"source": "source_video"}          # no times: the best clean moment is chosen at render
    data["scenes"][2]["background"] = ""                             # no colour named: a blur of the clip lies behind the phone
    pipeline.save_plan(normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, source_seconds=record["seconds"]))
    assert pipeline.estimate(pipeline.load_plan())["product_video_scenes"] == [3]
    final = asyncio.run(pipeline.render())
    assert Path(final).exists()

    choice = json.loads((working / "scenes" / "3" / "source_clip.json").read_text(encoding="utf-8"))
    assert 2.0 <= choice["start"] and choice["start"] + choice["seconds"] <= 5.8 and not choice["short"], "taken from the clean gameplay part, inside one shot"
    # fast-forward: the 4s gameplay part is too long for the 0.6s scene, so it plays at the top speed and still covers the scene
    assert choice["speed"] == 3.0 and choice["seconds"] == pytest.approx(0.75 * 3.0, abs=0.01)
    assert compositor.probe_duration(str(working / "scenes" / "3" / "source_clip.mp4")) == pytest.approx(0.75, abs=0.15)
    edl = json.loads((working / "edl.json").read_text(encoding="utf-8"))
    scene = next(item for item in edl["scenes"] if item["id"] == 3)
    assert scene["media"]["path"].endswith("source_clip.mp4") and scene["frame"] == {"style": "phone"} and scene["background"]["type"] == "blur"
    assert not any(item["path"].endswith("source_clip.mp4") for item in edl["audio"]), "the source video's own sound is not used"
    assert not any("green bid panel" in call["prompt"] for call in images.calls), "the screen was not AI-generated"

    # the phone is on screen with the clip inside it: bright moving picture in the middle, dark bezel beside it
    frame = np.asarray(Image.open(compositor.extract_frame(final, 1.95, str(tmp_path / "shot.png"))).convert("RGB")).astype(int)
    height, width = frame.shape[:2]
    middle = frame[height // 2 - 10:height // 2 + 10, width // 2 - 40:width // 2 + 40]
    assert middle.std() > 20, "the test pattern is visible on the phone screen"
    row = frame[height // 2]
    assert (row.sum(axis=1) < 90).any(), "the phone's black border is drawn"

    # resume: nothing is cut or generated again
    stamp = (working / "scenes" / "3" / "source_clip.mp4").stat().st_mtime_ns
    before = (len(images.calls), len(videos.calls))
    asyncio.run(pipeline.render())
    assert (working / "scenes" / "3" / "source_clip.mp4").stat().st_mtime_ns == stamp and (len(images.calls), len(videos.calls)) == before


def test_unwatchable_video_still_works_by_motion(tmp_path):
    working = tmp_path / "ad2video"
    pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), working, ad_config={"min_clip_seconds": 2, "generate_music": False})
    record = asyncio.run(pipeline.collect_source_video(str(_make_video(tmp_path / "gameplay.mp4"))))
    assert not record["watched"] and len(record["segments"]) == 3
    assert any("could not be watched" in warning for warning in pipeline.warnings)
    assert "could not be watched by a vision model" in source_video.source_context(pipeline.assets_dir)


def test_fast_forward_fits_the_whole_chosen_part_and_trim_keeps_normal_speed(tmp_path):
    video = _make_video(tmp_path / "gameplay.mp4")

    def render(name, config, media):
        working = tmp_path / name / "ad2video"
        pipeline = Ad2VideoPipeline(None, FakeImageGenerator(), FakeVideoGenerator(), working, ad_config={"min_clip_seconds": 2, "generate_music": False, "generate_voice": False, **config})
        record = asyncio.run(pipeline.collect_source_video(str(video)))
        data = _small(_plan_dict())
        data["scenes"][2]["media"] = {"source": "source_video", **media}
        pipeline.save_plan(normalize_ad_plan(AdPlan.model_validate(data), SCRIPT, source_seconds=record["seconds"]))
        asyncio.run(pipeline.render())
        return json.loads((working / "scenes" / "3" / "source_clip.json").read_text(encoding="utf-8"))

    # a 1.2s action in a 0.6s scene (0.75s with its spare frames): all of it is shown, fast-forwarded
    choice = render("fit", {}, {"source_start": 3.0, "source_end": 4.2})
    assert choice["speed"] == pytest.approx(1.6, abs=0.01) and choice["start"] == pytest.approx(3.0, abs=0.01)
    # a chosen part that crosses the cut at 2s: the scene stays on ONE shot, never across the cut
    choice = render("cut", {}, {"source_start": 1.0, "source_end": 4.0})
    assert choice["start"] >= 2.0 and choice["start"] + choice["seconds"] <= 4.01 and choice["shot"][0] >= 2.0 and not choice["short"]
    # a part no longer than the scene is never slowed down or sped up
    assert render("short", {}, {"source_start": 3.0, "source_end": 3.4})["speed"] == 1.0
    # trim mode: normal speed, only the liveliest moment of the scene's length
    choice = render("trim", {"source_video_fit": "trim"}, {"source_start": 2.5, "source_end": 5.5})
    assert choice["speed"] == 1.0 and choice["seconds"] == pytest.approx(0.75, abs=0.01)


def test_a_scene_never_crosses_a_cut_of_the_source_video():
    # the profile of a real recording: cuts at 7.5s, 13.25s and 24s (each seen in two readings)
    fps = source_video.PROFILE_FPS
    profile = [3.0] * (35 * fps)
    for cut in (7.5, 7.75, 13.25, 13.5, 24.0, 24.25):
        profile[int(cut * fps)] = 30.0
    shots = source_video.continuous_shots(profile, 35.0)
    assert shots == [(0.0, 7.25), (7.75, 13.0), (13.5, 23.75), (24.25, 35.0)]

    def crosses(pick):
        return any(pick["start"] < cut < pick["start"] + pick["seconds"] for cut in (7.5, 7.75, 13.25, 13.5, 24.0, 24.25))

    # a 6s scene given 6-15s (three shots): it stays on the middle shot, slowed a touch to last the scene
    pick = source_video.pick_shot(profile, 35.0, 6.0, 15.0, 6.15)
    assert pick["shot"] == [7.75, 13.0] and not crosses(pick) and not pick["short"] and 0.75 <= pick["speed"] < 1.0
    # a 2s scene given 22-25s (cut at 24s): normal speed, carried on along the same shot
    pick = source_video.pick_shot(profile, 35.0, 22.0, 25.0, 2.15)
    assert not crosses(pick) and pick["speed"] == 1.0 and pick["seconds"] == pytest.approx(2.15)
    # plenty of one shot: fast-forwarded, capped, still inside the shot
    pick = source_video.pick_shot(profile, 35.0, 14.0, 23.0, 2.0, max_speed=3.0)
    assert pick["speed"] == 3.0 and 14.0 <= pick["start"] and pick["start"] + pick["seconds"] <= 23.01
    # no shot long enough anywhere near: reported, so the user is told
    assert source_video.pick_shot(profile, 35.0, 8.0, 12.0, 9.0)["short"]
