"""Phase 5A + 5R: color-drift measurement and decay-reset chain hand-off.

Evidence base (2026-11-27, session 20261127-135803-video1): every chained
clip lost 2-9% mean saturation re-rendering the previous clip's pixels,
compounding to 42% over 10 shots. These tests pin the measurement math, the
restore behavior (including its caps and fail-open paths), the config flags,
and the loop integration in _generate_all_shot_videos.
"""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from pipelines.script2video_pipeline import Script2VideoPipeline
from utils.render_geometry import normalize_render_geometry
from utils.review_config import review_config_from_workspace
from utils.visual_consistency import (
    CHAIN_GAIN_CAP,
    color_drift_report,
    drift_needs_reset,
    mean_saturation,
    restore_frame_grade,
)


def _color_image(sat=180, val=200, hue=20, size=64):
    """A deterministic varied frame; identical pixel patterns cancel out in
    mean-difference math, so drops are exact by construction."""
    image = Image.new("HSV", (size, size))
    image.putdata(
        [
            ((hue + (x % 30)) % 256, max(0, min(255, sat - (y % 20))), max(0, min(255, val - (x % 10))))
            for y in range(size)
            for x in range(size)
        ]
    )
    return image.convert("RGB")


def _save(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(path))
    return str(path)


def _pipeline(tmp, geometry=None, review_config=None):
    return Script2VideoPipeline(
        chat_model=object(),
        image_generator=object(),
        video_generator=object(),
        working_dir=str(tmp),
        render_geometry=geometry,
        review_config=review_config,
    )


class DriftReportTests(unittest.TestCase):
    def test_identical_frames_report_zero_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _save(_color_image(), Path(tmp) / "a.png")
            report = color_drift_report(path, path)
        self.assertAlmostEqual(report["saturation_drop"], 0.0, places=6)
        self.assertAlmostEqual(report["value_drop"], 0.0, places=6)
        self.assertFalse(report["suspected"])
        self.assertFalse(drift_needs_reset(report))

    def test_five_percent_desaturation_is_measured_and_needs_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(sat=180), Path(tmp) / "start.png")
            end = _save(_color_image(sat=171), Path(tmp) / "end.png")  # -5%
            report = color_drift_report(start, end)
        self.assertAlmostEqual(report["saturation_drop"], 0.05, delta=0.005)
        self.assertAlmostEqual(report["value_drop"], 0.0, places=3)
        self.assertFalse(report["suspected"])  # decay, not a defect
        self.assertTrue(drift_needs_reset(report))

    def test_tiny_leak_below_threshold_needs_no_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(sat=180), Path(tmp) / "start.png")
            end = _save(_color_image(sat=179), Path(tmp) / "end.png")  # -0.5%
            report = color_drift_report(start, end)
        self.assertFalse(drift_needs_reset(report))

    def test_brightness_drop_alone_triggers_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(val=200), Path(tmp) / "start.png")
            end = _save(_color_image(val=170), Path(tmp) / "end.png")
            report = color_drift_report(start, end)
        self.assertTrue(report["value_drop"] > 0.02)
        self.assertTrue(drift_needs_reset(report))

    def test_huge_single_clip_drop_is_flagged_suspected(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(sat=180), Path(tmp) / "start.png")
            end = _save(_color_image(sat=40), Path(tmp) / "end.png")
            report = color_drift_report(start, end)
        self.assertTrue(report["suspected"])

    def test_unreadable_image_raises_so_callers_fail_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            junk = Path(tmp) / "junk.png"
            junk.write_bytes(b"end-pixels")
            with self.assertRaises(Exception):
                color_drift_report(str(junk), str(junk))


class RestoreGradeTests(unittest.TestCase):
    def test_restore_returns_saturation_to_start_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(sat=180), Path(tmp) / "start.png")
            end = _save(_color_image(sat=171), Path(tmp) / "end.png")
            out = _save(_color_image(sat=171), Path(tmp) / "out.png")
            restore_frame_grade(end, start, out)
            self.assertAlmostEqual(mean_saturation(out), mean_saturation(start), delta=2.0)

    def test_restore_only_half_the_brightness_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(val=200), Path(tmp) / "start.png")
            end = _save(_color_image(val=170), Path(tmp) / "end.png")
            out = _save(_color_image(val=170), Path(tmp) / "out.png")
            restore_frame_grade(end, start, out)
            start_v, end_v, out_v = (Image.open(p).convert("HSV").getdata(2) for p in (start, end, out))
            n = len(start_v)
            gap = sum(start_v) / n - sum(end_v) / n
            moved = sum(out_v) / n - sum(end_v) / n
            self.assertAlmostEqual(moved, gap * 0.5, delta=3.0)

    def test_gain_is_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(sat=200), Path(tmp) / "start.png")
            end = _save(_color_image(sat=60), Path(tmp) / "end.png")
            out = _save(_color_image(sat=60), Path(tmp) / "out.png")
            restore_frame_grade(end, start, out)
            restored = mean_saturation(out)
            original = mean_saturation(end)
            self.assertLessEqual(restored, original * (CHAIN_GAIN_CAP + 0.02))
            self.assertLess(restored, mean_saturation(start) * 0.6)  # nowhere near a full pull

    def test_no_decay_means_untouched_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            start = _save(_color_image(), Path(tmp) / "start.png")
            end = _save(_color_image(sat=190, val=210), Path(tmp) / "end.png")  # MORE saturated/brighter
            out = _save(_color_image(), Path(tmp) / "out.png")
            restore_frame_grade(end, start, out)
            self.assertAlmostEqual(mean_saturation(out), mean_saturation(end), delta=1.0)


class ChainHandOffTests(unittest.IsolatedAsyncioTestCase):
    """_generate_all_shot_videos hands the next clip a grade-restored frame."""

    def _shots(self):
        return [SimpleNamespace(idx=0, cam_idx=0), SimpleNamespace(idx=1, cam_idx=0)]

    def _setup_frames(self, tmp):
        start = _save(_color_image(sat=180), Path(tmp) / "shots" / "0" / "first_frame.png")
        end = _save(_color_image(sat=171), Path(tmp) / "shots" / "0" / "video_last_frame.png")
        Path(tmp, "shots", "1").mkdir(parents=True, exist_ok=True)
        return start, end

    async def test_drifted_end_frame_is_restored_into_chain_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp)
            start, end = self._setup_frames(tmp)
            received = {}

            async def fake_video(shot_description, progress=None, previous_end_frame_path=None):
                received[shot_description.idx] = previous_end_frame_path

            pipeline.generate_video_for_single_shot = fake_video
            pipeline._ensure_video_end_frame = lambda video_path, shot_idx: end if shot_idx == 0 else None
            events = []
            await pipeline._generate_all_shot_videos(
                self._shots(), progress=lambda stage, msg, meta: events.append((stage, meta))
            )
            chain_frame = Path(tmp) / "shots" / "0" / "chain_frame.png"
            self.assertTrue(chain_frame.exists())
            self.assertEqual(received[1], str(chain_frame))  # next clip anchored to the restored frame
            self.assertAlmostEqual(mean_saturation(str(chain_frame)), mean_saturation(start), delta=2.0)
            # the real end frame is untouched, and the next keyframe is the restored copy
            self.assertNotEqual(chain_frame.read_bytes(), Path(end).read_bytes())
            copied = Path(tmp) / "shots" / "1" / "first_frame.png"
            self.assertEqual(copied.read_bytes(), chain_frame.read_bytes())
            drift_events = [meta for stage, meta in events if stage == "chain_drift"]
            self.assertTrue(any(meta.get("reset_applied") for meta in drift_events))

    async def test_reset_disabled_copies_real_end_frame_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, geometry={"chain_grade_reset": False})
            start, end = self._setup_frames(tmp)

            async def fake_video(shot_description, progress=None, previous_end_frame_path=None):
                pass

            pipeline.generate_video_for_single_shot = fake_video
            pipeline._ensure_video_end_frame = lambda video_path, shot_idx: end if shot_idx == 0 else None
            await pipeline._generate_all_shot_videos(self._shots())
            self.assertFalse((Path(tmp) / "shots" / "0" / "chain_frame.png").exists())
            copied = Path(tmp) / "shots" / "1" / "first_frame.png"
            self.assertEqual(copied.read_bytes(), Path(end).read_bytes())

    async def test_review_chain_drift_disabled_skips_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, review_config={"enabled": False, "chain_drift": False})
            start, end = self._setup_frames(tmp)
            events = []

            async def fake_video(shot_description, progress=None, previous_end_frame_path=None):
                pass

            pipeline.generate_video_for_single_shot = fake_video
            pipeline._ensure_video_end_frame = lambda video_path, shot_idx: end if shot_idx == 0 else None
            await pipeline._generate_all_shot_videos(
                self._shots(), progress=lambda stage, msg, meta: events.append(stage)
            )
            self.assertFalse((Path(tmp) / "shots" / "0" / "chain_frame.png").exists())
            self.assertNotIn("chain_drift", events)
            copied = Path(tmp) / "shots" / "1" / "first_frame.png"
            self.assertEqual(copied.read_bytes(), Path(end).read_bytes())

    async def test_unreadable_frames_fail_open_to_real_end_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp)
            shots_dir = Path(tmp) / "shots"
            (shots_dir / "0").mkdir(parents=True)
            (shots_dir / "1").mkdir(parents=True)
            end = shots_dir / "0" / "video_last_frame.png"
            end.write_bytes(b"end-pixels")  # not an image, like the legacy chain tests
            (shots_dir / "0" / "first_frame.png").write_bytes(b"start-pixels")
            received = {}

            async def fake_video(shot_description, progress=None, previous_end_frame_path=None):
                received[shot_description.idx] = previous_end_frame_path

            pipeline.generate_video_for_single_shot = fake_video
            pipeline._ensure_video_end_frame = lambda video_path, shot_idx: str(end) if shot_idx == 0 else None
            await pipeline._generate_all_shot_videos(self._shots())
            self.assertEqual(received[1], str(end))
            copied = shots_dir / "1" / "first_frame.png"
            self.assertEqual(copied.read_bytes(), b"end-pixels")


class ConfigFlagTests(unittest.TestCase):
    def test_chain_grade_reset_defaults_on(self):
        geometry = normalize_render_geometry({})
        self.assertTrue(geometry["chain_grade_reset"])

    def test_chain_grade_reset_env_and_dict_overrides(self):
        with patch.dict(os.environ, {"VIMAX_CHAIN_GRADE_RESET": "0"}):
            self.assertFalse(normalize_render_geometry({})["chain_grade_reset"])
        self.assertFalse(normalize_render_geometry({"chain_grade_reset": False})["chain_grade_reset"])

    def test_review_config_carries_chain_drift_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            configs = Path(tmp) / "configs"
            configs.mkdir()
            (configs / "agent.local.yaml").write_text(
                "review:\n  chain_drift: false\n", encoding="utf-8"
            )
            resolved = review_config_from_workspace(tmp)
        self.assertFalse(resolved["chain_drift"])
        with patch.dict(os.environ, {"VIMAX_REVIEW_CHAIN_DRIFT": "1"}):
            self.assertTrue(review_config_from_workspace()["chain_drift"])

    def test_pipeline_reads_chain_drift_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(_pipeline(tmp).review_chain_drift)
            self.assertFalse(_pipeline(tmp, review_config={"chain_drift": False}).review_chain_drift)


if __name__ == "__main__":
    unittest.main()


class RegradeSaturationGainTests(unittest.TestCase):
    """The multiplier that restores a leaked clip's grade toward its start."""

    def test_gain_restores_the_measured_leak(self):
        from utils.visual_consistency import regrade_saturation_gain

        # video2 shot 3: start_sat 83.69 -> end_sat 73.01 (-12.8%)
        gain = regrade_saturation_gain({"start_sat": 83.69, "end_sat": 73.01})
        self.assertAlmostEqual(gain, 83.69 / 73.01, places=4)
        self.assertLess(gain, 1.25)  # under the cap

    def test_gain_is_capped(self):
        from utils.visual_consistency import regrade_saturation_gain

        self.assertEqual(regrade_saturation_gain({"start_sat": 100.0, "end_sat": 10.0}), 1.25)

    def test_no_leak_means_no_gain(self):
        from utils.visual_consistency import regrade_saturation_gain

        self.assertEqual(regrade_saturation_gain({"start_sat": 80.0, "end_sat": 80.0}), 1.0)
        self.assertEqual(regrade_saturation_gain({"start_sat": 80.0, "end_sat": 90.0}), 1.0)
        self.assertEqual(regrade_saturation_gain({"start_sat": 0.0, "end_sat": 0.0}), 1.0)


class DeliveredClipRegradeTests(unittest.TestCase):
    """The wash-out must be fixed in the DELIVERED clip, not only the hand-off.

    video2 evidence: 5R restored each hand-off frame, yet the final video
    still faded -14% because every clip kept its own in-clip leak — worst on
    the last clip, where no hand-off follows to correct it.
    """

    def test_small_leak_leaves_the_clip_alone(self):
        import json

        pipeline = _pipeline(tempfile.mkdtemp())
        shot_dir = Path(pipeline.working_dir) / "shots" / "0"
        shot_dir.mkdir(parents=True)
        # Build a 1s orange clip, then a faded copy as the delivered video.
        subprocess_cmd = lambda *args: __import__("subprocess").run(args, capture_output=True)
        assert subprocess_cmd("ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=orange:s=320x240:d=1",
                              str(shot_dir / "origin.mp4")).returncode == 0
        assert subprocess_cmd("ffmpeg", "-y", "-v", "error", "-i", str(shot_dir / "origin.mp4"),
                              "-vf", "eq=saturation=0.85", str(shot_dir / "video.mp4")).returncode == 0  # realistic ~15% leak
        assert subprocess_cmd("ffmpeg", "-y", "-v", "error", "-i", str(shot_dir / "origin.mp4"),
                              "-frames:v", "1", str(shot_dir / "first_frame.png")).returncode == 0
        assert subprocess_cmd("ffmpeg", "-y", "-v", "error", "-ss", "0.3", "-i", str(shot_dir / "video.mp4"),
                              "-frames:v", "1", str(shot_dir / "video_last_frame.png")).returncode == 0

        from utils.visual_consistency import mean_saturation

        faded = mean_saturation(str(shot_dir / "video_last_frame.png"))
        returned = pipeline._regrade_delivered_clip(str(shot_dir / "video.mp4"), 0, str(shot_dir / "video_last_frame.png"))
        self.assertIsNotNone(returned)
        # The delivered clip itself must have recovered its saturation.
        assert subprocess_cmd("ffmpeg", "-y", "-v", "error", "-ss", "0.3", "-i", str(shot_dir / "video.mp4"),
                              "-frames:v", "1", str(shot_dir / "regraded.png")).returncode == 0
        recovered = mean_saturation(str(shot_dir / "regraded.png"))
        self.assertGreater(recovered, faded + (0.7 * (mean_saturation(str(shot_dir / 'first_frame.png')) - faded)))

    def test_under_threshold_returns_input_path(self):
        pipeline = _pipeline(tempfile.mkdtemp())
        shot_dir = Path(pipeline.working_dir) / "shots" / "0"
        shot_dir.mkdir(parents=True)
        # Identical start/end frames: no leak, nothing to do.
        Image.new("RGB", (64, 64), (200, 120, 40)).save(shot_dir / "first_frame.png")
        Image.new("RGB", (64, 64), (200, 120, 40)).save(shot_dir / "video_last_frame.png")
        (shot_dir / "video.mp4").write_bytes(b"")
        returned = pipeline._regrade_delivered_clip(str(shot_dir / "video.mp4"), 0, str(shot_dir / "video_last_frame.png"))
        self.assertEqual(returned, str(shot_dir / "video_last_frame.png"))
        self.assertEqual((shot_dir / "video.mp4").read_bytes(), b"")  # untouched
