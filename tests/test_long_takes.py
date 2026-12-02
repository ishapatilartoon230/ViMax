"""Long continuous takes — the Google Flow pattern (2026-12-02).

video16 rendered a 7-beat script as 7 chained ~3s clips: dead air at every
seam, the camera re-anchored every 3s, and lines dropped by the clip cap.
Flow renders the same script as ONE continuous 10s take with speech filling
the clip. These tests pin the mechanical merge, the relaxed shot-count rule,
and the energetic, language-aware pace.
"""

import json
import tempfile
import unittest
from pathlib import Path

from interfaces.shot_description import ShotBriefDescription
from pipelines.script2video_pipeline import Script2VideoPipeline
from utils.dialogue_fit import (
    dialogue_fit_report,
    estimate_speech_seconds,
    extract_dialogue_lines,
    is_indic_line,
    merge_shots_into_takes,
    plan_long_takes,
)
from utils.render_geometry import normalize_render_geometry
from utils.script_fidelity import script_fidelity_report

# video16's script beats at the script's own timings (Shot 1..7).
VIDEO16_BEATS = [
    (4.0, '[Speaker] Grandma (Proud): "I been playing Bid Whist for fifty years!" [Speaker] Family member (Playful): "Well, Grandma, try it on your phone!"'),
    (4.0, '[Speaker] Grandma (Curious): "Hold up… y\'all got Downtown on here?" [Speaker] Family member (Affirming): "Yes, ma\'am!"'),
    (2.0, '[Speaker] Grandma (Thrilled): "Ooooh! I got the Big Joker!"'),
    (4.0, "[Sound Effect] Card deal sounds."),
    (3.0, '[Speaker] Grandma (Boisterous): "Take that, partner!"'),
    (3.0, '[Speaker] Grandma (Approving): "Now THIS is my kind of game!"'),
    (2.0, "[Sound Effect] Soft room tone."),
]
VIDEO16_SCRIPT = "\n".join(
    f"Shot {n}\nGrandma does beat {n}.\n" + " ".join(f'"{line}"' for line in extract_dialogue_lines(audio))
    for n, (_, audio) in enumerate(VIDEO16_BEATS, start=1)
)


def _briefs():
    return [
        ShotBriefDescription.model_validate({
            "idx": i, "is_last": i == len(VIDEO16_BEATS) - 1, "cam_idx": 0 if i < 2 else 1,
            "visual_desc": f"<Grandma> beat {i}", "audio_desc": audio, "duration_seconds": seconds,
        })
        for i, (seconds, audio) in enumerate(VIDEO16_BEATS)
    ]


class LongTakeMergeTests(unittest.TestCase):
    def test_video16_beats_become_two_ten_second_takes(self):
        groups = plan_long_takes(_briefs(), 3.0, 10.0)
        self.assertEqual(groups, [[0, 1, 2], [3, 4, 5, 6]])
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        self.assertEqual([shot.duration_seconds for shot in merged], [10.0, 10.0])
        self.assertEqual([shot.idx for shot in merged], [0, 1])
        self.assertEqual([shot.is_last for shot in merged], [False, True])

    def test_every_line_survives_in_order(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        original = [line for _, audio in VIDEO16_BEATS for line in extract_dialogue_lines(audio)]
        after = [line for shot in merged for line in extract_dialogue_lines(shot.audio_desc)]
        self.assertEqual(after, original)

    def test_merged_takes_fit_their_dialogue_at_the_cap(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        report = dialogue_fit_report(merged, 3.0, per_shot_cap=10.0)
        self.assertTrue(report["all_fit"], report)

    def test_merged_visual_is_one_continuous_take_with_timed_beats(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        visual = merged[0].visual_desc
        self.assertIn("ONE CONTINUOUS TAKE of 10s", visual)
        self.assertIn("Beat 1 (0.0-4.0s): <Grandma> beat 0", visual)
        self.assertIn("Beat 3 (8.0-10.0s): <Grandma> beat 2", visual)
        # 12s of beats compress into the 10s cap proportionally.
        self.assertIn("Beat 4 (8.3-10.0s): <Grandma> beat 6", merged[1].visual_desc)

    def test_merge_never_overfills_a_take_with_dialogue(self):
        long_line = '[Speaker] A: "' + " ".join(["word"] * 30) + '"'  # ~8.6s of speech
        shots = [{"duration_seconds": 3.0, "audio_desc": long_line}, {"duration_seconds": 3.0, "audio_desc": long_line}]
        self.assertEqual(plan_long_takes(shots, 3.0, 10.0), [[0], [1]])

    def test_nothing_to_merge_returns_the_input_unchanged(self):
        shots = [{"duration_seconds": 10.0, "audio_desc": ""}, {"duration_seconds": 10.0, "audio_desc": ""}]
        merged, groups = merge_shots_into_takes(shots, 3.0, 10.0)
        self.assertIs(merged, shots)
        self.assertEqual(groups, [[0], [1]])

    def test_pipeline_merges_and_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = Script2VideoPipeline(
                chat_model=object(), image_generator=object(), video_generator=object(), working_dir=tmp,
                render_geometry={"video_seconds": 10, "max_clip_seconds": 10, "long_takes": True},
                review_config={"enabled": False},
            )
            merged = pipeline._merge_into_long_takes(_briefs(), None, quiet=True)
            self.assertEqual(len(merged), 2)
            persisted = json.loads((Path(tmp) / "storyboard.json").read_text(encoding="utf-8"))
            self.assertEqual([shot["duration_seconds"] for shot in persisted], [10.0, 10.0])
            pipeline._validate_dialogue_fit(merged)  # passes at the real clip cap

    def test_long_takes_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = Script2VideoPipeline(
                chat_model=object(), image_generator=object(), video_generator=object(), working_dir=tmp,
                render_geometry={"video_seconds": 10, "max_clip_seconds": 10, "long_takes": "false"},
                review_config={"enabled": False},
            )
            self.assertEqual(len(pipeline._merge_into_long_takes(_briefs(), None, quiet=True)), 7)

    def test_long_takes_default_on(self):
        self.assertTrue(normalize_render_geometry({})["long_takes"])


class MergedShotFidelityTests(unittest.TestCase):
    def test_merged_plan_passes_when_allowed(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        self.assertFalse(script_fidelity_report(VIDEO16_SCRIPT, merged)["all_present"])  # strict: 7 expected
        report = script_fidelity_report(VIDEO16_SCRIPT, merged, allow_merged_shots=True)
        self.assertTrue(report["all_present"], report)

    def test_more_shots_than_the_script_still_fails(self):
        extra = _briefs() + [_briefs()[-1]]
        report = script_fidelity_report(VIDEO16_SCRIPT, extra, allow_merged_shots=True)
        self.assertFalse(report["shot_count_ok"])

    def test_dropped_line_still_fails_after_merge(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        merged[0].audio_desc = merged[0].audio_desc.replace('"Yes, ma\'am!"', "")
        report = script_fidelity_report(VIDEO16_SCRIPT, merged, allow_merged_shots=True)
        self.assertIn("Yes, ma'am!", report["missing_dialogue"])


class SpeakerAttributionTests(unittest.TestCase):
    def test_every_speaker_on_one_line_is_parsed(self):
        """video16 regression: two [Speaker] entries on ONE line — the parser
        kept only the first, so the off-camera line had no attribution."""
        audio = (
            '[Sound Effect] Room tone. [Speaker] Grandma (Proud, confident): "I been playing Bid Whist for fifty years!" '
            '[Speaker] Family member (Playful, encouraging): "Well, Grandma, try it on your phone!"'
        )
        self.assertEqual(Script2VideoPipeline._speaker_entries(audio), [
            ("Grandma (Proud, confident)", "I been playing Bid Whist for fifty years!"),
            ("Family member (Playful, encouraging)", "Well, Grandma, try it on your phone!"),
        ])

    def test_merged_take_keeps_every_speaker_in_order(self):
        merged, _ = merge_shots_into_takes(_briefs(), 3.0, 10.0)
        speakers = [name.split("(")[0].strip() for name, _ in Script2VideoPipeline._speaker_entries(merged[0].audio_desc)]
        self.assertEqual(speakers, ["Grandma", "Family member", "Grandma", "Family member", "Grandma"])

    def test_off_camera_line_is_marked_in_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = Script2VideoPipeline(
                chat_model=object(), image_generator=object(), video_generator=object(), working_dir=tmp,
                render_geometry={"max_clip_seconds": 10}, review_config={"enabled": False},
            )
            audio = '[Speaker] Grandma: "Ooooh!" [Speaker] Family member (off-camera): "Yes, ma\'am!"'
            text = pipeline._speaker_map_text({"audio_desc": audio}, audio)
        self.assertIn('Line 2 "Yes, ma\'am!" — Family member: OFF-CAMERA', text)
        self.assertIn('Line 1 "Ooooh!" — Grandma: ON-CAMERA', text)


class LanguagePaceTests(unittest.TestCase):
    GUJARATI = "હું પચાસ વર્ષથી બિડ વ્હિસ્ટ રમું છું!"

    def test_gujarati_and_hindi_are_indic(self):
        self.assertTrue(is_indic_line(self.GUJARATI))
        self.assertTrue(is_indic_line("मैं पचास साल से खेल रही हूँ!"))
        self.assertFalse(is_indic_line("I been playing Bid Whist for fifty years!"))

    def test_indic_lines_speak_fewer_words_per_second(self):
        # 7 Gujarati words at 3.0 w/s; 7 English words at 3.5 w/s.
        self.assertAlmostEqual(estimate_speech_seconds([self.GUJARATI]), 7 / 3.0, places=2)
        self.assertAlmostEqual(estimate_speech_seconds(["one two three four five six seven"]), 7 / 3.5, places=2)

    def test_typographic_quotes_are_dialogue(self):
        audio = f"[Speaker] Ba (Proud): “{self.GUJARATI}” [Speaker] Family: \"Yes!\""
        self.assertEqual(extract_dialogue_lines(audio), [self.GUJARATI, "Yes!"])

    def test_gujarati_fidelity_matches_verbatim(self):
        script = f"Shot 1\nBa: “{self.GUJARATI}”"
        shots = [{"audio_desc": f'[Speaker] Ba: "{self.GUJARATI}"', "visual_desc": "Ba"}]
        self.assertTrue(script_fidelity_report(script, shots)["all_present"])


if __name__ == "__main__":
    unittest.main()
