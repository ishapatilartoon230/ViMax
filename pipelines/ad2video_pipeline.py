"""ad2video: script of a short ad / montage -> finished, fully edited video.

Unlike script2video (one continuous live-action chain), an ad is a montage:
independent scenes of different kinds (footage, photos in frames, app or game
inserts, an end card) cut to a voice-over with captions, transitions, music
and sound effects.

Stages (each resume-safe: files already on disk are never regenerated):

    script -> ad_plan.json                      (AdPlanner, one LLM call)
    plan   -> character reference stills        (recurring characters only)
           -> per-scene media                   (user asset > freeze/reuse > AI image/video)
           -> backgrounds                       (colour / generated still / blurred frame)
           -> voice, music                      (user asset > AI take), synthesized SFX
           -> edl.json -> final_video.mp4       (utils/ad_compositor)

User-supplied files live in ``<working_dir>/assets``; the planner sees their
names and assigns them to scenes. Anything not supplied is generated.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from agents.ad_planner import AdPlanner
from interfaces.ad_plan import AdPlan, AdScene
from utils import ad_compositor as compositor
from utils import ad_qa
from utils import source_video
from utils.brand_assets import brand_context, brand_screens, collect_brand_assets

ProgressFn = Optional[Callable[[str, str, Optional[Dict[str, Any]]], None]]

_DEVICE = re.compile(r"\b(smart)?phone|\btablet\b|\bdevice\b|\bmock-?up\b", re.IGNORECASE)
# A speech model left alone reads flat, like an announcer. The feeling is asked for first, by name.
VOICE_FEELING = ("You are a real person telling this to people you love, not reading it. Smile while you speak so the smile is heard. "
                 "Let the feeling in the voice description come through strongly: delight, pride, a little laugh in the voice where it fits, "
                 "the melody rising and falling, the important word of the line lifted with joy. Never flat, never an announcer.")
_SCREEN_SHOWN = re.compile(r"\bon (the|her|his|their|its) (phone |smartphone )?screen\b|\bscreen\b[^.]{0,60}\b(show|display|visible)|\b(show|display)(s|ing)?\b[^.]{0,60}\bscreen\b|\b(up|out) (toward|towards|to|at) the (camera|viewer|lens)", re.IGNORECASE)
_HANDS = "fingers wrapped around its sides and thumb along the edge. It is a normal-sized phone. Each hand has five natural fingers."
# Showing the phone: the scene says what is on its screen.
SHOWN_PHONE = ("[Hands] The phone is shown to the camera in one hand, raised beside the shoulder, tilted slightly, never covering the face, "
               "its screen lit and showing what this scene describes (never blank or black), " + _HANDS)
# Only holding it (talking, reacting, playing): the screen is hers to look at, not ours.
HELD_PHONE = ("[Hands] The phone is simply held in one hand, low near the chest or resting toward the table, with its screen turned toward the person holding it. "
              "The camera sees only the back or thin edge of the phone, never a blank or black screen. It is not raised or presented to the camera, " + _HANDS)


def phone_block(text: str) -> str:
    """How a phone in a live shot is held: shown to the camera only when the scene says what is on its screen."""
    if not _DEVICE.search(text):
        return ""
    return SHOWN_PHONE if _SCREEN_SHOWN.search(text) else HELD_PHONE


NO_TEXT = "No text, letters, numbers, captions, subtitles, logos, or watermarks anywhere. Text is added in post-production."
VOICE_ASSET_HINTS = ("voice", "narration", "voiceover", "vo_", "_vo")
MUSIC_ASSET_HINTS = ("music", "bgm", "track", "song", "bed")

DEFAULT_AD_CONFIG: Dict[str, Any] = {
    "video_resolution": "720p",      # resolution requested for AI clips shown on screen
    "audio_take_resolution": "360p",  # voice / music takes: only their audio is used
    "min_clip_seconds": 4,            # shortest clip requested from the video model
    "words_per_second": 2.6,          # narration pace used to size voice takes
    "generate_voice": True,           # AI voice-over when the user supplied no voice file
    "voice_engine": "auto",           # auto = speech model when available, else video-model takes | tts | video
    "tts_voice": "",                  # prebuilt voice name; empty = chosen from the script's voice description
    "voice_max_tempo": 1.25,          # most a line may be sped up to fit its slot
    "brand_screens": "off",           # store screenshots: off = not used | reference = guide the look of generated product screens
    "auto_sfx": True,                 # add a fitting sound to animated entrances the script gave none
    "generate_music": True,           # AI music bed when the user supplied no music file
    "music_gain": 0.22,
    "clip_ambience_gain": 0.30,       # natural sound of non-speaking clips under the voice
    "sfx_gain": 0.5,
    "concurrency": 3,                 # parallel generation requests
    "source_video_max_minutes": 20,   # longest product video (YouTube link) that is downloaded and watched
    "source_video_max_height": 1080,  # download quality of that video
    "source_video_fit": "fast_forward",  # fast_forward = the whole matching part is sped up to fit the scene | trim = normal speed, only the best moment is kept
    "source_video_max_speed": 3.0,    # most the product video may be fast-forwarded (above this the rest is trimmed)
}


def load_ad_config(workspace_root: str | Path | None) -> Dict[str, Any]:
    """Defaults overlaid with the ``ad:`` section of configs/agent.local.yaml."""
    config = dict(DEFAULT_AD_CONFIG)
    if workspace_root is None:
        return config
    try:
        payload = yaml.safe_load((Path(workspace_root) / "configs" / "agent.local.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return config
    section = payload.get("ad") if isinstance(payload, dict) else None
    if not isinstance(section, dict):
        return config
    for key, default in DEFAULT_AD_CONFIG.items():
        if key not in section or section[key] in (None, ""):
            continue
        raw = section[key]
        try:
            if isinstance(default, bool):
                config[key] = raw if isinstance(raw, bool) else str(raw).strip().lower() in {"1", "true", "yes", "on"}
            elif isinstance(default, int):
                config[key] = int(float(raw))
            elif isinstance(default, float):
                config[key] = float(raw)
            else:
                config[key] = str(raw)
        except (TypeError, ValueError):
            logging.warning("Ignoring invalid ad.%s=%r", key, raw)
    return config


AD_SKILLS = ("ad_planning", "ad_motion", "ad_editing", "ad_voice", "ad_lipsync", "ad_brand", "ad_source_video")


def load_ad_skills(workspace_root: str | Path | None) -> str:
    """The ad craft skills (skills/ad_*.md) as one block for the planner; '' when the folder is absent."""
    if workspace_root is None:
        return ""
    from utils.skills import load_skill

    parts = [text for text in (load_skill(workspace_root, name) for name in AD_SKILLS) if text]
    if not parts:
        return ""
    return "**CRAFT SKILLS** (apply them wherever the script leaves a choice open; the script itself always wins)\n\n" + "\n\n".join(parts)


def scan_assets(assets_dir: str | Path) -> List[Dict[str, Any]]:
    """List the user's supplied files with their media type (and length)."""
    root = Path(assets_dir)
    if not root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        kind = compositor.media_type(path)
        if kind == "unknown":
            continue
        item: Dict[str, Any] = {"name": path.name, "type": kind, "path": str(path)}
        if kind in ("video", "audio"):
            item["seconds"] = compositor.probe_duration(str(path))
        items.append(item)
    return items


# Sound for an animated entrance when the script names none: (scene kind or '*', motion_in) -> effect.
AUTO_SFX = {
    ("photo", "zoom_out_reveal"): "shutter",
    ("photo", "slide_left"): "paper", ("photo", "slide_right"): "paper", ("photo", "slide_up"): "paper", ("photo", "slide_down"): "paper",
    ("end_card", "pop"): "pop",
    ("*", "slide_left"): "whoosh", ("*", "slide_right"): "whoosh", ("*", "slide_up"): "whoosh", ("*", "slide_down"): "whoosh",
    ("*", "whip"): "whoosh", ("*", "zoom_through"): "whoosh", ("*", "pop"): "pop",
}
# The sound lands when the motion does, not when it starts (a slide settles about 0.25s in).
AUTO_SFX_LEAD = {"paper": 0.22, "pop": 0.12, "whoosh": 0.0, "shutter": 0.0}


def schedule_voice(items: List[Dict[str, Any]], duration: float, max_tempo: float = 1.25, gap: float = 0.06, max_delay: float = 0.3) -> tuple[List[Dict[str, Any]], List[str]]:
    """Place voice lines so no two are ever heard at once and each stays with its picture.

    A line belongs to the moment it was written for, so its start is held: at
    most ``max_delay`` late. A line that runs long is sped up (never beyond
    ``max_tempo``), may borrow that small delay from the next line, and only
    then is faded out before the next one. Lines marked ``fixed`` are spoken
    on camera and never move. Returns the placed items and a note for every
    line that had to be cut.
    """
    placed = [dict(item) for item in sorted(items, key=lambda item: float(item.get("at") or 0.0))]
    notes: List[str] = []
    max_tempo = min(1.25, max(1.0, float(max_tempo)))
    floor = 0.0  # earliest moment the next line may start
    for index, item in enumerate(placed):
        if item.get("duration") is None:
            continue  # a finished voice track supplied by the user: left untouched
        planned = float(item["at"])
        if not item.get("fixed") and planned < floor:
            item["at"] = round(floor, 3)
        start, length = float(item["at"]), float(item["duration"])
        nxt = next((other for other in placed[index + 1:] if other.get("duration") is not None), None)
        if nxt is None:
            limit = duration
        elif nxt.get("fixed") or item.get("fixed"):
            limit = float(nxt["at"]) - gap  # an on-camera line starts with its lips: nothing may run into it
        else:
            limit = float(nxt["at"]) + max_delay - gap
        hard_stop = (float(nxt["at"]) - gap) if nxt is not None else duration
        if item.get("fixed"):
            # Spoken on camera: cannot be sped up or moved; the next voice-over line waits (within its allowance).
            if nxt is not None and not nxt.get("fixed"):
                limit = float(nxt["at"]) + max_delay - gap
            if start + length > limit:
                item["duration"] = round(max(0.1, limit - start), 3)
                item["fade_out"] = 0.15
        else:
            comfortable = hard_stop - start
            if length > comfortable > 0.2:
                item["tempo"] = round(min(max_tempo, length / comfortable), 4)
            played = length / float(item.get("tempo") or 1.0)
            if start + played > limit:
                room = max(0.1, limit - start)
                item["duration"] = round(room * float(item.get("tempo") or 1.0), 3)
                item["fade_out"] = 0.12
                notes.append(f"The voice line starting at {planned:.1f}s is {played - room:.1f}s too long for its slot even at a fast read, and its ending is cut; shorten the line or give it more time.")
        floor = float(item["at"]) + float(item["duration"]) / float(item.get("tempo") or 1.0) + gap
    return placed, notes


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "item"


def _word_count(text: str) -> int:
    return len(re.findall(r"[\w'’-]+", text or ""))


class Ad2VideoPipeline:
    def __init__(
        self,
        chat_model: Any,
        image_generator: Any,
        video_generator: Any,
        working_dir: str | Path,
        render_geometry: Optional[Dict[str, Any]] = None,
        ad_config: Optional[Dict[str, Any]] = None,
        planner_skills: str = "",
        tts: Any = None,
    ) -> None:
        self.chat_model = chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator
        self.working_dir = Path(working_dir)
        self.geometry = dict(render_geometry or {})
        self.config = {**DEFAULT_AD_CONFIG, **(ad_config or {})}
        self.planner_skills = planner_skills
        self.tts = tts  # optional speech model: synthesize(text, out_path, voice=, style=)
        self.qa: Dict[str, Any] = {}
        self.assets_dir = self.working_dir / "assets"
        self._semaphore = asyncio.Semaphore(max(1, int(self.config["concurrency"])))
        self._scene_tasks: Dict[int, asyncio.Task] = {}
        self._background_tasks: Dict[str, asyncio.Task] = {}
        self._character_refs: Dict[str, str] = {}
        self._source_used: List[tuple[float, float]] = []  # stretches of the product video already given to a scene
        self.warnings: List[str] = []

    # ------------------------------------------------------------------ plan

    @property
    def plan_path(self) -> Path:
        return self.working_dir / "ad_plan.json"

    def import_assets(self, source_dir: str | Path) -> List[str]:
        """Copy the user's files into the session's assets folder."""
        source = Path(source_dir)
        copied: List[str] = []
        if not source.is_dir():
            return copied
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(source.iterdir()):
            if path.is_file() and compositor.media_type(path) != "unknown":
                target = self.assets_dir / path.name
                if not target.exists() or target.stat().st_size != path.stat().st_size:
                    shutil.copy2(path, target)
                copied.append(path.name)
        return copied

    async def collect_brand(self, url: str, progress: ProgressFn = None) -> Dict[str, Any]:
        """Download the product's real logo, screenshots and brand facts into the assets folder."""
        self._emit(progress, "ad_brand", f"Collecting the logo and screenshots from {url}")
        record = await asyncio.to_thread(collect_brand_assets, url, self.assets_dir)
        self._emit(progress, "ad_brand", f"Brand kit: {', '.join(sorted(record['files'])) or 'nothing usable found'}", {"files": sorted(record["files"])})
        return record

    async def collect_source_video(self, link: str, progress: ProgressFn = None) -> Dict[str, Any]:
        """Download the user's product video, go through all of it and log what it shows when.

        The clean, lively parts of it are later played on the phone / app
        screen of the scenes the planner chooses. Returns its record.
        """
        self._emit(progress, "ad_source_video", f"Downloading the product video from {link}")
        record = await asyncio.to_thread(
            source_video.fetch_source_video, link, self.assets_dir,
            max_height=int(self.config["source_video_max_height"]), max_minutes=float(self.config["source_video_max_minutes"]),
        )
        if record.get("watched") and record.get("profile"):
            return record  # the same link, already watched
        self._emit(progress, "ad_source_video", f"Going through the whole video ({record['seconds']:.0f}s): motion, cuts and what is on screen")
        record, sheets = await asyncio.to_thread(source_video.analyze_source_video, self.assets_dir)
        try:
            from agents.source_video_watcher import SourceVideoWatcher

            segments = await SourceVideoWatcher(self.chat_model).watch(sheets, seconds=float(record["seconds"]), step=float(record["frame_step"]), title=str(record.get("title") or ""))
            segments = source_video.clean_segments(segments, float(record["seconds"]))
            if segments:
                record["segments"], record["watched"] = segments, True
                source_video.save_record(self.assets_dir, record)
        except Exception as exc:  # noqa: BLE001 - the motion reading alone still finds lively, cut-free moments
            self._warn(progress, f"The product video could not be watched by the vision model ({str(exc)[:160]}); its moments are chosen by motion only, so check that the right screens are shown.")
        usable = sum(1 for item in record["segments"] if item.get("clean"))
        self._emit(progress, "ad_source_video", f"Video logged: {len(record['segments'])} parts, {usable} usable on a phone screen", {"segments": len(record["segments"]), "usable": usable})
        return record

    async def plan(self, script: str, user_requirement: str = "", progress: ProgressFn = None, target_audience: str = "") -> AdPlan:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        (self.working_dir / "script.txt").write_text(script, encoding="utf-8")
        assets = scan_assets(self.assets_dir)
        self._emit(progress, "ad_planning", f"Reading the script and planning scenes ({len(assets)} user assets available)")
        source = source_video.load_record(self.assets_dir)
        context = "\n\n".join(part for part in (brand_context(self.assets_dir), source_video.source_context(self.assets_dir)) if part)
        plan = await AdPlanner(self.chat_model, self.planner_skills).plan(
            script, user_requirement, assets, target_audience=target_audience, brand=context, source_seconds=float(source["seconds"]) if source else 0.0)
        self.save_plan(plan)
        self._emit(progress, "ad_plan_ready", f"Plan ready: {len(plan.scenes)} scenes, {plan.duration:g}s", {"scenes": len(plan.scenes), "duration": plan.duration})
        return plan

    def save_plan(self, plan: AdPlan) -> None:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.plan_path.write_text(json.dumps(plan.model_dump(), ensure_ascii=False, indent=2), encoding="utf-8")

    def load_plan(self) -> AdPlan:
        return AdPlan.model_validate(json.loads(self.plan_path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------ estimates

    def _max_clip_seconds(self) -> float:
        try:
            return max(3.0, float(self.geometry.get("max_clip_seconds") or 10.0))
        except (TypeError, ValueError):
            return 10.0

    def _clip_seconds(self, scene: AdScene) -> int:
        """Length requested from the video model for a scene's clip."""
        length = scene.end - scene.start
        if scene.on_camera and scene.narration:
            length = max(length, _word_count(scene.narration) / float(self.config["words_per_second"]) + 0.8)
        low = int(self.config["min_clip_seconds"])
        return int(min(self._max_clip_seconds(), max(low, math.ceil(length + 0.6))))

    def _voice_take_seconds(self, take: List[AdScene]) -> int:
        """Clip length for a voice take: its words at the narration pace plus the pauses."""
        spoken = sum(_word_count(scene.narration) for scene in take) / float(self.config["words_per_second"])
        return int(min(self._max_clip_seconds(), max(int(self.config["min_clip_seconds"]), math.ceil(spoken + len(take) + 1))))

    def _voice_takes(self, plan: AdPlan) -> List[List[AdScene]]:
        """Group voice-over lines into takes that fit one generated clip each."""
        budget = max(6.0, (self._max_clip_seconds() - 1.5) * float(self.config["words_per_second"]))
        takes: List[List[AdScene]] = []
        current: List[AdScene] = []
        words = 0
        for scene in plan.scenes:
            if not scene.narration.strip():
                continue
            if scene.on_camera:
                if current:
                    takes.append(current)
                current, words = [], 0
                continue
            count = _word_count(scene.narration) + 2  # +2 ~ the pause between lines
            if current and words + count > budget:
                takes.append(current)
                current, words = [], 0
            current.append(scene)
            words += count
        if current:
            takes.append(current)
        return takes

    def estimate(self, plan: AdPlan) -> Dict[str, Any]:
        """What a render will generate, for the approval message."""
        assets = {item["name"]: item for item in scan_assets(self.assets_dir)}
        images = sum(1 for character in plan.characters if character.recurring)
        video_seconds = 0.0
        clips = 0
        backgrounds = set()
        for scene in plan.scenes:
            media = scene.media
            if media.source == "generate_video":
                images += 1
                clips += 1
                video_seconds += self._clip_seconds(scene)
            elif media.source == "generate_image":
                images += 1
                if media.animate:
                    clips += 1
                    video_seconds += self._clip_seconds(scene)
            if scene.background.strip().lower().startswith("image:"):
                backgrounds.add(scene.background.strip().lower())
        images += len(backgrounds)
        has_voice_asset = any(item["type"] == "audio" and any(hint in name.lower() for hint in VOICE_ASSET_HINTS) for name, item in assets.items())
        has_music_asset = any(item["type"] == "audio" and not any(hint in name.lower() for hint in VOICE_ASSET_HINTS) for name, item in assets.items())
        takes = [] if has_voice_asset or not self.config["generate_voice"] else self._voice_takes(plan)
        voice_takes = len(takes)
        music_takes = 0 if has_music_asset or not self.config["generate_music"] or not plan.music.strip() else 1
        audio_seconds = sum(self._voice_take_seconds(take) for take in takes) + music_takes * self._max_clip_seconds()
        return {
            "images": images,
            "video_clips": clips,
            "video_seconds": round(video_seconds, 1),
            "voice_takes": voice_takes,
            "music_takes": music_takes,
            "audio_take_seconds": round(audio_seconds, 1),
            "total_generated_video_seconds": round(video_seconds + audio_seconds, 1),
            "user_assets_used": sorted({scene.media.asset for scene in plan.scenes if scene.media.source == "asset" and scene.media.asset}),
            "product_video_scenes": [scene.id for scene in plan.scenes if scene.media.source == "source_video"],
        }

    # --------------------------------------------------------------- render

    async def render(self, progress: ProgressFn = None) -> str:
        plan = self.load_plan()
        self._break_reference_cycles(plan)
        self.warnings = []
        self._scene_tasks.clear()
        self._background_tasks.clear()
        self._source_used = []
        self._emit(progress, "ad_render_start", f"Rendering ad: {len(plan.scenes)} scenes", {"scenes": len(plan.scenes)})

        await self._prepare_character_refs(plan, progress)
        scene_media = await asyncio.gather(*(self._scene_media(plan, scene, progress) for scene in plan.scenes))
        media_by_id = {scene.id: path for scene, path in zip(plan.scenes, scene_media)}
        backgrounds = await asyncio.gather(*(self._scene_background(plan, scene, media_by_id, progress) for scene in plan.scenes))
        voice_items, music_items = await asyncio.gather(self._voice_audio(plan, media_by_id, progress), self._music_audio(plan, progress))

        edl = self._build_edl(plan, media_by_id, dict(zip((scene.id for scene in plan.scenes), backgrounds)), voice_items + music_items)
        (self.working_dir / "edl.json").write_text(json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8")
        problems = compositor.validate_edl(edl)
        if problems:
            raise RuntimeError("The ad cannot be composed: " + " ".join(problems))
        final_path = self.working_dir / "final_video.mp4"

        def compose_progress(stage: str, message: str) -> None:
            self._emit(progress, stage, message)

        await asyncio.to_thread(compositor.compose, edl, str(final_path), progress=compose_progress)
        self.qa = await asyncio.to_thread(ad_qa.check_ad, str(final_path), edl)
        (self.working_dir / "qa_report.json").write_text(json.dumps(self.qa, ensure_ascii=False, indent=2), encoding="utf-8")
        for problem in self.qa.get("problems", []):
            self._warn(progress, f"Quality check: {problem}")
        self._emit(progress, "ad_render_done", f"Ad rendered: {final_path.name}", {"warnings": self.warnings})
        return str(final_path)

    # ------------------------------------------------------------- helpers

    @staticmethod
    def _emit(progress: ProgressFn, stage: str, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        if progress is not None:
            try:
                progress(stage, message, metadata or {})
            except Exception:  # noqa: BLE001 - progress must never break a render
                logging.debug("progress callback failed", exc_info=True)

    def _warn(self, progress: ProgressFn, message: str) -> None:
        self.warnings.append(message)
        logging.warning(message)
        self._emit(progress, "ad_warning", message)

    @staticmethod
    def _break_reference_cycles(plan: AdPlan) -> None:
        by_id = {scene.id: scene for scene in plan.scenes}
        for scene in plan.scenes:
            seen = {scene.id}
            cursor = scene
            while cursor.media.from_scene is not None and cursor.media.from_scene in by_id:
                nxt = by_id[cursor.media.from_scene]
                if nxt.id in seen:
                    cursor.media.from_scene = None
                    if cursor.media.source in ("freeze", "reuse"):
                        cursor.media.source = "generate_video" if cursor.kind == "live" else "generate_image"
                    break
                seen.add(nxt.id)
                cursor = nxt

    def _aspect(self, plan: AdPlan) -> str:
        return "9:16" if plan.height >= plan.width else "16:9"

    async def _generate_image(self, prompt: str, references: List[str], out_path: Path, plan: AdPlan) -> str:
        if out_path.exists():
            return str(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._semaphore:
            output = await self.image_generator.generate_single_image(
                prompt=prompt,
                reference_image_paths=[ref for ref in references if ref and Path(ref).exists()][:3],
                aspect_ratio=self._aspect(plan),
                allow_portrait=True,
                enforce_landscape=False,
            )
        output.save(str(out_path))
        return str(out_path)

    async def _generate_video(self, prompt: str, references: List[str], out_path: Path, plan: AdPlan, seconds: int, resolution: Optional[str] = None) -> str:
        if out_path.exists():
            return str(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        (out_path.with_suffix(".prompt.txt")).write_text(prompt, encoding="utf-8")
        async with self._semaphore:
            output = await self.video_generator.generate_single_video(
                prompt=prompt,
                reference_image_paths=[ref for ref in references if ref and Path(ref).exists()][:3],
                resolution=resolution or str(self.config["video_resolution"]),
                aspect_ratio=self._aspect(plan),
                duration=int(seconds),
            )
        output.save(str(out_path))
        return str(out_path)

    # ---------------------------------------------------------- characters

    @staticmethod
    def _audience_block(plan: AdPlan) -> str:
        """Casting / styling direction so generated people and places fit the ad's audience."""
        if not plan.target_audience.strip() and not plan.audience_direction:
            return ""
        lines = [f"[Audience] This ad is made for: {plan.target_audience.strip() or 'the audience described below'}."]
        if plan.audience_direction:
            lines.append("People, wardrobe, places and props must feel authentic to them (never a caricature):")
            lines.extend(f"- {item}" for item in plan.audience_direction)
        lines.append("Anything this scene's own description states explicitly takes priority over these notes.")
        return "\n".join(lines)

    def _character_block(self, plan: AdPlan, names: List[str]) -> str:
        wanted = {name.strip().lower() for name in names}
        lines = [f"- {character.name}: {character.description}" for character in plan.characters if character.name.strip().lower() in wanted]
        return ("[Identity lock] Same face, hair, glasses and exact garments as described and as in the reference image:\n" + "\n".join(lines)) if lines else ""

    async def _prepare_character_refs(self, plan: AdPlan, progress: ProgressFn) -> None:
        async def one(character: Any) -> None:
            path = self.working_dir / "characters" / f"{_slug(character.name)}.png"
            prompt = (
                f"Character reference portrait, waist-up, facing the camera, neutral plain background, even soft light.\n"
                f"{character.name}: {character.description}\n[Style] {plan.style}\n{NO_TEXT}"
            )
            try:
                self._character_refs[character.name.strip().lower()] = await self._generate_image(prompt, [], path, plan)
            except Exception as exc:  # noqa: BLE001 - a missing reference degrades consistency, not the render
                self._warn(progress, f"Could not create a reference image for {character.name} ({exc}); their look may vary between scenes.")

        recurring = [character for character in plan.characters if character.recurring]
        if recurring:
            self._emit(progress, "ad_characters", f"Creating reference stills for {len(recurring)} recurring character(s)")
            await asyncio.gather(*(one(character) for character in recurring))

    def _refs_for(self, names: List[str]) -> List[str]:
        return [self._character_refs[name.strip().lower()] for name in names if name.strip().lower() in self._character_refs]

    # --------------------------------------------------------- scene media

    def _image_prompt(self, plan: AdPlan, scene: AdScene, *, keyframe: bool) -> str:
        media = scene.media
        parts = [media.prompt.strip() or scene.summary]
        if keyframe:
            parts.append("This is the opening frame of a video clip: show the moment just before the action begins.")
        if plan.style and scene.kind in ("live", "photo"):
            parts.append(f"[Style] {plan.style}")
        if scene.kind in ("live", "photo") and self._audience_block(plan):
            parts.append(self._audience_block(plan))
        block = self._character_block(plan, media.characters)
        if block:
            parts.append(block)
        if scene.kind == "insert":
            if str(self.config["brand_screens"]).lower() == "reference" and brand_screens(self.assets_dir):
                parts.append("[Real product look] The reference screenshots show the real product. Match its table, cards, buttons and colours. Ignore their slogans, banners, device frames and layout; draw only what this scene describes.")
            if plan.product_facts:
                parts.append(f"[Product: {plan.product}] Stay true to the real product:\n" + "\n".join(f"- {fact}" for fact in plan.product_facts))
            if media.from_scene is not None:
                parts.append("[Same graphic] The reference image is this same graphic at an earlier moment. Keep everything exactly as it is there: the device and its frame, its size and position, "
                             "the background, the layout, colours and every label. Change only what this description says is different.")
            elif _DEVICE.search(parts[0]):
                parts.append("[Layout] Front-on and centred, the whole device visible from top edge to bottom edge with an even margin around it. No hands, no surrounding scene.")
            elif scene.background.strip():
                parts.append("[Layout] Flat, front-on graphic that fills the whole frame edge to edge. No device, no hands, no surrounding scene.")
        if scene.kind == "live" and phone_block(parts[0] + " " + media.motion):
            parts.append(phone_block(parts[0] + " " + media.motion))
        if scene.kind == "photo":
            parts.append("[Framing] Keep the subjects inside the central square of the frame; it will be cropped to a square photo.")
        else:
            parts.append(f"[Framing] {'Vertical 9:16' if plan.height >= plan.width else 'Horizontal 16:9'} composition.")
        if media.allow_text and media.exact_text:
            parts.append("[Text] The only visible text is exactly these labels, sharp and correctly spelled: " + ", ".join(f'"{text}"' for text in media.exact_text) + ". No other text.")
        elif not media.allow_text:
            parts.append(NO_TEXT)
        if scene.effects:
            parts.append("[Effects] " + "; ".join(scene.effects))
        return "\n".join(parts)

    def _video_prompt(self, plan: AdPlan, scene: AdScene, seconds: int) -> str:
        media = scene.media
        length = scene.end - scene.start
        parts = [media.prompt.strip() or scene.summary]
        if plan.style and scene.kind in ("live", "photo"):
            parts.append(f"[Style] {plan.style}")
        if scene.kind in ("live", "photo") and self._audience_block(plan):
            parts.append(self._audience_block(plan))
        action = media.motion.strip() or "Natural, lively movement that fits the scene."
        parts.append(
            f"[Action] {action}\nThe action starts on the very first frame with no slow build-up; only the first {length:.1f} seconds are used, "
            f"so the key moment happens inside them. Keep everyone and everything moving naturally for the whole {seconds}-second clip."
        )
        block = self._character_block(plan, media.characters)
        if block:
            parts.append(block)
        if scene.kind == "live" and phone_block(parts[0] + " " + action):
            parts.append(phone_block(parts[0] + " " + action))
        if scene.kind == "insert" and plan.product_facts:
            parts.append(f"[Product: {plan.product}] Stay true to the real product:\n" + "\n".join(f"- {fact}" for fact in plan.product_facts))
        if scene.on_camera and scene.narration.strip():
            speaker = media.characters[0] if media.characters else (plan.narrator or "The character")
            parts.append(f'[Dialogue] {speaker} starts speaking immediately, to the camera, and says exactly: "{scene.narration.strip()}"\nSpeak the line exactly as written, in its original language, with real feeling: smiling, eyes bright, the voice warm and lively, never flat.')
            voice = self._voice_description(plan)
            if voice:
                parts.append(f"[Voice lock] {voice}")
            parts.append(
                f"[Lip sync] Only {speaker} speaks. Their face stays clearly visible, mouth unobstructed, and their lips form every word of the line in time with the voice, "
                "closing when the line ends. Anyone else in the shot listens with their mouth closed. Gestures happen during the words they belong to, never after."
            )
            parts.append(f"[Audio] {speaker}'s voice and quiet room tone only. No music.")
        else:
            parts.append("[No dialogue] Nobody speaks or mouths words (smiling or laughing is fine). No narration, no voice-over, no singing. Natural ambient sound of the scene only. No music.")
        if media.allow_text and media.exact_text:
            parts.append("[Text] Keep every label exactly as in the reference image, sharp and unchanged for the whole clip: " + ", ".join(f'"{text}"' for text in media.exact_text) + ". Add no other text.")
        elif not media.allow_text:
            parts.append(NO_TEXT)
        if scene.effects:
            parts.append("[Effects] " + "; ".join(scene.effects))
        return "\n".join(parts)

    def _voice_description(self, plan: AdPlan) -> str:
        if plan.voice.strip():
            return plan.voice.strip()
        for character in plan.characters:
            if plan.narrator and character.name.strip().lower() == plan.narrator.strip().lower() and character.voice:
                return character.voice
        return ""

    def _scene_media(self, plan: AdPlan, scene: AdScene, progress: ProgressFn) -> "asyncio.Task[Optional[str]]":
        if scene.id not in self._scene_tasks:
            self._scene_tasks[scene.id] = asyncio.ensure_future(self._resolve_scene_media(plan, scene, progress))
        return self._scene_tasks[scene.id]

    async def _reference_still(self, plan: AdPlan, scene_id: Optional[int], progress: ProgressFn, at_end: bool = False) -> Optional[str]:
        """A still image of another scene (its image, key frame, or a frame of its clip)."""
        by_id = {scene.id: scene for scene in plan.scenes}
        target = by_id.get(scene_id if scene_id is not None else -1)
        if target is None:
            return None
        path = await self._scene_media(plan, target, progress)
        if not path:
            return None
        if compositor.media_type(path) == "image":
            return path
        scene_dir = self.working_dir / "scenes" / str(target.id)
        if not at_end and (scene_dir / "first_frame.png").exists():
            return str(scene_dir / "first_frame.png")
        still = scene_dir / ("end_frame.png" if at_end else "ref_frame.png")
        if not still.exists():
            at = max(0.0, (target.end - target.start) - 1.0 / max(1, plan.fps)) if at_end else 0.0
            await asyncio.to_thread(compositor.extract_frame, path, at, str(still))
        return str(still)

    async def _resolve_scene_media(self, plan: AdPlan, scene: AdScene, progress: ProgressFn) -> Optional[str]:
        media = scene.media
        scene_dir = self.working_dir / "scenes" / str(scene.id)
        try:
            if media.source == "none":
                return None
            if media.source == "asset":
                path = self.assets_dir / str(media.asset)
                if path.exists() and compositor.media_type(path) in ("image", "video"):
                    return str(path)
                self._warn(progress, f"Scene {scene.id}: asset '{media.asset}' is not usable as picture; generating instead.")
                media.source = "generate_video" if scene.kind == "live" else "generate_image"
            if media.source == "source_video":
                clip = await self._source_clip(plan, scene, progress)
                if clip:
                    return clip
                media.source = "generate_image"
            if media.source == "freeze":
                still = await self._reference_still(plan, media.from_scene, progress, at_end=True)
                if still:
                    return still
                media.source = "generate_image"
            if media.source == "reuse":
                target = next((item for item in plan.scenes if item.id == media.from_scene), None)
                path = await self._scene_media(plan, target, progress) if target is not None else None
                if path:
                    return path
                media.source = "generate_image"

            references = self._refs_for(media.characters)
            if scene.kind == "insert" and str(self.config["brand_screens"]).lower() == "reference":
                references = references + brand_screens(self.assets_dir)
            if media.from_scene is not None:
                still = await self._reference_still(plan, media.from_scene, progress)
                if still:
                    references = [still] + references

            if media.source == "generate_image":
                self._emit(progress, "ad_scene_image", f"Scene {scene.id}: generating image", {"scene": scene.id})
                image = await self._generate_image(self._image_prompt(plan, scene, keyframe=False), references, scene_dir / "image.png", plan)
                if not media.animate:
                    return image
                self._emit(progress, "ad_scene_video", f"Scene {scene.id}: animating image", {"scene": scene.id})
                seconds = self._clip_seconds(scene)
                try:
                    return await self._generate_video(self._video_prompt(plan, scene, seconds), [image], scene_dir / "clip.mp4", plan, seconds)
                except Exception as exc:  # noqa: BLE001 - a still is an acceptable fallback for an animated insert
                    self._warn(progress, f"Scene {scene.id}: animation failed ({exc}); using the still with compositor motion.")
                    return image

            # generate_video: key frame first (locks look + identity), then the clip from it
            self._emit(progress, "ad_scene_image", f"Scene {scene.id}: generating key frame", {"scene": scene.id})
            keyframe = await self._generate_image(self._image_prompt(plan, scene, keyframe=True), references, scene_dir / "first_frame.png", plan)
            seconds = self._clip_seconds(scene)
            self._emit(progress, "ad_scene_video", f"Scene {scene.id}: generating {seconds}s clip", {"scene": scene.id, "seconds": seconds})
            try:
                return await self._generate_video(self._video_prompt(plan, scene, seconds), [keyframe], scene_dir / "clip.mp4", plan, seconds)
            except Exception as exc:  # noqa: BLE001 - keep the ad renderable with the key frame
                self._warn(progress, f"Scene {scene.id}: video generation failed ({exc}); using its key frame as a still.")
                return keyframe
        except Exception as exc:  # noqa: BLE001
            self._warn(progress, f"Scene {scene.id}: media could not be produced ({exc}).")
            return None

    async def _source_clip(self, plan: AdPlan, scene: AdScene, progress: ProgressFn) -> Optional[str]:
        """The stretch of the user's product video this scene plays: the liveliest cut-free moment inside the part the plan chose."""
        record = source_video.load_record(self.assets_dir)
        if record is None:
            self._warn(progress, f"Scene {scene.id}: the product video is missing; generating this screen instead.")
            return None
        media = scene.media
        length = scene.end - scene.start + 0.15  # a few frames spare so the clip never runs out before the cut
        total = float(record["seconds"])
        if media.source_start is not None:
            low, high = float(media.source_start), float(media.source_end if media.source_end is not None else media.source_start + length)
        else:
            low, high = source_video.auto_range(record, length, self._source_used)
        # One unbroken shot per scene: the picture stays on the same screen and never jumps.
        pick = source_video.pick_shot(
            record.get("profile") or [], total, low, high, length,
            fast_forward=str(self.config["source_video_fit"]).lower() != "trim",
            max_speed=min(source_video.MAX_SPEED, max(1.0, float(self.config["source_video_max_speed"]))),
            used=self._source_used,
        )
        start, need, speed = float(pick["start"]), float(pick["seconds"]), float(pick["speed"])
        self._source_used.append((start, start + need))
        out = self.working_dir / "scenes" / str(scene.id) / "source_clip.mp4"
        choice = {**pick, "searched": [round(low, 2), round(high, 2)]}
        sidecar = out.with_suffix(".json")
        try:
            same = out.exists() and json.loads(sidecar.read_text(encoding="utf-8")) == choice
        except (OSError, ValueError):
            same = False
        if not same:
            pace = f" at {speed:g}x" if abs(speed - 1.0) > 0.01 else ""
            self._emit(progress, "ad_scene_source", f"Scene {scene.id}: taking {start:g}-{start + need:.1f}s of the product video{pace} (one continuous shot)", {"scene": scene.id, **choice})
            await asyncio.to_thread(source_video.cut_clip, record, start, need, speed, out, plan.fps)
            sidecar.write_text(json.dumps(choice), encoding="utf-8")
        if pick["short"]:
            self._warn(progress, f"Scene {scene.id}: the product video has no unbroken shot long enough around {low:g}-{high:g}s for this {scene.end - scene.start:g}s scene; its last frame is held at the end. Shorten the scene or choose another part.")
        elif pick["motion"] < source_video.STILL_LEVEL:
            self._warn(progress, f"Scene {scene.id}: the chosen part of the product video ({low:g}-{high:g}s) barely moves; pick a livelier part for this scene.")
        return str(out)

    # --------------------------------------------------------- backgrounds

    async def _scene_background(self, plan: AdPlan, scene: AdScene, media_by_id: Dict[int, Optional[str]], progress: ProgressFn) -> Optional[Dict[str, Any]]:
        spec = scene.background.strip()
        lowered = spec.lower()
        if lowered.startswith("color:"):
            return {"type": "color", "color": spec.split(":", 1)[1].strip()}
        if lowered.startswith("image:"):
            description = spec.split(":", 1)[1].strip()
            key = hashlib.sha1(description.lower().encode("utf-8")).hexdigest()[:10]
            if key not in self._background_tasks:
                prompt = f"{description}\n[Use] Background plate: nothing in the centre of the frame, even detail, no people.\n[Style] {plan.style}\n{NO_TEXT}"
                self._background_tasks[key] = asyncio.ensure_future(self._generate_image(prompt, [], self.working_dir / "backgrounds" / f"{key}.png", plan))
            try:
                return {"type": "image", "path": await self._background_tasks[key]}
            except Exception as exc:  # noqa: BLE001
                self._warn(progress, f"Scene {scene.id}: background could not be generated ({exc}); using a flat colour.")
                return {"type": "color", "color": "#8A5A2B"}
        framed_video = scene.media.source == "source_video" and scene.media.device != "full"
        if lowered.startswith("blur:") or (not spec and (scene.kind == "end_card" or framed_video)):
            source_id: Optional[int] = None
            if lowered.startswith("blur:"):
                match = re.search(r"\d+", spec)
                source_id = int(match.group()) if match else None
            if source_id is None or not media_by_id.get(source_id):
                earlier = [item for item in plan.scenes if item.start < scene.start and item.kind == "live" and media_by_id.get(item.id)]
                source_id = earlier[-1].id if earlier else None
            own = media_by_id.get(scene.id)
            if own:
                return {"type": "blur", "path": own}
            if source_id is not None:
                still = await self._reference_still(plan, source_id, progress, at_end=True)
                if still:
                    return {"type": "blur", "path": still}
            return {"type": "color", "color": "#2A1D12"}
        if scene.kind == "photo":
            return {"type": "color", "color": "#F6B800"}  # a photo always needs something to lie on
        return None

    # --------------------------------------------------------------- audio

    def _audio_asset(self, hints: tuple[str, ...], *, exclude: tuple[str, ...] = ()) -> Optional[str]:
        for item in scan_assets(self.assets_dir):
            name = item["name"].lower()
            if item["type"] == "audio" and (not hints or any(hint in name for hint in hints)) and not any(hint in name for hint in exclude):
                return item["path"]
        return None

    async def _voice_audio(self, plan: AdPlan, media_by_id: Dict[int, Optional[str]], progress: ProgressFn) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        wps = float(self.config["words_per_second"])
        lines = [scene for scene in plan.scenes if scene.narration.strip()]
        if not lines:
            return items

        def line_time(scene: AdScene) -> float:
            return float(scene.narration_at) if scene.narration_at is not None else float(scene.start)

        # Lines spoken on camera come from that scene's own clip (true lip-sync).
        for scene in lines:
            path = media_by_id.get(scene.id)
            if scene.on_camera and path and compositor.media_type(path) == "video":
                bounds = compositor.speech_bounds(path)
                spoken_until = bounds[1] if bounds else _word_count(scene.narration) / wps + 1.0
                # 'fixed': the lips are in the picture, so this line cannot be moved or sped up.
                items.append({"path": path, "at": scene.start, "duration": round(spoken_until, 3), "gain": 1.0, "role": "voice", "fade_out": 0.15, "fixed": True})

        voice_asset = self._audio_asset(VOICE_ASSET_HINTS)
        if voice_asset:
            self._emit(progress, "ad_voice", "Using the supplied voice recording")
            # A supplied recording is the finished voice track (every line,
            # already timed), so it replaces the on-camera clip audio too.
            return [{"path": voice_asset, "at": 0.0, "gain": 1.0, "role": "voice"}]
        if not self.config["generate_voice"]:
            return items

        engine = str(self.config["voice_engine"]).lower()
        if self.tts is not None and engine in ("auto", "tts"):
            spoken = await self._tts_lines(plan, [scene for scene in lines if not scene.on_camera], line_time, progress)
            if spoken is not None:
                return self._fit_voice(items + spoken, plan, progress)
        elif engine == "tts":
            self._warn(progress, "voice_engine is 'tts' but no speech model is configured; using video-model voice takes.")

        takes = self._voice_takes(plan)
        # How long each line may take: until the next line starts (or the ad ends).
        starts = sorted((line_time(scene), scene.id) for scene in lines)
        budgets = {scene_id: max(0.6, (starts[index + 1][0] if index + 1 < len(starts) else float(plan.duration)) - start - 0.1) for index, (start, scene_id) in enumerate(starts)}
        pace = max(3.0, float(self.config["words_per_second"]))
        if not takes:
            return self._fit_voice(items, plan, progress)
        self._emit(progress, "ad_voice", f"Generating voice-over ({len(takes)} take(s))")
        voice = self._voice_description(plan) or "Warm, natural, friendly speaking voice."
        narrator_refs = self._refs_for([plan.narrator]) if plan.narrator else []
        narrator = next((c for c in plan.characters if plan.narrator and c.name.strip().lower() == plan.narrator.strip().lower()), None)
        who = f"{narrator.name} ({narrator.description})" if narrator is not None else "The narrator"
        audience_voice = f"[Audience] Speak the way this audience speaks and trusts: {plan.target_audience.strip()}.\n" if plan.target_audience.strip() else ""

        async def one(index: int, take: List[AdScene]) -> List[Dict[str, Any]]:
            numbered = "\n".join(f'{number}. "{scene.narration.strip()}"' for number, scene in enumerate(take, start=1))
            limits = " ".join(f"Line {number} takes at most {budgets[scene.id]:.1f} seconds." for number, scene in enumerate(take, start=1))
            prompt = (
                f"{who} sits in a quiet room and speaks warmly, directly to the camera. One continuous steady close-up shot.\n"
                f"[Voice lock] {voice}\n"
                f"{audience_voice}"
                f"[Dialogue] They say these lines exactly as written, in this order, in their original language, "
                f"with a clear silent pause of about one second between lines:\n{numbered}\n"
                f"[Pace] A lively ad read, about {pace:.1f} words per second: no drawn-out words, no pauses inside a line. {limits}\n"
                "[Audio] Clean, close, dry voice recording only. No music, no background noise, no sound effects, no other voices.\n"
                f"{NO_TEXT}"
            )
            path = self.working_dir / "voice" / f"take_{index}.mp4"
            seconds = self._voice_take_seconds(take)
            try:
                await self._generate_video(prompt, narrator_refs, path, plan, seconds, resolution=str(self.config["audio_take_resolution"]))
            except Exception as exc:  # noqa: BLE001 - the ad still renders, with captions carrying the words
                self._warn(progress, f"Voice-over take {index + 1} failed ({exc}); those lines will be silent (captions still show).")
                return []
            segments = await asyncio.to_thread(compositor.split_on_silence, str(path), len(take))
            if len(segments) != len(take):
                self._warn(progress, f"Voice-over take {index + 1}: could not separate its {len(take)} lines; playing the take as one piece from {line_time(take[0]):.1f}s.")
                return [{"path": str(path), "at": line_time(take[0]), "gain": 1.0, "role": "voice"}]
            placed: List[Dict[str, Any]] = []
            cursor = 0.0
            for scene, (start, end) in zip(take, segments):
                at = max(line_time(scene), cursor)
                placed.append({"path": str(path), "at": round(at, 3), "trim_start": round(start, 3), "duration": round(end - start, 3), "gain": 1.0, "role": "voice", "fade_in": 0.02, "fade_out": 0.05})
                cursor = at + (end - start) + 0.05
            return placed

        for group in await asyncio.gather(*(one(index, take) for index, take in enumerate(takes))):
            items.extend(group)
        return self._fit_voice(items, plan, progress)

    async def _tts_lines(self, plan: AdPlan, lines: List[AdScene], line_time: Callable[[AdScene], float], progress: ProgressFn) -> Optional[List[Dict[str, Any]]]:
        """One speech-model recording per line, all in the same voice. None = fall back to video-model takes."""
        if not lines:
            return []
        from tools.tts_gemini_google_api import pick_voice

        description = self._voice_description(plan) or "Warm, natural, friendly speaking voice."
        voice = str(self.config["tts_voice"]).strip() or pick_voice(description)
        voiced = sorted((line_time(scene), scene) for scene in plan.scenes if scene.narration.strip())
        budgets: Dict[int, float] = {}
        for index, (start, scene) in enumerate(voiced):
            until = voiced[index + 1][0] if index + 1 < len(voiced) else float(plan.duration)
            budgets[scene.id] = max(0.5, until - start - 0.1)

        def style_for(scene: AdScene, hurry: bool) -> str:
            # A speech model left alone reads like an audiobook; an ad line has a slot to hit.
            pace = ("Quicker this time, still full of feeling: no pauses, not even between sentences" if hurry
                    else "Keep it moving like lively talk, without long pauses or drawn-out words")
            return (f"{VOICE_FEELING} Voice: {description}. {pace}. "
                    f"The whole line takes about {budgets[scene.id]:.1f} seconds at most")
        self._emit(progress, "ad_voice", f"Recording the voice-over: {len(lines)} line(s), voice '{voice}'")

        async def one(scene: AdScene) -> Optional[Dict[str, Any]]:
            path = self.working_dir / "voice" / f"line_{scene.id}.wav"
            if not path.exists():
                async with self._semaphore:
                    await self.tts.synthesize(scene.narration.strip(), path, voice=voice, style=style_for(scene, False))
            bounds = await asyncio.to_thread(compositor.speech_bounds, str(path))
            if bounds is not None and bounds[1] - bounds[0] > budgets[scene.id]:
                # Too slow for its slot: one faster read, kept only if it really is shorter.
                retry = path.with_name(f"line_{scene.id}_fast.wav")
                try:
                    if not retry.exists():
                        async with self._semaphore:
                            await self.tts.synthesize(scene.narration.strip(), retry, voice=voice, style=style_for(scene, True))
                    faster = await asyncio.to_thread(compositor.speech_bounds, str(retry))
                except Exception:  # noqa: BLE001 - the first read is still usable
                    faster = None
                if faster is not None and faster[1] - faster[0] < bounds[1] - bounds[0]:
                    path, bounds = retry, faster
            if bounds is None:
                return None
            return {"path": str(path), "at": round(line_time(scene), 3), "trim_start": round(bounds[0], 3), "duration": round(bounds[1] - bounds[0], 3), "gain": 1.0, "role": "voice", "fade_in": 0.02, "fade_out": 0.05}

        try:
            placed = await asyncio.gather(*(one(scene) for scene in lines))
        except Exception as exc:  # noqa: BLE001 - the video model can still speak the lines
            self._warn(progress, f"The speech model could not record the voice-over ({str(exc)[:160]}); using video-model voice takes instead.")
            return None
        silent = [scene.id for scene, item in zip(lines, placed) if item is None]
        if silent:
            self._warn(progress, f"Voice-over for scene(s) {silent} came back silent; captions still carry those lines.")
        return [item for item in placed if item is not None]

    def _fit_voice(self, items: List[Dict[str, Any]], plan: AdPlan, progress: ProgressFn) -> List[Dict[str, Any]]:
        fitted, notes = schedule_voice(items, float(plan.duration), float(self.config["voice_max_tempo"]))
        for note in notes:
            self._warn(progress, note)
        return fitted

    async def _music_audio(self, plan: AdPlan, progress: ProgressFn) -> List[Dict[str, Any]]:
        end = float(plan.music_end) if plan.music_end else float(plan.duration)
        base = {"at": 0.0, "duration": max(0.5, end), "gain": float(self.config["music_gain"]), "role": "music", "loop": True, "fade_in": 0.15, "fade_out": 0.6}
        asset = self._audio_asset(MUSIC_ASSET_HINTS) or self._audio_asset((), exclude=VOICE_ASSET_HINTS)
        if asset:
            self._emit(progress, "ad_music", "Using the supplied music")
            return [{**base, "path": asset}]
        if not self.config["generate_music"] or not plan.music.strip():
            return []
        self._emit(progress, "ad_music", "Generating the music bed")
        prompt = (
            "A static close shot of a vintage radio on a wooden table, nothing moves.\n"
            f"[Audio] Instrumental music only, playing continuously from the first to the last frame: {plan.music.strip()}\n"
            "No speech, no vocals, no singing, no sound effects, no ambient noise.\n"
            f"{NO_TEXT}"
        )
        path = self.working_dir / "music" / "take.mp4"
        try:
            await self._generate_video(prompt, [], path, plan, int(self._max_clip_seconds()), resolution=str(self.config["audio_take_resolution"]))
        except Exception as exc:  # noqa: BLE001 - music is optional
            self._warn(progress, f"Music could not be generated ({exc}); the ad will have voice and effects only.")
            return []
        return [{**base, "path": str(path), "trim_start": 0.3}]

    # ----------------------------------------------------------------- edl

    def _build_edl(self, plan: AdPlan, media_by_id: Dict[int, Optional[str]], backgrounds: Dict[int, Optional[Dict[str, Any]]], audio: List[Dict[str, Any]]) -> Dict[str, Any]:
        logo_asset = next((item["path"] for item in scan_assets(self.assets_dir) if item["type"] == "image" and "logo" in item["name"].lower()), None)
        cta_asset = next((item["path"] for item in scan_assets(self.assets_dir) if item["type"] == "image" and any(hint in item["name"].lower() for hint in ("button", "cta", "play_now", "playnow"))), None)
        scenes: List[Dict[str, Any]] = []
        sfx: List[Dict[str, Any]] = []
        audio = list(audio)
        voiced = {(item["path"], item["at"]) for item in audio if item.get("role") == "voice"}
        for scene in plan.scenes:
            path = media_by_id.get(scene.id)
            entry: Dict[str, Any] = {
                "id": scene.id,
                "start": scene.start,
                "end": scene.end,
                "kind": scene.kind,
                "media": {"path": path} if path else {},
                "background": backgrounds.get(scene.id),
                "motion_in": scene.motion_in,
                "motion_out": scene.motion_out,
                "camera_move": scene.camera_move,
                "show_title": scene.show_title,
                "captions": [caption.model_dump() for caption in scene.captions],
            }
            if scene.kind == "photo" and scene.frame is not None:
                entry["frame"] = {"style": scene.frame.style, "label": scene.frame.label, "tilt": scene.frame.tilt}
            if scene.media.source == "source_video" and scene.media.device != "full" and entry["background"] is not None:
                entry["frame"] = {"style": scene.media.device}
            if scene.kind == "end_card":
                entry["logo"] = {"path": logo_asset, "text": scene.logo_text}
                entry["cta"] = {"path": cta_asset, "text": scene.cta_text}
                entry["media"] = {}
            if scene.kind != "end_card" and not path:
                # Keep the timeline intact when a scene's media failed: a plain card carries its captions.
                entry["kind"] = "end_card"
                entry["background"] = entry["background"] or {"type": "color", "color": "#2A1D12"}
                entry["show_title"] = scene.show_title
            scenes.append(entry)
            for effect in scene.sfx:
                sfx.append({"kind": effect.kind, "at": effect.at, "gain": float(self.config["sfx_gain"])})
            if self.config["auto_sfx"]:
                # A card that slides, pops or lands without a sound feels unfinished.
                kind = AUTO_SFX.get((scene.kind, scene.motion_in)) or AUTO_SFX.get(("*", scene.motion_in))
                if kind and not any(abs(effect.at - scene.start) <= 0.3 for other in plan.scenes for effect in other.sfx):
                    sfx.append({"kind": kind, "at": round(scene.start + AUTO_SFX_LEAD.get(kind, 0.0), 3), "gain": float(self.config["sfx_gain"]) * 0.7})
            # natural sound of a non-speaking clip, low under the voice
            if path and compositor.media_type(path) == "video" and scene.media.source not in ("reuse", "source_video") and (path, scene.start) not in voiced:
                audio.append({"path": path, "at": scene.start, "duration": scene.end - scene.start, "gain": float(self.config["clip_ambience_gain"]), "role": "clip", "fade_in": 0.04, "fade_out": 0.08})
        title_end = next((scene.start for scene in plan.scenes if scene.kind == "end_card"), plan.duration)
        return {
            "width": plan.width,
            "height": plan.height,
            "fps": plan.fps,
            "duration": plan.duration,
            "grain": plan.grain,
            "title": {"text": plan.title_text, "start": plan.title_start, "end": title_end} if plan.title_text.strip() else {},
            "caption_style": {"color": plan.caption_color, "outline": plan.caption_outline},
            "scenes": scenes,
            "audio": audio,
            "sfx": sfx,
        }
