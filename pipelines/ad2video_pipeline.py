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

ProgressFn = Optional[Callable[[str, str, Optional[Dict[str, Any]]], None]]

NO_TEXT = "No text, letters, numbers, captions, subtitles, logos, or watermarks anywhere. Text is added in post-production."
VOICE_ASSET_HINTS = ("voice", "narration", "voiceover", "vo_", "_vo")
MUSIC_ASSET_HINTS = ("music", "bgm", "track", "song", "bed")

DEFAULT_AD_CONFIG: Dict[str, Any] = {
    "video_resolution": "720p",      # resolution requested for AI clips shown on screen
    "audio_take_resolution": "360p",  # voice / music takes: only their audio is used
    "min_clip_seconds": 4,            # shortest clip requested from the video model
    "words_per_second": 2.6,          # narration pace used to size voice takes
    "generate_voice": True,           # AI voice-over when the user supplied no voice file
    "generate_music": True,           # AI music bed when the user supplied no music file
    "music_gain": 0.22,
    "clip_ambience_gain": 0.30,       # natural sound of non-speaking clips under the voice
    "sfx_gain": 0.5,
    "concurrency": 3,                 # parallel generation requests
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
    ) -> None:
        self.chat_model = chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator
        self.working_dir = Path(working_dir)
        self.geometry = dict(render_geometry or {})
        self.config = {**DEFAULT_AD_CONFIG, **(ad_config or {})}
        self.planner_skills = planner_skills
        self.assets_dir = self.working_dir / "assets"
        self._semaphore = asyncio.Semaphore(max(1, int(self.config["concurrency"])))
        self._scene_tasks: Dict[int, asyncio.Task] = {}
        self._background_tasks: Dict[str, asyncio.Task] = {}
        self._character_refs: Dict[str, str] = {}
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

    async def plan(self, script: str, user_requirement: str = "", progress: ProgressFn = None, target_audience: str = "") -> AdPlan:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        (self.working_dir / "script.txt").write_text(script, encoding="utf-8")
        assets = scan_assets(self.assets_dir)
        self._emit(progress, "ad_planning", f"Reading the script and planning scenes ({len(assets)} user assets available)")
        plan = await AdPlanner(self.chat_model, self.planner_skills).plan(script, user_requirement, assets, target_audience=target_audience)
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
        }

    # --------------------------------------------------------------- render

    async def render(self, progress: ProgressFn = None) -> str:
        plan = self.load_plan()
        self._break_reference_cycles(plan)
        self.warnings = []
        self._scene_tasks.clear()
        self._background_tasks.clear()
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
            if plan.product_facts:
                parts.append(f"[Product: {plan.product}] Stay true to the real product:\n" + "\n".join(f"- {fact}" for fact in plan.product_facts))
            if scene.background.strip():
                parts.append("[Layout] Flat, front-on graphic that fills the whole frame edge to edge. No device, no hands, no surrounding scene.")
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
        if scene.kind == "insert" and plan.product_facts:
            parts.append(f"[Product: {plan.product}] Stay true to the real product:\n" + "\n".join(f"- {fact}" for fact in plan.product_facts))
        if scene.on_camera and scene.narration.strip():
            speaker = media.characters[0] if media.characters else (plan.narrator or "The character")
            parts.append(f'[Dialogue] {speaker} starts speaking immediately, to the camera, and says exactly: "{scene.narration.strip()}"\nSpeak the line exactly as written, in its original language.')
            voice = self._voice_description(plan)
            if voice:
                parts.append(f"[Voice lock] {voice}")
            parts.append("[Audio] Her voice and quiet room tone only. No music.")
        else:
            parts.append("[No dialogue] Nobody speaks. No narration, no voice-over, no singing. Natural ambient sound of the scene only. No music.")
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
        if lowered.startswith("blur:") or (scene.kind == "end_card" and not spec):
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
                items.append({"path": path, "at": scene.start, "duration": _word_count(scene.narration) / wps + 1.0, "gain": 1.0, "role": "voice", "fade_out": 0.15})

        voice_asset = self._audio_asset(VOICE_ASSET_HINTS)
        if voice_asset:
            self._emit(progress, "ad_voice", "Using the supplied voice recording")
            # A supplied recording is the finished voice track (every line,
            # already timed), so it replaces the on-camera clip audio too.
            return [{"path": voice_asset, "at": 0.0, "gain": 1.0, "role": "voice"}]
        if not self.config["generate_voice"]:
            return items

        takes = self._voice_takes(plan)
        if not takes:
            return items
        self._emit(progress, "ad_voice", f"Generating voice-over ({len(takes)} take(s))")
        voice = self._voice_description(plan) or "Warm, natural, friendly speaking voice."
        narrator_refs = self._refs_for([plan.narrator]) if plan.narrator else []
        narrator = next((c for c in plan.characters if plan.narrator and c.name.strip().lower() == plan.narrator.strip().lower()), None)
        who = f"{narrator.name} ({narrator.description})" if narrator is not None else "The narrator"
        audience_voice = f"[Audience] Speak the way this audience speaks and trusts: {plan.target_audience.strip()}.\n" if plan.target_audience.strip() else ""

        async def one(index: int, take: List[AdScene]) -> List[Dict[str, Any]]:
            numbered = "\n".join(f'{number}. "{scene.narration.strip()}"' for number, scene in enumerate(take, start=1))
            prompt = (
                f"{who} sits in a quiet room and speaks warmly, directly to the camera. One continuous steady close-up shot.\n"
                f"[Voice lock] {voice}\n"
                f"{audience_voice}"
                f"[Dialogue] They say these lines exactly as written, in this order, in their original language, "
                f"with a clear silent pause of about one second between lines:\n{numbered}\n"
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
        return items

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
            # natural sound of a non-speaking clip, low under the voice
            if path and compositor.media_type(path) == "video" and scene.media.source != "reuse" and (path, scene.start) not in voiced:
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
