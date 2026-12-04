"""Ad planner: reads an ad / montage script and produces an AdPlan.

The planner's job is understanding, not invention: every scene, timing,
caption, narration line and sound effect comes from the script. What it adds
is the production decision for each scene (footage, photo frame, app/game
insert, end card), where each scene's media comes from (a user asset when one
fits, otherwise AI generation), and product knowledge that keeps app/game
inserts faithful to the real product.
"""

from __future__ import annotations

import logging
import re
from typing import Any, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from interfaces.ad_plan import AdFrame, AdPlan
from utils.robust_json_parser import TrailingCommaTolerantPydanticOutputParser as PydanticOutputParser

AD_PLANNER_SYSTEM_PROMPT = """
You are a senior ad editor and motion designer. You receive the script of a short ad (usually vertical, 10-40 seconds) and turn it into a precise production plan that an automated pipeline will execute: an AI image/video generator produces the footage, and a compositor adds photo frames, panels, captions, transitions, the end card and the soundtrack.

**UNDERSTAND THE SCRIPT FIRST**
Read the whole script before planning. Work out: what is being advertised, who appears and whether the same person returns in several scenes, the era and look of each scene, which scenes are real footage and which are graphics (photo frames, app or game screens, gameplay, logo card), where the narration falls, and what the edit rhythm is.

**FIDELITY RULES**
1. One plan scene per script scene, same order, same start and end times. Never add, drop, merge or reorder scenes. If the script gives no timings, divide the stated total sensibly by content.
2. Captions, titles, labels, narration, button text and logo text are copied character for character from the script. Never reword, translate, or invent on-screen text or spoken words.
3. Every sound effect cue is kept with its absolute time. Map each to the nearest available kind: `whoosh` (movement, cards flying, a transition), `tap` (a finger tapping a button on a screen), `click` (a UI or mechanical click), `shutter` (a camera shutter), `paper` (a photo or card landing on a table), `pop` (something popping in, a logo landing), `ding` (a bright confirmation chime), `shimmer` (sparkle, glow, magic, electricity), `swell` (a rising build).
4. Keep the script's own visual wording in each media prompt and add only what a generator needs to be unambiguous (subject, setting, era, wardrobe, lighting, lens, composition for the frame's aspect ratio).
5. If the script asks for something the pipeline cannot do exactly, choose the closest achievable treatment and say so in `notes`. Do not silently drop it.

**TARGET AUDIENCE**
Every ad is made for someone. Fill `target_audience` with the audience the user states (it is given below when they stated one); if they did not, infer it from the script and the product. Then write `audience_direction`: the specific casting, wardrobe, hair, homes and places, props, era and cultural references, narrator voice and way of speaking, pacing and caption tone that this audience recognises as their own. Apply those choices consistently in every media prompt and in `voice`. The audience shapes HOW the script is shown, never WHAT it says: details the script states explicitly (who appears, where, what is said, every on-screen word) always win, and you never rewrite the script's words to suit the audience. Avoid stereotypes and caricature; aim for people and places the audience would call authentic.

**ON-SCREEN TEXT**
On-screen text is fully supported: it is drawn in post, sharp and exactly as written. Use every title, caption and label the script gives. When the script has spoken lines but lists no on-screen text and the user asks for captions, subtitles or text, add each spoken line as that scene's caption, verbatim. Add no captions only when the script or the user explicitly says there is no on-screen text.

**CHOOSING THE SCENE KIND**
- `live`: full-screen footage of people or places.
- `photo`: footage or a still shown inside an instant-photo frame (the script says Polaroid, photo, snapshot, memory, "year" label). Put the handwritten label (often a year) in `frame.label`.
- `insert`: an app screen, game UI panel, gameplay view, or product shot. When the script places it on a flat colour, set `background` to that colour and it becomes a panel; otherwise it fills the screen.
- `end_card`: logo plus call-to-action button over a soft or blurred background.

**WHERE EACH SCENE'S MEDIA COMES FROM**
- If a REAL PRODUCT VIDEO is listed below, scenes that show the product's own screen (phone mock-up, app screen, gameplay insert) play a stretch of it: `source: "source_video"` with `source_start` / `source_end` chosen from its timeline to match what the scene describes.
- If one of the user's supplied assets fits the scene (a logo, a gameplay recording, an app screenshot, a photo), use it: `source: "asset"` and the exact file name. User assets always win over generation.
- "The last frame of scene N freezes and becomes a photo" -> `source: "freeze"`, `from_scene: N`.
- The same graphic appearing again unchanged -> `source: "reuse"`. The same graphic with a small change (a different button highlighted) -> `source: "generate_image"` with `from_scene` pointing at the first one, and a prompt that says exactly what differs.
- People, action, anything alive -> `generate_video`, with `motion` describing what happens across the scene's length. A scene needs at least one clear action; very short scenes get one small action.
- Flat UI panels and screens -> `generate_image` with `allow_text: true`, `exact_text` listing every label, and `animate: false` (the compositor slides and pops them, and their text stays sharp).
- Gameplay or pieces that visibly move (cards popping, glowing, tiles flowing) -> `generate_image` with `animate: true` and a `motion` description, or `generate_video`.
- Generated footage of people must never contain text; set `allow_text: false` there. Captions are added in post.
- A character who returns in a later scene must be listed in `characters` with one fixed description and `recurring: true`, and named in each scene's `media.characters`.

**PRODUCT AND GAME KNOWLEDGE**
Identify the product. If it is a real app or game you know (a card game such as Bid Whist or Spades, a puzzle game, etc.), write what you reliably know into `product_facts` (its rules and signature terms, what its table, pieces, cards and screens look like) and use those facts so every insert is correct for that game: the right cards, the right bid options, the right board. When the script's terms belong to the game (for example bids, trump calls, special cards), show them the way the real game does. If you do not know the product, leave `product_facts` empty and rely only on the script and the user's assets; never invent product features.

**MOTION AND EFFECTS**
Translate the script's camera and transition language into `motion_in`, `motion_out` and `camera_move`:
- "zoom-out reveal", "becomes a photo" -> motion_in `zoom_out_reveal`.
- "slides in" -> `slide_left` (enters from the right), `slide_right` (from the left), `slide_up` (from below).
- "whip in" -> `whip`. "pops in", "bounce" -> `pop`. "spin out" -> motion_out `spin_out`.
- "light-leak flash", "flash" at the end of a scene -> motion_out `flash`. "zoom-through transition in" -> motion_in `zoom_through`.
- "slow push-in" -> camera_move `push_in`. "fast push-in" -> `push_in_fast`.
- Anything else the script asks for (glow, motion blur, film grain) goes in the scene's `effects` in the script's words, and into the media `motion` or prompt when the generator can produce it. Film grain for the whole ad -> `grain` (0.15-0.35).
Scenes with no stated transition use `cut`.

**NARRATION**
Put each narration phrase in the scene where it starts, verbatim, with `narration_at` when the script gives a time. Set `on_camera: true` whenever the script shows a character visibly saying that phrase ("talking", "speaking warmly", "says to camera"), even when the phrase then carries on over later scenes; otherwise false. A phrase that continues over later scenes is written once, in its first scene.

**THE PERSISTENT TITLE**
If the same heading sits at the top across many scenes, put it in `title_text` with `title_start`, set `show_title: false` on scenes where the script does not show it (typically gameplay, close-ups and the end card), and do not repeat it in those scenes' captions.

**AVAILABLE USER ASSETS**
{assets}

**OUTPUT**
{format_instructions}
"""

AD_PLANNER_HUMAN_PROMPT = """
<SCRIPT_START>
{script}
<SCRIPT_END>

<USER_REQUIREMENT_START>
{user_requirement}
<USER_REQUIREMENT_END>

<TARGET_AUDIENCE_START>
{target_audience}
<TARGET_AUDIENCE_END>
"""

_AD_SCRIPT_CUES = (
    re.compile(r"(?im)^\s*(text|captions?|on[- ]screen text|super)\s*:"),
    re.compile(r"(?im)^\s*(narration|voice[- ]?over|vo)\s*:"),
    re.compile(r"(?im)^\s*(sfx|sound effects?|music)\s*:"),
    re.compile(r"(?i)\b(polaroid|end card|play now|cta|logo pops?|call[- ]to[- ]action)\b"),
    re.compile(r"(?i)\bscene\s+\d+\s*\(\s*\d+(\.\d+)?\s*[-–]\s*\d+(\.\d+)?\s*s?\s*\)"),
)


def looks_like_ad_script(script: str) -> bool:
    """Heuristic: a timed ad script with on-screen text, narration, SFX or an end card."""
    return sum(1 for pattern in _AD_SCRIPT_CUES if pattern.search(script or "")) >= 2


def describe_assets(assets: List[dict[str, Any]]) -> str:
    if not assets:
        return "None supplied. Everything is generated, and the logo and button are drawn from their text."
    return "\n".join(f"- {item['name']} ({item['type']}{', ' + str(round(item['seconds'], 1)) + 's' if item.get('seconds') else ''})" for item in assets)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


_SPEAKING = re.compile(r"\b(speak(s|ing)?|talk(s|ing)?|say(s|ing)?|tell(s|ing)?)\b", re.IGNORECASE)


_STYLE_OBJECTS = re.compile(r"\b(polaroids?|instant photos?|borders?|frames?|framed|(smart)?phones?|mock-?ups?|devices?|screens?|tablets?|logos?|buttons?|captions?|titles?)\b", re.IGNORECASE)


def _look_only(style: str) -> str:
    """Keep only the look (light, colour, film) of a style line.

    The style is added to every generated picture. A clause that names an
    object ("Polaroid borders", "phone mock-ups") makes the image model draw
    that object around every scene, so those clauses are dropped.
    """
    clauses = [clause.strip() for clause in re.split(r"[,;]", style or "") if clause.strip()]
    kept = [clause for clause in clauses if not _STYLE_OBJECTS.search(clause)]
    return ", ".join(kept)


def _shown_speaking(plan: AdPlan, scene: Any) -> bool:
    """True when a scene's own description shows the narrator character saying its line."""
    narrator = (plan.narrator or "").strip().lower()
    if not narrator or scene.kind != "live" or not scene.narration.strip():
        return False
    if narrator not in [name.strip().lower() for name in scene.media.characters]:
        return False
    return bool(_SPEAKING.search(" ".join([scene.summary or "", scene.media.prompt or "", scene.media.motion or ""])))


def normalize_ad_plan(plan: AdPlan, script: str = "", asset_names: Optional[List[str]] = None, source_seconds: float = 0.0) -> AdPlan:
    """Mechanical repairs so a plan is always renderable.

    Fixes ordering, gaps/overlaps, dangling scene references and unknown
    assets, fills end-card defaults, and records anything it changed (plus
    on-screen text that does not appear in the script) in ``plan.notes``.
    """
    names = {name.lower(): name for name in (asset_names or [])}
    notes = list(plan.notes)
    scenes = sorted(plan.scenes, key=lambda scene: (scene.start, scene.id))
    seen: set[int] = set()
    for index, scene in enumerate(scenes):
        if scene.id in seen or scene.id <= 0:
            scene.id = max(seen | {0}) + 1
        seen.add(scene.id)
        scene.start = max(0.0, float(scene.start))
        if index == 0 and scene.start < 0.3:
            scene.start = 0.0
    for index, scene in enumerate(scenes):
        nxt = scenes[index + 1] if index + 1 < len(scenes) else None
        if nxt is not None:
            scene.end = nxt.start  # the edit is one continuous timeline
        scene.end = max(scene.end, scene.start + 0.2)
        if nxt is not None and nxt.start < scene.end:
            nxt.start = scene.end
    plan.duration = round(max(float(plan.duration or 0.0), scenes[-1].end if scenes else 0.0), 3)
    if scenes:
        scenes[-1].end = plan.duration

    by_id = {scene.id: scene for scene in scenes}
    script_norm = _norm(script)
    for scene in scenes:
        media = scene.media
        length = scene.end - scene.start
        if media.source == "asset":
            resolved = names.get(str(media.asset or "").lower())
            if resolved is None:
                notes.append(f"Scene {scene.id}: asset '{media.asset}' was not supplied; it will be AI-generated instead.")
                media.asset = None
                media.source = "generate_video" if scene.kind == "live" else "generate_image"
            else:
                media.asset = resolved
        if media.source == "source_video":
            if source_seconds <= 0 or scene.kind == "end_card":
                notes.append(f"Scene {scene.id}: no product video is available for it; it will be AI-generated instead.")
                media.source = "generate_video" if scene.kind == "live" else "generate_image"
            else:
                scene.kind = "insert"
                media.source_speed = min(2.0, max(1.0, float(media.source_speed or 1.0)))
                need = length * media.source_speed
                if media.source_start is not None:
                    media.source_start = min(max(0.0, float(media.source_start)), max(0.0, source_seconds - min(need, source_seconds)))
                    end = float(media.source_end) if media.source_end is not None else media.source_start + need
                    media.source_end = min(source_seconds, max(end, media.source_start + min(need, source_seconds)))
                    if media.source_end - media.source_start < need - 0.05:
                        notes.append(f"Scene {scene.id}: the chosen part of the product video ({media.source_start:g}-{media.source_end:g}s) is shorter than the scene needs; the cut runs on past it.")
                else:
                    media.source_end = None
                media.animate, media.allow_text, media.exact_text = False, False, []
        if media.source in ("freeze", "reuse"):
            target = by_id.get(media.from_scene or -1)
            if target is None or target.id == scene.id or target.media.source == "none":
                notes.append(f"Scene {scene.id}: referenced scene {media.from_scene} is not usable; generating this scene's media instead.")
                media.source = "generate_video" if scene.kind == "live" else "generate_image"
                media.from_scene = None
        elif media.from_scene is not None and (media.from_scene not in by_id or media.from_scene == scene.id):
            media.from_scene = None
        if scene.kind == "photo" and scene.frame is None:
            scene.frame = AdFrame()
        if scene.kind == "end_card":
            scene.logo_text = scene.logo_text or plan.product or plan.title
            scene.show_title = False
        elif media.source == "none":
            media.source = "generate_video" if scene.kind == "live" else "generate_image"
        if media.source in ("generate_video", "generate_image") and not media.prompt.strip():
            media.prompt = scene.summary
        for caption in scene.captions:
            caption.start = min(max(0.0, caption.start), max(0.0, length - 0.1))
            if caption.end is not None:
                caption.end = min(max(caption.start + 0.1, caption.end), length)
            if script_norm and _norm(caption.text) and _norm(caption.text) not in script_norm:
                notes.append(f"Scene {scene.id}: on-screen text \"{caption.text}\" is not in the script word for word; check it.")
        scene.sfx = [effect for effect in scene.sfx if 0.0 <= effect.at <= plan.duration]
        if scene.narration_at is not None:
            scene.narration_at = min(max(0.0, scene.narration_at), plan.duration)
        if not scene.on_camera and _shown_speaking(plan, scene):
            # Seen talking while the narrator's line plays: the lips must be made with the voice, in the same clip.
            scene.on_camera = True
            notes.append(f"Scene {scene.id}: {plan.narrator} is shown speaking, so this line is spoken on camera (lip-synced) instead of laid over as voice-over.")
        if scene.narration and script_norm and _norm(scene.narration) not in script_norm:
            notes.append(f"Scene {scene.id}: narration \"{scene.narration}\" is not in the script word for word; check it.")
    plan.scenes = scenes
    if source_seconds > 0:
        taken = [scene for scene in scenes if scene.media.source == "source_video"]
        if taken:
            notes.append("Real product video used in scene(s) " + ", ".join(
                f"{scene.id} ({scene.media.source_start:g}-{scene.media.source_end:g}s)" if scene.media.source_start is not None and scene.media.source_end is not None else f"{scene.id} (best moment chosen at render)"
                for scene in taken) + ".")
        else:
            notes.append("The product video is not used in any scene: no scene shows the product's screen in a way the video matches. Say which scene should show it to have it placed there.")
    look = _look_only(plan.style)
    if look != (plan.style or "").strip():
        notes.append("The overall style named objects (frames, devices); they were removed from it so they are not drawn around every scene.")
        plan.style = look
    plan.grain = min(max(float(plan.grain or 0.0), 0.0), 1.0)
    plan.fps = int(min(max(plan.fps or 30, 12), 60))
    # de-duplicate notes, keep order
    plan.notes = list(dict.fromkeys(note.strip() for note in notes if note and note.strip()))
    return plan


class AdPlanner:
    def __init__(self, chat_model: Any, planner_skills: str = "") -> None:
        self.chat_model = chat_model
        self.planner_skills = (planner_skills or "").strip()

    async def plan(self, script: str, user_requirement: str = "", assets: Optional[List[dict[str, Any]]] = None, attempts: int = 3, target_audience: str = "", brand: str = "", source_seconds: float = 0.0) -> AdPlan:
        assets = assets or []
        parser = PydanticOutputParser(pydantic_object=AdPlan)
        listing = describe_assets(assets) + (f"\n\n{brand.strip()}" if brand.strip() else "")
        system = AD_PLANNER_SYSTEM_PROMPT.format(assets=listing, format_instructions=parser.get_format_instructions())
        if self.planner_skills:
            system += f"\n{self.planner_skills}"
        messages = [
            SystemMessage(content=system),
            HumanMessage(content=AD_PLANNER_HUMAN_PROMPT.format(
                script=script,
                user_requirement=user_requirement or "(none)",
                target_audience=target_audience.strip() or "(not stated by the user: infer it from the script and product)",
            )),
        ]
        chain = self.chat_model | parser
        last_error: Exception | None = None
        for attempt in range(max(1, attempts)):
            try:
                plan = await chain.ainvoke(messages)
                if not plan.scenes:
                    raise ValueError("The plan has no scenes.")
                if target_audience.strip():
                    plan.target_audience = target_audience.strip()  # the user's own words always win
                return normalize_ad_plan(plan, script, [item["name"] for item in assets], source_seconds=source_seconds)
            except Exception as exc:  # noqa: BLE001 - retry on any malformed plan
                last_error = exc
                logging.warning("AdPlanner attempt %d/%d failed: %s", attempt + 1, attempts, str(exc)[:300])
        raise RuntimeError(f"Could not produce a valid ad plan: {last_error}") from last_error
