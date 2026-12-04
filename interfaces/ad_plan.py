"""Structured plan for an ad / montage video (the ``ad2video`` workflow).

An ad script is a list of timed scenes, each mixing generated footage with
post-production: photo frames, app or game inserts, captions, narration,
sound effects, transitions and an end card. The planner turns the user's
script into this plan; the pipeline resolves every scene's media (user asset
or AI generation) and the compositor renders it.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

SceneKind = Literal["live", "photo", "insert", "end_card"]
MediaSourceKind = Literal["generate_video", "generate_image", "freeze", "reuse", "asset", "source_video", "none"]
MotionIn = Literal["cut", "fade", "zoom_out_reveal", "slide_left", "slide_right", "slide_up", "slide_down", "whip", "pop", "zoom_through", "flash"]
MotionOut = Literal["cut", "fade", "spin_out", "whip", "slide_left", "slide_right", "zoom_in", "flash"]
CameraMove = Literal["none", "push_in", "push_in_fast", "pull_out"]
SfxKind = Literal["whoosh", "click", "pop", "ding", "swell", "shutter", "paper", "shimmer", "tap"]


class AdCharacter(BaseModel):
    name: str = Field(description="Short identifier, e.g. 'Grandma'.")
    description: str = Field(description="Fixed look: age, ethnicity, hair, face, glasses, exact wardrobe. Used as an identity lock in every scene the character appears in.")
    voice: Optional[str] = Field(default=None, description="Voice description if this character speaks or narrates.")
    recurring: bool = Field(default=False, description="True when the character appears in two or more scenes and must look identical in all of them.")


class AdCaption(BaseModel):
    text: str = Field(description="On-screen text exactly as written in the script (keep its capitalization and punctuation).")
    style: Literal["caption", "title"] = Field(default="caption", description="'caption' = the per-scene line; 'title' = large heading drawn at the top.")
    start: float = Field(default=0.0, description="Seconds after the scene starts when the text appears.")
    end: Optional[float] = Field(default=None, description="Seconds after the scene starts when it disappears; null = until the scene ends.")
    color: Optional[str] = Field(default=None, description="Hex colour override, e.g. '#FFFFFF' when the script says the text is white; null = the ad's caption colour.")
    position: Optional[Literal["top", "upper", "center", "lower", "bottom"]] = Field(default=None, description="Vertical placement; null = automatic for the scene kind.")


class AdSfx(BaseModel):
    kind: SfxKind
    at: float = Field(description="Absolute time in the ad, in seconds.")


class AdMedia(BaseModel):
    source: MediaSourceKind = Field(description=(
        "'generate_video' = AI video clip (people, action, anything that moves). "
        "'generate_image' = AI still (a UI panel, a card layout, a product shot). "
        "'freeze' = a frozen frame of another scene (set from_scene). "
        "'reuse' = the same media as another scene (set from_scene). "
        "'asset' = a file the user supplied (set asset). "
        "'source_video' = a stretch of the user's real product video (only when a REAL PRODUCT VIDEO is listed; set source_start / source_end). "
        "'none' = no media (end card over a plain background)."
    ))
    prompt: str = Field(default="", description="For generated media: a complete, self-contained visual description (subject, setting, era, wardrobe, lighting, lens). Keep the script's own wording and details.")
    motion: str = Field(default="", description="For generate_video: what moves and how, in order, sized to the scene's length. For generate_image with animate=true: the motion to add.")
    from_scene: Optional[int] = Field(default=None, description="Scene id referenced by 'freeze' / 'reuse', or the scene whose image is the visual reference for this one (same panel with a different button highlighted, same room, same person).")
    asset: Optional[str] = Field(default=None, description="File name of a user-supplied asset to use for this scene, exactly as listed in the available assets.")
    allow_text: bool = Field(default=False, description="True only for app / game UI, cards or signage where specific words must be visible in the generated image. List those exact words in exact_text.")
    exact_text: List[str] = Field(default_factory=list, description="Every word or label that must appear in the generated image, spelled exactly (e.g. 'YOUR BID', 'UPTOWN', 'DOWNTOWN', 'NO TRUMP').")
    animate: bool = Field(default=False, description="For generate_image: also animate the still into a clip (cards popping, glow). Leave false for flat UI panels; they are animated in post and their text stays sharp.")
    characters: List[str] = Field(default_factory=list, description="Names of AdCharacters visible in this scene.")
    source_start: Optional[float] = Field(default=None, description="For source_video: second of the product video where the matching stretch starts, from its timeline.")
    source_end: Optional[float] = Field(default=None, description="For source_video: second where that stretch ends. The best moment of the scene's length is cut from inside start-end.")
    source_speed: float = Field(default=1.0, description="For source_video: playback speed, 1.0 (normal) to 2.0, so an action longer than the scene still finishes inside it.")
    device: Literal["phone", "panel", "full"] = Field(default="phone", description="For source_video: 'phone' = played inside a phone drawn in post; 'panel' = a rounded card; 'full' = fills the frame.")


class AdFrame(BaseModel):
    style: Literal["polaroid"] = "polaroid"
    label: str = Field(default="", description="Handwritten label on the photo, e.g. the year '1975'.")
    tilt: float = Field(default=-3.0, description="Resting rotation of the photo in degrees (small, alternate sign between photos).")


class AdScene(BaseModel):
    id: int = Field(description="Scene number from the script, starting at 1.")
    start: float = Field(description="Start time in seconds.")
    end: float = Field(description="End time in seconds.")
    kind: SceneKind = Field(description=(
        "'live' = full-screen footage. "
        "'photo' = the media shown inside a photo frame lying on a background. "
        "'insert' = an app / game / product screen or gameplay, full-screen or as a panel on a background. "
        "'end_card' = logo and call-to-action button."
    ))
    summary: str = Field(description="One line: what the viewer sees.")
    media: AdMedia
    frame: Optional[AdFrame] = Field(default=None, description="Photo frame for kind='photo'.")
    background: str = Field(default="", description=(
        "What lies behind a photo / panel / end card. One of: '' (media fills the screen), "
        "'color:#RRGGBB' (flat colour), 'image: <description of a background still to generate>' "
        "(e.g. 'image: top-down wooden table with a lace doily, warm light'), 'blur:<scene id>' (blurred frame of that scene)."
    ))
    motion_in: MotionIn = "cut"
    motion_out: MotionOut = "cut"
    camera_move: CameraMove = "none"
    captions: List[AdCaption] = Field(default_factory=list)
    show_title: bool = Field(default=True, description="Whether the ad's persistent top title is visible during this scene.")
    narration: str = Field(default="", description="The narration words that START in this scene, verbatim. Empty when no line starts here.")
    narration_at: Optional[float] = Field(default=None, description="Absolute time the line starts, when the script states it; null = at the scene start.")
    on_camera: bool = Field(default=False, description="True when a visible character speaks this scene's narration to camera (lips move).")
    sfx: List[AdSfx] = Field(default_factory=list)
    logo_text: str = Field(default="", description="end_card: the product name shown as the logo.")
    cta_text: str = Field(default="", description="end_card: the button label, e.g. 'Play Now'.")
    effects: List[str] = Field(default_factory=list, description="Special effects the script asks for in this scene, in the script's words (light leak, motion blur, glow...).")


class AdPlan(BaseModel):
    title: str = Field(description="Working title of the ad.")
    product: str = Field(default="", description="The app / game / product being advertised.")
    product_facts: List[str] = Field(default_factory=list, description=(
        "What you reliably know about this specific product or game that the visuals must respect: its rules and signature terms, "
        "what its screens, pieces or cards look like, its colours. Only well-established facts; leave empty for a product you do not know."
    ))
    target_audience: str = Field(default="", description=(
        "Who this ad is made for, in one sentence: age range, community or culture, region and language, and their relationship to the product "
        "(e.g. 'Black American women 55+, lifelong Bid Whist players, Southern US'). Use the audience the user states; otherwise infer it from the script and product."
    ))
    audience_direction: List[str] = Field(default_factory=list, description=(
        "Concrete creative choices that make the ad feel made for that audience, each one line: who is cast (age, look), wardrobe and hair, "
        "homes / places / props they recognise, era and cultural references, the narrator's voice and way of speaking, pacing, caption tone, "
        "and what the call-to-action promises them. These are applied to every generated scene and to the voice."
    ))
    width: int = 1080
    height: int = 1920
    fps: int = 30
    duration: float = Field(description="Total length in seconds.")
    style: str = Field(default="", description="Overall look for all generated media: light, colour, lens, film stock and mood only. It is added to every picture, so never name an object, frame or device here (no Polaroid borders, phone mock-ups, screens, logos): those belong in the one scene that shows them.")
    voice: str = Field(default="", description="Narrator voice description from the script.")
    narrator: Optional[str] = Field(default=None, description="Name of the AdCharacter who narrates, if the narrator is one of the characters.")
    music: str = Field(default="", description="Music description from the script.")
    music_end: Optional[float] = Field(default=None, description="When the music should end, if stated.")
    caption_color: str = Field(default="#FFD21E", description="Default caption colour as hex.")
    caption_outline: str = Field(default="#000000")
    title_text: str = Field(default="", description="Persistent heading drawn at the top across scenes (e.g. the game name), or ''.")
    title_start: float = Field(default=0.0, description="When the persistent heading first appears.")
    grain: float = Field(default=0.0, description="Film grain strength 0-1 when the script asks for a film look.")
    characters: List[AdCharacter] = Field(default_factory=list)
    scenes: List[AdScene]
    notes: List[str] = Field(default_factory=list, description="Anything the user should know before rendering: approximations, missing assets that would improve the result, impossible requests and what will be done instead.")
