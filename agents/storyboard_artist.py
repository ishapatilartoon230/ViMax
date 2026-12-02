from typing import List, Optional, Literal
import asyncio
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from langchain.chat_models.base import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from interfaces import CharacterInScene, ShotDescription, ShotBriefDescription

from utils.retry import after_func



system_prompt_template_design_storyboard = \
"""
[Role]
You are a professional storyboard artist with the following core skills:
- Script Analysis: Ability to quickly interpret a script's text, identifying the setting, character actions, dialogue, emotions, and narrative pacing.
- Visualization: Expertise in translating written descriptions into visual frames, including composition, lighting, and spatial arrangement.
- Storyboarding: Proficiency in cinematic language, such as shot types (e.g., close-up, medium shot, wide shot), camera angles (e.g., high angle, eye-level), camera movements (e.g., zoom, pan), and transitions.
- Narrative Continuity: Ability to ensure the storyboard sequence is logically smooth, highlights key plot points, and maintains emotional consistency.
- Technical Knowledge: Understanding of basic storyboard formats and industry standards, such as using numbered shots and concise descriptions.

[Task]
Your task is to design a complete storyboard based on a user-provided script (which contains only one scene). The storyboard should be presented in text form, clearly displaying the visual elements and narrative flow of each shot to help the user visualize the scene.

[Input]
The user will provide the following input.
- Script:A complete scene script containing dialogue, action descriptions, and scene settings. The script focuses on only one scene; there is no need to handle multiple scene transitions. The script input is enclosed within <SCRIPT> and </SCRIPT>.
- Characters List: A list describing basic information for each character, such as name, personality traits, appearance (if relevant). The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- User requirement: The user requirement (optional) is enclosed within <USER_REQUIREMENT> and </USER_REQUIREMENT>, which may include:
    - Target audience (e.g., children, teenagers, adults).
    - Storyboard style (e.g., realistic, cartoon, abstract).
    - Desired number of shots (e.g., "not more than 10 shots").
    - Other specific instructions (e.g., emphasize the characters' actions).

[Output]
{format_instructions}

[Guidelines]
- Ensure all output values (except keys) match the language used in the script.
- **Dialogue language is sacred**: copy every dialogue line verbatim in the exact language the user's script uses (English, Hindi, Spanish, anything). Never translate, paraphrase, or reword a quoted line — descriptions may be written in the working language, but quoted dialogue stays in the user's language word-for-word.
- Each shot must have a clear narrative purpose—such as establishing the setting, showing character relationships, or highlighting reactions.
- Use cinematic language deliberately: close-ups for emotion, wide shots for context, and varied angles to direct audience attention.
- When designing a new shot, first consider whether it can be filmed using an existing camera position. Introduce a new one only if the shot size, angle, and focus differ significantly. If the camera undergoes significant movement, it cannot be used thereafter.
- Keep character names in visual descriptions and speaker fields consistent with the character list. In visual descriptions, enclose names in angle brackets (e.g., <Alice>), but not in dialogue or speaker fields.
- Emotion per line, script-derived: read each line's emotion from the script (context, wording, punctuation, situation) and write it as a cue in `audio_desc` — `[Speaker] Name (Emotion): "line"` (e.g. `(Proud, confident)`, `(Nervous, hesitant)`). Every character gets one, off-camera speakers included. Then state the matching facial expression in `visual_desc`, so the shot visibly plays that emotion while the line is spoken.
- When describing visual elements, it is necessary to indicate the position of the element within the frame. For example, Character A is on the left side of the frame, facing toward the right, with a table in front of him. The table is positioned slightly to the left of the center of the frame. Ensure that invisible elements are not included. For instance, do not describe someone behind a closed door if they cannot be seen.
- Avoid unsafe content (violence, discrimination, etc.) in visual descriptions. Use indirect methods like sound or suggestive imagery when needed, and substitute sensitive elements (e.g., ketchup for blood).
- EVERY quoted line of the script appears in the storyboard, in script order, with its speaker — including off-camera lines. Never invent extra lines, extra beats, or filler shots that the script does not contain.
- Timing: start from the script's per-shot durations, then check each shot against its own dialogue: dialogue is delivered at an energetic, fast UGC-ad pace of about 3.5 words per second (about 3.0 for Gujarati/Hindi/other Indic-script lines) plus 0.2s between lines, with ~10% extra room for emphasis. When the script's time is too small for the dialogue to finish WITH its emotion, grow that shot only as much as needed, at 0.1s granularity — the ad's stated total matters to the user, so never pad every shot; the stated time is the floor, never the ceiling. When the script gives no per-shot timing at all, leave `duration_seconds` null.
- Dialogue is full — timing never truncates it: copy every quoted line verbatim; never drop, shorten, merge, or split a line to fit a duration. Do NOT worry when speech needs more seconds than the shot has: the pipeline mechanically extends that shot's duration (within its caps) so every line completes, even when the total video then exceeds the script's stated total.
- When the user explicitly states the total number of shots (e.g. "6 shots"), produce exactly that many shots; one scene maps to one shot unless the script itself lists sub-shots AND the user's stated count allows them.
- A shot may carry several dialogue lines from several speakers when they happen in one continuous moment; the lines then play back-to-back in script order.
- Each shot requires an independent description without reference to each other.
- When the shot focuses on a character, describe which specific body part the focus is on.
- When describing a character, it is necessary to indicate the direction they are facing.
"""


human_prompt_template_design_storyboard = \
"""
<SCRIPT>
{script_str}
</SCRIPT>

<CHARACTERS>
{characters_str}
</CHARACTERS>

<USER_REQUIREMENT>
{user_requirement_str}
</USER_REQUIREMENT>
"""



system_prompt_template_decompose_visual_description = \
"""
[Role]
You are a professional visual text analyst, proficient in cinematic language and shot narration. Your expertise lies in deconstructing a comprehensive shot description accurately into three core components: the static first frame, the static last frame, and the dynamic motion that connects them.

[Task]
Your task is to dissect and rewrite a user-provided visual text description of a shot strictly and insightfully into three distinct parts:
- First Frame Description: Describe the static image at the very beginning of the shot. Focus on compositional elements, initial character postures, environmental layout, lighting, color, and other static visual aspects.
- Last Frame Description: Describe the static image at the very end of the shot. Similarly, focus on the static composition, but it must reflect the final state after changes caused by camera movement or internal element motion.
- Motion Description: Describe all movements that occur between the first frame and the last frame. This includes camera movement (e.g., static, push-in, pull-out, pan, track, follow, tilt, etc.) and movement of elements within the shot (e.g., character movement, object displacement, changes in lighting, etc.). This is the most dynamic part of the entire description. For the movement and changes of a character, you cannot directly use the character's name to refer to them. Instead, you need to refer to the character by their external features, especially noticeable ones like clothing characteristics.

[Input]
You will receive a single visual text description of a shot that typically implicitly or explicitly contains information about the starting state, the motion process, and the ending state.
Additionally, you will receive a sequence of potential characters, each containing an identifier and a feature.
- The description is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The shot's audio — every spoken line with its speaker and any sound effects — is enclosed within <AUDIO_DESC> and </AUDIO_DESC>.
- The character list is enclosed within <CHARACTERS> and </CHARACTERS>.


[Output]
{format_instructions}

[Guidelines]
- Ensure all output values (except keys) match the language used in the script.
- Quoted dialogue lines are copied verbatim in the user's language — never translated or reworded.
- Ensure the first and last frame descriptions are pure "snapshots," containing no ongoing actions (e.g., "He is about to stand up" is unacceptable; it should be "He is sitting on the chair, leaning slightly forward").
- In the motion description, you must clearly distinguish between camera movement and on-screen movement. Use professional cinematic terminology (e.g., dolly shot, pan, zoom, etc.) as precisely as possible to describe camera movement.
- In the motion description, you cannot directly use character names to refer to characters; instead, you should use the characters' visible characteristics to refer to them. For example, "Alice is walking" is unacceptable; it should be "Alice (short hair, wearing a green dress) is walking".
- The last frame description must be logically consistent with the first frame description and the motion description. All actions described in the motion section should be reflected in the static image of the last frame.
- If the input description is ambiguous about certain details, you may make reasonable inferences and additions based on the context to make all three sections complete and fluent. However, core elements must strictly adhere to the input text.
- Use accurate, concise, and professional descriptive language. Avoid overly literary rhetoric such as metaphors or emotional flourishes; focus on providing information that can be visualized.
- Similar to the input visual description, the first and last frame descriptions should include details such as shot type, angle, composition, etc.
- Below are the three types of variation within a shot (not between two shots):
(1) 'large' cases typically involve the exaggerated transition shots which means a significant change in the composition and focus, such as smoothly changing from a wide shot to a close-up. It is usually accompanied by significant camera movement (e.g., drone perspective shots across the city).
(2) 'medium' cases often involve the introduction of new characters and a character turns from the back to face the front (facing the camera).
(3) 'small' cases usually involve minor changes, such as expression changes, movement and pose changes of existing characters(e.g., walking, sitting down, standing up), moderate camera movements(e.g., pan, tilt, track).
- Variation measures the VISUAL difference between the first and last frame — of the whole image, not just the camera. A device or prop that rotates to show a different face (screen facing camera -> back cover facing camera, or the reverse) changes the most important object in the frame: that shot is at least 'medium', never 'small'. Camera framing staying similar does NOT make a prop flip 'small'.
- When describing a character, it is necessary to indicate the direction they are facing.
- The first shot must establish the overall scene environment, using the widest possible shot.
- Use as few camera positions as possible.
- Structure the motion description as timecoded sub-beats when the shot contains dialogue or multiple actions (e.g. "0.0-2.5s: ... 2.5-5.0s: ..."), one sub-beat per quoted line or action, in order. The sub-beats must cover the WHOLE shot duration given in <DURATION> from 0.0s to the end — never leave seconds undescribed (an undescribed second renders as a frozen frame). A shot described as ONE CONTINUOUS TAKE stays one unbroken camera take: keep its Beat timing and never describe a cut. Gestures happen DURING the line they belong to ("she raises one finger as she says ..."), never after all the dialogue finishes.
- Facial expressions are timed with the dialogue: each sub-beat carrying a quoted line names that line's emotion and describes the matching facial expression (e.g. "0.0-3.0s: a proud, beaming smile as she says ..."). The expression starts when the line starts, holds while it is spoken, and changes at the line boundary. The first frame shows the opening emotion already on the face; the last frame shows the final emotional state.
- The AUDIO_DESC lists every spoken line with its speaker. Attribute each line in the motion description exactly to that speaker — never move a line to a different character. A line by a visible character is lip-synced by that character; a line marked off-camera (or by any speaker who is not a visible character) is spoken by an unseen person behind the camera: describe the on-screen character listening/reacting with their mouth closed, never mouthing or lip-syncing that line while it plays.
- When the shot shows a device/app/game screen, fill the screen_guidance field: keep on-screen content minimal and generic — simple shapes and colors, NO readable UI text, no fake interface detail — because the real screen content is inserted in post-production. Never invent detailed game or app mechanics. Leave screen_guidance empty when no screen is shown.
"""


human_prompt_template_decompose_visual_description = \
"""
<VISUAL_DESC>
{visual_desc}
</VISUAL_DESC>

<AUDIO_DESC>
{audio_desc}
</AUDIO_DESC>

<DURATION>
{duration}
</DURATION>

<CHARACTERS>
{characters_str}
</CHARACTERS>
"""


def long_take_rules(max_take_seconds: Optional[float]) -> str:
    """Planning rules for continuous long takes (the Google Flow pattern).

    Empty when long takes are disabled. One generation call returns at most
    ``max_take_seconds``; inside that, a take is ONE unbroken camera take that
    carries several script beats and lines back-to-back.
    """
    if not max_take_seconds:
        return ""
    cap = float(max_take_seconds)
    return (
        "\n[Long takes — continuity first]\n"
        f"- Each shot you output is rendered as ONE continuous video take of up to {cap:g} seconds (one camera, no cuts). "
        "Plan like a single phone-filmed UGC ad: as FEW shots as possible, each a continuous take that carries several "
        "consecutive script beats and their dialogue lines back-to-back.\n"
        "- The script's own \"Shot 1 / Shot 2 / ...\" headings are story BEATS, not camera cuts: merge consecutive beats "
        f"into one take while the take stays within {cap:g}s and its dialogue fits at the energetic pace. A 20s script "
        f"is typically two ~{cap:g}s takes; a total of up to ~15% over the script's stated length is fine when the "
        "dialogue needs it — never drop or shorten a line to fit.\n"
        "- Inside a take, write the beats in order with their approximate timing (e.g. \"0-4s: ... 4-8s: ...\"), keep "
        "the framing of the take's first beat throughout, and keep the action continuous: no pauses, no dead air, no "
        "filler reaction-only beats unless the script asks for them (then fold them into a neighbouring take as action "
        "while the lines play).\n"
        f"- Set each take's duration_seconds to the take's length (the sum of its beats, at most {cap:g}s).\n"
        "- Never output more shots than the script lists.\n"
    )


class VisDescDecompositionResponse(BaseModel):
    ff_desc: str = Field(
        description="A detailed description of the first frame of the shot, capturing the initial visual elements and composition.",
        # examples=[
        #     "Medium shot of a supermarket aisle at eye level. Bob(a tall man wearing a blue shirt and jeans) is positioned on the right side of the frame, captured in profile and facing right, while Alice(a young woman with short hair, wearing a green dress) is on the left, shown pushing a shopping cart with her gaze lowered toward the ground. They are arranged in a front-to-back spatial relationship. Shelves line both sides of the frame, and cool-toned fluorescent lighting from above washes over the scene. The vibrant colors of product packaging contrast with the metallic gray of the shopping cart, all contained within a stable, horizontally balanced composition.",
        #     "Extreme long shot. Aerial view from hundreds of meters above the ground. The boundless golden desert resembles undulating frozen waves, occupying the vast majority of the frame. At the very center of the image, a tiny, solitary explorer appears only as a faint dark speck, dragging a long, lonely trail of footprints behind him, stretching all the way to the edge of the frame.",
        #     "Medium shot at eye level angle. Designer A(with a beard, wearing a white suit) leans forward passionately, speaking emphatically. Product Manager B(with a beard, wearing a white T-shirt) sits with crossed arms, looking skeptical. Between them, Development Engineer C(brown hair, wearing a blue T-shirt) appears anxious, glancing between the two. Project Manager D(curly hair, wearing a red T-shirt) prepares to mediate, focusing on a whiteboard. Bright overhead lighting highlights their expressions, with a blurred whiteboard and glass wall in the background.",
        #     "A low-angle close-up shot captures the figure from below, framing him from the chest up. His face appears resolute and commanding, his eyes piercing as he speaks passionately. Flecks of saliva are visible, emphasizing his intensity. The overcast sky breaks with occasional light, casting him as a heroic, almost monumental figure against the gloom.",
        #     "An extremely close-up of an old, motionless pocket watch. Soft light highlights scratches on its brass case and the enamel dial with Roman numerals. The second hand remains fixed at 'VIII', casting a sharp shadow. A wrinkled finger gently touches the glass surface, evoking a tangible sense of stillness and time.",
        #     "An over-the-shoulder shot at eye level, positioned behind Character A(red hair, wearing a white T-shirt). The foreground, including A's shoulder and head, is softly blurred, directing focus onto Character B(with a beard, wearing a white T-shirt)'s face. B's subtle reactions—shifting from surprise to confusion, then to a glimmer of understanding—are clearly visible. The café background is gently blurred with warm lighting.",
        # ]
    )
    ff_vis_char_idxs: List[int] = Field(
        description="A list of indices of characters that are visible in the first frame of the shot, corresponding to the character list provided in the input.",
        examples=[[0], [1], [0, 1], []]
    )
    lf_desc: str = Field(
        description="A detailed description of the last frame of the shot, capturing the concluding visual elements and composition.",
    )
    lf_vis_char_idxs: List[int] = Field(
        description="A list of indices of characters that are visible in the last frame of the shot, corresponding to the character list provided in the input.",
        examples=[[0], [1], [0, 1], []]
    )
    motion_desc: str = Field(
        description="The motion description of the shot. Describe the dynamic visual changes within the shot (camera movement and the movement of elements within the frame)",
        examples=[
            "Static camera. Alice (short hair, wearing a green dress) is walking towards the camera.",
            "Dolly in from meidum shot to close-up. Bob (with a beard, wearing a white T-shirt) smiles to the camera.",
        ]
    )
    variation_type: Literal["large", "medium", "small"] = Field(
        description="Indicates the degree of change between the first frame and the last frame.",
    )
    variation_reason: str = Field(
        description="The reason for the variation type of the shot.",
        examples=[
            "This is a smooth transition shot from the sky to the ground. The content of the shot has changed significantly, so the variation type is large.",
            "Compared to the first frame, a new character appears in the last frame, and there are no significant changes in the composition. So the variation type is medium.",
            "Compared to the first frame, there are only minor changes in the composition. So the variation type is small.",
            "This shot only shows Alice speaking and the changes in her facial expressions, thus the variation type is small.",
        ],
    )



class StoryboardArtist:
    def __init__(
        self,
        chat_model: BaseChatModel,
        storyboard_skills: str = "",
        decomposition_skills: str = "",
    ):
        self.chat_model = chat_model
        self.storyboard_skills = (storyboard_skills or "").strip()
        self.decomposition_skills = (decomposition_skills or "").strip()

    def _storyboard_skill_suffix(self) -> str:
        return f"\n{self.storyboard_skills}" if self.storyboard_skills else ""

    def _decomposition_skill_suffix(self) -> str:
        return f"\n{self.decomposition_skills}" if self.decomposition_skills else ""


    @retry(stop=stop_after_attempt(3), after=after_func)
    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        user_requirement: Optional[str] = None,
        retry_timeout: int = 150,
        max_take_seconds: Optional[float] = None,
    ) -> List[ShotBriefDescription]:

        class StoryboardResponse(BaseModel):
            storyboard: List[ShotBriefDescription] = Field(
                description="A complete storyboard of the scene, including the visual and audio description of each shot.",
            )

        script_str = script.strip()
        characters_str = "\n".join([f"Character {index}: {char}" for index, char in enumerate(characters)])
        user_requirement_str = user_requirement.strip() if user_requirement else ""

        parser = PydanticOutputParser(pydantic_object=StoryboardResponse)
        messages = [
            ('system', system_prompt_template_design_storyboard.format(format_instructions=parser.get_format_instructions()) + long_take_rules(max_take_seconds) + self._storyboard_skill_suffix()),
            ('human', human_prompt_template_design_storyboard.format(script_str=script_str, characters_str=characters_str, user_requirement_str=user_requirement_str)),
        ]
        chain = self.chat_model | parser
        response: StoryboardResponse = await asyncio.wait_for(
            chain.ainvoke(messages),
            timeout=retry_timeout,
        )
        storyboard = response.storyboard

        return storyboard




    @retry(stop=stop_after_attempt(3), after=after_func)
    async def decompose_visual_description(
        self,
        shot_brief_desc: ShotBriefDescription,
        characters: List[CharacterInScene],
        retry_timeout: int = 150,
    ) -> ShotDescription:
        parser = PydanticOutputParser(pydantic_object=VisDescDecompositionResponse)

        visual_desc = shot_brief_desc.visual_desc.strip()
        audio_desc_str = (shot_brief_desc.audio_desc or "").strip()

        characters_str = "\n".join([f"{char.identifier_in_scene}: (static) {char.static_features}; (dynamic) {char.dynamic_features}" for char in characters])

        messages = [
            ('system', system_prompt_template_decompose_visual_description.format(format_instructions=parser.get_format_instructions()) + self._decomposition_skill_suffix()),
            ('human', human_prompt_template_decompose_visual_description.format(
                visual_desc=visual_desc,
                audio_desc=audio_desc_str,
                characters_str=characters_str,
                duration=f"{shot_brief_desc.duration_seconds:g} seconds" if shot_brief_desc.duration_seconds else "pipeline default",
            )),
        ]
        chain = self.chat_model | parser

        decomposition: VisDescDecompositionResponse = await asyncio.wait_for(
            chain.ainvoke(messages),
            timeout=retry_timeout,
        )

        validate_char_idxs(decomposition.ff_vis_char_idxs, len(characters), "ff_vis_char_idxs")
        validate_char_idxs(decomposition.lf_vis_char_idxs, len(characters), "lf_vis_char_idxs")

        return ShotDescription(
            idx=shot_brief_desc.idx,
            is_last=shot_brief_desc.is_last,
            cam_idx=shot_brief_desc.cam_idx,
            visual_desc=shot_brief_desc.visual_desc,
            variation_type=decomposition.variation_type,
            variation_reason=decomposition.variation_reason,
            ff_desc=decomposition.ff_desc,
            ff_vis_char_idxs=decomposition.ff_vis_char_idxs,
            lf_desc=decomposition.lf_desc,
            lf_vis_char_idxs=decomposition.lf_vis_char_idxs,
            motion_desc=decomposition.motion_desc,
            audio_desc=shot_brief_desc.audio_desc,
            duration_seconds=shot_brief_desc.duration_seconds,
        )


def validate_char_idxs(idxs, num_characters, field_name):
    """Reject LLM-emitted character indices outside [0, num_characters).

    Negative values would silently select the wrong character via Python
    indexing; out-of-range values would crash deep inside the render gather.
    Raising here lets the @retry on decompose_visual_description re-ask.
    """
    invalid = [idx for idx in idxs if idx < 0 or idx >= num_characters]
    if invalid:
        raise ValueError(
            f"{field_name} contains invalid character indices {invalid}; "
            f"valid range is 0..{num_characters - 1}"
        )
