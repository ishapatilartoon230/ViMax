"""Watches a product video from start to end and writes its timeline.

The vision model is shown the whole video as timestamped contact sheets and
reports what is on screen when, which stretches are the clean product screen
(usable inside a phone frame) and how lively each one is. The ad planner then
reads that timeline as text and picks the stretch each scene needs.
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Any, List, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from utils.robust_json_parser import TrailingCommaTolerantPydanticOutputParser as PydanticOutputParser


class SourceSegment(BaseModel):
    start: float = Field(description="Second where this stretch starts.")
    end: float = Field(description="Second where it ends.")
    shows: str = Field(description="What is on screen and what happens, concretely: which screen of the product, what moves, what the player does, the result.")
    kind: Literal["gameplay", "app", "menu", "win", "title_text", "people", "logo", "other"] = Field(description=(
        "'gameplay' = the game being played; 'app' = the app being used; 'menu' = lobby, settings, store or bid/choice panels; 'win' = a win, reward or celebration screen; "
        "'title_text' = marketing slogans or text cards; 'people' = live-action people; 'logo' = a logo or end card."
    ))
    clean: bool = Field(description="True only when the frame is the product's own screen edge to edge: no marketing text laid over it, no drawn phone or device around it, no hands or people, no logo card.")
    energy: int = Field(description="1 = almost still, 5 = constant fast movement and effects.")


class SourceTimeline(BaseModel):
    segments: List[SourceSegment] = Field(description="The whole video, start to end, in order, with no gaps left undescribed.")


WATCHER_SYSTEM_PROMPT = """
You are an assistant editor logging a product video before an ad is cut from it. You are shown the entire video as contact sheets: every tile is one frame, stamped with its time in seconds, in order, {step:.1f} seconds apart. The video is {seconds:.1f} seconds long.

Go through every tile, start to end, and write the timeline.
- Start a new stretch whenever what is on screen changes: a different screen of the product, a different activity, a cut to a text card, people, or a logo.
- Times come from the stamps. A stretch starts at the stamp of its first tile and ends at the stamp of the next stretch's first tile; the last one ends at the video's end.
- `shows` is specific enough that an editor could choose it without seeing it: name the screen, the pieces or cards visible, the action, and any big on-screen words that belong to the product (a bid panel, "YOU WIN").
- `clean` is strict. A slogan over the picture, a drawn phone around the gameplay, a split screen, a presenter in a corner or a watermark covering the play area all make it false.
- `energy` is judged from how much changes between neighbouring tiles.
- Report only what the tiles show. Never guess at what happens between them.

{format_instructions}
"""


def _data_url(image: Any) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class SourceVideoWatcher:
    def __init__(self, chat_model: Any) -> None:
        self.chat_model = chat_model

    async def watch(self, sheets: List[Any], *, seconds: float, step: float, title: str = "", product_hint: str = "", attempts: int = 2) -> List[dict[str, Any]]:
        """Timeline of the video as plain dicts. Raises when the model cannot produce one."""
        parser = PydanticOutputParser(pydantic_object=SourceTimeline)
        content: List[dict[str, Any]] = [{"type": "text", "text": f"Video title: {title or '(unknown)'}\n{product_hint}".strip()}]
        for sheet in sheets:
            content.append({"type": "image_url", "image_url": {"url": _data_url(sheet)}})
        messages = [
            SystemMessage(content=WATCHER_SYSTEM_PROMPT.format(step=step, seconds=seconds, format_instructions=parser.get_format_instructions())),
            HumanMessage(content=content),
        ]
        chain = self.chat_model | parser
        last_error: Exception | None = None
        for attempt in range(max(1, attempts)):
            try:
                timeline = await chain.ainvoke(messages)
                if not timeline.segments:
                    raise ValueError("The timeline is empty.")
                return [segment.model_dump() for segment in timeline.segments]
            except Exception as exc:  # noqa: BLE001 - retry on any malformed answer
                last_error = exc
                logging.warning("SourceVideoWatcher attempt %d/%d failed: %s", attempt + 1, attempts, str(exc)[:300])
        raise RuntimeError(f"The video could not be watched: {last_error}") from last_error
