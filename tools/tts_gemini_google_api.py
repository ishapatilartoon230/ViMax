"""Gemini text-to-speech: one named voice, one WAV per spoken line.

Used by ad2video for the voice-over. A dedicated speech model gives what a
voice track needs and a video model's audio does not: the same voice on
every line, exactly the written words, and a clip that ends when the line
ends. The delivery (age, warmth, pace) is steered in plain language.

Docs: https://ai.google.dev/gemini-api/docs/speech-generation
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import wave
from pathlib import Path
from typing import Any, Optional

import aiohttp

# Prebuilt voices grouped by how they sound, used when no voice is configured.
_VOICE_BY_PROFILE = {
    ("female", "mature"): "Gacrux",
    ("female", "warm"): "Sulafat",
    ("female", "bright"): "Leda",
    ("female", "neutral"): "Kore",
    ("male", "mature"): "Algieba",
    ("male", "warm"): "Achird",
    ("male", "bright"): "Puck",
    ("male", "neutral"): "Charon",
}
_MALE = re.compile(r"\b(man|male|he|his|grandfather|grandpa|father|dad|boy|guy|gentleman|baritone)\b", re.I)
_MATURE = re.compile(r"\b(\d0s|sixt|sevent|eight|elder|old|older|senior|grandm|grandp|grandf|mature|raspy|gravel)", re.I)
_WARM = re.compile(r"\b(warm|friendly|soft|gentle|kind|smil|cozy|soothing|nostalg)", re.I)
_BRIGHT = re.compile(r"\b(energetic|upbeat|excited|young|bright|playful|punchy|hype)", re.I)


def pick_voice(description: str) -> str:
    """A prebuilt voice that suits a free-text voice description."""
    gender = "male" if _MALE.search(description or "") else "female"
    if _MATURE.search(description or ""):
        tone = "mature"
    elif _BRIGHT.search(description or ""):
        tone = "bright"
    elif _WARM.search(description or ""):
        tone = "warm"
    else:
        tone = "neutral"
    return _VOICE_BY_PROFILE[(gender, tone)]


class TTSGeminiGoogleAPI:
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash-preview-tts",
        base_url: str = "https://generativelanguage.googleapis.com",
        request_timeout_seconds: float = 120.0,
        max_attempts: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.request_timeout_seconds = request_timeout_seconds
        self.max_attempts = max_attempts

    @staticmethod
    def _find_audio(node: Any) -> Optional[dict]:
        if isinstance(node, dict):
            inline = node.get("inlineData") or node.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                return inline
            for value in node.values():
                found = TTSGeminiGoogleAPI._find_audio(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = TTSGeminiGoogleAPI._find_audio(item)
                if found is not None:
                    return found
        return None

    async def synthesize(self, text: str, out_path: str | Path, *, voice: str, style: str = "") -> str:
        """Speak ``text`` in ``voice`` and save it as a WAV file. Returns the path."""
        spoken = text.strip()
        prompt = f"{style.strip().rstrip(':.')}. Say exactly this and nothing else: {spoken}" if style.strip() else spoken
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
            },
        }
        url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        timeout = aiohttp.ClientTimeout(total=self.request_timeout_seconds)
        last_error: Exception | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(url, headers=headers, json=payload) as response:
                        body = await response.json(content_type=None)
                        if response.status in (429, 500, 502, 503, 504):
                            raise RuntimeError(f"HTTP {response.status}: {str(body)[:200]}")
                        if response.status != 200:
                            # A wrong model, voice or key will not fix itself on retry.
                            raise ValueError(f"HTTP {response.status}: {str(body)[:300]}")
                audio = self._find_audio(body)
                if audio is None:
                    raise RuntimeError(f"No audio in the response: {str(body)[:200]}")
                pcm = base64.b64decode(audio["data"])
                mime = str(audio.get("mimeType") or audio.get("mime_type") or "")
                rate_match = re.search(r"rate=(\d+)", mime)
                out = Path(out_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                if pcm[:4] == b"RIFF":
                    out.write_bytes(pcm)
                else:
                    with wave.open(str(out), "wb") as handle:
                        handle.setnchannels(1)
                        handle.setsampwidth(2)
                        handle.setframerate(int(rate_match.group(1)) if rate_match else 24000)
                        handle.writeframes(pcm)
                return str(out)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - transient errors are retried
                last_error = exc
                logging.warning("TTS attempt %d/%d failed: %s", attempt, self.max_attempts, str(exc)[:200])
                await asyncio.sleep(2.0 * attempt)
        raise RuntimeError(f"Speech could not be generated: {last_error}")
