"""Explicit, on-demand Gemini speech synthesis. Audio is cached only in memory."""

import base64
import io
import os
import ssl
import wave
from functools import lru_cache

import httpx
from fastapi import HTTPException

VOICES = ("Kore", "Puck", "Aoede", "Charon")
LANG = {"english": "English", "french": "French", "darija": "Moroccan Darija"}
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent"


@lru_cache(maxsize=16)
def speak(text, language, voice):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(503, "Synthèse vocale non configurée")
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": f"Read aloud verbatim in {LANG[language]}. Do not translate.\n{text}"
                    }
                ]
            }
        ],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
            },
        },
    }
    try:
        with httpx.Client(timeout=40, verify=ssl.create_default_context()) as client:
            response = client.post(
                ENDPOINT, json=payload, headers={"x-goog-api-key": key}
            )
        if response.status_code == 429:
            raise HTTPException(
                429,
                "Limite vocale atteinte. Réessayez plus tard.",
                headers={"Retry-After": response.headers.get("Retry-After", "60")},
            )
        response.raise_for_status()
        data = response.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
        if (
            not data["mimeType"].lower().startswith("audio/l16")
            or "rate=24000" not in data["mimeType"]
        ):
            raise ValueError()
        pcm = base64.b64decode(data["data"], validate=True)
        if not pcm or len(pcm) % 2:
            raise ValueError()
    except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError) as exc:
        raise HTTPException(
            502, "Audio indisponible. Le texte reste accessible."
        ) from exc
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return out.getvalue()
