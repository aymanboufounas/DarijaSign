"""Only the text explicitly selected for playback leaves the workstation."""

import os
import re
import ssl
from functools import lru_cache

import httpx
from fastapi import HTTPException

ENDPOINT = "https://api.elevenlabs.io/v1/text-to-speech"
LANGUAGES = {"darija": "ar", "english": "en", "french": "fr"}
VOICES = {"George": "JBFqnCBsd6RMkjVDRZzb", "Sarah": "EXAVITQu4vr4xnSDxMaL"}


def voices():
    custom = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    return {"Ma voix": custom, **VOICES} if custom else VOICES


def configured():
    return bool(os.getenv("ELEVENLABS_API_KEY", "").strip())


def speak(text, language, voice=None):
    text = text.strip()
    if not text or language not in LANGUAGES:
        raise HTTPException(422, "Texte ou langue invalide.")
    options = voices()
    voice_id = options.get(voice or next(iter(options)), "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", voice_id):
        raise HTTPException(422, "Voix ElevenLabs indisponible.")
    if not configured():
        raise HTTPException(503, "La clé ElevenLabs manque sur le serveur.")
    return _generate(text, LANGUAGES[language], voice_id)


@lru_cache(maxsize=16)
def _generate(text, language_code, voice_id):
    try:
        with httpx.Client(timeout=40, verify=ssl.create_default_context()) as client:
            response = client.post(
                f"{ENDPOINT}/{voice_id}",
                params={"output_format": "mp3_44100_128"},
                headers={
                    "xi-api-key": os.environ["ELEVENLABS_API_KEY"].strip(),
                    "Accept": "audio/mpeg",
                },
                json={
                    "text": text,
                    "model_id": "eleven_flash_v2_5",
                    "language_code": language_code,
                },
            )
    except httpx.HTTPError:
        raise HTTPException(502, "Connexion à ElevenLabs impossible.") from None
    if response.status_code == 429:
        delay = response.headers.get("Retry-After", "")
        raise HTTPException(
            429,
            "Limite ElevenLabs atteinte. Réessayez plus tard.",
            headers={"Retry-After": delay if delay.isdigit() else "60"},
        )
    if response.status_code in (401, 402, 403):
        raise HTTPException(502, "Vérifiez la clé, les droits et le quota ElevenLabs.")
    if response.status_code in (404, 422):
        raise HTTPException(502, "ElevenLabs ne peut pas utiliser cette voix.")
    media_type = response.headers.get("content-type", "").split(";")[0].lower()
    if (
        not response.is_success
        or media_type not in ("audio/mpeg", "audio/mp3")
        or not response.content
    ):
        raise HTTPException(502, "Audio ElevenLabs indisponible.")
    return response.content


def clear_cache():
    _generate.cache_clear()
