"""Accessibility: spoken questions (speech-to-text) and read-aloud answers (text-to-speech)."""
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from config import settings
from services import speech

router = APIRouter(prefix="/speech", tags=["speech"])

MAX_AUDIO_BYTES = 12_000_000  # 60 s of 48 kHz mono 16-bit WAV is under 6 MB


@router.post("/stt")
async def transcribe(request: Request, learner: str | None = None, session: str | None = None) -> dict[str, Any]:
    """The body is a PCM WAV recording (Content-Type: audio/wav)."""
    if problem := speech.status()["stt"]:
        raise HTTPException(503, f"Voice questions unavailable: {problem}.")
    if request.headers.get("content-type", "").split(";")[0] != "audio/wav":
        raise HTTPException(415, "Send the recording as audio/wav.")
    wav = bytearray()
    async for chunk in request.stream():
        wav.extend(chunk)
        if len(wav) > MAX_AUDIO_BYTES:
            raise HTTPException(413, "The recording is too large.")
    try:
        heard = await run_in_threadpool(lambda: speech.get_stt().transcribe(bytes(wav), user_id=learner,
                                                                            session_id=session))
    except Exception as exc:  # unreadable or too long recording, model not downloadable: the learner can type
        raise HTTPException(422, f"Couldn't understand the recording ({exc}). "
                                 "Please try again or type your question.") from exc
    return {"text": heard.text, "duration_s": heard.duration_s, "latency_ms": heard.latency_ms}


class Say(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)  # the model reads up to TTS_MAX_CHARS of it
    voice: str | None = Field(default=None, max_length=40)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)
    learner: str | None = None
    session: str | None = None


@lru_cache(maxsize=128)
def _speech(text: str, voice: str, speed: float, learner: str | None, session: str | None) -> bytes:
    """Cached per text, voice and speed (and session, so a replay elsewhere is traced in its own session)."""
    return speech.get_tts().synthesize(text, voice=voice, speed=speed, user_id=learner, session_id=session).wav


@router.post("/tts")
def synthesize(body: Say) -> Response:
    from services.speech.tts import VOICES

    if problem := speech.status()["tts"]:
        raise HTTPException(503, f"Read-aloud unavailable: {problem}.")
    voice = body.voice or settings.tts_voice
    if voice != settings.tts_voice and voice not in VOICES:  # it becomes part of a model file name
        raise HTTPException(422, f"Unknown voice {voice!r}.")
    try:
        wav = _speech(body.text, voice, body.speed or settings.tts_speed, body.learner, body.session)
    except Exception as exc:
        raise HTTPException(500, f"Couldn't read this aloud ({exc}).") from exc
    return Response(wav, media_type="audio/wav")
