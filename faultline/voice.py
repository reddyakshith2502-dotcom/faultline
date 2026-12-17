"""Voice Incident Commander: Groq Whisper transcription and spoken briefing generator."""
from __future__ import annotations

import base64
import os
from typing import Any

from groq import Groq

WHISPER_MODELS = ("whisper-large-v3-turbo", "whisper-large-v3")


def decode_audio_base64(audio_base64: str) -> bytes:
    """Decode raw or data-URL-prefixed base64 audio payloads into bytes."""
    payload = (audio_base64 or "").strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    return base64.b64decode(payload)


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "incident.webm",
    llm: Any | None = None,
) -> dict[str, str]:
    """Transcribe spoken deployment/incident audio via Groq Whisper models."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")

    client = llm
    if client is None:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        client = Groq(api_key=api_key)

    last_err: Exception | None = None
    for model in WHISPER_MODELS:
        try:
            res = client.audio.transcriptions.create(
                model=model,
                file=(filename or "incident.webm", audio_bytes),
                response_format="json",
            )
            text = (getattr(res, "text", None) or (res.get("text") if isinstance(res, dict) else "") or "").strip()
            return {"text": text, "model": model}
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Voice transcription failed: {last_err}")


def build_voice_briefing(result: dict[str, Any]) -> str:
    """Build a concise spoken reliability briefing from a FaultLine 2.0 review result."""
    verdict = result.get("verdict", "INFO")
    confidence = result.get("confidence", 0)
    citations = result.get("grounded_citations") or []
    twin = result.get("digital_twin") or {}
    proj = twin.get("projected_metrics") or {}
    steps = result.get("safe_steps") or []

    parts = [f"FaultLine verdict: {verdict}. Confidence {confidence} percent."]
    if citations:
        parts.append(f"Hindsight matched past record {', '.join(citations)}.")
    if twin.get("risk_level") in {"HIGH", "CRITICAL"}:
        parts.append(
            f"Digital twin projects {twin.get('risk_level')} risk with {proj.get('p99_latency_ms', 0)} millisecond p99 latency."
        )
    reply = (result.get("reply") or "").strip()
    if reply:
        parts.append(reply)
    if steps:
        parts.append(f"First safe step: {steps[0]}")
    return " ".join(parts)
