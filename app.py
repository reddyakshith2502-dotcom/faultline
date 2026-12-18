"""FastAPI server exposing FaultLine 2.0 Voice, Multi-Agent Council, Twin, Graph & Learning APIs."""
from __future__ import annotations

import logging
import os
import pathlib
import sys
import threading
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("faultline.api")

from faultline.agent import FaultLineAgent  # noqa: E402
from faultline.memory import Memory  # noqa: E402
from faultline.voice import decode_audio_base64, transcribe_audio  # noqa: E402
from scripts.seed import load_records, seed  # noqa: E402

app = FastAPI(
    title="FaultLine 2.0",
    description="Voice-Enabled Adversarial Deployment Intelligence & Persistent Memory Platform",
    version="2.0.0",
)
memory = Memory()
memory.ensure_bank()
BASE_BANK = memory.bank_id
agent = FaultLineAgent(memory)
_lock = threading.Lock()
_RECORDS = load_records()
_seeded_banks: dict[str, int] = {}


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    memory_on: bool = True
    session_id: str = "demo"
    model: str | None = None
    bank_id: str | None = None


class VoiceIn(BaseModel):
    audio_base64: str = Field(..., min_length=1)
    filename: str = "incident.webm"
    memory_on: bool = True
    session_id: str = "demo"
    model: str | None = None
    bank_id: str | None = None


class CompareIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    session_id: str = "compare"
    model: str | None = None
    bank_id: str | None = None


class SeedIn(BaseModel):
    bank_id: str | None = None


class ApproveIn(BaseModel):
    prediction_id: str = Field(..., min_length=1)
    reviewer: str = Field(default="on-call-engineer", min_length=1, max_length=120)
    notes: str = ""


class LearnIn(BaseModel):
    prediction_id: str | None = None
    bank_id: str | None = None
    actual_outcome: str = Field(..., pattern="^(success|rollback|incident|near_miss)$")
    actual_p99_ms: int | None = Field(default=None, ge=0, le=600000)
    actual_error_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    notes: str = ""


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse({"error": "Internal server error", "detail": str(exc)}, status_code=500)


@app.post("/api/chat")
def chat(body: ChatIn):
    """Run the 5-agent reliability council, dependency graph, digital twin, and evidence gate."""
    target_bank = (body.bank_id or memory.bank_id).strip() or BASE_BANK
    return agent.run(
        body.session_id,
        body.message.strip(),
        body.memory_on,
        model=body.model,
        bank_id=target_bank,
    )


@app.post("/api/voice")
def voice_review(body: VoiceIn):
    """Transcribe spoken audio via Groq Whisper and run a FaultLine 2.0 council review."""
    try:
        audio_bytes = decode_audio_base64(body.audio_base64)
        transcript_info = transcribe_audio(
            audio_bytes,
            filename=body.filename,
            llm=agent._get_llm(),
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    transcript = transcript_info["text"]
    if not transcript:
        return JSONResponse({"error": "Could not detect speech in audio."}, status_code=400)

    target_bank = (body.bank_id or memory.bank_id).strip() or BASE_BANK
    result = agent.run(
        body.session_id,
        transcript,
        body.memory_on,
        model=body.model,
        bank_id=target_bank,
    )
    result["transcript"] = transcript
    result["whisper_model"] = transcript_info["model"]
    return result


@app.post("/api/compare")
def compare_cold_vs_memory(body: CompareIn):
    """Run side-by-side Cold (stateless) vs. Hindsight Active counterfactual comparison."""
    target_bank = (body.bank_id or memory.bank_id).strip() or BASE_BANK
    clean_msg = body.message.strip()
    cold = agent.run(f"{body.session_id}-cold", clean_msg, memory_on=False, model=body.model, bank_id=target_bank)
    warm = agent.run(f"{body.session_id}-warm", clean_msg, memory_on=True, model=body.model, bank_id=target_bank)
    return {
        "cold": cold,
        "warm": warm,
        "delta": {
            "verdict_changed": cold["verdict"] != warm["verdict"],
            "cold_verdict": cold["verdict"],
            "warm_verdict": warm["verdict"],
            "citations_unlocked": warm.get("grounded_citations") or [],
            "risk_caught_by_memory": warm["verdict"] == "BLOCK" and cold["verdict"] != "BLOCK",
            "baseline_scope": "Prompt only (no Hindsight history, service graph, or policies)",
        },
    }


@app.post("/api/seed")
def seed_history(body: SeedIn | None = None):
    """Ingest missing operational records idempotently into Hindsight and return live counts."""
    try:
        target_bank = (body.bank_id if body and body.bank_id else memory.bank_id).strip() or BASE_BANK
        retained = seed(memory, bank_id=target_bank)
        live = memory.counts(bank_id=target_bank)
        with _lock:
            prev = _seeded_banks.get(target_bank, 0)
            rec_count = live["records"] or max(prev, retained)
            _seeded_banks[target_bank] = rec_count
        return {
            "retained": retained,
            "records": rec_count,
            "facts": live["facts"],
            "already_seeded": retained == 0 and rec_count >= len(_RECORDS),
            "bank": target_bank,
        }
    except Exception as exc:
        logger.warning("Seeding failed: %s", exc)
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/reset")
def reset():
    """Create a fresh, empty Hindsight bank so cold-to-warm demos work across serverless instances."""
    fresh_bank = f"{BASE_BANK}-{int(time.time())}-{uuid.uuid4().hex[:4]}"
    memory.ensure_bank(bank_id=fresh_bank)
    with _lock:
        memory.bank_id = fresh_bank
        _seeded_banks[fresh_bank] = 0
        agent.history.clear()
    return {"bank": fresh_bank}


@app.post("/api/approve")
def approve_plan(body: ApproveIn):
    """Record human reviewer sign-off for a simulated safe rollout plan."""
    return agent.learning.approve_plan(body.prediction_id, body.reviewer.strip(), body.notes.strip())


@app.post("/api/learn")
def learn_outcome(body: LearnIn):
    """Compare predicted vs. actual deployment outcome and retain lesson in Hindsight."""
    target_bank = (body.bank_id or memory.bank_id).strip() or BASE_BANK
    return agent.learning.record_actual_outcome(
        prediction_id=body.prediction_id,
        bank_id=target_bank,
        actual_outcome=body.actual_outcome,
        actual_p99_ms=body.actual_p99_ms,
        actual_error_pct=body.actual_error_pct,
        notes=body.notes.strip(),
    )


@app.get("/api/graph")
def get_graph():
    """Return the full live service dependency graph and historical incident links."""
    return agent.graph.snapshot()


@app.get("/api/analytics")
def get_analytics():
    """Return organizational learning metrics and Hindsight + Band AI stack status."""
    return {
        "learning": agent.learning.analytics(),
        "stack": {
            "memory": "Hindsight Persistent Memory",
            "orchestration": "5-Agent Reliability Council + Band AI",
            "voice": "Groq Whisper (whisper-large-v3-turbo) + Spoken Briefing",
            "twin": "Pre-Deploy Digital Twin Simulator",
        },
    }


@app.get("/api/incidents")
def list_incidents(kind: str | None = Query(default=None)):
    """Return the structured operational dataset records for inspection."""
    items = _RECORDS if not kind else [r for r in _RECORDS if r.get("kind") == kind]
    return {"count": len(items), "records": items}


@app.get("/api/status")
def status(bank_id: str | None = Query(default=None)):
    """Return active bank, live Hindsight record & fact counts, and available Groq models."""
    target_bank = (bank_id or memory.bank_id).strip() or BASE_BANK
    live = memory.counts(bank_id=target_bank)
    with _lock:
        rec_count = live["records"] or _seeded_banks.get(target_bank, 0)
        return {
            "bank": target_bank,
            "seeded": rec_count,
            "records": rec_count,
            "facts": live["facts"],
            "dataset_size": len(_RECORDS),
            "model": agent.models[0],
            "models": agent.models,
            "voice_models": ["whisper-large-v3-turbo", "whisper-large-v3"],
        }


@app.get("/api/health")
def health():
    """Lightweight liveness probe."""
    return {"ok": True, "version": app.version, "bank": memory.bank_id}


@app.get("/")
def index():
    """Serve the FaultLine 2.0 Voice-Enabled Command Center UI."""
    return FileResponse(ROOT / "static" / "index.html")
