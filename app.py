"""FastAPI server exposing the FaultLine change-review API and Memory Inspector UI."""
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
from scripts.seed import load_records, seed  # noqa: E402

app = FastAPI(
    title="FaultLine",
    description="Adversarial Pre-Deployment & Live-Incident AI Agent Powered by Hindsight Persistent Memory",
    version="1.2.0",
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


class SeedIn(BaseModel):
    bank_id: str | None = None


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled API error: %s", exc)
    return JSONResponse({"error": "Internal server error", "detail": str(exc)}, status_code=500)


@app.post("/api/chat")
def chat(body: ChatIn):
    """Evaluate a proposed deployment change or live incident against Hindsight memory."""
    target_bank = (body.bank_id or memory.bank_id).strip() or BASE_BANK
    return agent.run(
        body.session_id,
        body.message.strip(),
        body.memory_on,
        model=body.model,
        bank_id=target_bank,
    )


@app.post("/api/seed")
def seed_history(body: SeedIn | None = None):
    """Ingest the operational dataset into the target Hindsight memory bank."""
    try:
        target_bank = (body.bank_id if body and body.bank_id else memory.bank_id).strip() or BASE_BANK
        count = seed(memory, bank_id=target_bank)
        with _lock:
            _seeded_banks[target_bank] = count
        return {"retained": count, "bank": target_bank}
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


@app.get("/api/incidents")
def list_incidents(kind: str | None = Query(default=None)):
    """Return the structured operational dataset records for inspection."""
    items = _RECORDS if not kind else [r for r in _RECORDS if r.get("kind") == kind]
    return {"count": len(items), "records": items}


@app.get("/api/status")
def status(bank_id: str | None = Query(default=None)):
    """Return active bank, seeded count, dataset size, and available Groq models."""
    with _lock:
        target_bank = (bank_id or memory.bank_id).strip() or BASE_BANK
        return {
            "bank": target_bank,
            "seeded": _seeded_banks.get(target_bank, 0),
            "dataset_size": len(_RECORDS),
            "model": agent.models[0],
            "models": agent.models,
        }


@app.get("/api/health")
def health():
    """Lightweight liveness probe."""
    return {"ok": True, "version": app.version, "bank": memory.bank_id}


@app.get("/")
def index():
    """Serve the FaultLine Memory Inspector UI."""
    return FileResponse(ROOT / "static" / "index.html")
