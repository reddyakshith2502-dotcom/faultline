"""FastAPI server exposing the FaultLine change-review API and Memory Inspector UI."""
from __future__ import annotations

import pathlib
import sys
import threading
import time

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = pathlib.Path(__file__).parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from faultline.agent import FaultLineAgent  # noqa: E402
from faultline.memory import Memory  # noqa: E402
from scripts.seed import load_records, seed  # noqa: E402

app = FastAPI(title="FaultLine", version="1.1.0")
memory = Memory()
memory.ensure_bank()
BASE_BANK = memory.bank_id
agent = FaultLineAgent(memory)
_lock = threading.Lock()
state = {"seeded": 0, "dataset_size": len(load_records())}


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)
    memory_on: bool = True
    session_id: str = "demo"
    model: str | None = None


@app.post("/api/chat")
def chat(body: ChatIn):
    """Evaluate a proposed deployment change or live incident against Hindsight memory."""
    return agent.run(body.session_id, body.message.strip(), body.memory_on, model=body.model)


@app.post("/api/seed")
def seed_history():
    """Ingest the operational dataset into the active Hindsight memory bank."""
    try:
        with _lock:
            count = seed(memory)
            state["seeded"] = count
            bank = memory.bank_id
        return {"retained": count, "bank": bank}
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/reset")
def reset():
    """Switch to a fresh, empty Hindsight bank so cold-to-warm demos can be replayed."""
    with _lock:
        memory.bank_id = f"{BASE_BANK}-{int(time.time())}"
        memory.ensure_bank()
        agent.history.clear()
        state["seeded"] = 0
        bank = memory.bank_id
    return {"bank": bank}


@app.get("/api/status")
def status():
    """Return active bank, seeded count, dataset size, and available Groq models."""
    with _lock:
        return {
            "bank": memory.bank_id,
            "seeded": state["seeded"],
            "dataset_size": state["dataset_size"],
            "model": agent.models[0],
            "models": agent.models,
        }


@app.get("/api/health")
def health():
    """Lightweight liveness probe."""
    return {"ok": True, "bank": memory.bank_id}


@app.get("/")
def index():
    """Serve the FaultLine Memory Inspector UI."""
    return FileResponse(ROOT / "static" / "index.html")
