"""FastAPI server: chat endpoint + Memory Inspector UI."""
import os
import pathlib
import sys
import time

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from faultline.agent import FaultLineAgent  # noqa: E402
from faultline.memory import Memory  # noqa: E402
from scripts.seed import seed  # noqa: E402

app = FastAPI(title="FaultLine")
memory = Memory()
memory.ensure_bank()
BASE_BANK = memory.bank_id
agent = FaultLineAgent(memory)
state = {"seeded": 0}


class ChatIn(BaseModel):
    message: str
    memory_on: bool = True
    session_id: str = "demo"
    model: str | None = None


@app.post("/api/chat")
def chat(body: ChatIn):
    return agent.run(body.session_id, body.message, body.memory_on, model=body.model)


@app.post("/api/seed")
def seed_history():
    """Demo step 2: ingest historical incidents into Hindsight."""
    try:
        state["seeded"] = seed(memory)
        return {"retained": state["seeded"], "bank": memory.bank_id}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=502)


@app.post("/api/reset")
def reset():
    """Switch to a fresh, empty memory bank so the cold-to-warm demo can be replayed."""
    memory.bank_id = f"{BASE_BANK}-{int(time.time())}"
    memory.ensure_bank()
    agent.history.clear()
    state["seeded"] = 0
    return {"bank": memory.bank_id}


@app.get("/api/status")
def status():
    return {
        "bank": memory.bank_id,
        "seeded": state["seeded"],
        "model": agent.models[0],
        "models": agent.models,
    }


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
