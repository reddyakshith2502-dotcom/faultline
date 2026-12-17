# FaultLine

An adversarial change-risk and incident-triage agent that remembers every production failure.
Stateless assistants approve the same risky shortcut every time. FaultLine recalls the
exact incident that shortcut caused last time and blocks it.

## How Hindsight memory is used

| Hindsight call | Where | Purpose |
|---|---|---|
| `create_bank(mission=...)` | `faultline/memory.py` | One bank holds incidents, changes, couplings, runbook outcomes |
| `retain(...)` | `scripts/seed.py`, `record_outcome` tool | Ingest history, and learn from outcomes reported in chat |
| `recall(...)` | `faultline/agent.py` | Every review starts with a recall; the agent can also issue extra recalls as a tool |

The UI's **Memory recall and confidence** panel shows each recalled memory, which ones the answer
cites, and a confidence score. Citations are checked against what Hindsight actually returned;
an invented incident ID is flagged and its confidence capped.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env            # add GROQ_API_KEY (+ BAND_AGENT_ID / BAND_API_KEY for Band AI)

# Hindsight (local). Needs an LLM key for its own extraction, see Hindsight docs:
docker run --rm -it -p 8888:8888 -p 9999:9999 ghcr.io/vectorize-io/hindsight:latest
# or use Hindsight Cloud and set HINDSIGHT_URL + HINDSIGHT_API_KEY

# Option 1: Local web Memory Inspector
uvicorn app:app --reload        # open http://localhost:8000

# Option 2: Band AI Desktop remote agent (mention @FaultLine in a Band Room)
python band_agent.py            # supports /seed, /reset, /cold <prompt>
```

## 60-second demo

1. Click **New empty memory**, turn memory on, pick the first sample (skip cache warm-up). Generic advice.
2. Click **Load incident history** (retains 14 records, including INC-2041).
3. Send the same message. The agent returns BLOCK, cites INC-2041, and prints the verified rollout sequence.
4. Toggle memory off and resend to show the contrast.

## Layout

- `faultline/memory.py` Hindsight wrapper
- `faultline/agent.py` Groq tool-calling loop with retries and model fallback
- `band_agent.py` Band AI remote agent adapter (`SimpleAdapter`)
- `data/incidents.json` synthetic incident history (14 records)
- `static/index.html` chat plus Memory Inspector
