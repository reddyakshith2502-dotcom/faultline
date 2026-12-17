# FaultLine

[![CI](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml/badge.svg)](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Adversarial Pre-Deployment & Live-Incident AI Agent Powered by Hindsight Persistent Memory**

**Live App:** [`https://faultline-rho-lilac.vercel.app`](https://faultline-rho-lilac.vercel.app)

Stateless AI assistants evaluate every deployment in isolation and cheerfully approve risky shortcuts. **FaultLine** acts like a principal reliability engineer with institutional memory—retaining past outages, risky change outcomes, hidden service couplings, and runbook effectiveness in [Hindsight](https://github.com/vectorize-io/hindsight), blocking unsafe releases before they hit production.

---

## Architecture

```mermaid
flowchart LR
    UI["Web Memory Inspector<br/>(static/index.html)"] -->|"POST /api/chat"| API["FastAPI Server<br/>(app.py)"]
    BAND["Band AI Desktop Room<br/>(band_agent.py)"] -->|"SimpleAdapter"| Agent
    API --> Agent["FaultLineAgent<br/>(faultline/agent.py)"]
    Agent -->|"1. Deterministic pre-recall<br/>+ recall_incidents()"| Mem["Memory Wrapper<br/>(faultline/memory.py)"]
    Agent -->|"2. Groq LLM + Fallback<br/>(gpt-oss-120b / qwen3.8-27b)"| Groq["Groq Inference"]
    Agent -->|"3. record_outcome() retain"| Mem
    Mem <-->|"create_bank / retain_batch / recall"| HS[("Hindsight Memory Bank<br/>INC-* | CHG-* | COUP-* | RB-*")]
    Agent -->|"4. Grounded Citations + Verdict"| UI
```

### How Hindsight Memory Is Used

| Hindsight API | Location | Purpose |
|---|---|---|
| `create_bank(reflect_mission=..., retain_mission=...)` | [`faultline/memory.py`](faultline/memory.py) | Initializes an adversarial SRE memory bank with version fallbacks |
| `retain_batch(...)` / `retain(...)` | [`scripts/seed.py`](scripts/seed.py), `record_outcome` tool | Batch-ingests historical records and learns new deployment outcomes live |
| `recall(...)` | [`faultline/agent.py`](faultline/agent.py) | Deterministic pre-recall on every turn (cached per turn) + multi-hop tool recall |

### Reliability Guardrails

- **Deterministic Pre-Recall:** Queries Hindsight *before* the LLM sees the user message so safety never depends on whether the model decides to invoke a tool.
- **Citation Grounding Check:** Cross-checks every cited ID (`INC-*`, `CHG-*`, `COUP-*`, `RB-*`) against Hindsight's actual returned memories in `_finish()`; any invented citation is flagged and caps confidence at `40%`.
- **Groq Tool-Call Resilience:** Retries transient `tool_use_failed` errors cleanly without tools, strips `<think>...</think>` blocks, and falls back across configured models.

---

## Quickstart

### 1. Install dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

- `GROQ_API_KEY`: From [Groq Console](https://console.groq.com)
- `HINDSIGHT_URL` + `HINDSIGHT_API_KEY`: From Hindsight Cloud (`https://api.hindsight.ai`), or run Hindsight locally with Docker:
  ```bash
  docker run --rm -it -p 8888:8888 -p 9999:9999 ghcr.io/vectorize-io/hindsight:latest
  ```
- *(Optional for Band AI)* `BAND_AGENT_ID` + `BAND_API_KEY`: From your Band AI remote agent settings (`https://app.band.ai`)

### 3. Run the Web Console or Band AI Agent

```bash
# Option A: Web Memory Inspector (http://localhost:8000)
uvicorn app:app --reload

# Option B: Band AI Desktop / Room remote agent (requires Band SDK)
pip install -r requirements-band.txt
python band_agent.py
```

### Deploy to Vercel

1. Import `reddyakshith2502-dotcom/faultline` in [Vercel](https://vercel.com/new) (or run `vercel --prod`).
2. Add environment variables in Vercel Project Settings: `GROQ_API_KEY`, `HINDSIGHT_URL`, `HINDSIGHT_API_KEY`, and `HINDSIGHT_BANK_ID`.
3. `vercel.json` routes all web and API traffic to `app.py` while excluding the long-running `band_agent.py` WebSocket worker.

---

## 60-Second Demo Flow (Cold vs. Hindsight Active)

1. Open `http://localhost:8000` (fresh bank: `0` records).
2. Select **`INC-2041 · Skip Cache Warm-up`** and click **Review** → FaultLine gives a generic cold `WARN` response with zero recalled history.
3. Click **`Load incident history`** → Batch-retains 14 real-world incident, change, coupling, and runbook records from [`data/incidents.json`](data/incidents.json).
4. Re-run the exact same prompt → FaultLine returns **`BLOCK`**, cites **`INC-2041`** & **`RB-031`**, shows the grounded confidence ring, and prints the verified rollout sequence.
5. Switch mode to **`Log Outcome (Retain)`** to record a deployment result live into Hindsight.

### Band AI Room Commands

Mention `@FaultLine` inside any Band AI room:
- `@FaultLine /seed` — Load all 14 operational records into Hindsight
- `@FaultLine /reset` — Switch to a fresh empty Hindsight bank
- `@FaultLine /cold <prompt>` — Evaluate with Hindsight disabled for contrast
- `@FaultLine /help` — Show available commands

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | FaultLine Memory Inspector UI |
| `POST` | `/api/chat` | Run change review / triage (`message`, `memory_on`, `session_id`, `model`) |
| `POST` | `/api/seed` | Batch-retain `data/incidents.json` into Hindsight |
| `POST` | `/api/reset` | Switch to a fresh timestamped empty Hindsight bank |
| `GET` | `/api/incidents` | Browse structured operational history (`?kind=incident\|change\|coupling\|runbook`) |
| `GET` | `/api/status` | Active bank, seeded count, dataset size, and model list (`?bank_id=...`) |
| `GET` | `/api/health` | Liveness probe |

---

## Tests

Run the unit test suite (offline, zero API keys required):

```bash
python -m unittest discover -s tests -v
```

---

## Project Layout

```text
faultline/
├── .github/workflows/ci.yml # GitHub Actions syntax + unit test CI
├── app.py                   # FastAPI server & API routes
├── band_agent.py            # Band AI SimpleAdapter remote agent runner
├── faultline/
│   ├── agent.py             # Pre-recall, Groq tool loop, citation grounding
│   └── memory.py            # Thread-safe Hindsight bank, batch retain, and recall wrapper
├── scripts/
│   └── seed.py              # Dataset loader & batch seeder
├── data/
│   └── incidents.json       # 14 synthetic incident, change, coupling & runbook records
├── static/
│   └── index.html           # Editorial Memory Inspector UI + History Catalog
├── tests/
│   └── test_faultline.py    # Deterministic unit tests
├── pyproject.toml           # Project metadata & Ruff lint config
├── LICENSE                  # MIT License
├── vercel.json              # Vercel Python serverless configuration
├── requirements.txt
├── requirements-band.txt
└── .env.example
```
