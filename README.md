# FaultLine 2.0

[![CI](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml/badge.svg)](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Autonomous Production Reliability & Deployment Intelligence Platform**

**Live App:** [`https://faultline-rho-lilac.vercel.app`](https://faultline-rho-lilac.vercel.app)

Normal AI assistants forget past outages and rubber-stamp risky shortcuts. **FaultLine 2.0** predicts deployment failures before you ship by combining a **5-Agent Reliability Council**, **Live Service Dependency Graph**, **Deployment Digital Twin**, **Evidence-Based Approval Gate**, and **Organizational Learning Engine**—powered by **Hindsight** persistent memory, **Band AI**, **Groq**, and optional **Microsoft Azure** adapters.

---

## How FaultLine 2.0 Works

```text
Deploy Plan (Web UI or @FaultLine in Band AI)
      │
      ▼
5-Agent Reliability Council (faultline/council.py)
  1. Incident Memory Agent    ──► Hindsight recall() + grounded citations
  2. Dependency Agent         ──► Multi-hop service blast radius (faultline/graph.py)
  3. Deployment Risk Agent    ──► Groq LLM adversarial review (faultline/agent.py)
  4. Simulation Agent (Twin)  ──► Simulated p99, errors & recovery (faultline/twin.py)
  5. Compliance & Recovery    ──► Policy checks + safe rollout sequence
      │
      ▼
Evidence Gate (APPROVE / WARN / BLOCK + Human Sign-Off)
      │
      ▼
Organizational Learning Engine (/api/learn) ──► Predicted vs. actual retained in Hindsight
```

---

## Run Locally

```bash
pip install -r requirements.txt
cp .env.example .env          # Add GROQ_API_KEY and HINDSIGHT_* keys
uvicorn app:app --reload      # Open http://localhost:8000
```

### Band AI Desktop Agent

```bash
pip install -r requirements-band.txt
python band_agent.py
```

Inside a Band AI room, tag `@FaultLine`:
- `@FaultLine /seed` — Load all 14 historical incidents, changes, couplings, and runbooks
- `@FaultLine /reset` — Switch to a fresh empty memory bank
- `@FaultLine /cold <plan>` — Compare without Hindsight memory
- `@FaultLine <plan>` — Run the full 5-agent council & digital twin review

---

## Project Layout

- `app.py` — FastAPI server (`/api/chat`, `/api/seed`, `/api/reset`, `/api/approve`, `/api/learn`, `/api/graph`, `/api/analytics`, `/api/incidents`)
- `faultline/memory.py` — Thread-safe Hindsight client (`create_bank`, `retain_batch`, `recall`)
- `faultline/graph.py` — Service dependency graph & multi-hop blast radius analyzer
- `faultline/twin.py` — Pre-deploy digital twin simulator (clearly labeled simulated predictions)
- `faultline/council.py` — 5-agent reliability council, policy gate, human approval, and learning engine
- `faultline/azure_adapters.py` — Optional Azure AI Foundry / AI Search / Cosmos DB readiness adapters
- `faultline/agent.py` — Groq tool loop + deterministic citation verification
- `band_agent.py` — Band AI `SimpleAdapter` remote agent runner
- `static/index.html` — Command Center UI (Decision, 5-Agent Council, Digital Twin & Graph, Learning Engine)
- `tests/test_faultline.py` — Offline unit test suite (`python -m unittest discover -s tests -v`)
