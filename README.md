# FaultLine

[![CI](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml/badge.svg)](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**An AI deployment reviewer that remembers past outages and blocks risky shortcuts before they reach production.**

**Live Demo:** [`https://faultline-rho-lilac.vercel.app`](https://faultline-rho-lilac.vercel.app)

---

## What It Does (In 10 Seconds)

Normal AI assistants forget everything between chats, so they cheerfully say *"looks good"* when an engineer skips a safety step.

**FaultLine** uses [Hindsight](https://github.com/vectorize-io/hindsight) persistent memory to remember what actually broke before:
- **Without memory:** *"Skipping cache warm-up? Looks fine, just monitor latency."* (`WARN`)
- **With Hindsight memory:** *"BLOCK — skipping cache warm-up caused incident `INC-2041` (6.4s latency spike). Run `catalog-warm` first, then canary 5%."* (`BLOCK`)

---

## How It Works (3 Simple Steps)

```text
1. Engineer asks FaultLine to review a deploy
        │
        ▼
2. FaultLine searches Hindsight memory FIRST (faultline/memory.py)
        │
        ▼
3. Groq LLM checks the plan + verifies every cited incident ID (faultline/agent.py)
```

Every time an engineer shares a new deployment result, FaultLine saves it back to Hindsight (`record_outcome`) so it keeps learning over time.

---

## Run Locally (3 Commands)

```bash
pip install -r requirements.txt
cp .env.example .env          # Add your GROQ_API_KEY and HINDSIGHT_* keys
uvicorn app:app --reload      # Open http://localhost:8000
```

### Band AI Desktop Agent (Optional)

```bash
pip install -r requirements-band.txt
python band_agent.py
```

Inside a Band AI room, mention `@FaultLine`:
- `@FaultLine /seed` — Load the 14 past incidents
- `@FaultLine /reset` — Start with empty memory
- `@FaultLine /cold <plan>` — Test without memory
- `@FaultLine <plan>` — Review a deployment with Hindsight active

---

## Main Files (Easy to Read)

- `app.py` — Small FastAPI web server
- `faultline/memory.py` — Saves (`retain`) and searches (`recall`) Hindsight memories
- `faultline/agent.py` — Searches Hindsight first, calls Groq, and verifies incident IDs
- `static/index.html` — Simple 2-pane UI (Chat on the left, Memory Proof on the right)
- `data/incidents.json` — 14 sample past incidents, risky changes, and runbooks
- `band_agent.py` — Connects FaultLine to Band AI rooms

---

## Run Tests

```bash
python -m unittest discover -s tests -v
```
