# FaultLine 2.0

[![CI](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml/badge.svg)](https://github.com/reddyakshith2502-dotcom/faultline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Voice-Enabled Adversarial Deployment Intelligence & Persistent Memory Platform**

**Live App:** [`https://faultline-rho-lilac.vercel.app`](https://faultline-rho-lilac.vercel.app)

Normal AI assistants forget past outages and rubber-stamp risky shortcuts. **FaultLine 2.0** is an original reliability war-room built natively on **Hindsight** persistent memory, **Band AI**, and **Groq** (`gpt-oss-120b` + `whisper-large-v3-turbo` voice)—combining a **Voice Incident Commander**, **Side-by-Side Counterfactual Replay**, **5-Agent Reliability Council**, **Live SVG Service Blast-Radius Map**, **Deployment Digital Twin**, and **Organizational Learning Engine**.

---

## What Makes FaultLine 2.0 Different

- **Hands-Free Voice Incident Commander (`POST /api/voice`):** Speak a deployment plan or alert into the microphone; Groq `whisper-large-v3-turbo` transcribes it, runs all 5 council agents, and speaks back a crisp verdict briefing.
- **One-Click Counterfactual Replay (`POST /api/compare`):** Runs the exact same deployment plan simultaneously *without Hindsight* vs. *with Hindsight* side-by-side to prove how institutional memory changes `WARN`/`APPROVE` into an evidence-backed `BLOCK`.
- **5-Agent Reliability Council (`faultline/council.py`):** Incident Memory, Dependency Graph, Deployment Risk, Digital Twin Simulation, and Compliance & Recovery agents vote independently and enforce an evidence gate (unverified IDs cap confidence at `40%`).
- **Live SVG Service Blast-Radius Map + Digital Twin (`faultline/graph.py`, `faultline/twin.py`):** Visualizes 1–2 hop downstream dependencies and simulated p99 latency, error rate, and recovery paths before you deploy.
- **Organizational Learning Engine (`POST /api/learn`):** Compares predicted vs. actual post-deploy outcomes and retains verified lessons back into Hindsight.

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

- `app.py` — FastAPI server (`/api/chat`, `/api/voice`, `/api/compare`, `/api/seed`, `/api/reset`, `/api/approve`, `/api/learn`, `/api/graph`, `/api/analytics`, `/api/incidents`)
- `faultline/voice.py` — Groq Whisper audio transcription + spoken reliability briefings
- `faultline/memory.py` — Thread-safe Hindsight client (`create_bank`, `retain_batch`, `recall`)
- `faultline/graph.py` — Service dependency graph & multi-hop blast radius analyzer
- `faultline/twin.py` — Pre-deploy digital twin simulator (clearly labeled simulated predictions)
- `faultline/council.py` — 5-agent reliability council, policy gate, human approval, and learning engine
- `faultline/agent.py` — Groq tool loop + deterministic citation verification
- `band_agent.py` — Band AI `SimpleAdapter` remote agent runner
- `static/index.html` — Voice & Memory War Room UI
- `tests/test_faultline.py` — Offline unit test suite (`python -m unittest discover -s tests -v`)
