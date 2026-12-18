"""FaultLine agent: deterministic Hindsight pre-recall, Groq tool loop, and citation grounding."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from groq import Groq

from .council import LearningEngine, build_council_report
from .graph import DependencyGraph
from .memory import ID_RE, Memory
from .twin import simulate_deployment
from .voice import build_voice_briefing

logger = logging.getLogger("faultline.agent")

VALID_VERDICTS = frozenset({"BLOCK", "WARN", "APPROVE", "INFO"})
MAX_HISTORY_MESSAGES = 24
MAX_TOOL_TURNS = 2

SYSTEM_MEMORY = """You are FaultLine, a principal reliability engineer with institutional memory of this
organisation's production history. Engineers bring you proposed changes and live incidents.

Verdict calibration (use ALL verdicts accurately, never default to BLOCK unnecessarily):
- APPROVE: The proposed change follows verified safe patterns (e.g. cache warm-up >90% + staged canary 5%->25%->100%, safe service order, or off-peak throttled run) and avoids known failure triggers. Cite supporting reference records like CHG-0955 when recalled.
- WARN: The change has moderate risk, touches coupled services, or lacks one recommended safeguard (e.g. missing canary stage, moderate rate-limit bump, unverified off-peak window), without directly repeating a severe outage.
- BLOCK: The proposed change directly repeats a known incident/rollback trigger (e.g. skipping cache warm-up, raising pgbouncer pool to 400, deploying billing-webhooks before auth-service, Friday unattended checkout deploy, or raw 100% TLS/reindex cutover). Cite the exact recalled record ID (e.g. INC-2041).

Rules:
- Stay focused ONLY on the engineer's actual change and affected services. Do NOT add off-topic advice or policies (never mention Friday 15:00 UTC / CHG-0931 unless the engineer asks about Friday or a release day/time).
- Keep "reply" under 60 words and include 2 to 5 concise "safe_steps" (each under 20 words).
- Only cite record IDs that appear in the recalled memories. Never invent incidents, numbers or IDs. If Hindsight recalled "(no relevant memories)", state honestly that memory has no relevant history for this change and do NOT invent incidents.
- In "citations", put ONLY short record IDs (e.g. ["CHG-0955", "COUP-019"]), never full fact sentences. Every ID referenced in "reply" or "safe_steps" MUST be listed in "citations".
- Cite EVERY recalled record ID whose rule, constraint, or metric you rely on (e.g., if mentioning the catalog-warm 01:30 / 02:40 UTC schedule or inventory-sync collision, cite COUP-019 in "citations" alongside CHG-0955).
- Preserve time windows accurately: COUP-019 requires catalog-warm at 01:30 UTC (before the 02:00 UTC inventory-sync) or after 02:40 UTC — NEVER write ">=01:30 UTC" or say 01:30 is after inventory-sync.
- Prefer remediation steps with the best historical success rate over textbook order.
- Pre-recalled memories are already provided below. Only call recall_incidents if a different service needs a second lookup; otherwise answer directly without extra tool calls.
- When the engineer tells you how a change or incident ended, call record_outcome.
- Only call the provided tools (recall_incidents, record_outcome). When giving your final answer, reply in plain text with ONLY a JSON object (never call a "json" tool):
{"reply": "<short, direct answer for the engineer>",
 "verdict": "BLOCK" | "WARN" | "APPROVE" | "INFO",
 "confidence": <0-100 integer, how strongly recalled history supports the verdict>,
 "citations": ["INC-2041", ...],
 "safe_steps": ["step 1", "step 2", ...]}"""

SYSTEM_COLD = """You are a stateless DevOps assistant reviewing a proposed change or incident.
You have NO access to institutional history, NO internal service dependency graph, and NO internal runbooks or service names beyond what the user explicitly writes in their message.
Give concise general best-practice advice referencing ONLY services/terms mentioned in the prompt itself.
Keep "reply" under 60 words and include at most 5 "safe_steps" (each under 20 words).
Respond with ONLY a JSON object:
{"reply": "<answer>", "verdict": "APPROVE" | "WARN" | "INFO", "confidence": <0-100>, "citations": [], "safe_steps": []}"""

_EMPTY_GRAPH: dict[str, Any] = {
    "direct_services": [],
    "indirect_services": [],
    "all_affected": [],
    "edges": [],
    "related_records": [],
    "blast_radius_score": 0,
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_incidents",
            "description": "Search institutional memory for past incidents, risky changes, service couplings and runbook outcomes.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Services, symptoms or the proposed change"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_outcome",
            "description": "Store the outcome of a deployment, incident or remediation so it is remembered next time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "What happened, which services, what worked or failed"},
                    "outcome": {"type": "string", "enum": ["success", "rollback", "incident", "near_miss"]},
                },
                "required": ["summary", "outcome"],
            },
        },
    },
]


_BAD_WARM_WINDOW_RE = re.compile(
    r"(?:after the inventory-sync window\s*\([^)]*01:30[^)]*\)|(?:>=|≥)\s*01:30\s*UTC(?:\s*,?\s*preferably\s*after\s*02:40\s*UTC)?)",
    re.I,
)


def _fix_schedule_phrasing(text: str) -> str:
    """Fix mangled '>=01:30 UTC' timing paraphrases into the exact COUP-019 safe window."""
    if not text:
        return text
    return _BAD_WARM_WINDOW_RE.sub("at 01:30 UTC, or after 02:40 UTC", text)


def _extract_json(text: str) -> dict[str, Any] | None:
    """Parse JSON from model output: strict json.loads, then outer-brace extraction."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.M).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None


def _unescape_json_str(raw_s: str) -> str:
    try:
        return json.loads(f'"{raw_s}"')
    except Exception:
        return raw_s.replace('\\"', '"').replace("\\n", " ").strip()


def _recover_partial_json(text: str) -> dict[str, Any] | None:
    """Recover structured fields via regex when model output truncated before closing JSON."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m_reply = re.search(r'"reply"\s*:\s*"((?:\\.|[^"\\])*)"', cleaned, flags=re.S)
    if not m_reply:
        m_reply = re.search(r'"reply"\s*:\s*"((?:\\.|[^"\\]+)*)$', cleaned, flags=re.S)
    if not m_reply:
        return None

    reply_text = _unescape_json_str(m_reply.group(1)).strip()
    if not reply_text:
        return None

    verdict = "INFO"
    m_verdict = re.search(r'"verdict"\s*:\s*"([A-Za-z]+)"', cleaned)
    if m_verdict and m_verdict.group(1).upper() in VALID_VERDICTS:
        verdict = m_verdict.group(1).upper()

    confidence = 0
    m_conf = re.search(r'"confidence"\s*:\s*(\d+)', cleaned)
    if m_conf:
        confidence = max(0, min(100, int(m_conf.group(1))))

    citations: list[str] = []
    m_cit = re.search(r'"citations"\s*:\s*\[([^\]]*)', cleaned, flags=re.S)
    if m_cit:
        citations = [_unescape_json_str(x) for x in re.findall(r'"((?:\\.|[^"\\])*)"', m_cit.group(1))]

    safe_steps: list[str] = []
    m_steps = re.search(r'"safe_steps"\s*:\s*\[(.*)$', cleaned, flags=re.S)
    if m_steps:
        safe_steps = [
            _unescape_json_str(x).strip()
            for x in re.findall(r'"((?:\\.|[^"\\])*)"', m_steps.group(1))
            if _unescape_json_str(x).strip()
        ]

    return {
        "reply": reply_text,
        "verdict": verdict,
        "confidence": confidence,
        "citations": citations,
        "safe_steps": safe_steps,
    }


def _normalize_query(query: str) -> str:
    return " ".join((query or "").lower().split())


def _format_hits(hits: list[dict[str, Any]], empty_text: str) -> str:
    lines: list[str] = []
    for hit in hits[:8]:
        ids = hit.get("incident_ids") or []
        text = hit.get("text") or ""
        prefix = f"[{', '.join(ids)}] " if ids and not any(rec_id in text for rec_id in ids) else ""
        lines.append(f"- {prefix}{text}")
    return "\n".join(lines) or empty_text


class FaultLineAgent:
    """Executes change-risk and incident-triage reviews backed by Hindsight memory."""

    def __init__(
        self,
        memory: Memory,
        llm: Any | None = None,
        graph: DependencyGraph | None = None,
        learning: LearningEngine | None = None,
    ):
        self.memory = memory
        self._llm = llm
        self.graph = graph or DependencyGraph()
        self.learning = learning or LearningEngine(memory)
        self.models = [
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b"),
            "openai/gpt-oss-20b",
            "openai/gpt-oss-safeguard-20b",
        ]
        self.history: dict[str, list[dict[str, str]]] = {}

    def _get_llm(self) -> Any:
        if self._llm is None:
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("GROQ_API_KEY is not set in .env")
            self._llm = Groq(api_key=api_key, timeout=20.0, max_retries=0)
        return self._llm

    def _chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        preferred_model: str | None = None,
    ) -> tuple[Any, str]:
        """Call Groq with retries, tool-validation fallback, and ordered model fallback."""
        llm = self._get_llm()
        last_err: Exception | None = None
        order = self.models
        if preferred_model:
            order = [preferred_model] + [m for m in self.models if m != preferred_model]

        for pass_idx in range(2):
            saw_short_rate_limit = False
            retry_wait = 0.0
            for model in order:
                use_tools = tools
                use_json_mode = tools is None
                for _attempt in range(2):
                    try:
                        kwargs: dict[str, Any] = {
                            "model": model,
                            "messages": messages,
                            "temperature": 0.15,
                            "max_tokens": 1100,
                        }
                        if use_tools:
                            kwargs.update(tools=use_tools, tool_choice="auto")
                        elif use_json_mode:
                            kwargs["response_format"] = {"type": "json_object"}
                        return llm.chat.completions.create(**kwargs), model
                    except Exception as exc:  # tool_use_failed, response_format unsupported, rate limit, timeout
                        last_err = exc
                        err_s = str(exc).lower()
                        if "rate_limit" in err_s or "429" in err_s:
                            m_wait = re.search(r"try again in\s+([0-9.]+)s", err_s)
                            if m_wait:
                                w = float(m_wait.group(1))
                                if w <= 12.5:
                                    saw_short_rate_limit = True
                                    retry_wait = max(retry_wait, w)
                            break
                        if "timeout" in err_s or "timed out" in err_s:
                            break
                        if use_tools and "tool_use_failed" in err_s:
                            use_tools = None
                            use_json_mode = True
                        elif use_json_mode and ("response_format" in err_s or "json_object" in err_s or "json mode" in err_s):
                            use_json_mode = False
                        else:
                            break
            if pass_idx == 0 and saw_short_rate_limit:
                time.sleep(min(12.5, retry_wait + 0.5))
                continue
            break
        raise RuntimeError(f"LLM unavailable: {last_err}")

    def _recall_once(
        self,
        query: str,
        trace: dict[str, Any],
        recall_cache: dict[str, list[dict[str, Any]]],
        bank_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query Hindsight while deduplicating identical queries within the same turn."""
        key = _normalize_query(query)
        if key in recall_cache:
            return recall_cache[key]

        t0 = time.perf_counter()
        hits = self.memory.recall(query, bank_id=bank_id)
        trace["timing"]["recall_ms"] += round((time.perf_counter() - t0) * 1000)
        recall_cache[key] = hits
        trace["recalls"].append({"query": query, "results": hits})
        return hits

    def run(
        self,
        session_id: str,
        message: str,
        memory_on: bool = True,
        model: str | None = None,
        bank_id: str | None = None,
    ) -> dict[str, Any]:
        """Run one review or triage turn and return verdict, grounded citations, and trace."""
        t_start = time.perf_counter()
        active_bank = (bank_id or self.memory.bank_id).strip() or self.memory.bank_id
        history_key = f"{active_bank}:{session_id}"

        trace: dict[str, Any] = {
            "bank": active_bank,
            "recalls": [],
            "retained": [],
            "memory_on": memory_on,
            "model": model or self.models[0],
            "timing": {"recall_ms": 0, "llm_ms": 0, "total_ms": 0},
            "errors": [],
        }
        recall_cache: dict[str, list[dict[str, Any]]] = {}

        hist = self.history.setdefault(history_key, [])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_MEMORY if memory_on else SYSTEM_COLD},
            *(hist[-6:] if memory_on else []),
        ]

        graph_analysis = dict(_EMPTY_GRAPH)
        if memory_on:
            try:
                hits = self._recall_once(message, trace, recall_cache, bank_id=active_bank)
                block = _format_hits(hits, "(no relevant memories)")
                messages.append({"role": "system", "content": f"Hindsight recalled these memories:\n{block}"})
            except Exception as exc:
                trace["errors"].append(f"Hindsight recall failed: {exc}")

            graph_analysis = self.graph.analyze(message)
            if graph_analysis["all_affected"]:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Service dependency blast radius:\n"
                            f"- Direct services: {', '.join(graph_analysis['direct_services'])}\n"
                            f"- Indirect affected services: {', '.join(graph_analysis['indirect_services']) or 'none'}\n"
                            f"- Related incident IDs in graph: {', '.join(graph_analysis['related_records']) or 'none'}"
                        ),
                    }
                )

        messages.append({"role": "user", "content": message})

        try:
            tools = TOOLS if memory_on else None
            t_llm = time.perf_counter()
            for _ in range(MAX_TOOL_TURNS):
                resp, used_model = self._chat(messages, tools, preferred_model=model)
                trace["model"] = used_model
                msg = resp.choices[0].message
                tool_calls = getattr(msg, "tool_calls", None)
                if not tool_calls:
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                },
                            }
                            for call in tool_calls
                        ],
                    }
                )
                for call in tool_calls:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": self._run_tool(call, trace, recall_cache, bank_id=active_bank),
                        }
                    )
            else:
                resp, used_model = self._chat(messages, preferred_model=model)
                trace["model"] = used_model
                msg = resp.choices[0].message

            trace["timing"]["llm_ms"] = round((time.perf_counter() - t_llm) * 1000)
            raw = msg.content or ""
            data = _extract_json(raw)

            # Retry once in forced JSON mode if model returned malformed/truncated JSON.
            if data is None:
                logger.info("Incomplete JSON from model %s; retrying in forced JSON mode.", trace["model"])
                retry_msgs = messages + [
                    {
                        "role": "user",
                        "content": (
                            "Your previous JSON output was cut off or invalid. Retry once: output ONLY one complete "
                            'JSON object {"reply": "<under 60 words>", "verdict": "BLOCK|WARN|APPROVE|INFO", '
                            '"confidence": 85, "citations": [...], "safe_steps": ["<max 5 steps, under 20 words each>"]}.'
                        ),
                    }
                ]
                retry_resp, retry_model = self._chat(retry_msgs, tools=None, preferred_model=trace["model"])
                trace["model"] = retry_model
                raw_retry = retry_resp.choices[0].message.content or ""
                data = _extract_json(raw_retry) or _recover_partial_json(raw_retry) or _recover_partial_json(raw)

            if data is None:
                looks_like_json = "{" in raw or '"reply"' in raw
                clean_fallback = (
                    "The council completed guardrail and twin checks, though the summary text could not be finalized cleanly."
                    if looks_like_json or not raw.strip()
                    else raw.strip()
                )
                data = {"reply": clean_fallback, "verdict": "INFO", "citations": [], "safe_steps": []}
        except Exception as exc:
            logger.warning("Agent run failed (bank=%s): %s", active_bank, exc)
            trace["errors"].append(str(exc))
            trace["timing"]["total_ms"] = round((time.perf_counter() - t_start) * 1000)
            return self._finish(
                history_key,
                active_bank,
                memory_on,
                message,
                {"reply": f"Agent error: {exc}", "verdict": "INFO"},
                trace,
                graph_analysis,
            )

        trace["timing"]["total_ms"] = round((time.perf_counter() - t_start) * 1000)
        result = self._finish(history_key, active_bank, memory_on, message, data, trace, graph_analysis)
        logger.info(
            "review bank=%s model=%s verdict=%s confidence=%s citations=%s total_ms=%s",
            active_bank,
            trace["model"],
            result["verdict"],
            result["confidence"],
            result["grounded_citations"],
            trace["timing"]["total_ms"],
        )
        return result

    def _run_tool(
        self,
        call: Any,
        trace: dict[str, Any],
        recall_cache: dict[str, list[dict[str, Any]]],
        bank_id: str | None = None,
    ) -> str:
        try:
            args = json.loads(call.function.arguments or "{}")
            if not isinstance(args, dict):
                return "Error: tool arguments must be a JSON object."
        except Exception:
            return "Error: tool arguments were not valid JSON. Retry with valid JSON."

        name = call.function.name
        try:
            if name == "recall_incidents":
                query = str(args.get("query", "")).strip()
                if not query:
                    return "Error: query must be a non-empty string."
                hits = self._recall_once(query, trace, recall_cache, bank_id=bank_id)
                return _format_hits(hits, "No relevant memories.")

            if name == "record_outcome":
                summary = str(args.get("summary", "")).strip()
                outcome = str(args.get("outcome", "info")).strip()
                if not summary:
                    return "Error: summary must be non-empty."
                text = f"[engineer-reported, {outcome}] {summary}"
                self.memory.retain(
                    text,
                    context="outcome reported during chat",
                    tags=["outcome"],
                    bank_id=bank_id,
                )
                trace["retained"].append(text)
                return "Stored in Hindsight."
        except Exception as exc:
            trace["errors"].append(f"{name} failed: {exc}")
            return f"Error: {exc}"

        return f"Error: unknown tool '{name}'."

    def _finish(
        self,
        history_key: str,
        active_bank: str,
        memory_on: bool,
        message: str,
        data: dict[str, Any],
        trace: dict[str, Any],
        graph_analysis: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate verdict, ground citations, run council/twin/policies, and log prediction."""
        recalled_hits = [hit for r in trace["recalls"] for hit in r["results"]]
        recalled_ids = {incident_id for hit in recalled_hits for incident_id in hit["incident_ids"]}

        verdict = str(data.get("verdict", "INFO")).upper()
        data["verdict"] = verdict if verdict in VALID_VERDICTS else "INFO"

        recalled_corpus = " ".join(" ".join((h.get("text") or "").lower().split()) for h in recalled_hits)
        cited: list[str] = []
        for raw_c in data.get("citations", []):
            if not isinstance(raw_c, str):
                continue
            item = raw_c.strip()
            if not item:
                continue
            extracted_ids = ID_RE.findall(item)
            if extracted_ids:
                cited.extend(extracted_ids)
                continue
            norm_item = " ".join(item.lower().split()).rstrip(".")
            matched_hit_ids = [
                rec_id
                for hit in recalled_hits
                if norm_item and norm_item in " ".join((hit.get("text") or "").lower().split())
                for rec_id in (hit.get("incident_ids") or [])
            ]
            if matched_hit_ids:
                cited.extend(matched_hit_ids)
            elif norm_item and norm_item in recalled_corpus:
                continue
            else:
                cited.append(item)

        steps = data.get("safe_steps")
        cleaned_steps = [_fix_schedule_phrasing(str(s)) for s in steps] if isinstance(steps, list) else []
        cleaned_reply = _fix_schedule_phrasing(str(data.get("reply") or ""))

        # Drop unrequested Friday/CHG-0931 deployment-window filler unless user asked about Friday/evening.
        msg_lower = (message or "").lower()
        asked_window = any(w in msg_lower for w in ("friday", "15:00", "17:00", "evening", "weekend"))
        if not asked_window:
            cleaned_steps = [
                s for s in cleaned_steps
                if "friday" not in s.lower() and "15:00" not in s.lower() and "CHG-0931" not in s
            ]
            cleaned_reply = re.sub(
                r"[^.]*(?:friday|15:00\s*utc|chg-0931)[^.]*\.",
                "",
                cleaned_reply,
                flags=re.I,
            ).strip()
        data["reply"] = cleaned_reply

        # Align citations honestly with every record ID mentioned anywhere in the reply or steps.
        combined_text = cleaned_reply + " " + " ".join(cleaned_steps)
        for inline_id in ID_RE.findall(combined_text):
            if inline_id not in cited:
                cited.append(inline_id)

        uses_sync_window = any(k in combined_text.lower() for k in ("inventory-sync", "01:30", "02:40"))
        if memory_on and "COUP-019" in recalled_ids and uses_sync_window and "COUP-019" not in cited:
            cited.append("COUP-019")

        data["citations"] = list(dict.fromkeys(cited))
        data["grounded_citations"] = [c for c in data["citations"] if c in recalled_ids]
        data["ungrounded_citations"] = [c for c in data["citations"] if c not in recalled_ids]
        data["safe_steps"] = cleaned_steps

        try:
            data["confidence"] = max(0, min(100, int(data.get("confidence", 0))))
        except Exception:
            data["confidence"] = 0

        if data["ungrounded_citations"]:
            data["confidence"] = min(data["confidence"], 40)

        twin = (
            simulate_deployment(message, graph_analysis, recalled_hits)
            if memory_on
            else {
                "is_simulated": True,
                "label": "STATELESS BASELINE (Digital Twin disabled when Memory is OFF)",
                "risk_level": "UNKNOWN",
                "baseline_metrics": {"p99_latency_ms": 220, "error_rate_pct": 0.2, "saturation_pct": 38},
                "projected_metrics": {"p99_latency_ms": 220, "error_rate_pct": 0.2, "saturation_pct": 38},
                "affected_services": [],
                "failure_modes": [],
                "recovery_scenarios": [],
            }
        )
        council = build_council_report(
            message=message,
            memory_on=memory_on,
            recalled_hits=recalled_hits,
            graph_analysis=graph_analysis,
            twin=twin,
            llm_data=data,
        )
        data["verdict"] = council["final_verdict"]
        conf_info = council["confidence"]
        data["confidence"] = conf_info["score"]
        data["confidence_label"] = conf_info["label"]
        data["confidence_formula"] = conf_info["formula"]
        data["confidence_breakdown"] = conf_info["breakdown"]
        if not data["safe_steps"] and council["safe_steps"]:
            data["safe_steps"] = council["safe_steps"]

        pred_id = self.learning.record_prediction(
            bank_id=active_bank,
            message=message,
            verdict=data["verdict"],
            confidence=data["confidence"],
            twin=twin,
            grounded_citations=data["grounded_citations"],
        )

        data["prediction_id"] = pred_id
        data["council"] = council["agents"]
        data["policies"] = council["policies"]
        data["requires_human_approval"] = council["requires_human_approval"]
        data["dependency_graph"] = graph_analysis
        data["digital_twin"] = twin
        data["voice_briefing"] = build_voice_briefing(data)

        updated = self.history.get(history_key, []) + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": str(data.get("reply", ""))},
        ]
        self.history[history_key] = updated[-MAX_HISTORY_MESSAGES:]
        data["trace"] = trace
        return data
