"""FaultLine agent: Groq function calling on top of Hindsight memory."""
import json
import os
import re

from groq import Groq

from .memory import Memory

SYSTEM_MEMORY = """You are FaultLine, a principal reliability engineer with perfect memory of this
organisation's production history. Engineers bring you proposed changes and live incidents.

Rules:
- Be adversarial but constructive. If a proposed change resembles something in the recalled history that
  caused an incident or rollback, say BLOCK and cite the exact record ID (e.g. INC-2041).
- Only cite record IDs that appear in the recalled memories. Never invent incidents, numbers or IDs.
- If memory has nothing relevant, say so plainly and give a conservative general answer (verdict WARN or APPROVE).
- Prefer remediation steps with the best historical success rate over textbook order.
- Use recall_incidents for extra searches (different services, symptoms, or couplings).
- When the engineer tells you how a change or incident ended, call record_outcome.
- Only call the provided tools (recall_incidents, record_outcome). When giving your final answer, reply in plain text with ONLY a JSON object (never call a "json" tool):
{"reply": "<short, direct answer for the engineer>",
 "verdict": "BLOCK" | "WARN" | "APPROVE" | "INFO",
 "confidence": <0-100 integer, how strongly recalled history supports the verdict>,
 "citations": ["INC-2041", ...],
 "safe_steps": ["step 1", "step 2", ...]}"""

SYSTEM_COLD = """You are a helpful DevOps assistant. Review the proposed change or incident and give
general best-practice advice. You have no knowledge of this organisation's history.
Respond with ONLY a JSON object:
{"reply": "<answer>", "verdict": "APPROVE" | "WARN" | "INFO", "confidence": <0-100>, "citations": [], "safe_steps": []}"""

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


def _extract_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


class FaultLineAgent:
    def __init__(self, memory: Memory):
        self.memory = memory
        self._llm: Groq | None = None
        self.models = [
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            os.getenv("GROQ_FALLBACK_MODEL", "qwen/qwen3.8-27b"),
            "openai/gpt-oss-20b",
        ]
        self.history: dict[str, list[dict]] = {}

    def _get_llm(self) -> Groq:
        if self._llm is None:
            api_key = os.getenv("GROQ_API_KEY", "").strip()
            if not api_key:
                raise RuntimeError("GROQ_API_KEY is not set in .env")
            self._llm = Groq(api_key=api_key)
        return self._llm

    # --- LLM call with retries + model fallback (Groq tool calls can fail validation) ---
    def _chat(self, messages, tools=None, preferred_model: str | None = None):
        llm = self._get_llm()
        last_err = None
        order = self.models
        if preferred_model:
            order = [preferred_model] + [m for m in self.models if m != preferred_model]
        for model in order:
            use_tools = tools
            for _attempt in range(2):
                try:
                    kwargs = {"model": model, "messages": messages, "temperature": 0.2}
                    if use_tools:
                        kwargs.update(tools=use_tools, tool_choice="auto")
                    return llm.chat.completions.create(**kwargs), model
                except Exception as e:  # tool_use_failed, rate limit, malformed call...
                    last_err = e
                    # If the model tried to emit its final JSON via a fake 'json' tool, retry without tools.
                    if use_tools and "tool_use_failed" in str(e):
                        use_tools = None
        raise RuntimeError(f"LLM unavailable: {last_err}")

    def run(self, session_id: str, message: str, memory_on: bool = True, model: str | None = None) -> dict:
        trace = {"recalls": [], "retained": [], "memory_on": memory_on, "model": model or self.models[0], "errors": []}
        hist = self.history.setdefault(session_id, [])
        messages = [{"role": "system", "content": SYSTEM_MEMORY if memory_on else SYSTEM_COLD}]
        messages += hist[-6:]

        if memory_on:
            # Always recall first, so the answer never depends on the model choosing to call a tool.
            try:
                hits = self.memory.recall(message)
                trace["recalls"].append({"query": message, "results": hits})
                block = "\n".join(f"- {h['text']}" for h in hits) or "(no relevant memories)"
                messages.append({"role": "system", "content": f"Hindsight recalled these memories:\n{block}"})
            except Exception as e:
                trace["errors"].append(f"Hindsight recall failed: {e}")
        messages.append({"role": "user", "content": message})

        try:
            tools = TOOLS if memory_on else None
            for _ in range(4):  # bounded tool loop
                resp, used_model = self._chat(messages, tools, preferred_model=model)
                trace["model"] = used_model
                msg = resp.choices[0].message
                if not getattr(msg, "tool_calls", None):
                    break
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {"id": c.id, "type": "function",
                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                            for c in msg.tool_calls
                        ],
                    }
                )
                for call in msg.tool_calls:
                    messages.append(
                        {"role": "tool", "tool_call_id": call.id, "content": self._run_tool(call, trace)}
                    )
            else:
                resp, used_model = self._chat(messages, preferred_model=model)  # force a final answer
                trace["model"] = used_model
                msg = resp.choices[0].message
            raw = msg.content or ""
        except Exception as e:
            trace["errors"].append(str(e))
            return self._finish(session_id, message, {"reply": f"Agent error: {e}", "verdict": "INFO"}, trace)

        data = _extract_json(raw) or {"reply": raw.strip() or "No answer produced.", "verdict": "INFO"}
        return self._finish(session_id, message, data, trace)

    def _run_tool(self, call, trace) -> str:
        try:
            args = json.loads(call.function.arguments or "{}")
        except Exception:
            return "Error: tool arguments were not valid JSON. Retry with valid JSON."
        try:
            if call.function.name == "recall_incidents":
                hits = self.memory.recall(args.get("query", ""))
                trace["recalls"].append({"query": args.get("query", ""), "results": hits})
                return "\n".join(f"- {h['text']}" for h in hits) or "No relevant memories."
            if call.function.name == "record_outcome":
                text = f"[engineer-reported, {args.get('outcome')}] {args.get('summary')}"
                self.memory.retain(text, context="outcome reported during chat", tags=["outcome"])
                trace["retained"].append(text)
                return "Stored in Hindsight."
        except Exception as e:
            trace["errors"].append(f"{call.function.name} failed: {e}")
            return f"Error: {e}"
        return "Error: unknown tool."

    def _finish(self, session_id, message, data, trace) -> dict:
        recalled_ids = {i for r in trace["recalls"] for h in r["results"] for i in h["incident_ids"]}
        cited = [c for c in data.get("citations", []) if isinstance(c, str)]
        data["citations"] = cited
        data["grounded_citations"] = [c for c in cited if c in recalled_ids]
        data["ungrounded_citations"] = [c for c in cited if c not in recalled_ids]
        data.setdefault("safe_steps", [])
        try:
            data["confidence"] = max(0, min(100, int(data.get("confidence", 0))))
        except Exception:
            data["confidence"] = 0
        if data["ungrounded_citations"]:  # never let the UI present an invented record as memory
            data["confidence"] = min(data["confidence"], 40)
        self.history[session_id] = self.history.get(session_id, []) + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": data.get("reply", "")},
        ]
        data["trace"] = trace
        return data
