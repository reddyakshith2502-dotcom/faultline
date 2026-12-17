"""Band AI remote agent runner for FaultLine (Hindsight + Groq)."""
from __future__ import annotations

import asyncio
import os
import pathlib
import re
import time
from typing import Any

from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).parent
load_dotenv(ROOT / ".env")

from band import Agent, Emit, PlatformMessage  # noqa: E402
from band.core.protocols import AgentToolsProtocol, send_event_safe  # noqa: E402
from band.core.simple_adapter import SimpleAdapter  # noqa: E402

from faultline.agent import FaultLineAgent  # noqa: E402
from faultline.memory import Memory  # noqa: E402
from scripts.seed import seed  # noqa: E402

MENTION_RE = re.compile(r"^@\S+\s*")

HELP_TEXT = (
    "**FaultLine Commands:**\n"
    "- Describe any deployment, hotfix, or incident to review it with Hindsight memory.\n"
    "- `/seed` — Load the 14 historical incident, change, coupling, and runbook records.\n"
    "- `/reset` — Switch to a fresh empty Hindsight bank (cold baseline).\n"
    "- `/cold <prompt>` — Run a review with Hindsight memory disabled for side-by-side contrast."
)


def _format_reply(data: dict[str, Any]) -> str:
    """Render FaultLine 2.0 council verdict, digital twin summary, and citations for Band rooms."""
    verdict = data.get("verdict", "INFO")
    confidence = data.get("confidence", 0)
    grounded = data.get("grounded_citations", [])
    ungrounded = data.get("ungrounded_citations", [])
    trace = data.get("trace") or {}
    timing = trace.get("timing") or {}

    header = f"**[{verdict}]** (Confidence: {confidence}%)"
    if grounded:
        header += f" · Grounded in: {', '.join(grounded)}"

    lines = [header, "", (data.get("reply") or "").strip()]

    twin = data.get("digital_twin") or {}
    if twin:
        proj = twin.get("projected_metrics") or {}
        lines.extend([
            "",
            f"**Digital Twin (Simulated {twin.get('risk_level', 'LOW')} Risk):** "
            f"p99 ~{proj.get('p99_latency_ms', 0)} ms · errors ~{proj.get('error_rate_pct', 0)}% · "
            f"saturation ~{proj.get('saturation_pct', 0)}%",
        ])

    dep = data.get("dependency_graph") or {}
    indirect = dep.get("indirect_services") or []
    if indirect:
        lines.append(f"**Indirect Blast Radius:** {', '.join(indirect[:5])}")

    council = data.get("council") or []
    if council:
        lines.extend(["", "**5-Agent Council:**"])
        lines.extend(f"- **{a['name']}** (`{a['stance']}`): {a['summary']}" for a in council)

    steps = data.get("safe_steps") or []
    if steps:
        lines.extend(["", "**Recommended safe sequence:**"])
        lines.extend(f"{i}. {step}" for i, step in enumerate(steps, 1))

    if ungrounded:
        lines.extend([
            "",
            f"_Note: Ignored ungrounded citations ({', '.join(ungrounded)}); confidence capped._",
        ])

    retained = trace.get("retained") or []
    if retained:
        lines.extend(["", f"_Retained {len(retained)} new outcome(s) to Hindsight._"])

    if timing.get("total_ms"):
        lines.extend([
            "",
            f"_Model: `{trace.get('model', '')}` · Recall: {timing.get('recall_ms', 0)} ms · Total: {timing['total_ms']} ms_",
        ])

    return "\n".join(lines).strip()


def _resolve_mentions(msg: PlatformMessage, tools: AgentToolsProtocol) -> list[Any]:
    if msg.sender_id:
        return [{"id": msg.sender_id, "handle": msg.sender_name or ""}]
    return [p["id"] for p in tools.participants[:1] if isinstance(p, dict) and p.get("id")]


class FaultLineBandAdapter(SimpleAdapter[list[dict[str, Any]]]):
    """Bridges Band AI room messages into FaultLineAgent + Hindsight memory."""

    SUPPORTED_EMIT = frozenset({Emit.TOOL_CALLS, Emit.THOUGHTS})

    def __init__(self, memory: Memory, agent: FaultLineAgent):
        super().__init__()
        self.memory = memory
        self.base_bank = memory.bank_id
        self.agent = agent

    async def on_started(self, agent_name: str, agent_description: str) -> None:
        await super().on_started(agent_name, agent_description)
        print(f"FaultLine connected to Band AI as '{agent_name}' (bank: {self.memory.bank_id})")

    async def on_message(
        self,
        msg: PlatformMessage,
        tools: AgentToolsProtocol,
        history: list[dict[str, Any]],
        participants_msg: str | None,
        contacts_msg: str | None,
        *,
        is_session_bootstrap: bool,
        room_id: str,
    ) -> None:
        del history, participants_msg, contacts_msg, is_session_bootstrap
        text = MENTION_RE.sub("", (msg.content or "").strip()).strip()
        mention = _resolve_mentions(msg, tools)

        if not text or text.lower() in {"/help", "help"}:
            await tools.send_message(HELP_TEXT, mentions=mention)
            return

        if text.lower() == "/seed":
            try:
                count = await asyncio.to_thread(seed, self.memory)
                await tools.send_message(
                    f"Retained {count} incident, change, coupling, and runbook records into Hindsight bank `{self.memory.bank_id}`.",
                    mentions=mention,
                )
            except Exception as exc:
                await tools.send_message(f"Seeding failed: {exc}", mentions=mention)
            return

        if text.lower() == "/reset":
            self.memory.bank_id = f"{self.base_bank}-{int(time.time())}"
            await asyncio.to_thread(self.memory.ensure_bank)
            self.agent.history.clear()
            await tools.send_message(
                f"Switched to fresh empty Hindsight bank `{self.memory.bank_id}`. Memory is now cold.",
                mentions=mention,
            )
            return

        memory_on = True
        if text.lower().startswith("/cold "):
            memory_on = False
            text = text[6:].strip()

        await send_event_safe(
            tools,
            f"Checking Hindsight bank `{self.memory.bank_id}` (memory_on={memory_on})...",
            "thought",
        )

        try:
            result = await asyncio.to_thread(self.agent.run, room_id, text, memory_on)
            for rec in (result.get("trace") or {}).get("recalls") or []:
                await send_event_safe(
                    tools,
                    f"Hindsight recall `{rec.get('query', '')}` -> {len(rec.get('results', []))} hit(s)",
                    "tool_result",
                )
            await tools.send_message(_format_reply(result), mentions=mention)
        except Exception as exc:
            await tools.send_message(f"FaultLine error: {exc}", mentions=mention)


async def main() -> None:
    agent_id = os.environ.get("BAND_AGENT_ID", "").strip()
    api_key = os.environ.get("BAND_API_KEY", "").strip()
    if not agent_id or not api_key:
        raise SystemExit("Set BAND_AGENT_ID and BAND_API_KEY in .env before running band_agent.py")

    memory = Memory()
    await asyncio.to_thread(memory.ensure_bank)
    faultline_agent = FaultLineAgent(memory)

    adapter = FaultLineBandAdapter(memory, faultline_agent)
    band_agent = Agent.create(
        adapter=adapter,
        agent_id=agent_id,
        api_key=api_key,
        ws_url=os.getenv("BAND_WS_URL") or None,
        rest_url=os.getenv("BAND_REST_URL") or None,
    )
    await band_agent.run()


if __name__ == "__main__":
    asyncio.run(main())
