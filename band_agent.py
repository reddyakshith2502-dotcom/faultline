"""Band AI remote agent runner for FaultLine (Hindsight + Groq)."""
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


def _format_reply(data: dict) -> str:
    """Render FaultLine's structured verdict and grounded citations for Band rooms."""
    verdict = data.get("verdict", "INFO")
    confidence = data.get("confidence", 0)
    grounded = data.get("grounded_citations", [])
    ungrounded = data.get("ungrounded_citations", [])

    header = f"**[{verdict}]** (Confidence: {confidence}%)"
    if grounded:
        header += f" · Grounded in: {', '.join(grounded)}"

    lines = [header, "", data.get("reply", "").strip()]

    steps = data.get("safe_steps") or []
    if steps:
        lines.append("")
        lines.append("**Recommended safe sequence:**")
        lines.extend(f"{i}. {step}" for i, step in enumerate(steps, 1))

    if ungrounded:
        lines.append("")
        lines.append(
            f"_Note: Ignored ungrounded citations ({', '.join(ungrounded)}); confidence capped._"
        )

    retained = (data.get("trace") or {}).get("retained") or []
    if retained:
        lines.append("")
        lines.append(f"_Retained {len(retained)} new outcome(s) to Hindsight._")

    return "\n".join(lines).strip()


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
        if msg.sender_id:
            mention: list[Any] = [{"id": msg.sender_id, "handle": msg.sender_name or ""}]
        else:
            mention = [p["id"] for p in tools.participants[:1] if isinstance(p, dict) and p.get("id")]

        if not text:
            await tools.send_message(
                "Describe a deployment, hotfix, or incident to review (or run `/seed`, `/reset`, `/cold <prompt>`).",
                mentions=mention,
            )
            return

        if text.lower() == "/seed":
            try:
                count = await asyncio.to_thread(seed, self.memory)
                await tools.send_message(
                    f"Retained {count} incident, change, coupling, and runbook records into Hindsight bank `{self.memory.bank_id}`.",
                    mentions=mention,
                )
            except Exception as e:
                await tools.send_message(f"Seeding failed: {e}", mentions=mention)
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
        except Exception as e:
            await tools.send_message(f"FaultLine error: {e}", mentions=mention)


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
