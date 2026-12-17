"""Thin, resilient wrapper around the Hindsight client for FaultLine."""
from __future__ import annotations

import os
import re
from typing import Any

from hindsight_client import Hindsight

ID_RE = re.compile(r"\b(?:INC|CHG|COUP|RB)-\d+\b")

BANK_MISSION = (
    "I am a principal reliability engineer. I remember production incidents, "
    "risky shortcuts and what they broke, hidden service couplings, and which "
    "runbook steps actually worked. I challenge risky changes using that history."
)


class Memory:
    """Manages Hindsight bank lifecycle, memory retention, and semantic recall."""

    def __init__(self, client: Any | None = None, bank_id: str | None = None):
        if client is not None:
            self.client = client
        else:
            kwargs: dict[str, Any] = {
                "base_url": os.getenv("HINDSIGHT_URL", "http://localhost:8888"),
            }
            api_key = os.getenv("HINDSIGHT_API_KEY", "").strip()
            if api_key:
                kwargs["api_key"] = api_key
            self.client = Hindsight(**kwargs)

        self.bank_id = bank_id or os.getenv("HINDSIGHT_BANK_ID", "faultline")

    def ensure_bank(self) -> None:
        """Create or update the Hindsight memory bank with graceful signature fallbacks."""
        attempts = (
            {"bank_id": self.bank_id, "name": "FaultLine", "reflect_mission": BANK_MISSION, "retain_mission": BANK_MISSION},
            {"bank_id": self.bank_id, "name": "FaultLine", "mission": BANK_MISSION},
            {"bank_id": self.bank_id, "name": "FaultLine"},
        )
        for kwargs in attempts:
            try:
                self.client.create_bank(**kwargs)
                return
            except TypeError:
                continue
            except Exception:
                # Bank likely already exists or the server is temporarily unreachable.
                return

    def retain(
        self,
        content: str,
        context: str = "",
        document_id: str | None = None,
        tags: list[str] | None = None,
    ) -> Any:
        """Store a single operational memory item in Hindsight."""
        kwargs: dict[str, Any] = {"bank_id": self.bank_id, "content": content}
        if context:
            kwargs["context"] = context
        if document_id:
            kwargs["document_id"] = document_id
        if tags:
            kwargs["tags"] = tags

        try:
            return self.client.retain(**kwargs)
        except TypeError:
            # Older client versions only accept bank_id and content.
            return self.client.retain(bank_id=self.bank_id, content=content)

    def retain_batch(self, items: list[dict[str, Any]]) -> int:
        """Store multiple memory items in one batch request, falling back to single retains."""
        if not items:
            return 0

        if hasattr(self.client, "retain_batch"):
            try:
                self.client.retain_batch(bank_id=self.bank_id, items=items)
                return len(items)
            except TypeError:
                pass

        for item in items:
            self.retain(
                content=item["content"],
                context=item.get("context", ""),
                document_id=item.get("document_id"),
                tags=item.get("tags"),
            )
        return len(items)

    def recall(self, query: str, max_tokens: int = 2048) -> list[dict[str, Any]]:
        """Query Hindsight for relevant past incidents, changes, couplings, and runbooks."""
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        try:
            res = self.client.recall(bank_id=self.bank_id, query=clean_query, max_tokens=max_tokens)
        except TypeError:
            res = self.client.recall(bank_id=self.bank_id, query=clean_query)

        out: list[dict[str, Any]] = []
        for record in getattr(res, "results", []) or []:
            text = getattr(record, "text", "") or ""
            doc_id = getattr(record, "document_id", "") or ""
            ids = ID_RE.findall(text) or ID_RE.findall(doc_id)
            out.append(
                {
                    "text": text,
                    "type": getattr(record, "type", None),
                    "context": getattr(record, "context", None),
                    "incident_ids": sorted(set(ids)),
                }
            )
        return out
