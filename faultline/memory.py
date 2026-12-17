"""Thin wrapper around the Hindsight client: retain / recall for FaultLine."""
import os
import re
from hindsight_client import Hindsight

ID_RE = re.compile(r"\b(?:INC|CHG|COUP|RB)-\d+\b")


class Memory:
    def __init__(self):
        kwargs = {"base_url": os.getenv("HINDSIGHT_URL", "http://localhost:8888")}
        if os.getenv("HINDSIGHT_API_KEY"):
            kwargs["api_key"] = os.environ["HINDSIGHT_API_KEY"]
        self.client = Hindsight(**kwargs)
        self.bank_id = os.getenv("HINDSIGHT_BANK_ID", "faultline")

    def ensure_bank(self):
        try:
            self.client.create_bank(
                bank_id=self.bank_id,
                name="FaultLine",
                mission=(
                    "I am a principal reliability engineer. I remember production incidents, "
                    "risky shortcuts and what they broke, hidden service couplings, and which "
                    "runbook steps actually worked. I challenge risky changes using that history."
                ),
            )
        except Exception:
            # Bank probably exists already (or this server version has no mission arg).
            try:
                self.client.create_bank(bank_id=self.bank_id, name="FaultLine")
            except Exception:
                pass

    def retain(self, content: str, context: str = "", document_id: str | None = None, tags=None):
        kwargs = {"bank_id": self.bank_id, "content": content}
        if context:
            kwargs["context"] = context
        if document_id:
            kwargs["document_id"] = document_id
        if tags:
            kwargs["tags"] = tags
        try:
            return self.client.retain(**kwargs)
        except TypeError:
            # Older client without some optional kwargs.
            return self.client.retain(bank_id=self.bank_id, content=content)

    def recall(self, query: str, max_tokens: int = 2048) -> list[dict]:
        try:
            res = self.client.recall(bank_id=self.bank_id, query=query, max_tokens=max_tokens)
        except TypeError:
            res = self.client.recall(bank_id=self.bank_id, query=query)
        out = []
        for r in getattr(res, "results", []) or []:
            text = getattr(r, "text", "") or ""
            ids = ID_RE.findall(text) or ID_RE.findall(getattr(r, "document_id", "") or "")
            out.append(
                {
                    "text": text,
                    "type": getattr(r, "type", None),
                    "context": getattr(r, "context", None),
                    "incident_ids": sorted(set(ids)),
                }
            )
        return out
