"""Thin, thread-safe wrapper around the Hindsight client for FaultLine."""
from __future__ import annotations

import logging
import os
import re
from typing import Any

from hindsight_client import Hindsight

logger = logging.getLogger("faultline.memory")

ID_RE = re.compile(r"\b(?:INC|CHG|COUP|RB)-\d+\b")

# Generic DevOps boilerplate words excluded when testing domain relevance of Hindsight hits.
_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "onto", "after", "before",
        "until", "above", "below", "over", "under", "right", "just", "then", "also", "only",
        "deploy", "deployment", "deploys", "release", "rollout", "plan", "planned", "ship",
        "shipping", "hotfix", "change", "changes", "update", "updated", "create", "increase",
        "raise", "skip", "skipped", "service", "services", "server", "production", "prod",
        "prod-env", "staging", "brand", "brand-new", "new", "using", "check", "risk",
        "metrics", "monitor", "monitoring", "enabled", "healthcheck", "ready", "readyz",
        "status", "traffic", "current", "first", "second", "step", "minutes", "minute",
        "hour", "hours", "percent", "worker", "containers", "container", "version",
    }
)


def _domain_tokens(text: str) -> set[str]:
    """Extract meaningful technical, service, and operation tokens (minus boilerplate)."""
    tokens = set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+|[a-z]{3,}", (text or "").lower()))
    expanded: set[str] = set()
    for tok in tokens:
        if tok in _STOP_WORDS:
            continue
        expanded.add(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if len(part) >= 3 and part not in _STOP_WORDS:
                    expanded.add(part)
    return expanded


def _core_fact_key(text: str) -> str:
    """Normalize a Hindsight fact into its canonical sentence stem for duplicate removal."""
    norm = " ".join((text or "").lower().split())
    stem = norm.split(" | ")[0].strip()
    stem = re.sub(
        r"\s+on\s+(?:\d{4}-\d{2}-\d{2}|(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s*\d{4})\.?$",
        "",
        stem,
    )
    return stem.rstrip(".").strip()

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

    def _target(self, bank_id: str | None) -> str:
        return (bank_id or self.bank_id).strip() or self.bank_id

    def ensure_bank(self, bank_id: str | None = None) -> str:
        """Create or update the Hindsight memory bank with graceful signature fallbacks."""
        target = self._target(bank_id)
        attempts = (
            {"bank_id": target, "name": "FaultLine", "reflect_mission": BANK_MISSION, "retain_mission": BANK_MISSION},
            {"bank_id": target, "name": "FaultLine", "mission": BANK_MISSION},
            {"bank_id": target, "name": "FaultLine"},
        )
        for kwargs in attempts:
            try:
                self.client.create_bank(**kwargs)
                return target
            except TypeError:
                continue
            except Exception as exc:
                logger.debug("ensure_bank skipped for %s: %s", target, exc)
                return target
        return target

    def retain(
        self,
        content: str,
        context: str = "",
        document_id: str | None = None,
        tags: list[str] | None = None,
        bank_id: str | None = None,
    ) -> Any:
        """Store a single operational memory item in Hindsight."""
        target = self._target(bank_id)
        kwargs: dict[str, Any] = {"bank_id": target, "content": content}
        if context:
            kwargs["context"] = context
        if document_id:
            kwargs["document_id"] = document_id
        if tags:
            kwargs["tags"] = tags

        try:
            return self.client.retain(**kwargs)
        except TypeError:
            return self.client.retain(bank_id=target, content=content)

    def retain_batch(self, items: list[dict[str, Any]], bank_id: str | None = None) -> int:
        """Store multiple memory items in one batch request, falling back to single retains."""
        if not items:
            return 0

        target = self._target(bank_id)
        if hasattr(self.client, "retain_batch"):
            try:
                self.client.retain_batch(bank_id=target, items=items)
                return len(items)
            except TypeError:
                pass

        for item in items:
            self.retain(
                content=item["content"],
                context=item.get("context", ""),
                document_id=item.get("document_id"),
                tags=item.get("tags"),
                bank_id=target,
            )
        return len(items)

    def list_document_ids(self, bank_id: str | None = None) -> set[str]:
        """Return the set of stored document IDs in Hindsight when supported."""
        target = self._target(bank_id)
        if not hasattr(self.client, "list_documents"):
            return set()
        try:
            res = self.client.list_documents(bank_id=target, limit=200)
            return {
                str(getattr(item, "id", "")).strip()
                for item in (getattr(res, "items", []) or [])
                if getattr(item, "id", None)
            }
        except Exception as exc:
            logger.debug("list_document_ids failed for %s: %s", target, exc)
            return set()

    def counts(self, bank_id: str | None = None) -> dict[str, int]:
        """Query live record (document) and extracted fact (memory) counts from Hindsight."""
        target = self._target(bank_id)
        records = 0
        facts = 0
        if hasattr(self.client, "list_documents"):
            try:
                docs = self.client.list_documents(bank_id=target, limit=1)
                total = getattr(docs, "total", None)
                records = int(total) if total is not None else len(getattr(docs, "items", []) or [])
            except Exception as exc:
                logger.debug("counts list_documents failed for %s: %s", target, exc)
        if hasattr(self.client, "list_memories"):
            try:
                mems = self.client.list_memories(bank_id=target, limit=1)
                total = getattr(mems, "total", None)
                facts = int(total) if total is not None else len(getattr(mems, "items", []) or [])
            except Exception as exc:
                logger.debug("counts list_memories failed for %s: %s", target, exc)
        return {"records": records, "facts": facts}

    def clear_and_recreate(self, bank_id: str | None = None) -> str:
        """Delete a bank if supported and recreate a clean empty bank."""
        target = self._target(bank_id)
        if hasattr(self.client, "delete_bank"):
            try:
                self.client.delete_bank(bank_id=target)
            except Exception as exc:
                logger.debug("delete_bank skipped for %s: %s", target, exc)
        return self.ensure_bank(bank_id=target)

    def recall(self, query: str, max_tokens: int = 1400, bank_id: str | None = None) -> list[dict[str, Any]]:
        """Query Hindsight for relevant past incidents, changes, couplings, and runbooks."""
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        target = self._target(bank_id)
        try:
            res = self.client.recall(bank_id=target, query=clean_query, max_tokens=max_tokens)
        except TypeError:
            res = self.client.recall(bank_id=target, query=clean_query)

        kept: list[dict[str, Any]] = []
        kept_stems: list[str] = []
        q_tokens = _domain_tokens(clean_query)
        has_any_scores = any(getattr(r, "scores", None) is not None for r in (getattr(res, "results", []) or []))

        raw_map = {id(r): r for r in (getattr(res, "results", []) or [])}
        scored_entries: list[tuple[float, dict[str, Any]]] = []
        for record in getattr(res, "results", []) or []:
            text = getattr(record, "text", "") or ""
            stem = _core_fact_key(text)
            if not stem:
                continue
            doc_id = getattr(record, "document_id", "") or ""
            ids = sorted(set(ID_RE.findall(text) or ID_RE.findall(doc_id)))
            scores = getattr(record, "scores", None)
            kw_score = float(getattr(scores, "keyword", 0.0) or 0.0) if scores is not None else 0.0
            sem_score = float(getattr(scores, "semantic", 0.0) or 0.0) if scores is not None else 0.0
            hit_tokens = _domain_tokens(text + " " + (getattr(record, "context", "") or ""))
            overlap = q_tokens & hit_tokens

            # Filter out noise when real Hindsight scores are present (e.g., novel/unseen services).
            if has_any_scores:
                strong_kw = kw_score >= 4.0
                strong_sem_and_overlap = bool(overlap) and (sem_score >= 0.62 or kw_score >= 2.2)
                if not (strong_kw or strong_sem_and_overlap):
                    continue

            relevance = "direct" if (len(overlap) >= 2 or kw_score >= 6.0) else "related"
            rel_rank = (len(overlap) * 4.0) + kw_score + (sem_score * 5.0)
            scored_entries.append(
                (
                    rel_rank,
                    {
                        "text": text,
                        "type": getattr(record, "type", None),
                        "context": getattr(record, "context", None),
                        "incident_ids": ids,
                        "relevance": relevance,
                        "_stem": stem,
                    },
                )
            )

        # Put higher-relevance, ID-tagged world facts first so duplicates collapse cleanly into the ID card.
        scored_entries.sort(key=lambda pair: (bool(pair[1]["incident_ids"]), pair[0], len(pair[1]["text"])), reverse=True)
        for _rank, entry in scored_entries:
            stem = entry.pop("_stem")
            is_dup = any(
                stem == s or (len(stem) >= 32 and len(s) >= 32 and (s.startswith(stem) or stem.startswith(s)))
                for s in kept_stems
            )
            if is_dup:
                continue
            kept_stems.append(stem)
            kept.append(entry)
            if len(kept) >= 12:
                break
        return kept
