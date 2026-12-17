"""Optional Microsoft Azure AI Foundry, AI Search, and Cosmos DB adapters.

FaultLine 2.0 runs out-of-the-box in Hybrid Mode (Groq + Hindsight + local Twin/Graph)
and automatically surfaces Azure integration readiness when Azure environment variables
are configured. No Azure secrets are required for local or Vercel execution.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AzureReadiness:
    """Reports which Azure services are configured vs. running via Hybrid fallback."""

    foundry_configured: bool
    search_configured: bool
    cosmos_configured: bool
    monitor_configured: bool

    @property
    def mode(self) -> str:
        if self.foundry_configured and (self.search_configured or self.cosmos_configured):
            return "azure-native"
        if any((self.foundry_configured, self.search_configured, self.cosmos_configured, self.monitor_configured)):
            return "azure-hybrid"
        return "hybrid-ready (groq+hindsight, azure-adapters-ready)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "services": {
                "azure_ai_foundry": "configured" if self.foundry_configured else "adapter-ready (using Groq fallback)",
                "azure_ai_search": "configured" if self.search_configured else "adapter-ready (using Hindsight recall)",
                "azure_cosmos_db": "configured" if self.cosmos_configured else "adapter-ready (using Hindsight + in-memory ledger)",
                "azure_monitor": "configured" if self.monitor_configured else "adapter-ready (using structured trace timings)",
            },
        }


def get_azure_readiness() -> AzureReadiness:
    """Inspect environment variables to report Azure adapter status."""
    return AzureReadiness(
        foundry_configured=bool(os.getenv("AZURE_FOUNDRY_ENDPOINT", "").strip() and os.getenv("AZURE_FOUNDRY_API_KEY", "").strip()),
        search_configured=bool(os.getenv("AZURE_SEARCH_ENDPOINT", "").strip() and os.getenv("AZURE_SEARCH_KEY", "").strip()),
        cosmos_configured=bool(os.getenv("AZURE_COSMOS_ENDPOINT", "").strip() and os.getenv("AZURE_COSMOS_KEY", "").strip()),
        monitor_configured=bool(os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING", "").strip()),
    )


class AzureFoundryChatClient:
    """OpenAI-compatible wrapper targeting Azure AI Foundry model deployments when configured."""

    def __init__(self):
        self.endpoint = os.getenv("AZURE_FOUNDRY_ENDPOINT", "").strip().rstrip("/")
        self.api_key = os.getenv("AZURE_FOUNDRY_API_KEY", "").strip()
        self.deployment = os.getenv("AZURE_FOUNDRY_DEPLOYMENT", "gpt-4o").strip()

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint and self.api_key)

    def create_chat_completion(self, messages: list[dict[str, Any]], temperature: float = 0.2) -> dict[str, Any]:
        """Execute a REST call against Azure AI Foundry inference when enabled."""
        if not self.enabled:
            raise RuntimeError("Azure AI Foundry credentials are not configured.")
        import json
        import urllib.request

        url = f"{self.endpoint}/models/chat/completions?api-version=2024-05-01-preview"
        payload = json.dumps(
            {"model": self.deployment, "messages": messages, "temperature": temperature}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", "api-key": self.api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
