"""Live Service Dependency Intelligence: builds a service graph and computes blast radius."""
from __future__ import annotations

import json
import pathlib
from collections import deque
from typing import Any

DATA_PATH = pathlib.Path(__file__).resolve().parents[1] / "data" / "incidents.json"

# Known architectural & operational couplings across services.
BASE_EDGES: list[dict[str, str]] = [
    {"from": "api-gateway", "to": "checkout-api", "kind": "routes", "note": "Customer checkout traffic"},
    {"from": "api-gateway", "to": "inventory-service", "kind": "routes", "note": "Rate limits protect inventory-service (INC-2094)"},
    {"from": "api-gateway", "to": "auth-service", "kind": "verifies", "note": "JWKS signing key validation (RB-044)"},
    {"from": "checkout-api", "to": "redis-catalog-cache", "kind": "reads", "note": "Hot product catalog lookups (INC-2041)"},
    {"from": "checkout-api", "to": "redis-sessions", "kind": "reads", "note": "User session persistence (INC-2080)"},
    {"from": "checkout-api", "to": "payments-gateway", "kind": "calls", "note": "Payment capture & TLS handshakes (INC-2071)"},
    {"from": "checkout-api", "to": "order-service", "kind": "calls", "note": "Order creation path"},
    {"from": "redis-catalog-cache", "to": "catalog-pg", "kind": "fallback", "note": "Cache misses fall through to catalog-pg (INC-2041)"},
    {"from": "catalog-service", "to": "redis-catalog-cache", "kind": "populates", "note": "Safe canary & warm-up pattern (CHG-0955)"},
    {"from": "catalog-warm", "to": "redis-catalog-cache", "kind": "warms", "note": "Pre-populates top 50k keys"},
    {"from": "inventory-sync", "to": "catalog-pg", "kind": "scans", "note": "02:00 UTC heavy scan collides with warm-up (COUP-019)"},
    {"from": "order-service", "to": "pgbouncer", "kind": "queries", "note": "Pooled DB connections"},
    {"from": "pgbouncer", "to": "orders-db", "kind": "pools", "note": "Primary max_connections=500 cap (INC-2057)"},
    {"from": "billing-webhooks", "to": "auth-service", "kind": "depends_on", "note": "Requires /v2/token endpoint first (CHG-0877)"},
    {"from": "billing-webhooks", "to": "auth-token-refresh", "kind": "overloads", "note": "Unjittered retries saturate auth refresh (COUP-012)"},
    {"from": "auth-service", "to": "auth-token-refresh", "kind": "hosts", "note": "Token refresh path"},
    {"from": "search-indexer", "to": "elasticsearch", "kind": "writes", "note": "Full reindex spikes ES heap (INC-2063)"},
    {"from": "notifications-service", "to": "notifications-db", "kind": "writes", "note": "380M-row table lock risk (CHG-0902)"},
]

SERVICE_ALIASES: dict[str, tuple[str, ...]] = {
    "checkout-api": ("checkout-api", "checkout"),
    "redis-catalog-cache": ("redis-catalog-cache", "catalog cache", "cache warm-up", "cache warmup"),
    "catalog-pg": ("catalog-pg", "catalog db", "catalog postgres"),
    "catalog-warm": ("catalog-warm", "warm-up", "warmup"),
    "catalog-service": ("catalog-service",),
    "inventory-sync": ("inventory-sync",),
    "inventory-service": ("inventory-service", "inventory"),
    "api-gateway": ("api-gateway", "gateway", "rate limit"),
    "auth-service": ("auth-service", "auth pods", "auth", "401"),
    "auth-token-refresh": ("auth-token-refresh", "token refresh"),
    "billing-webhooks": ("billing-webhooks", "billing"),
    "payments-gateway": ("payments-gateway", "payments", "tls", "cipher"),
    "order-service": ("order-service", "orders"),
    "pgbouncer": ("pgbouncer", "pool size", "connection pool"),
    "orders-db": ("orders-db", "postgres connections"),
    "redis-sessions": ("redis-sessions", "sessions", "eviction policy"),
    "search-indexer": ("search-indexer", "reindex"),
    "elasticsearch": ("elasticsearch",),
    "notifications-service": ("notifications-service", "notifications"),
    "notifications-db": ("notifications-db",),
}


class DependencyGraph:
    """Directed graph of services, operational couplings, and multi-hop blast radius."""

    def __init__(self, records: list[dict[str, Any]] | None = None):
        if records is None and DATA_PATH.exists():
            records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        self.records = records or []
        self.edges: list[dict[str, str]] = list(BASE_EDGES)
        self.nodes: set[str] = set()
        self.incident_links: dict[str, list[str]] = {}

        for edge in self.edges:
            self.nodes.add(edge["from"])
            self.nodes.add(edge["to"])

        for rec in self.records:
            svcs = rec.get("services") or []
            for svc in svcs:
                self.nodes.add(svc)
                self.incident_links.setdefault(svc, []).append(rec["id"])

        self.adj: dict[str, list[dict[str, str]]] = {}
        self.rev: dict[str, list[dict[str, str]]] = {}
        for edge in self.edges:
            self.adj.setdefault(edge["from"], []).append(edge)
            self.rev.setdefault(edge["to"], []).append(edge)

    def detect_services(self, text: str) -> list[str]:
        """Identify directly mentioned services from deployment or incident text."""
        lower = (text or "").lower()
        found: list[str] = []
        for svc, aliases in SERVICE_ALIASES.items():
            if any(alias in lower for alias in aliases):
                found.append(svc)
        return sorted(set(found))

    def analyze(self, text: str, max_hops: int = 2) -> dict[str, Any]:
        """Compute direct services, indirect 1-2 hop blast radius, and relevant edges."""
        direct = self.detect_services(text)
        if not direct:
            return {
                "direct_services": [],
                "indirect_services": [],
                "all_affected": [],
                "edges": [],
                "related_records": [],
                "blast_radius_score": 0,
            }

        visited = set(direct)
        indirect: set[str] = set()
        relevant_edges: list[dict[str, str]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        queue: deque[tuple[str, int]] = deque((svc, 0) for svc in direct)
        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors = [(e, e["to"]) for e in self.adj.get(node, [])] + [
                (e, e["from"]) for e in self.rev.get(node, [])
            ]
            for edge, nxt in neighbors:
                sig = (edge["from"], edge["to"], edge["kind"])
                if sig not in seen_edges:
                    seen_edges.add(sig)
                    relevant_edges.append(edge)
                if nxt not in visited:
                    visited.add(nxt)
                    indirect.add(nxt)
                    queue.append((nxt, depth + 1))

        related_records = sorted(
            {
                rec_id
                for svc in visited
                for rec_id in self.incident_links.get(svc, [])
            }
        )
        blast_score = min(100, len(direct) * 20 + len(indirect) * 12)
        return {
            "direct_services": direct,
            "indirect_services": sorted(indirect),
            "all_affected": sorted(visited),
            "edges": relevant_edges,
            "related_records": related_records,
            "blast_radius_score": blast_score,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return full service graph metadata for inspection and visualization."""
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": [
                {"id": node, "records": sorted(set(self.incident_links.get(node, [])))}
                for node in sorted(self.nodes)
            ],
            "edges": self.edges,
        }
