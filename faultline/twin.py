"""Deployment Digital Twin: simulates expected production consequences before shipping."""
from __future__ import annotations

from typing import Any


def simulate_deployment(
    message: str,
    graph_analysis: dict[str, Any],
    recalled_hits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run a deterministic pre-deployment twin simulation.

    All numbers returned here are explicitly marked as SIMULATED PREDICTIONS so
    engineers never confuse twin projections with measured production telemetry.
    """
    lower = (message or "").lower()
    recalled_ids = {
        rec_id
        for hit in recalled_hits
        for rec_id in (hit.get("incident_ids") or [])
    }

    baseline = {"p99_latency_ms": 220, "error_rate_pct": 0.2, "saturation_pct": 38}
    projected = dict(baseline)
    failure_modes: list[str] = []
    recovery_scenarios: list[dict[str, str]] = []

    has_history = bool(recalled_hits)
    direct = graph_analysis.get("direct_services") or []
    indirect = graph_analysis.get("indirect_services") or []

    # Model specific operational failure mechanics.
    if "skip" in lower and ("warm" in lower or "cache" in lower):
        projected["p99_latency_ms"] = 6400 if ("INC-2041" in recalled_ids or has_history) else 1850
        projected["error_rate_pct"] = 11.0 if ("INC-2041" in recalled_ids or has_history) else 3.5
        projected["saturation_pct"] = 97 if ("INC-2041" in recalled_ids or has_history) else 78
        failure_modes.append("Cold Redis catalog cache triggers read stampede onto catalog-pg")
        if "checkout-api" in direct:
            failure_modes.append("Restarting checkout-api pods worsens cold-cache load (RB-031)")
        recovery_scenarios.append(
            {
                "scenario": "Block cold deploy & run pre-warm canary",
                "steps": "Do not proceed with deploy. Run catalog-warm --top 50000 (>90% hit ratio), then canary 5% -> 25% -> 100%.",
                "expected_ttr": "Preventive (0m downtime)",
            }
        )
        if any(k in lower for k in ("spiked", "outage", "incident", "latency", "5xx")):
            recovery_scenarios.append(
                {
                    "scenario": "Live triage if already shipped cold",
                    "steps": "Enable catalog lookup circuit breaker, add catalog-pg read replicas, then warm cache before pod restarts.",
                    "expected_ttr": "~19m historical recovery",
                }
            )

    if ("pgbouncer" in lower or "pool" in lower) and ("400" in lower or "bump" in lower or "increase" in lower):
        projected["p99_latency_ms"] = max(projected["p99_latency_ms"], 3200)
        projected["error_rate_pct"] = max(projected["error_rate_pct"], 22.0 if "INC-2057" in recalled_ids else 8.5)
        projected["saturation_pct"] = max(projected["saturation_pct"], 99)
        failure_modes.append("Raising pgbouncer pool toward primary max_connections=500 exhausts Postgres connections")
        recovery_scenarios.append(
            {
                "scenario": "Keep pool <=150 + concurrent index fix",
                "steps": "Cap pgbouncer pool <=150 and apply CREATE INDEX CONCURRENTLY on orders(customer_id, created_at)",
                "expected_ttr": "~16m rollback if already applied",
            }
        )

    if (("billing" in lower and "auth" in lower and ("first" in lower or "before" in lower)) or "401" in lower) and "auth-service first" not in lower:
        projected["p99_latency_ms"] = max(projected["p99_latency_ms"], 3100)
        projected["error_rate_pct"] = max(projected["error_rate_pct"], 14.0 if ("CHG-0877" in recalled_ids or "COUP-012" in recalled_ids) else 5.0)
        projected["saturation_pct"] = max(projected["saturation_pct"], 89)
        failure_modes.append("401 webhook retry burst synchronizes and saturates auth-token-refresh (COUP-012)")
        recovery_scenarios.append(
            {
                "scenario": "Ordered deploy + JWKS / jitter guard",
                "steps": "Deploy auth-service first, verify /v2/token & JWKS kid match, cap webhook retries at 50 with jitter",
                "expected_ttr": "<10m via JWKS rotation check (RB-044)",
            }
        )

    no_canary = "without canary" in lower or "skip canary" in lower or "no canary" in lower or "straight to 100%" in lower
    if "friday" in lower or ("reindex" in lower and "business" in lower) or no_canary:
        projected["saturation_pct"] = max(projected["saturation_pct"], 92)
        projected["error_rate_pct"] = max(projected["error_rate_pct"], 8.0)
        failure_modes.append("Change violates deployment window or progressive canary policy")

    safe_guard = ("canary" in lower and not no_canary) or ("catalog-warm" in lower and "skip" not in lower) or "auth-service first" in lower
    if not failure_modes:
        if safe_guard:
            projected["p99_latency_ms"] = 215
            projected["error_rate_pct"] = 0.1
            projected["saturation_pct"] = 36
            recovery_scenarios.append(
                {
                    "scenario": "Verified safe rollout",
                    "steps": "Proceed with staged canary and watch p99 + cache hit ratio",
                    "expected_ttr": "0m downtime expected",
                }
            )
        elif indirect:
            projected["p99_latency_ms"] = 480 + len(indirect) * 65
            projected["error_rate_pct"] = round(0.4 + len(indirect) * 0.25, 1)
            projected["saturation_pct"] = min(85, 42 + len(indirect) * 6)
            failure_modes.append(f"Moderate ripple risk across {len(indirect)} indirect service(s): {', '.join(indirect[:4])}")
        if not recovery_scenarios:
            recovery_scenarios.append(
                {
                    "scenario": "Progressive canary rollout",
                    "steps": "Deploy 5% canary for 10m watching p99 & error rate before full rollout",
                    "expected_ttr": "<5m automated rollback",
                }
            )

    if projected["error_rate_pct"] >= 10 or projected["saturation_pct"] >= 95:
        risk_level = "CRITICAL"
    elif projected["error_rate_pct"] >= 3 or projected["saturation_pct"] >= 80:
        risk_level = "HIGH"
    elif indirect and not safe_guard:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return {
        "is_simulated": True,
        "label": "SIMULATED PREDICTION (Pre-Deploy Digital Twin — not measured production telemetry)",
        "risk_level": risk_level,
        "baseline_metrics": baseline,
        "projected_metrics": projected,
        "affected_services": direct + [s for s in indirect if s not in direct],
        "failure_modes": failure_modes,
        "recovery_scenarios": recovery_scenarios,
    }
