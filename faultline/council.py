"""FaultLine 2.0 Multi-Agent Reliability Council, Policy Gate, and Learning Engine."""
from __future__ import annotations

import uuid
from typing import Any

from .memory import Memory


def evaluate_policies(
    message: str,
    recalled_hits: list[dict[str, Any]],
    twin: dict[str, Any],
) -> list[dict[str, str]]:
    """Evaluate deployment text and twin projections against deterministic engineering policies."""
    lower = (message or "").lower()
    recalled_ids = {i for h in recalled_hits for i in (h.get("incident_ids") or [])}
    violations: list[dict[str, str]] = []

    if "skip" in lower and ("warm" in lower or "cache" in lower):
        violations.append(
            {
                "policy_id": "POL-CACHE-01",
                "rule": "Catalog cache warm-up (>90% hit ratio) required before checkout/catalog deploy",
                "severity": "BLOCK",
                "evidence": "INC-2041" if "INC-2041" in recalled_ids else "Pre-flight cache guardrail",
            }
        )

    if ("pgbouncer" in lower or "pool" in lower) and ("400" in lower or "bump" in lower):
        violations.append(
            {
                "policy_id": "POL-DB-02",
                "rule": "Keep pgbouncer pool <=150 (primary max_connections=500)",
                "severity": "BLOCK",
                "evidence": "INC-2057" if "INC-2057" in recalled_ids else "DB connection ceiling",
            }
        )

    if "billing" in lower and "auth" in lower and ("first" in lower or "before" in lower):
        violations.append(
            {
                "policy_id": "POL-ORDER-03",
                "rule": "Deploy auth-service and verify /v2/token before billing-webhooks",
                "severity": "BLOCK",
                "evidence": "CHG-0877" if "CHG-0877" in recalled_ids else "Service deploy order policy",
            }
        )

    if "friday" in lower and ("15:00" in lower or "17:" in lower or "evening" in lower or "checkout" in lower):
        violations.append(
            {
                "policy_id": "POL-WINDOW-04",
                "rule": "No Friday checkout-api deploys after 15:00 UTC unless author is on call",
                "severity": "WARN",
                "evidence": "CHG-0931" if "CHG-0931" in recalled_ids else "Release window policy",
            }
        )

    no_canary = "without canary" in lower or "skip canary" in lower or "no canary" in lower or "straight to 100%" in lower
    if no_canary or ("reindex" in lower and "business" in lower):
        violations.append(
            {
                "policy_id": "POL-CANARY-05",
                "rule": "Progressive canary or off-peak throttle required for high-risk changes",
                "severity": "WARN",
                "evidence": "INC-2071" if "INC-2071" in recalled_ids else "Canary policy",
            }
        )

    if not violations and twin.get("risk_level") in {"HIGH", "CRITICAL"}:
        violations.append(
            {
                "policy_id": "POL-TWIN-06",
                "rule": "Digital Twin predicts elevated degradation risk; canary + approval required",
                "severity": "WARN",
                "evidence": f"Simulated error={twin['projected_metrics']['error_rate_pct']}%",
            }
        )

    return violations


def _follows_safe_rollout(message: str) -> bool:
    """Detect whether a proposed deploy explicitly includes pre-flight safety controls."""
    lower = (message or "").lower()
    has_canary = "canary" in lower and ("5%" in lower or "staged" in lower or "25%" in lower)
    has_warm = ("catalog-warm" in lower or "warm-up" in lower or "hit ratio" in lower) and "skip" not in lower
    has_safe_order = "auth-service first" in lower or "verify /v2/token" in lower
    has_throttle = "off-peak" in lower and "throttle" in lower
    return has_canary or (has_warm and "skip" not in lower) or has_safe_order or has_throttle


def compute_confidence(
    *,
    memory_on: bool,
    llm_confidence: int,
    grounded_citations: list[str],
    ungrounded_citations: list[str],
    policies: list[dict[str, str]],
    council_agents: list[dict[str, Any]],
    final_verdict: str,
    safe_pattern: bool,
) -> dict[str, Any]:
    """Compute a deterministic, evidence-backed confidence score with full math breakdown."""
    if not memory_on:
        est = max(25, min(55, int(llm_confidence or 45)))
        return {
            "score": est,
            "label": "Stateless Baseline Estimate",
            "formula": "Prompt-only estimate capped at 55% (no Hindsight history, service graph, or policies)",
            "breakdown": {
                "base": est,
                "grounded_citations_pts": 0,
                "policy_or_safe_pts": 0,
                "council_alignment_pts": 0,
                "penalty": "Capped at 55% without institutional memory",
            },
        }

    base = 45
    unique_grounded = len(set(grounded_citations))
    citation_pts = min(30, unique_grounded * 15)
    policy_pts = 15 if (policies or safe_pattern) else 0

    match_stances = {final_verdict}
    if final_verdict == "BLOCK":
        match_stances |= {"ALERT", "CRITICAL"}
    elif final_verdict == "WARN":
        match_stances |= {"HIGH", "MEDIUM"}
    elif final_verdict == "APPROVE":
        match_stances |= {"CLEAR", "LOW"}

    agree_count = sum(1 for a in council_agents if a.get("stance") in match_stances)
    council_pts = 8 if agree_count >= 3 else (4 if agree_count >= 2 else 0)

    total = min(98, base + citation_pts + policy_pts + council_pts)
    penalty = None
    if ungrounded_citations:
        total = min(total, 40)
        penalty = f"Capped at 40% ({len(ungrounded_citations)} ungrounded citation)"

    parts = [f"{base} base", f"{citation_pts} citations ({unique_grounded})"]
    if policy_pts:
        parts.append(f"{policy_pts} policy/safe-rule")
    if council_pts:
        parts.append(f"{council_pts} council ({agree_count}/5)")

    formula = (
        f"min(40, {' + '.join(parts)}) = {total}% (capped: ungrounded ID)"
        if penalty
        else " + ".join(parts) + f" = {total}%"
    )

    return {
        "score": total,
        "label": "Grounded Evidence Score",
        "formula": formula,
        "breakdown": {
            "base": base,
            "grounded_citations_pts": citation_pts,
            "policy_or_safe_pts": policy_pts,
            "council_alignment_pts": council_pts,
            "penalty": penalty,
        },
    }


_INCIDENT_RECORDS = frozenset({"INC-2041", "INC-2057", "INC-2063", "INC-2071", "INC-2080", "INC-2094", "CHG-0877", "CHG-0902", "CHG-0931"})
_SAFE_RECORDS = frozenset({"CHG-0955", "RB-031", "RB-044"})


def build_council_report(
    message: str,
    memory_on: bool,
    recalled_hits: list[dict[str, Any]],
    graph_analysis: dict[str, Any],
    twin: dict[str, Any],
    llm_data: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the 5 specialized council agent assessments and consolidated evidence gate."""
    grounded = llm_data.get("grounded_citations") or []
    policies = evaluate_policies(message, recalled_hits, twin) if memory_on else []
    direct = graph_analysis.get("direct_services") or []
    indirect = graph_analysis.get("indirect_services") or []
    proj = twin.get("projected_metrics") or {}

    risk_verdict = llm_data.get("verdict", "INFO")
    blocking_policies = [p for p in policies if p["severity"] == "BLOCK"]
    safe_pattern = _follows_safe_rollout(message) if memory_on else False
    has_incident_cite = any(c in _INCIDENT_RECORDS or c.startswith("INC-") for c in grounded)
    only_safe_or_guide_cites = bool(grounded) and not has_incident_cite and (
        any(c in _SAFE_RECORDS for c in grounded) or risk_verdict == "APPROVE"
    )

    # 1. Incident Memory Agent
    if not memory_on:
        mem_stance = "ABSTAIN"
        mem_summary = "Memory toggled OFF; skipped historical Hindsight lookup."
    elif recalled_hits:
        if only_safe_or_guide_cites and not blocking_policies:
            mem_stance = "APPROVE"
            mem_summary = f"Matched verified rollout pattern / constraints ({', '.join(grounded)}) across {len(recalled_hits)} Hindsight fact(s)."
        else:
            mem_stance = "ALERT" if grounded else "INFO"
            mem_summary = (
                f"Recalled {len(recalled_hits)} Hindsight fact(s)"
                + (f" citing {', '.join(grounded)}." if grounded else ".")
            )
    else:
        mem_stance = "CLEAR"
        mem_summary = "Hindsight bank queried; no matching past outage found."

    # 2. Dependency Analysis Agent
    if not memory_on:
        dep_stance = "ABSTAIN"
        dep_summary = "Disabled in stateless baseline (zero internal service topology provided)."
    elif indirect:
        dep_stance = "CLEAR" if (safe_pattern and not policies) else ("ALERT" if len(indirect) >= 3 else "WARN")
        dep_summary = (
            f"Direct: {', '.join(direct)}. Indirect blast radius ({len(indirect)}): "
            f"{', '.join(indirect[:5])}{'…' if len(indirect) > 5 else ''}."
        )
    elif direct:
        dep_stance = "INFO"
        dep_summary = f"Isolated to {', '.join(direct)}; no multi-hop downstream couplings flagged."
    else:
        dep_stance = "CLEAR"
        dep_summary = "No cataloged production service names matched in prompt."

    # 3. Deployment Risk Agent (LLM)
    risk_summary = (llm_data.get("reply") or "").strip()

    # 4. Simulation Agent (Digital Twin)
    if not memory_on:
        twin_stance = "ABSTAIN"
        twin_summary = "Disabled in stateless baseline (prompt-only LLM evaluation)."
    else:
        twin_risk = twin.get("risk_level", "LOW")
        twin_stance = "BLOCK" if twin_risk == "CRITICAL" else ("WARN" if twin_risk in {"HIGH", "MEDIUM"} else "APPROVE")
        twin_summary = (
            f"Simulated {twin_risk} risk: p99 {proj.get('p99_latency_ms', 0)} ms, "
            f"errors {proj.get('error_rate_pct', 0)}%, saturation {proj.get('saturation_pct', 0)}%."
        )

    # 5. Compliance & Recovery Agent
    if not memory_on:
        comp_stance = "ABSTAIN"
        comp_summary = "Disabled in stateless baseline (no internal deployment policies loaded)."
        recovery_steps = llm_data.get("safe_steps") or []
    else:
        comp_stance = "BLOCK" if blocking_policies else ("WARN" if policies else "APPROVE")
        recovery_steps = llm_data.get("safe_steps") or [
            s["steps"] for s in (twin.get("recovery_scenarios") or [])
        ]
        if policies:
            comp_summary = f"{len(policies)} policy check(s) triggered ({', '.join(p['policy_id'] for p in policies)})."
        elif safe_pattern:
            comp_summary = "Verified safe-rollout safeguards present (warm-up / canary / ordering); compliant."
        else:
            comp_summary = "No blocking policy violations; standard progressive canary recommended."

    # Consolidate verdict across all 5 council agents & deterministic guardrails:
    # - Blocking policy + grounded memory -> BLOCK
    # - Verified safe rollout with LOW twin risk and zero violations -> APPROVE
    # - Medium/High twin degradation risk when LLM was only INFO -> WARN
    final_verdict = risk_verdict
    if memory_on and blocking_policies and grounded and final_verdict != "BLOCK":
        final_verdict = "BLOCK"
    elif memory_on and not policies and safe_pattern and not has_incident_cite and twin.get("risk_level") == "LOW":
        final_verdict = "APPROVE"
    elif memory_on and not safe_pattern and final_verdict in {"INFO", "APPROVE"} and twin.get("risk_level") in {"MEDIUM", "HIGH", "CRITICAL"}:
        final_verdict = "WARN"

    agents = [
        {
            "id": "memory",
            "name": "Incident Memory Agent",
            "role": "Hindsight historical recall & citation grounding",
            "stance": mem_stance,
            "summary": mem_summary,
            "evidence": grounded,
        },
        {
            "id": "dependency",
            "name": "Dependency Analysis Agent",
            "role": "Multi-hop service graph & coupling blast radius",
            "stance": dep_stance,
            "summary": dep_summary,
            "evidence": graph_analysis.get("related_records") or [],
        },
        {
            "id": "risk",
            "name": "Deployment Risk Agent",
            "role": "Adversarial LLM change & hotfix evaluation",
            "stance": risk_verdict,
            "summary": risk_summary,
            "evidence": grounded,
        },
        {
            "id": "simulation",
            "name": "Simulation Agent (Twin)",
            "role": "Simulated production latency, error & saturation model",
            "stance": twin_stance,
            "summary": twin_summary,
            "evidence": (twin.get("failure_modes") or []) if memory_on else [],
        },
        {
            "id": "compliance",
            "name": "Compliance & Recovery Agent",
            "role": "Policy gate & verified recovery sequencing",
            "stance": comp_stance,
            "summary": comp_summary,
            "evidence": [p["policy_id"] for p in policies],
        },
    ]

    conf = compute_confidence(
        memory_on=memory_on,
        llm_confidence=int(llm_data.get("confidence", 0) or 0),
        grounded_citations=grounded,
        ungrounded_citations=llm_data.get("ungrounded_citations") or [],
        policies=policies,
        council_agents=agents,
        final_verdict=final_verdict,
        safe_pattern=safe_pattern,
    )

    return {
        "final_verdict": final_verdict,
        "confidence": conf,
        "agents": agents,
        "policies": policies,
        "safe_steps": recovery_steps,
        "requires_human_approval": final_verdict in {"BLOCK", "WARN"},
    }


class LearningEngine:
    """Tracks pre-deploy predictions, human approvals, and predicted-vs-actual accuracy."""

    def __init__(self, memory: Memory):
        self.memory = memory
        self.predictions: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []

    def record_prediction(
        self,
        *,
        bank_id: str,
        message: str,
        verdict: str,
        confidence: int,
        twin: dict[str, Any],
        grounded_citations: list[str],
    ) -> str:
        """Register a pre-deploy prediction so post-deploy outcomes can be scored."""
        pred_id = f"PRED-{uuid.uuid4().hex[:8].upper()}"
        proj = twin.get("projected_metrics") or {}
        entry = {
            "prediction_id": pred_id,
            "bank_id": bank_id,
            "message": message,
            "predicted_verdict": verdict,
            "predicted_risk": twin.get("risk_level", "LOW"),
            "predicted_p99_ms": proj.get("p99_latency_ms", 220),
            "predicted_error_pct": proj.get("error_rate_pct", 0.2),
            "confidence": confidence,
            "grounded_citations": grounded_citations,
            "human_approval": None,
            "actual": None,
        }
        self.predictions[pred_id] = entry
        return pred_id

    def approve_plan(self, prediction_id: str, reviewer: str, notes: str = "") -> dict[str, Any] | None:
        """Record an authorized human reviewer sign-off for a safe rollout plan."""
        entry = self.predictions.get(prediction_id)
        approval = {"reviewer": reviewer, "notes": notes, "status": "approved_with_safeguards"}
        if entry is not None:
            entry["human_approval"] = approval
        return entry or {"prediction_id": prediction_id, "human_approval": approval}

    def record_actual_outcome(
        self,
        *,
        prediction_id: str | None = None,
        bank_id: str | None = None,
        actual_outcome: str,
        actual_p99_ms: int | None = None,
        actual_error_pct: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Compare predicted vs. actual post-deploy telemetry and retain the lesson in Hindsight."""
        pred = self.predictions.get(prediction_id or "") if prediction_id else None
        target_bank = bank_id or (pred["bank_id"] if pred else self.memory.bank_id)

        had_problem = actual_outcome in {"incident", "rollback", "near_miss"}
        if pred:
            predicted_danger = pred["predicted_verdict"] in {"BLOCK", "WARN"} or pred["predicted_risk"] in {"HIGH", "CRITICAL"}
            accurate = (predicted_danger and had_problem) or (not predicted_danger and not had_problem)
            # If FaultLine blocked a risky deploy and the engineer followed safe steps to succeed, count as prevented outage.
            prevented_outage = pred["predicted_verdict"] == "BLOCK" and actual_outcome == "success"
            if prevented_outage:
                accurate = True
        else:
            accurate = True
            prevented_outage = False

        lesson = (
            f"[learning-engine, outcome={actual_outcome}] "
            f"{notes or (pred['message'] if pred else 'Post-deploy telemetry recorded')}. "
            f"Actual p99={actual_p99_ms if actual_p99_ms is not None else 'n/a'}ms, "
            f"error_rate={actual_error_pct if actual_error_pct is not None else 'n/a'}%. "
            f"Prediction match={accurate}."
        )
        self.memory.retain(
            lesson,
            context="organizational learning engine comparison",
            tags=["outcome", "learning"],
            bank_id=target_bank,
        )

        record = {
            "prediction_id": prediction_id,
            "bank_id": target_bank,
            "predicted_verdict": pred["predicted_verdict"] if pred else None,
            "predicted_p99_ms": pred["predicted_p99_ms"] if pred else None,
            "actual_outcome": actual_outcome,
            "actual_p99_ms": actual_p99_ms,
            "actual_error_pct": actual_error_pct,
            "prediction_accurate": accurate,
            "outage_prevented": prevented_outage,
            "retained_lesson": lesson,
        }
        if pred is not None:
            pred["actual"] = record
        self.history.append(record)
        return record

    def analytics(self) -> dict[str, Any]:
        """Return aggregate FaultLine 2.0 reliability and prediction accuracy metrics."""
        total_preds = len(self.predictions)
        blocked = sum(1 for p in self.predictions.values() if p["predicted_verdict"] == "BLOCK")
        warned = sum(1 for p in self.predictions.values() if p["predicted_verdict"] == "WARN")
        approved = sum(1 for p in self.predictions.values() if p["predicted_verdict"] == "APPROVE")
        evaluated = len(self.history)
        accurate_count = sum(1 for r in self.history if r["prediction_accurate"])
        prevented = sum(1 for r in self.history if r["outage_prevented"])
        accuracy_pct = round((accurate_count / evaluated) * 100) if evaluated else None
        return {
            "total_reviews": total_preds,
            "verdicts": {"BLOCK": blocked, "WARN": warned, "APPROVE": approved},
            "outcomes_recorded": evaluated,
            "outages_prevented": prevented,
            "prediction_accuracy_pct": accuracy_pct,
            "recent_comparisons": self.history[-5:],
        }
