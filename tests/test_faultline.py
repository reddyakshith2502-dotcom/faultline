"""Deterministic unit tests for FaultLine memory, agent loop, seeding, and Band formatting."""
from __future__ import annotations

import json
import pathlib
import sys
import unittest
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from band_agent import _format_reply  # noqa: E402
from faultline.agent import FaultLineAgent, _extract_json  # noqa: E402
from faultline.graph import DependencyGraph  # noqa: E402
from faultline.memory import Memory  # noqa: E402
from faultline.twin import simulate_deployment  # noqa: E402
from faultline.voice import build_voice_briefing, decode_audio_base64, transcribe_audio  # noqa: E402
from scripts.seed import format_record, seed  # noqa: E402


class FakeHindsightClient:
    """In-memory stub of the Hindsight SDK client."""

    def __init__(self):
        self.banks = []
        self.retained = []
        self.recall_calls = []
        self.canned_results = []

    def create_bank(self, **kwargs):
        self.banks.append(kwargs)
        return {"ok": True}

    def retain(self, **kwargs):
        self.retained.append(kwargs)
        return {"ok": True}

    def retain_batch(self, bank_id, items, **_kwargs):
        for item in items:
            self.retained.append({"bank_id": bank_id, **item})
        return {"count": len(items)}

    def list_documents(self, bank_id, **_kwargs):
        doc_ids = [item.get("document_id") for item in self.retained if item.get("bank_id") == bank_id and item.get("document_id")]
        return SimpleNamespace(total=len(set(doc_ids)), items=[SimpleNamespace(id=d) for d in set(doc_ids)])

    def list_memories(self, bank_id, **_kwargs):
        count = sum(1 for item in self.retained if item.get("bank_id") == bank_id)
        return SimpleNamespace(total=count, items=[])

    def recall(self, bank_id, query, **_kwargs):
        self.recall_calls.append((bank_id, query))
        return SimpleNamespace(results=self.canned_results)


class FakeCompletions:
    def __init__(self, handler):
        self._handler = handler

    def create(self, **kwargs):
        return self._handler(**kwargs)


class FakeLLM:
    def __init__(self, handler):
        self.chat = SimpleNamespace(completions=FakeCompletions(handler))


def _msg_response(content: str = "", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _tool_call(call_id: str, name: str, arguments: dict):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments)),
    )


class TestExtractJson(unittest.TestCase):
    def test_handles_fences_and_think_tags(self):
        raw = '<think>reasoning...</think>\n```json\n{"verdict": "BLOCK", "confidence": 95}\n```'
        parsed = _extract_json(raw)
        self.assertEqual(parsed, {"verdict": "BLOCK", "confidence": 95})

    def test_returns_none_for_invalid_text(self):
        self.assertIsNone(_extract_json("plain text without json"))


class TestMemoryAndSeeding(unittest.TestCase):
    def test_batch_seed_retains_all_records_idempotently(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")
        first = seed(memory)
        second = seed(memory)
        self.assertEqual(first, 14)
        self.assertEqual(second, 0)
        self.assertEqual(len(client.retained), 14)
        self.assertTrue(any("INC-2041" in item["content"] for item in client.retained))

    def test_recall_extracts_incident_ids(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="[INC-2041] Checkout latency spike after hotfix skipped cache warm-up",
                type="world",
                context="incident",
                document_id="INC-2041",
            )
        ]
        memory = Memory(client=client, bank_id="test-bank")
        hits = memory.recall("checkout-api cache warm-up")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["incident_ids"], ["INC-2041"])

    def test_recall_dedupes_observation_and_prefers_tagged_world_fact(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="catalog-service v7.1 rollout was successful with zero incidents on 2026-11-12.",
                type="observation",
                context=None,
                document_id=None,
            ),
            SimpleNamespace(
                text="catalog-service v7.1 rollout was successful with zero incidents. | When: 2026-11-12",
                type="world",
                context="change record",
                document_id="CHG-0955",
            ),
        ]
        memory = Memory(client=client, bank_id="test-bank")
        hits = memory.recall("catalog-service rollout")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["incident_ids"], ["CHG-0955"])

    def test_low_relevance_scores_filtered_for_unseen_service(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="[INC-2071] Required process for payments-gateway TLS config change.",
                type="world",
                context="incident record for payments-gateway",
                document_id="INC-2071",
                scores=SimpleNamespace(semantic=0.56, keyword=1.4),
            )
        ]
        memory = Memory(client=client, bank_id="test-bank")
        hits = memory.recall("Deploy a brand-new pdf-invoice-worker v1.0 with healthcheck /readyz")
        self.assertEqual(hits, [])

    def test_format_record_contains_expected_fields(self):
        text = format_record(
            {
                "id": "INC-9999",
                "kind": "incident",
                "date": "2026-10-01",
                "title": "Sample outage",
                "services": ["api", "db"],
                "narrative": "Rolled back.",
            }
        )
        self.assertIn("[INC-9999]", text)
        self.assertIn("api, db", text)


class TestFaultLineAgent(unittest.TestCase):
    def test_prerecall_deduplication_and_citation_grounding(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="[INC-2041] Cache stampede on checkout-api.",
                type="world",
                context="incident",
                document_id="INC-2041",
            )
        ]
        memory = Memory(client=client, bank_id="test-bank")

        turns = {"n": 0}

        def handler(**_kwargs):
            turns["n"] += 1
            if turns["n"] == 1:
                # Duplicate query should hit per-turn cache without a second Hindsight call.
                return _msg_response(
                    tool_calls=[_tool_call("c1", "recall_incidents", {"query": "skip cache warm-up"})]
                )
            return _msg_response(
                json.dumps(
                    {
                        "reply": "Blocked due to INC-2041.",
                        "verdict": "BLOCK",
                        "confidence": 96,
                        "citations": ["INC-2041", "INC-9999"],
                        "safe_steps": ["Run catalog-warm", "Canary 5%"],
                    }
                )
            )

        agent = FaultLineAgent(memory=memory, llm=FakeLLM(handler))
        res = agent.run("s1", "skip cache warm-up", memory_on=True)

        self.assertEqual(len(client.recall_calls), 1)
        self.assertEqual(res["verdict"], "BLOCK")
        self.assertEqual(res["grounded_citations"], ["INC-2041"])
        self.assertEqual(res["ungrounded_citations"], ["INC-9999"])
        # Ungrounded citation must cap confidence at 40.
        self.assertEqual(res["confidence"], 40)
        self.assertIn("timing", res["trace"])

    def test_cold_mode_skips_memory_graph_and_tools(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")

        seen_tools = []
        seen_prompts = []

        def handler(**kwargs):
            seen_tools.append(kwargs.get("tools"))
            seen_prompts.append(kwargs.get("messages"))
            return _msg_response(
                json.dumps({"reply": "Watch metrics.", "verdict": "WARN", "confidence": 85, "citations": [], "safe_steps": []})
            )

        agent = FaultLineAgent(memory=memory, llm=FakeLLM(handler))
        res = agent.run("s1", "Deploy checkout-api and skip cache warm-up", memory_on=False)

        self.assertEqual(client.recall_calls, [])
        self.assertEqual(seen_tools, [None])
        self.assertEqual(res["verdict"], "WARN")
        # Fair stateless mode must not leak internal service topology or incident IDs.
        joined = json.dumps(seen_prompts[0])
        self.assertNotIn("redis-catalog-cache", joined)
        self.assertNotIn("INC-2041", joined)
        self.assertLessEqual(res["confidence"], 55)
        self.assertIn("Stateless", res["confidence_label"])

    def test_tool_use_failed_falls_back_cleanly(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")
        calls = []

        def handler(**kwargs):
            calls.append(kwargs.get("tools"))
            if kwargs.get("tools") is not None:
                raise RuntimeError("tool_use_failed: attempted to call tool 'json'")
            return _msg_response(
                json.dumps({"reply": "Safe.", "verdict": "APPROVE", "confidence": 80, "citations": [], "safe_steps": []})
            )

        agent = FaultLineAgent(memory=memory, llm=FakeLLM(handler))
        res = agent.run("s1", "deploy service", memory_on=True)

        self.assertEqual(res["verdict"], "APPROVE")
        self.assertIsNotNone(calls[0])
        self.assertIsNone(calls[1])

    def test_record_outcome_retains_new_memory(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")
        turns = {"n": 0}

        def handler(**_kwargs):
            turns["n"] += 1
            if turns["n"] == 1:
                return _msg_response(
                    tool_calls=[
                        _tool_call(
                            "c1",
                            "record_outcome",
                            {"summary": "checkout-api canary passed", "outcome": "success"},
                        )
                    ]
                )
            return _msg_response(
                json.dumps({"reply": "Logged.", "verdict": "INFO", "confidence": 90, "citations": [], "safe_steps": []})
            )

        agent = FaultLineAgent(memory=memory, llm=FakeLLM(handler))
        res = agent.run("s1", "Canary succeeded", memory_on=True)

        self.assertEqual(len(res["trace"]["retained"]), 1)
        self.assertIn("checkout-api canary passed", res["trace"]["retained"][0])


    def test_bank_id_isolation_per_request(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="default-bank")
        agent = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps({"reply": "Ok.", "verdict": "APPROVE", "confidence": 85, "citations": [], "safe_steps": []})
                )
            ),
        )
        res = agent.run("s1", "deploy check", memory_on=True, bank_id="custom-bank")
        self.assertEqual(client.recall_calls, [("custom-bank", "deploy check")])
        self.assertEqual(res["trace"]["bank"], "custom-bank")
        self.assertEqual(memory.bank_id, "default-bank")


class TestFaultLine2Features(unittest.TestCase):
    def test_dependency_graph_finds_indirect_blast_radius(self):
        graph = DependencyGraph()
        analysis = graph.analyze("Deploy checkout-api v2.4.0 and skip cache warm-up")
        self.assertIn("checkout-api", analysis["direct_services"])
        self.assertIn("catalog-pg", analysis["indirect_services"])
        self.assertGreater(analysis["blast_radius_score"], 0)
        self.assertIn("INC-2041", analysis["related_records"])

    def test_digital_twin_marks_predictions_as_simulated(self):
        graph = DependencyGraph()
        dep = graph.analyze("Deploy checkout-api v2.4.0 and skip cache warm-up")
        twin = simulate_deployment(
            "Deploy checkout-api v2.4.0 and skip cache warm-up",
            dep,
            [{"incident_ids": ["INC-2041"], "text": "INC-2041"}],
        )
        self.assertTrue(twin["is_simulated"])
        self.assertIn("SIMULATED", twin["label"])
        self.assertEqual(twin["risk_level"], "CRITICAL")
        self.assertEqual(twin["projected_metrics"]["p99_latency_ms"], 6400)

    def test_council_and_learning_engine_end_to_end(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="[INC-2041] Cache stampede on checkout-api.",
                type="world",
                context="incident",
                document_id="INC-2041",
            )
        ]
        memory = Memory(client=client, bank_id="test-bank")
        agent = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps(
                        {
                            "reply": "Skip cache warm-up caused INC-2041.",
                            "verdict": "WARN",
                            "confidence": 92,
                            "citations": ["INC-2041"],
                            "safe_steps": ["Run catalog-warm", "Canary 5%"],
                        }
                    )
                )
            ),
        )
        res = agent.run("s1", "Deploy checkout-api and skip cache warm-up", memory_on=True)
        # Blocking policy + grounded INC-2041 escalates WARN -> BLOCK.
        self.assertEqual(res["verdict"], "BLOCK")
        self.assertEqual(len(res["council"]), 5)
        self.assertTrue(res["requires_human_approval"])
        self.assertTrue(any(p["policy_id"] == "POL-CACHE-01" for p in res["policies"]))

        approved = agent.learning.approve_plan(res["prediction_id"], "alice", "Using safe canary")
        self.assertEqual(approved["human_approval"]["reviewer"], "alice")

        learned = agent.learning.record_actual_outcome(
            prediction_id=res["prediction_id"],
            actual_outcome="success",
            actual_p99_ms=230,
            actual_error_pct=0.1,
            notes="Followed catalog-warm and canary safely",
        )
        self.assertTrue(learned["prediction_accurate"])
        self.assertTrue(learned["outage_prevented"])
        self.assertEqual(agent.learning.analytics()["outages_prevented"], 1)

    def test_voice_transcription_and_briefing(self):
        import base64

        raw_b64 = "data:audio/webm;base64," + base64.b64encode(b"fake-audio-bytes").decode("ascii")
        decoded = decode_audio_base64(raw_b64)
        self.assertEqual(decoded, b"fake-audio-bytes")

        fake_whisper = SimpleNamespace(
            audio=SimpleNamespace(
                transcriptions=SimpleNamespace(
                    create=lambda **_kw: SimpleNamespace(text="Skip cache warm-up on checkout-api")
                )
            )
        )
        res = transcribe_audio(decoded, filename="clip.webm", llm=fake_whisper)
        self.assertEqual(res["text"], "Skip cache warm-up on checkout-api")
        self.assertEqual(res["model"], "whisper-large-v3-turbo")

        briefing = build_voice_briefing(
            {
                "verdict": "BLOCK",
                "confidence": 94,
                "grounded_citations": ["INC-2041"],
                "digital_twin": {"risk_level": "CRITICAL", "projected_metrics": {"p99_latency_ms": 6400}},
                "reply": "Do not skip warm-up.",
                "safe_steps": ["Run catalog-warm"],
            }
        )
        self.assertIn("BLOCK", briefing)
        self.assertIn("INC-2041", briefing)
        self.assertIn("6400 millisecond", briefing)


    def test_verdict_calibration_approve_warn_and_block(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")

        # 1. Safe rollout -> APPROVE
        agent_ok = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps(
                        {
                            "reply": "Follows CHG-0955 safe canary.",
                            "verdict": "APPROVE",
                            "confidence": 92,
                            "citations": [],
                            "safe_steps": ["Run catalog-warm", "Canary 5% -> 25% -> 100%"],
                        }
                    )
                )
            ),
        )
        res_ok = agent_ok.run(
            "s-ok",
            "Deploy catalog-service v7.1: run catalog-warm until hit ratio is above 90%, canary 5% for 10m, then 25% for 10m, then 100%.",
            memory_on=True,
        )
        self.assertEqual(res_ok["verdict"], "APPROVE")
        self.assertEqual(res_ok["digital_twin"]["risk_level"], "LOW")
        self.assertFalse(res_ok["requires_human_approval"])

        # 2. Moderate rate-limit bump -> WARN
        agent_warn = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps(
                        {
                            "reply": "Moderate rate-limit bump requires queue monitoring.",
                            "verdict": "WARN",
                            "confidence": 75,
                            "citations": [],
                            "safe_steps": ["Watch inventory-service CPU"],
                        }
                    )
                )
            ),
        )
        res_warn = agent_warn.run(
            "s-warn",
            "Raise api-gateway partner rate limit from 600 to 850 req/s for Northwind with queue monitoring enabled.",
            memory_on=True,
        )
        self.assertEqual(res_warn["verdict"], "WARN")
        self.assertTrue(res_warn["requires_human_approval"])

    def test_coup019_timing_rewrite_and_honest_citation_and_safe_stance(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="Default rollout pattern for catalog-service.",
                type="world",
                context="change record",
                document_id="CHG-0955",
            ),
            SimpleNamespace(
                text="catalog-warm must run at 01:30 UTC or after 02:40 UTC to avoid inventory-sync.",
                type="world",
                context="coupling record",
                document_id="COUP-019",
            ),
        ]
        memory = Memory(client=client, bank_id="test-bank")
        agent = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps(
                        {
                            "reply": "Approved. Schedule catalog-warm after the inventory-sync window (≥01:30 UTC, preferably after 02:40 UTC).",
                            "verdict": "APPROVE",
                            "confidence": 95,
                            "citations": ["CHG-0955", "Default rollout pattern for catalog-service."],
                            "safe_steps": ["Schedule catalog-warm >=01:30 UTC"],
                        }
                    )
                )
            ),
        )
        res = agent.run("s-safe", "Deploy catalog-service v7.1: run catalog-warm until hit ratio > 90%, canary 5% then 25% then 100%.", memory_on=True)
        self.assertEqual(res["verdict"], "APPROVE")
        self.assertEqual(res["ungrounded_citations"], [])
        self.assertGreaterEqual(res["confidence"], 90)
        self.assertIn("at 01:30 UTC, or after 02:40 UTC", res["reply"])
        self.assertNotIn("≥01:30", res["reply"])
        self.assertIn("COUP-019", res["grounded_citations"])
        mem_agent = next(a for a in res["council"] if a["id"] == "memory")
        self.assertEqual(mem_agent["stance"], "APPROVE")

    def test_unrequested_friday_dropped_and_inline_ids_synced(self):
        client = FakeHindsightClient()
        client.canned_results = [
            SimpleNamespace(
                text="[INC-2080] Redis eviction policy change logged users out on redis-sessions.",
                type="world",
                context="incident",
                document_id="INC-2080",
            ),
            SimpleNamespace(
                text="[CHG-0931] No Friday checkout-api deploys after 15:00 UTC.",
                type="world",
                context="change",
                document_id="CHG-0931",
            ),
        ]
        memory = Memory(client=client, bank_id="test-bank")
        agent = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    json.dumps(
                        {
                            "reply": "Audit keys without TTL per INC-2080 before increasing TTL.",
                            "verdict": "WARN",
                            "confidence": 80,
                            "citations": [],
                            "safe_steps": ["Check TTLs per INC-2080", "Do not ship Friday after 15:00 UTC per CHG-0931"],
                        }
                    )
                )
            ),
        )
        res = agent.run("s-custom", "Increase Redis session TTL from 30 minutes to 24 hours on checkout-api.", memory_on=True)
        self.assertIn("INC-2080", res["grounded_citations"])
        self.assertNotIn("CHG-0931", res["grounded_citations"])
        self.assertFalse(any("Friday" in s for s in res["safe_steps"]))

    def test_truncated_json_triggers_json_mode_retry_and_never_leaks_raw_json(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")
        calls = []

        def handler(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                # Truncated mid-safe_steps JSON
                return _msg_response(
                    '{"reply": "Block due to INC-2041.", "verdict": "BLOCK", "safe_steps": ["Run warm-up", "if after 15'
                )
            return _msg_response(
                json.dumps(
                    {
                        "reply": "Blocked to prevent cold cache stampede.",
                        "verdict": "BLOCK",
                        "confidence": 92,
                        "citations": [],
                        "safe_steps": ["Do not deploy cold", "Run catalog-warm", "Canary 5% -> 25% -> 100%"],
                    }
                )
            )

        agent = FaultLineAgent(memory=memory, llm=FakeLLM(handler))
        res = agent.run("s-trunc", "Deploy checkout-api and skip cache warm-up", memory_on=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].get("max_tokens"), 1100)
        self.assertEqual(calls[1].get("response_format"), {"type": "json_object"})
        self.assertNotIn('"reply"', res["reply"])
        self.assertNotIn("{", res["reply"])
        self.assertEqual(len(res["safe_steps"]), 3)

    def test_double_truncation_recovers_reply_via_regex_without_raw_json(self):
        client = FakeHindsightClient()
        memory = Memory(client=client, bank_id="test-bank")

        agent = FaultLineAgent(
            memory=memory,
            llm=FakeLLM(
                lambda **_kw: _msg_response(
                    '{"reply": "Recovered summary text without raw JSON.", "verdict": "WARN", "safe_steps": ["Step 1", "cut off...'
                )
            ),
        )
        res = agent.run("s-regex", "Deploy service", memory_on=False)
        self.assertEqual(res["reply"], "Recovered summary text without raw JSON.")
        self.assertEqual(res["safe_steps"], ["Step 1"])
        self.assertNotIn("{", res["reply"])


class TestBandFormatting(unittest.TestCase):
    def test_format_reply_renders_sections(self):
        formatted = _format_reply(
            {
                "verdict": "BLOCK",
                "confidence": 94,
                "grounded_citations": ["INC-2041"],
                "ungrounded_citations": [],
                "reply": "Do not skip cache warm-up.",
                "safe_steps": ["Warm cache", "Canary 5%"],
                "trace": {"model": "openai/gpt-oss-120b", "retained": [], "timing": {"recall_ms": 42, "total_ms": 310}},
            }
        )
        self.assertIn("**[BLOCK]** (Confidence: 94%)", formatted)
        self.assertIn("Grounded in: INC-2041", formatted)
        self.assertIn("1. Warm cache", formatted)
        self.assertIn("Recall: 42 ms", formatted)


if __name__ == "__main__":
    unittest.main()
