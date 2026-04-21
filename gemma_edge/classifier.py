"""Tiered routing classifier using local Gemma with grammar-constrained JSON output.

Classifies incoming user queries on two dimensions:

- tier: "local" (handle with Gemma 4 E4B) vs "escalate" (route through AI Gateway
        to a larger model under Unity Catalog governance)
- depth: "quick" (single-pass generation) vs "deep" (engage thinking mode for
         step-by-step reasoning)

Uses llama-cpp-python's LlamaGrammar.from_json_schema to constrain token
generation so the output is always valid JSON matching the schema. Runs at
low temperature for deterministic classification.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Literal

from llama_cpp import Llama, LlamaGrammar

logger = logging.getLogger(__name__)

Tier = Literal["local", "escalate"]
Depth = Literal["quick", "deep"]

CLASSIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "tier": {"type": "string", "enum": ["local", "escalate"]},
        "depth": {"type": "string", "enum": ["quick", "deep"]},
        "reason": {"type": "string", "maxLength": 160},
    },
    "required": ["tier", "depth", "reason"],
    "additionalProperties": False,
}

_CLASSIFIER_SYSTEM = """You are a query router for a tiered LLM system. Classify the user's query on two dimensions and output strict JSON.

tier:
  "local"    — handle with a small 4B edge model. Use for greetings, simple factual questions, short formatting/rewriting, basic lookups, small code snippets.
  "escalate" — route to a larger governed model. Use for complex analysis, long code generation, multi-step business reasoning, nuanced domain expertise, or tasks needing high-quality output.

depth:
  "quick" — one-pass generation. Use when the answer is straightforward.
  "deep"  — engage chain-of-thought / thinking mode. Use for math, logic puzzles, multi-step reasoning, debugging, planning.

Output one compact JSON object with keys: tier, depth, reason. The reason is a short sentence (under 120 chars) explaining the choice."""

_grammar: LlamaGrammar | None = None


def _get_grammar() -> LlamaGrammar:
    global _grammar
    if _grammar is None:
        _grammar = LlamaGrammar.from_json_schema(json.dumps(CLASSIFIER_SCHEMA))
    return _grammar


@dataclass(frozen=True)
class Routing:
    tier: Tier
    depth: Depth
    reason: str
    latency_ms: int


def _last_user_message(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def classify_query(model: Llama, messages: list[dict]) -> Routing:
    """Run a grammar-constrained classification call on the user's latest message."""
    user_query = _last_user_message(messages)
    if not user_query:
        return Routing(
            tier="local", depth="quick", reason="empty query", latency_ms=0
        )

    classifier_messages = [
        {"role": "system", "content": _CLASSIFIER_SYSTEM},
        {"role": "user", "content": f"Classify this query:\n\n{user_query}"},
    ]

    t0 = time.monotonic()
    try:
        response = model.create_chat_completion(
            messages=classifier_messages,
            max_tokens=128,
            temperature=0.1,
            top_p=1.0,
            grammar=_get_grammar(),
        )
        raw = response["choices"][0]["message"]["content"]
        parsed = json.loads(raw)
        latency_ms = int((time.monotonic() - t0) * 1000)
        routing = Routing(
            tier=parsed["tier"],
            depth=parsed["depth"],
            reason=parsed.get("reason", "").strip() or "(no reason)",
            latency_ms=latency_ms,
        )
        logger.info(
            "CLASSIFIER: tier=%s depth=%s latency=%dms reason=%r",
            routing.tier, routing.depth, routing.latency_ms, routing.reason,
        )
        return routing
    except Exception as e:
        logger.warning("Classifier failed, defaulting to local/quick: %s", e)
        return Routing(
            tier="local",
            depth="quick",
            reason=f"classifier failed: {type(e).__name__}",
            latency_ms=int((time.monotonic() - t0) * 1000),
        )
