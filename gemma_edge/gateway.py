"""AI Gateway streaming client using OBO user tokens.

Calls a Databricks Model Serving endpoint through the OpenAI-compatible
interface, passing the authenticated user's token so AI Gateway applies
per-user rate limits, guardrails, usage tracking, and UC governance.

For deep-mode (escalate + depth=deep), enables Claude's extended thinking
via the `thinking` extra_body parameter and normalizes the streamed thinking
content into Gemma's `<|channel>thought\\n...<channel|>` framing so the
existing frontend parser works unchanged.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from typing import Any

from openai import OpenAI

logger = logging.getLogger(__name__)

SERVING_ENDPOINT = os.environ.get("SERVING_ENDPOINT", "databricks-claude-sonnet-4-6")
THINKING_BUDGET_TOKENS = int(os.environ.get("THINKING_BUDGET_TOKENS", "2048"))

THINK_OPEN = "<|channel>thought\n"
THINK_CLOSE = "<channel|>"


def _get_host() -> str:
    host = os.environ.get("DATABRICKS_HOST", "")
    if not host:
        from databricks.sdk import WorkspaceClient
        host = WorkspaceClient().config.host
    if host and not host.startswith("http"):
        host = f"https://{host}"
    return host.rstrip("/")


def _resolve_token(user_token: str | None) -> str:
    """Use the user's OBO token when available; otherwise fall back to app SP
    credentials (via WorkspaceClient) for local dev and background ops."""
    if user_token:
        return user_token
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    auth = w.config.authenticate()
    return auth.get("Authorization", "").replace("Bearer ", "")


def _build_client(user_token: str | None) -> OpenAI:
    host = _get_host()
    token = _resolve_token(user_token)
    return OpenAI(api_key=token, base_url=f"{host}/serving-endpoints")


def _coerce_text(val: Any) -> str:
    """Flatten Claude's structured content blocks into a plain string.

    Claude with extended thinking streams deltas as lists of blocks like
    [{"type": "thinking_delta", "thinking": "..."}, {"type": "text_delta", "text": "..."}].
    Standard OpenAI streams deliver plain strings. Normalize to a string.
    """
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        out = ""
        for block in val:
            if isinstance(block, str):
                out += block
            elif isinstance(block, dict):
                for k in ("text", "thinking", "reasoning_content", "reasoning", "content"):
                    v = block.get(k)
                    if isinstance(v, str):
                        out += v
                        break
        return out
    return ""


def _extract_reasoning(delta_dict: dict[str, Any]) -> str:
    """Claude extended thinking may arrive under several field names and as a
    list of structured blocks. Check all known variants and coerce to string."""
    # First check dedicated reasoning fields
    for key in ("reasoning_content", "reasoning", "thinking"):
        s = _coerce_text(delta_dict.get(key))
        if s:
            return s
    # Content may also be a list of blocks where some are thinking/reasoning
    content = delta_dict.get("content")
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in (
                "thinking", "thinking_delta", "reasoning", "reasoning_delta"
            ):
                for k in ("thinking", "reasoning", "text"):
                    v = block.get(k)
                    if isinstance(v, str):
                        parts.append(v)
                        break
        if parts:
            return "".join(parts)
    return ""


def _extract_text_content(delta_dict: dict[str, Any]) -> str:
    """Extract plain text content, skipping thinking/reasoning blocks."""
    content = delta_dict.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in ("text", "text_delta"):
                v = block.get("text")
                if isinstance(v, str):
                    parts.append(v)
        return "".join(parts)
    return ""


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _make_chunk(chunk_id: str, model: str, created: int, content: str) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"content": content}, "finish_reason": None}
        ],
    }


def _make_final_chunk(chunk_id: str, model: str, created: int, finish_reason: str) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }


def stream_gateway(
    *,
    user_token: str | None,
    messages: list[dict],
    thinking: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    endpoint: str | None = None,
) -> Iterator[str]:
    """Stream a chat completion from the serving endpoint, yielding SSE strings.

    When thinking=True, normalizes Claude's reasoning_content stream into
    Gemma's <|channel>thought\\n...<channel|> framing.
    """
    client = _build_client(user_token)
    model_id = endpoint or SERVING_ENDPOINT

    # Claude requires max_tokens > thinking.budget_tokens. Guarantee at least
    # 1024 tokens of response budget beyond the thinking budget.
    effective_max_tokens = (
        max(max_tokens, THINKING_BUDGET_TOKENS + 1024) if thinking else max_tokens
    )

    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": effective_max_tokens,
        "stream": True,
    }
    if thinking:
        # Claude extended thinking requires temperature=1 and top_p>=0.95 (or unset).
        # We force temperature=1 and omit top_p so the provider default applies.
        kwargs["temperature"] = 1.0
        kwargs["extra_body"] = {
            "thinking": {"type": "enabled", "budget_tokens": THINKING_BUDGET_TOKENS}
        }
    else:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p

    logger.info("GATEWAY: model=%s thinking=%s obo=%s", model_id, thinking, user_token is not None)

    t_start = time.monotonic()
    token_count = 0
    # state: "none" — no output yet; "thinking" — inside <|channel>thought…; "content" — post-thinking
    state = "none"
    last_chunk_id = ""
    last_model = model_id
    last_created = int(time.time())
    finish_reason: str | None = None

    stream = client.chat.completions.create(**kwargs)
    try:
        for chunk in stream:
            last_chunk_id = chunk.id or last_chunk_id
            last_model = chunk.model or last_model
            last_created = chunk.created or last_created

            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta is None:
                continue
            delta_dict = delta.model_dump() if hasattr(delta, "model_dump") else dict(delta)

            reasoning = _extract_reasoning(delta_dict)
            content = _extract_text_content(delta_dict)

            out = ""
            if reasoning:
                if state == "none":
                    out += THINK_OPEN
                    state = "thinking"
                elif state == "content":
                    # reasoning after content started — unusual; ignore tag transitions
                    pass
                out += reasoning
            if content:
                if state == "thinking":
                    out += THINK_CLOSE
                    state = "content"
                elif state == "none":
                    state = "content"
                out += content

            if out:
                token_count += 1
                yield _sse(_make_chunk(last_chunk_id or "gw", last_model, last_created, out))

            if choice.finish_reason:
                finish_reason = choice.finish_reason

        # Close an unterminated thinking block defensively
        if state == "thinking":
            yield _sse(_make_chunk(last_chunk_id or "gw", last_model, last_created, THINK_CLOSE))

        yield _sse(_make_final_chunk(
            last_chunk_id or "gw", last_model, last_created, finish_reason or "stop"
        ))
    finally:
        elapsed = time.monotonic() - t_start
        logger.info(
            "GATEWAY: done — %d chunks, %.2fs, state=%s, finish=%s",
            token_count, elapsed, state, finish_reason,
        )
