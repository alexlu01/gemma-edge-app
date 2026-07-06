import asyncio
import json
import logging
import os
import time as _time
from typing import Literal

import mlflow
from mlflow.entities import SpanType

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from gemma_edge.classifier import Routing, classify_query
from gemma_edge.gateway import SERVING_ENDPOINT, stream_gateway
from gemma_edge.model import get_model
from gemma_edge.obo import UserAuth, get_user_auth
from gemma_edge.stream_cache import stream_cache

logger = logging.getLogger(__name__)
router = APIRouter()

LOCAL_MODEL_ID = "gemma-4-e4b"
CLASSIFIER_ENABLED = os.environ.get("CLASSIFIER_ENABLED", "true").lower() == "true"
# When true, the escalation path uses the user's OBO token so AI Gateway applies
# per-user governance. When false (default), it uses the app service principal.
# OBO for Model Serving via Databricks Apps requires a user_api_scope that is not
# yet publicly documented; the SP fallback matches what every other Databricks
# App does today and still benefits from endpoint-level guardrails & rate limits.
USE_OBO_FOR_GATEWAY = os.environ.get("USE_OBO_FOR_GATEWAY", "false").lower() == "true"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant running as Gemma 4 E4B on CPU. "
    "Be concise and direct. Avoid unnecessary preamble or filler. "
    "Use markdown formatting when it aids readability. "
    "If a question is ambiguous, give the most likely answer rather than listing every possibility."
)

THINK_OPEN = "<|channel>thought\n"
THINK_CLOSE = "<channel|>"

RoutingMode = Literal["auto", "local_only", "always_escalate"]
DepthMode = Literal["auto", "off", "on"]


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = LOCAL_MODEL_ID
    messages: list[Message]
    max_tokens: int = Field(default=512, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=500)
    repeat_penalty: float = Field(default=1.1, ge=1.0, le=2.0)
    stream: bool = False
    routing_mode: RoutingMode = "auto"
    depth_mode: DepthMode = "auto"


def _build_messages(request_messages: list[Message]) -> tuple[list[dict], bool]:
    messages = [{"role": m.role, "content": m.content} for m in request_messages]
    injected = False
    if not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
        injected = True
    return messages, injected


_thinking_formatter = None


def _get_thinking_formatter(model):
    global _thinking_formatter
    if _thinking_formatter is not None:
        return _thinking_formatter
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    template = model.metadata.get("tokenizer.chat_template", "")
    bos = model.detokenize([model.token_bos()], special=True).decode("utf-8")
    eos = model.detokenize([model.token_eos()], special=True).decode("utf-8")
    _thinking_formatter = Jinja2ChatFormatter(
        template=template, eos_token=eos, bos_token=bos
    )
    return _thinking_formatter


def _render_thinking_prompt(model, messages: list[dict]) -> list[int]:
    """Tokenize the thinking-enabled prompt with special tokens correctly encoded."""
    formatter = _get_thinking_formatter(model)
    result = formatter(messages=messages, enable_thinking=True)
    return model.tokenize(result.prompt.encode("utf-8"), add_bos=False, special=True)


def _parse_thinking(text: str) -> tuple[str, str]:
    if not text.startswith(THINK_OPEN):
        return "", text
    close_idx = text.find(THINK_CLOSE)
    if close_idx == -1:
        return text[len(THINK_OPEN):], ""
    return text[len(THINK_OPEN):close_idx], text[close_idx + len(THINK_CLOSE):]


def _resolve_routing(
    model, messages: list[dict], routing_mode: RoutingMode, depth_mode: DepthMode,
) -> tuple[Routing, str]:
    """Apply user overrides on top of classifier output.

    Returns the effective Routing and a short source label for logging/traces
    ('classifier', 'user_override', 'classifier_disabled').
    """
    classified: Routing | None = None

    if routing_mode == "auto" and depth_mode == "auto" and CLASSIFIER_ENABLED:
        classified = classify_query(model, messages)
        return classified, "classifier"

    if routing_mode != "auto" or depth_mode != "auto":
        # At least one dimension is overridden — only run classifier if we still need
        # the other dimension from it.
        needs_tier = routing_mode == "auto"
        needs_depth = depth_mode == "auto"
        if (needs_tier or needs_depth) and CLASSIFIER_ENABLED:
            classified = classify_query(model, messages)

        tier = (
            "escalate" if routing_mode == "always_escalate"
            else "local" if routing_mode == "local_only"
            else (classified.tier if classified else "local")
        )
        depth = (
            "deep" if depth_mode == "on"
            else "quick" if depth_mode == "off"
            else (classified.depth if classified else "quick")
        )
        reason_parts = []
        if routing_mode != "auto":
            reason_parts.append(f"user forced tier={routing_mode}")
        if depth_mode != "auto":
            reason_parts.append(f"user forced depth={depth_mode}")
        if classified:
            reason_parts.append(f"classifier: {classified.reason}")
        return (
            Routing(
                tier=tier, depth=depth,
                reason="; ".join(reason_parts) or "user override",
                latency_ms=classified.latency_ms if classified else 0,
            ),
            "user_override",
        )

    return (
        Routing(tier="local", depth="quick", reason="classifier disabled", latency_ms=0),
        "classifier_disabled",
    )


def _routing_model_id(tier: str) -> str:
    return LOCAL_MODEL_ID if tier == "local" else SERVING_ENDPOINT


@router.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {"id": LOCAL_MODEL_ID, "object": "model", "owned_by": "google"},
            {"id": SERVING_ENDPOINT, "object": "model", "owned_by": "databricks-ai-gateway"},
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    user_auth: UserAuth = Depends(get_user_auth),
):
    try:
        model = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    inference_params = {
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "repeat_penalty": request.repeat_penalty,
    }

    if request.stream:
        return StreamingResponse(
            _stream(model, request, inference_params, user_auth),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    return _non_streaming(model, request, inference_params)


def _non_streaming(model, request: ChatCompletionRequest, inference_params: dict):
    """Non-streaming path always runs locally with no thinking — used by non-UI callers."""
    with mlflow.start_span(name="chat_completions", span_type=SpanType.CHAIN) as root:
        root.set_inputs({
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": False,
            **inference_params,
        })
        messages, _ = _build_messages(request.messages)
        gen_kwargs = dict(
            max_tokens=inference_params["max_tokens"],
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            repeat_penalty=request.repeat_penalty,
        )
        response = model.create_chat_completion(messages=messages, **gen_kwargs)
        output_text = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        root.set_outputs({"content": output_text, "usage": response.get("usage", {})})
    return response


def _local_stream_iter(model, messages: list[dict], depth: str, params: dict):
    """Yields chunk dicts (OpenAI-format) from local Gemma inference."""
    gen_kwargs = dict(
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
        top_k=params["top_k"],
        repeat_penalty=params["repeat_penalty"],
        stream=True,
    )
    if depth == "deep":
        tokens = _render_thinking_prompt(model, messages)
        for chunk in model.create_completion(prompt=tokens, **gen_kwargs):
            text = chunk["choices"][0]["text"]
            yield {
                "id": chunk["id"],
                "model": chunk["model"],
                "created": chunk["created"],
                "object": "chat.completion.chunk",
                "choices": [{
                    "index": 0,
                    "delta": {"content": text} if text else {},
                    "finish_reason": chunk["choices"][0].get("finish_reason"),
                }],
            }
    else:
        for chunk in model.create_chat_completion(messages=messages, **gen_kwargs):
            yield chunk


def _gateway_stream_iter(user_token: str | None, messages: list[dict], depth: str, params: dict):
    """Yields chunk dicts (OpenAI-format) by parsing SSE strings from the gateway."""
    for sse_str in stream_gateway(
        user_token=user_token,
        messages=messages,
        thinking=(depth == "deep"),
        max_tokens=params["max_tokens"],
        temperature=params["temperature"],
        top_p=params["top_p"],
    ):
        # sse_str is "data: {...}\n\n" — extract the dict so the outer loop
        # can re-serialize with consistent cache/accumulate behavior.
        if sse_str.startswith("data: "):
            payload = sse_str[6:].strip()
            if payload and payload != "[DONE]":
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    logger.warning("GATEWAY: bad SSE payload, skipping")


async def _stream(
    model, request: ChatCompletionRequest, inference_params: dict, user_auth: UserAuth,
):
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    accumulated = ""
    t_start = _time.monotonic()
    token_count = 0
    keepalive_count = 0

    stream_id = stream_cache.create_stream()
    yield f"event: stream_id\ndata: {json.dumps({'stream_id': stream_id})}\n\n"

    with mlflow.start_span(name="chat_completions", span_type=SpanType.CHAIN) as root:
        root.set_inputs({
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "stream": True,
            "routing_mode": request.routing_mode,
            "depth_mode": request.depth_mode,
            "user_email": user_auth.email,
            "obo_auth": user_auth.has_obo,
            **inference_params,
        })

        messages, injected = _build_messages(request.messages)

        # --- Routing decision ---
        with mlflow.start_span(name="routing_decision", span_type=SpanType.CHAIN) as rs:
            rs.set_inputs({
                "routing_mode": request.routing_mode,
                "depth_mode": request.depth_mode,
                "latest_user_message": next(
                    (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
                ),
            })
            routing, source = _resolve_routing(
                model, messages, request.routing_mode, request.depth_mode
            )
            tier, depth = routing.tier, routing.depth
            model_id = _routing_model_id(tier)
            rs.set_outputs({
                "tier": tier, "depth": depth, "reason": routing.reason,
                "source": source, "classifier_latency_ms": routing.latency_ms,
                "model": model_id,
            })

        # Emit routing metadata as a named SSE event (not cached — client tracks it once)
        routing_payload = {
            "tier": tier,
            "depth": depth,
            "reason": routing.reason,
            "model": model_id,
            "source": source,
        }
        yield f"event: routing\ndata: {json.dumps(routing_payload)}\n\n"
        logger.info(
            "STREAM [%s]: tier=%s depth=%s model=%s source=%s",
            stream_id, tier, depth, model_id, source,
        )

        # --- Inference ---
        span_type = SpanType.CHAT_MODEL
        span_name = "local_inference" if tier == "local" else "gateway_inference"
        with mlflow.start_span(name=span_name, span_type=span_type) as ms:
            ms.set_inputs({
                "messages": messages, "tier": tier, "depth": depth, "model": model_id,
                **inference_params,
            })
            ms.set_attributes({
                "tier": tier, "depth": depth, "model": model_id,
                "user_email": user_auth.email or "local-dev",
                "obo_auth": user_auth.has_obo,
                "system_prompt_injected": injected,
            })

            def _generate():
                try:
                    if tier == "local":
                        iterator = _local_stream_iter(model, messages, depth, inference_params)
                    else:
                        gateway_token = user_auth.token if USE_OBO_FOR_GATEWAY else None
                        logger.info(
                            "STREAM [%s]: gateway auth=%s (obo_available=%s)",
                            stream_id,
                            "obo" if gateway_token else "app_sp",
                            user_auth.has_obo,
                        )
                        iterator = _gateway_stream_iter(
                            gateway_token, messages, depth, inference_params,
                        )
                    for chunk in iterator:
                        loop.call_soon_threadsafe(queue.put_nowait, chunk)
                except Exception as e:
                    logger.error("STREAM [%s]: generation error: %s", stream_id, e, exc_info=True)
                    loop.call_soon_threadsafe(queue.put_nowait, e)
                loop.call_soon_threadsafe(queue.put_nowait, None)

            loop.run_in_executor(None, _generate)

            yield ": stream-start\n\n"

            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=5.0)
                    except asyncio.TimeoutError:
                        keepalive_count += 1
                        elapsed = _time.monotonic() - t_start
                        logger.info(
                            "STREAM [%s]: keep-alive #%d at %.1fs (tokens=%d)",
                            stream_id, keepalive_count, elapsed, token_count,
                        )
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        break
                    if isinstance(item, Exception):
                        break

                    choices = item.get("choices", [])
                    if choices:
                        delta_content = choices[0].get("delta", {}).get("content", "")
                        if delta_content:
                            accumulated += delta_content
                            token_count += 1
                            if token_count == 1:
                                logger.info(
                                    "STREAM [%s]: first token at %.1fs",
                                    stream_id, _time.monotonic() - t_start,
                                )

                    chunk_str = f"data: {json.dumps(item)}\n\n"
                    stream_cache.append_chunk(stream_id, chunk_str)
                    yield chunk_str
            finally:
                elapsed = _time.monotonic() - t_start
                logger.info(
                    "STREAM [%s]: done — %d chunks, %d keep-alives, %.1fs",
                    stream_id, token_count, keepalive_count, elapsed,
                )
                thinking_text, response_text = _parse_thinking(accumulated)
                ms.set_outputs({"content": response_text or accumulated})
                ms.set_attributes({"thinking_content": thinking_text or None})

        done_str = "data: [DONE]\n\n"
        stream_cache.append_chunk(stream_id, done_str)
        stream_cache.mark_done(stream_id)
        yield done_str
        root.set_outputs({
            "content": accumulated, "tier": tier, "depth": depth, "model": model_id,
        })


@router.get("/v1/chat/stream/{stream_id}")
async def resume_stream(stream_id: str, request: Request):
    cached = stream_cache.get_stream(stream_id)
    if cached is None:
        raise HTTPException(status_code=404, detail="Stream not found or expired")

    try:
        cursor = max(0, int(request.headers.get("X-Stream-Cursor", "0")))
    except ValueError:
        cursor = 0
    logger.info(
        "RESUME [%s]: cursor=%d cached=%d done=%s",
        stream_id, cursor, len(cached.chunks), cached.done,
    )

    async def _resume():
        nonlocal cursor
        while cursor < len(cached.chunks):
            yield cached.chunks[cursor]
            cursor += 1
        if cached.done:
            return
        event = stream_cache.register_waiter(stream_id)
        if event is None:
            return
        try:
            while not cached.done:
                while cursor < len(cached.chunks):
                    yield cached.chunks[cursor]
                    cursor += 1
                if cached.done:
                    break
                event.clear()
                try:
                    await asyncio.wait_for(event.wait(), timeout=5.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            stream_cache.unregister_waiter(stream_id, event)

    return StreamingResponse(
        _resume(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
