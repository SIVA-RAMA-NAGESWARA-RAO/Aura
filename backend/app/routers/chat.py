from __future__ import annotations

import json
import time
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..config import get_settings
from ..conversation import ConversationStore
from ..models import (
    ChatRequest,
    ChatResponse,
    ChatResponseMessage,
    ErrorResponse,
    Message,
    SessionResetRequest,
    SessionResetResponse,
    Usage,
)
from ..prompting import build_prompt_text, normalize_messages

router = APIRouter(prefix="/api/v1", tags=["chat"])


def _get_engine(request: Request):
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")
    return engine


def _get_store(request: Request) -> ConversationStore:
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Conversation store not initialized.")
    return store


def _new_id() -> str:
    return f"aura-{uuid.uuid4().hex[:16]}"


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Generate a chat completion",
)
async def chat(request: Request, body: ChatRequest) -> ChatResponse:
    settings = get_settings()
    engine = _get_engine(request)
    store = _get_store(request)

    # Resolve conversation history.
    incoming_messages = list(body.messages)
    if body.session_id:
        history = await store.get_history(body.session_id)
        # If the client sent a full history, prefer it; otherwise merge server history.
        # Heuristic: if only the latest user message was sent, prepend server history.
        non_system_incoming = [m for m in incoming_messages if m.role != "system"]
        if len(non_system_incoming) == 1 and history:
            incoming_messages = history + incoming_messages

    try:
        normalized = normalize_messages(incoming_messages, system_prompt=settings.system_prompt)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    prompt_text = build_prompt_text(engine.tokenizer, normalized) if engine.tokenizer else _fallback_prompt(normalized)

    from ..inference import run_in_thread

    try:
        result = await run_in_thread(
            engine.generate,
            prompt_text,
            max_new_tokens=body.max_new_tokens,
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
            repetition_penalty=body.repetition_penalty,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    response = ChatResponse(
        id=_new_id(),
        created=int(time.time()),
        model=settings.model_id,
        message=ChatResponseMessage(role="assistant", content=result.text),
        usage=Usage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        ),
        session_id=body.session_id,
        finish_reason=result.finish_reason,  # type: ignore[arg-type]
    )

    # Persist context.
    if body.session_id:
        user_only = [m for m in incoming_messages if m.role != "system"]
        # Only append the latest user turn (the last one) to avoid duplicating history.
        last_user = [m for m in reversed(user_only) if m.role == "user"]
        to_append = [last_user[0]] if last_user else []
        await store.append_exchange(
            body.session_id,
            user_messages=to_append,
            assistant_message=Message(role="assistant", content=result.text),
        )

    return response


@router.post(
    "/chat/stream",
    summary="Stream a chat completion (SSE)",
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def chat_stream(request: Request, body: ChatRequest) -> StreamingResponse:
    settings = get_settings()
    engine = _get_engine(request)
    store = _get_store(request)

    incoming_messages = list(body.messages)
    if body.session_id:
        history = await store.get_history(body.session_id)
        non_system_incoming = [m for m in incoming_messages if m.role != "system"]
        if len(non_system_incoming) == 1 and history:
            incoming_messages = history + incoming_messages

    try:
        normalized = normalize_messages(incoming_messages, system_prompt=settings.system_prompt)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    prompt_text = build_prompt_text(engine.tokenizer, normalized) if engine.tokenizer else _fallback_prompt(normalized)

    response_id = _new_id()
    created = int(time.time())

    async def event_generator() -> AsyncIterator[str]:
        # Initial event with metadata.
        meta = {
            "id": response_id,
            "object": "chat.completion.chunk",
            "model": settings.model_id,
            "created": created,
            "session_id": body.session_id,
        }
        yield f"event: meta\ndata: {json.dumps(meta, ensure_ascii=False)}\n\n"

        full_text_parts: list[str] = []
        try:
            # Run the blocking streamer in a thread and relay chunks.
            import asyncio
            import queue
            import threading

            q: queue.Queue[str | None | Exception] = queue.Queue()

            def producer():
                try:
                    for chunk in engine.generate_stream(
                        prompt_text,
                        max_new_tokens=body.max_new_tokens,
                        temperature=body.temperature,
                        top_p=body.top_p,
                        top_k=body.top_k,
                        repetition_penalty=body.repetition_penalty,
                    ):
                        q.put(chunk)
                    q.put(None)
                except Exception as ex:
                    q.put(ex)

            t = threading.Thread(target=producer, daemon=True)
            t.start()

            while True:
                item = await asyncio.to_thread(q.get)
                if item is None:
                    break
                if isinstance(item, Exception):
                    err = {"error": str(item)}
                    yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"
                    return
                full_text_parts.append(item)
                payload = {
                    "id": response_id,
                    "delta": {"content": item},
                }
                yield f"event: token\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

            full_text = "".join(full_text_parts).strip()
            done_payload = {
                "id": response_id,
                "done": True,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": full_text},
            }
            yield f"event: done\ndata: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

            # Persist context after stream completes.
            if body.session_id:
                user_only = [m for m in incoming_messages if m.role != "system"]
                last_user = [m for m in reversed(user_only) if m.role == "user"]
                to_append = [last_user[0]] if last_user else []
                await store.append_exchange(
                    body.session_id,
                    user_messages=to_append,
                    assistant_message=Message(role="assistant", content=full_text),
                )

        except Exception as e:
            err = {"error": str(e)}
            yield f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/session/reset",
    response_model=SessionResetResponse,
    summary="Clear server-side conversation history for a session",
)
async def reset_session(request: Request, body: SessionResetRequest) -> SessionResetResponse:
    store = _get_store(request)
    cleared = await store.reset(body.session_id)
    return SessionResetResponse(status="ok", session_id=body.session_id, cleared=cleared)


def _fallback_prompt(messages: list[dict[str, str]]) -> str:
    # Used in demo mode when no tokenizer is loaded.
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)
