from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------- Request schemas ----------


class Message(BaseModel):
    role: Literal["system", "user", "assistant"] = Field(
        ..., description="Role of the message author."
    )
    content: str = Field(..., min_length=1, max_length=16000, description="Message content.")


class ChatRequest(BaseModel):
    messages: list[Message] = Field(
        ...,
        min_length=1,
        description="Conversation messages in chronological order. The last user message is the prompt.",
    )
    session_id: str | None = Field(
        default=None,
        description="Optional session id for server-side conversation context management. "
        "When provided, the server maintains history for this session.",
        max_length=128,
    )
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=500)
    repetition_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    stream: bool = Field(default=False, description="If true, stream tokens via SSE.")


class SessionResetRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)


# ---------- Response schemas ----------


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    model: str
    created: int
    message: ChatResponseMessage
    usage: Usage
    session_id: str | None = None
    finish_reason: Literal["stop", "length", "error"] = "stop"


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    model_id: str
    model_loaded: bool
    device: str | None = None
    quantization: str
    demo_mode: bool


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


class SessionResetResponse(BaseModel):
    status: Literal["ok"]
    session_id: str
    cleared: bool
