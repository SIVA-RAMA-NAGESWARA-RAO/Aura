from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import Message


DEFAULT_SYSTEM_PROMPT = (
    "You are Aura, a helpful, concise, and honest AI assistant. "
    "Answer clearly and directly. If you are unsure, say so. "
    "Follow the user's instructions carefully and stay on topic."
)


@dataclass(frozen=True)
class PromptConfig:
    """Structured prompt configuration.

    Keeps prompting concerns explicit and auditable: the system prompt is always
    applied first, conversation history is normalized, and the final user turn is
    validated before inference.
    """

    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def normalize_messages(
    messages: Iterable[Message],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """Normalize incoming messages into a clean chat-format list.

    Rules:
    - Exactly one system prompt is placed at the front (the configured system
      prompt). If the client supplies system messages, their content is appended
      to the configured system prompt as additional instructions so the server's
      baseline behavior is preserved.
    - Empty/whitespace-only messages are dropped.
    - Roles are preserved in order for user/assistant turns.
    """

    system_parts: list[str] = [system_prompt.strip()]
    turns: list[dict[str, str]] = []

    for msg in messages:
        content = (msg.content or "").strip()
        if not content:
            continue
        if msg.role == "system":
            # Treat client system messages as additional instructions.
            if content != system_prompt.strip():
                system_parts.append(content)
            continue
        if msg.role in ("user", "assistant"):
            turns.append({"role": msg.role, "content": content})

    if not turns:
        raise ValueError("At least one non-empty user message is required.")

    # Ensure the conversation ends with a user turn.
    if turns[-1]["role"] != "user":
        raise ValueError("The last non-system message must be from the user.")

    system_text = "\n\n".join(part for part in system_parts if part)
    return [{"role": "system", "content": system_text}, *turns]


def build_prompt_text(tokenizer, messages: list[dict[str, str]]) -> str:
    """Render messages into a model-ready prompt string.

    Uses the tokenizer's chat template when available (Qwen2.5-Instruct provides
    one), falling back to a simple ChatML-style format.
    """

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # Fallback: minimal ChatML-style prompt.
    lines: list[str] = []
    for m in messages:
        lines.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    lines.append("<|im_start|>assistant\n")
    return "\n".join(lines)
