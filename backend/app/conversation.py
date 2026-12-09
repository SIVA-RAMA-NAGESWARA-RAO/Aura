from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from .models import Message


@dataclass
class ConversationSession:
    session_id: str
    messages: list[Message] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.updated_at = time.time()


class ConversationStore:
    """In-memory conversation context manager.

    Responsibilities:
    - maintain per-session message history when a session_id is supplied
    - trim history to a bounded number of turns
    - expire stale sessions (TTL)
    - provide safe concurrent access within a single process

    This is intentionally lightweight and dependency-free. For multi-replica
    deployments, swap this for a shared store (Redis/Postgres) behind the same
    interface.
    """

    def __init__(self, *, max_turns: int = 20, ttl_seconds: int = 6 * 3600, max_sessions: int = 1000):
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._sessions: dict[str, ConversationSession] = {}
        self._lock = asyncio.Lock()

    async def get_history(self, session_id: str) -> list[Message]:
        async with self._lock:
            self._purge_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                return []
            session.touch()
            return list(session.messages)

    async def append_exchange(
        self,
        session_id: str,
        *,
        user_messages: list[Message],
        assistant_message: Message,
    ) -> list[Message]:
        """Persist the latest exchange and return the updated history.

        We store only user/assistant turns (system prompts are managed by the
        prompting layer so they stay consistent across deployments).
        """
        async with self._lock:
            self._purge_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                session = ConversationSession(session_id=session_id)
                self._sessions[session_id] = session

            # Only persist non-system messages from the incoming request.
            for m in user_messages:
                if m.role in ("user", "assistant"):
                    session.messages.append(Message(role=m.role, content=m.content))
            session.messages.append(assistant_message)

            # Trim to last N turns (a turn = one user+assistant pair; keep system out).
            session.messages = self._trim_messages(session.messages)
            session.touch()
            self._enforce_capacity_locked()
            return list(session.messages)

    async def reset(self, session_id: str) -> bool:
        async with self._lock:
            existed = session_id in self._sessions
            self._sessions.pop(session_id, None)
            return existed

    async def count(self) -> int:
        async with self._lock:
            self._purge_expired_locked()
            return len(self._sessions)

    def _trim_messages(self, messages: list[Message]) -> list[Message]:
        # Keep at most max_turns user messages and their corresponding assistants.
        # Simple approach: keep the last (max_turns * 2) non-system messages.
        max_messages = max(2, self.max_turns * 2)
        if len(messages) <= max_messages:
            return messages
        return messages[-max_messages:]

    def _purge_expired_locked(self) -> None:
        now = time.time()
        expired = [sid for sid, s in self._sessions.items() if (now - s.updated_at) > self.ttl_seconds]
        for sid in expired:
            del self._sessions[sid]

    def _enforce_capacity_locked(self) -> None:
        if len(self._sessions) <= self.max_sessions:
            return
        # Evict oldest-updated sessions first.
        ordered = sorted(self._sessions.values(), key=lambda s: s.updated_at)
        to_evict = len(self._sessions) - self.max_sessions
        for session in ordered[:to_evict]:
            self._sessions.pop(session.session_id, None)
