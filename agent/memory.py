"""agent/memory.py - conversation memory (the "state" layer of the app).

LangChain 1.x moved short-term memory into its agent framework and deprecated the
old `BaseChatMessageHistory` helpers, so this project keeps the memory explicit:
one list of LangChain messages per browser session, replayed into the prompt on
every turn and trimmed to the last few exchanges.

Two things come out of that. Follow-up questions work ("and the second one?"),
and the context window cannot grow without bound, which is the point the RAG
section makes about state: the model remembers nothing, the app remembers for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass
class SessionMemory:
    """The message history of one conversation."""

    messages: list[BaseMessage] = field(default_factory=list)

    def add_turn(self, question: str, answer: str) -> None:
        self.messages.append(HumanMessage(content=question))
        self.messages.append(AIMessage(content=answer))

    def trimmed(self, turns: int) -> list[BaseMessage]:
        """The last `turns` exchanges (two messages each), oldest first."""
        if turns <= 0:
            return []
        return self.messages[-turns * 2 :]

    def clear(self) -> None:
        self.messages.clear()

    def as_dicts(self) -> list[dict]:
        return [{"role": message.type, "content": message.content} for message in self.messages]


class MemoryStore:
    """One SessionMemory per session id, created on first use."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionMemory] = {}

    def get(self, session_id: str) -> SessionMemory:
        return self._sessions.setdefault(session_id or "default", SessionMemory())

    def reset(self, session_id: str) -> None:
        self._sessions.pop(session_id or "default", None)

    def sessions(self) -> list[str]:
        return sorted(self._sessions)
