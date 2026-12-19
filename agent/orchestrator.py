"""agent/orchestrator.py - routing + tool calling + reflection over the RAG pipeline.

One question goes through this flow:

    question
      -> ROUTE       rule match first (cheap), otherwise the router chain picks
                     docs / summarize / general
      -> PLAN        the planner chain turns the question into JSON tool calls
      -> ACT         each call runs through the LangChain tools; the passages are
                     collected and de-duplicated
      -> ANSWER      the grounded chain answers from the numbered context only
      -> REFLECT     the critic chain checks the answer against the context;
                     one revision if it finds unsupported claims
      -> STATE       the exchange is appended to the session's message history

Every stage appends to `steps`, so the UI can show what the agent actually did.
Each model-dependent stage has a deterministic fallback, so one weak model reply
cannot take the whole request down.

With `offline=True` there is no chat model at all: routing is rule-based, the plan
is a single search, the answer is extracted word for word from the retrieved
passages by `agent/extractive.py`, and the reflection step checks that every
sentence can be traced back to the passage it cites. Same steps, same trace, no
model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import re

from agent import chains, extractive
from agent.memory import MemoryStore
from agent.tools import Toolbox
from config import settings as default_settings
from llm import LLMError, build_llm, explain_error
from rag.pipeline import RagPipeline

NO_DOCUMENTS = (
    "No documents are indexed yet, so there is nothing to retrieve. "
    "Upload a file (or drop one in data/docs) and press Rebuild index."
)

NOT_FOUND = (
    "The documents do not cover that. I searched the index and the closest passages "
    "are not about this question, so I will not guess."
)

OFFLINE_GREETING = (
    "I am running without a language model, so I can only answer from the indexed "
    "documents. Ask a question about them, for example what one of the sections says."
)

GREETING_RE = re.compile(
    r"^\s*(hi|hey|hello|yo|salam|salaam|thanks|thank you|ok|okay|test)\b[\s!.?]*$",
    re.IGNORECASE,
)


@dataclass
class Step:
    """One line of the agent trace."""

    name: str
    detail: str
    ok: bool = True


@dataclass
class AgentAnswer:
    answer: str
    route: str
    steps: list[Step] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    grounded: bool = True
    revised: bool = False
    latency_ms: int = 0


class CourseAgent:
    """The agent the web backend exposes."""

    def __init__(self, pipeline: RagPipeline, llm=None, settings=None, offline: bool = False) -> None:
        self.pipeline = pipeline
        self.settings = settings or default_settings
        self._llm = llm
        self.offline = offline
        self._chains: dict = {}
        self._memory = MemoryStore()

    # — public API ————————————————————————————————————————
    def ask(self, question: str, session_id: str = "default") -> AgentAnswer:
        question = (question or "").strip()
        if not question:
            raise ValueError("the question is empty")

        started = time.perf_counter()
        steps: list[Step] = []

        route = self._route(question, session_id, steps)

        if route == "summarize":
            result = self._summarize(question, session_id, steps)
        elif route == "general":
            result = self._general(question, session_id, steps)
        else:
            result = self._answer_from_documents(question, session_id, steps)

        result.latency_ms = int((time.perf_counter() - started) * 1000)
        return result

    def reset(self, session_id: str) -> None:
        self._memory.reset(session_id)

    def history(self, session_id: str) -> list[dict]:
        return self._memory.get(session_id).as_dicts()

    # — 1. route ——————————————————————————————————————————
    def _route(self, question: str, session_id: str, steps: list[Step]) -> str:
        rule = chains.rule_route(question)
        if rule:
            steps.append(Step("route", f"keyword rule -> {rule}"))
            return rule
        if self.offline:
            if GREETING_RE.match(question):
                steps.append(Step("route", "offline mode: greeting -> general"))
                return "general"
            steps.append(Step("route", "offline mode: no model to route, defaulting to docs"))
            return "docs"
        try:
            history = self._memory.get(session_id).trimmed(self.settings.history_turns)
            route = self.chains["router"].invoke({"question": question, "history": history})
            steps.append(Step("route", f"router chain -> {route}"))
            return route
        except Exception as exc:
            steps.append(Step("route", f"router failed ({exc}); using docs", ok=False))
            return "docs"

    # — 2-4. documents route: plan -> act -> answer -> reflect —
    def _answer_from_documents(self, question: str, session_id: str, steps: list[Step]) -> AgentAnswer:
        if not self.pipeline.is_ready():
            steps.append(Step("retrieve", "index is empty", ok=False))
            return AgentAnswer(answer=NO_DOCUMENTS, route="docs", steps=steps)

        hits = self._retrieve(question, session_id, steps)
        if not hits:
            return AgentAnswer(answer=NOT_FOUND, route="docs", steps=steps)

        context = self.pipeline.context_block(hits)
        citations = self.pipeline.citations(hits)
        steps.append(Step("context", f"{len(citations)} passages, {len(context)} characters"))

        if self.offline:
            answer, quotes = extractive.compose_answer(question, hits)
            if not quotes:
                steps.append(Step("answer", "offline mode: no passage sentence matched the question", ok=False))
                return AgentAnswer(answer=NOT_FOUND, route="docs", steps=steps)
            steps.append(Step("answer", f"offline mode: {len(quotes)} sentence(s) quoted from the passages"))
            grounded, revised, answer = self._reflect(question, context, answer, steps, quotes=quotes, hits=hits)
        else:
            answer = self._invoke(
                "answer",
                {
                    "question": question,
                    "context": context,
                    "history": self._memory.get(session_id).trimmed(self.settings.history_turns),
                },
            )
            grounded, revised, answer = self._reflect(question, context, answer, steps)
        self._remember(session_id, question, answer)

        return AgentAnswer(
            answer=answer,
            route="docs",
            steps=steps,
            sources=citations,
            grounded=grounded,
            revised=revised,
        )

    def _retrieve(self, question: str, session_id: str, steps: list[Step]):
        """Plan the searches, run them as tools, collect the passages."""
        toolbox = Toolbox(self.pipeline)
        plan = self._plan(question, session_id, toolbox, steps)

        for call in plan:
            result = toolbox.call(call["tool"], call["args"])
            steps.append(
                Step(
                    "tool",
                    f"{call['tool']}({_short_args(call['args'])}) -> {len(result)} characters",
                    ok=not result.startswith(("Unknown tool", "Tool '")),
                )
            )

        hits = toolbox.collected_hits
        if not hits:                                   # plan found nothing -> one plain search
            steps.append(Step("retrieve", "tools returned nothing; falling back to one search", ok=False))
            hits = self.pipeline.retrieve(question)

        return hits[: self.settings.top_k * 2]

    def _plan(self, question: str, session_id: str, toolbox: Toolbox, steps: list[Step]) -> list[dict]:
        if self.offline:
            steps.append(Step("plan", "offline mode: single search, no model to plan with"))
            return [{"tool": "search_documents", "args": {"query": question, "k": self.settings.top_k}}]
        try:
            history = self._memory.get(session_id).trimmed(self.settings.history_turns)
            plan = self.chains["planner"].invoke({"question": question, "history": history})
            steps.append(Step("plan", f"{len(plan)} tool call(s) planned"))
            return plan
        except Exception as exc:
            steps.append(Step("plan", f"planner failed ({_why(exc)}); using one plain search", ok=False))
            return [{"tool": "search_documents", "args": {"query": question, "k": self.settings.top_k}}]

    def _reflect(self, question: str, context: str, answer: str, steps: list[Step],
                 quotes=None, hits=None):
        """Check the answer against the context. One revision at most."""
        if self.offline:
            quotes = quotes or []
            grounded, issues = extractive.check_grounding(quotes, hits or [])
            if grounded:
                steps.append(Step("reflect", f"{len(quotes)} of {len(quotes)} quotes found word for word in the passage they cite"))
            else:
                steps.append(Step("reflect", "unsupported: " + " | ".join(issues[:3]), ok=False))
            return grounded, False, answer

        try:
            verdict = self.chains["critic"].invoke({"context": context, "answer": answer})
        except Exception as exc:
            steps.append(Step("reflect", f"critic failed ({_why(exc)}); answer kept as written", ok=False))
            return True, False, answer

        if verdict["grounded"]:
            steps.append(Step("reflect", "grounded: every claim is supported by the context"))
            return True, False, answer

        issues = verdict["issues"][:5]
        steps.append(Step("reflect", "not grounded: " + " | ".join(issues) or "unsupported claims", ok=False))

        try:
            revised = self._invoke(
                "revise",
                {"context": context, "answer": answer, "issues": "\n".join(f"- {issue}" for issue in issues)},
            )
        except Exception as exc:
            steps.append(Step("revise", f"revision failed ({_why(exc)}); answer kept", ok=False))
            return False, False, answer

        steps.append(Step("revise", "answer rewritten from the same context"))
        return False, True, revised or answer

    # — summarize route (map-reduce over the corpus) ————————
    def _summarize(self, question: str, session_id: str, steps: list[Step]) -> AgentAnswer:
        sources = self.pipeline.sources()
        if not sources:
            steps.append(Step("summarize", "index is empty", ok=False))
            return AgentAnswer(answer=NO_DOCUMENTS, route="summarize", steps=steps)

        per_document: list[str] = []
        collected: list[tuple[str, list]] = []
        for item in sources[:6]:
            source = item["source"]
            chunks = self.pipeline.chunks_of(source)
            collected.append((source, chunks))
            if self.offline:
                steps.append(Step("summarize", f"{source}: {len(chunks)} chunk(s) -> outline from its own headings"))
                continue
            text = "\n\n".join(chunk.text for chunk in chunks[:3])[:3000]
            summary = self._invoke("summary_map", {"source": source, "text": text})
            per_document.append(f"### {source}\n{summary}")
            steps.append(Step("summarize", f"{source}: {len(chunks)} chunk(s) -> summary"))

        if self.offline:
            overview = extractive.compose_summary(collected)
            steps.append(Step("summarize", f"{len(collected)} outlines combined, no model used"))
        else:
            overview = self._invoke(
                "summary_reduce", {"question": question, "summaries": "\n\n".join(per_document)}
            )
            steps.append(Step("summarize", f"{len(per_document)} summaries combined"))

        self._remember(session_id, question, overview)
        return AgentAnswer(
            answer=overview,
            route="summarize",
            steps=steps,
            sources=[{"number": index, "source": item["source"], "chunk": 0, "score": 1.0, "preview": ""}
                     for index, item in enumerate(sources[:6], start=1)],
        )

    # — general route (no retrieval) ————————————————————————
    def _general(self, question: str, session_id: str, steps: list[Step]) -> AgentAnswer:
        steps.append(Step("answer", "general route: no retrieval"))
        if self.offline:
            steps.append(Step("reply", "offline mode: fixed reply, no model"))
            self._remember(session_id, question, OFFLINE_GREETING)
            return AgentAnswer(answer=OFFLINE_GREETING, route="general", steps=steps)

        answer = self._invoke(
            "general",
            {
                "question": question,
                "history": self._memory.get(session_id).trimmed(self.settings.history_turns),
            },
        )
        self._remember(session_id, question, answer)
        return AgentAnswer(answer=answer, route="general", steps=steps)

    # — state ————————————————————————————————————————————
    def _remember(self, session_id: str, question: str, answer: str) -> None:
        self._memory.get(session_id).add_turn(question, answer)

    # — chains ————————————————————————————————————————————
    def _invoke(self, name: str, payload: dict) -> str:
        """Run one chain. A dead model becomes an LLMError the API can explain."""
        try:
            return self.chains[name].invoke(payload).strip()
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(explain_error(exc)) from exc

    @property
    def chains(self) -> dict:
        if self.offline:
            raise LLMError("the agent is in offline mode: no chat model is loaded")
        if not self._chains:
            llm = self._llm or build_llm()
            self._chains = {
                "router": chains.build_router_chain(llm),
                "planner": chains.build_planner_chain(llm, list(TOOL_NAMES)),
                "answer": chains.build_answer_chain(llm),
                "critic": chains.build_critic_chain(llm),
                "revise": chains.build_revise_chain(llm),
                "summary_map": chains.build_summary_map_chain(llm),
                "summary_reduce": chains.build_summary_reduce_chain(llm),
                "general": chains.build_general_chain(llm),
            }
        return self._chains


TOOL_NAMES = ("search_documents", "list_documents", "read_document")


def _short_args(arguments: dict) -> str:
    parts = []
    for key, value in arguments.items():
        text = str(value)
        parts.append(f"{key}={text[:60] + ('...' if len(text) > 60 else '')}")
    return ", ".join(parts)


def _why(exc: Exception) -> str:
    if isinstance(exc, LLMError):
        return str(exc)
    text = str(exc).strip().splitlines()
    return text[0][:160] if text else exc.__class__.__name__
