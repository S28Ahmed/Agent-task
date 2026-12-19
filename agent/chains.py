"""agent/chains.py - the LangChain side of the agent: LCEL chains and their parsers.

Every chain is built the same way the section code builds them:

    prompt | llm | StrOutputParser()

with a small `RunnableLambda` at the end where the output has to be machine
readable (JSON from the planner, JSON from the critic). Parsing is a plain
function, so a bad model reply becomes a `ValidationError` the orchestrator can
handle instead of an exception in the middle of a request.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableLambda

from agent import prompts


class ValidationError(ValueError):
    """Raised when a model reply cannot be used (bad JSON, missing keys)."""


# — parsers (plain functions, no model) ————————————————————
def extract_json(text: str) -> Any:
    """Pull a JSON value out of a model reply (handles ```json fences and chatter)."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValidationError("no JSON found in the model reply")

    for end_char in ("}", "]"):
        end = text.rfind(end_char)
        if end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValidationError("the model reply was not valid JSON")


def parse_plan(raw: str, allowed_tools: list[str], max_calls: int = 3) -> list[dict]:
    """Validate the planner's JSON into a list of {tool, args} calls."""
    data = extract_json(raw)
    calls = data.get("calls") if isinstance(data, dict) else data
    if not isinstance(calls, list) or not calls:
        raise ValidationError("the plan has no calls")

    clean: list[dict] = []
    for item in calls:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool", "")).strip()
        args = item.get("args") or {}
        if name not in allowed_tools or not isinstance(args, dict):
            continue
        clean.append({"tool": name, "args": args})
        if len(clean) >= max_calls:
            break

    if not clean:
        raise ValidationError("the plan named no usable tool")
    return clean


def parse_critic(raw: str) -> dict:
    """Validate the critic's JSON into {grounded: bool, issues: list[str]}."""
    data = extract_json(raw)
    if not isinstance(data, dict) or "grounded" not in data:
        raise ValidationError("the critic reply has no 'grounded' key")

    issues = data.get("issues") or []
    if isinstance(issues, str):
        issues = [issues]
    issues = [str(item).strip() for item in issues if str(item).strip()]
    return {"grounded": bool(data["grounded"]), "issues": issues}


ROUTE_LABELS = ("docs", "summarize", "general")


def normalize_label(raw: str) -> str:
    """Map a free-text model reply to a route; anything odd -> 'docs' (the safe branch)."""
    words = re.findall(r"[a-z]+", (raw or "").lower())
    for word in words:
        if word in ROUTE_LABELS:
            return word
    return "docs"


_SUMMARY_RE = re.compile(
    r"\b(summar\w*|overview|tl;?dr|what are these (documents|files)|list the (documents|files))\b",
    re.IGNORECASE,
)


def rule_route(question: str) -> str | None:
    """Cheap, deterministic routing before any model call. None means 'ask the model'."""
    if _SUMMARY_RE.search(question or ""):
        return "summarize"
    return None


# — chains ————————————————————————————————————————————————
# The system prompts go in as literal SystemMessage objects, not as templates:
# several of them contain JSON examples, and a template would read those braces
# as missing variables.

def build_router_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.ROUTER_SYSTEM),MessagesPlaceholder("history"), ("human", "{question}")]
    )
    return prompt | llm | StrOutputParser() | RunnableLambda(normalize_label)


def build_planner_chain(llm, allowed_tools: list[str]) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.PLANNER_SYSTEM),MessagesPlaceholder("history"), ("human", "{question}")]
    )
    return (
        prompt
        | llm
        | StrOutputParser()
        | RunnableLambda(lambda raw: parse_plan(raw, allowed_tools))
    )


def build_answer_chain(llm) -> Runnable:
    """Grounded answer chain. Takes question, context and the conversation history."""
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=prompts.ANSWER_SYSTEM),
            MessagesPlaceholder("history"),
            ("human", prompts.ANSWER_USER),
        ]
    )
    return prompt | llm | StrOutputParser()


def build_critic_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.CRITIC_SYSTEM), ("human", prompts.CRITIC_USER)]
    )
    return prompt | llm | StrOutputParser() | RunnableLambda(parse_critic)


def build_revise_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.REVISE_SYSTEM), ("human", prompts.REVISE_USER)]
    )
    return prompt | llm | StrOutputParser()


def build_summary_map_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.SUMMARY_MAP_SYSTEM), ("human", prompts.SUMMARY_MAP_USER)]
    )
    return prompt | llm | StrOutputParser()


def build_summary_reduce_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [SystemMessage(content=prompts.SUMMARY_REDUCE_SYSTEM), ("human", prompts.SUMMARY_REDUCE_USER)]
    )
    return prompt | llm | StrOutputParser()


def build_general_chain(llm) -> Runnable:
    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=prompts.GENERAL_SYSTEM),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()

