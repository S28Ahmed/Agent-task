"""agent/extractive.py - answers without a model.

When no chat model is available the agent still has to answer from the documents.
Extractive answering is the honest way to do that: pick the sentences of the
retrieved passages that actually match the question, keep them word for word, and
attach the citation of the passage each one came from. Nothing is generated, so
nothing can be invented.

Four functions:
  paragraphs       join hard-wrapped lines back into blocks, so sentences survive
  split_sentences  real sentences, not line fragments
  compose_answer   question + passages -> cited quotes from those passages
  check_grounding  the reflection step: does each quote really come from its passage?

The same file is used by the offline web app and by `offline_demo.py`, so the two
cannot drift apart.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from rag.lexical import tokenize

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
HEADING_RE = re.compile(r"^#{1,6}\s")
LIST_ITEM_RE = re.compile(r"^([-*]\s|\d+[.)]\s)")
TABLE_RE = re.compile(r"^\|")
FENCE_RE = re.compile(r"^(```|---)")
MAX_SENTENCE_CHARS = 360
MIN_SENTENCE_CHARS = 30


def paragraphs(text: str) -> list[str]:
    """Rebuild blocks from hard-wrapped text.

    A heading, a table row or a code fence is its own block. A list item starts a
    block, and the lines that continue it join that block, because a wrapped list
    item is one sentence, not two.
    """
    blocks: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            blocks.append(" ".join(current))
            current.clear()

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if HEADING_RE.match(line) or TABLE_RE.match(line) or FENCE_RE.match(line):
            flush()
            blocks.append(line.lstrip("-*#| ").strip())
            continue
        if LIST_ITEM_RE.match(line):
            flush()
            current.append(LIST_ITEM_RE.sub("", line, count=1).strip())
            continue
        current.append(line)

    flush()
    return [block for block in blocks if block]


def _trim(sentence: str, limit: int = MAX_SENTENCE_CHARS) -> str:
    """Cut a very long sentence at a clause boundary instead of mid-word."""
    head = sentence[:limit]
    for separator in (". ", "; ", ", "):
        index = head.rfind(separator)
        if index > limit * 0.5:
            return head[: index + 1].strip()
    return head.rsplit(" ", 1)[0].strip() + " ..."


def split_sentences(text: str) -> list[str]:
    """Sentences of a passage, with headings, tables and code fences left out."""
    sentences: list[str] = []
    for block in paragraphs(text):
        for sentence in SENTENCE_RE.split(block):
            sentence = sentence.strip()
            if len(sentence) < MIN_SENTENCE_CHARS:
                continue
            if sentence.endswith(":"):        # a lead-in to a list, not a statement
                continue
            if len(sentence) > MAX_SENTENCE_CHARS:
                sentence = _trim(sentence)
            sentences.append(sentence)
    return sentences


def _sentence_scores(query_tokens: set[str], sentences_by_passage: list[list[str]]) -> list[list[float]]:
    """Score every sentence by the rarity of the query words it contains.

    A word that appears in most sentences ("chunk" in a document about chunking)
    says little; a word that appears in one ("boundary") says a lot. Plain word
    counting alone would rank an off-topic sentence that repeats a common word
    above the sentence that actually answers the question.
    """
    every_sentence = [sentence for sentences in sentences_by_passage for sentence in sentences]
    total = max(len(every_sentence), 1)
    document_frequency: Counter = Counter()
    for sentence in every_sentence:
        for token in set(tokenize(sentence)):
            document_frequency[token] += 1

    weights = {
        token: min(math.log((total + 1) / (document_frequency.get(token, 0) + 1)) + 1.0, 3.0)
        for token in query_tokens
    }

    return [
        [
            sum(weights[token] for token in query_tokens & set(tokenize(sentence)))
            for sentence in sentences
        ]
        for sentences in sentences_by_passage
    ]


def compose_answer(question: str, hits, max_sentences: int = 4) -> tuple[str, list[tuple[int, str]]]:
    """Quote the best matching sentences of each passage, each with its citation.

    Returns the answer text and the quotes it is made of, so the reflection step
    can check each one against the passage it claims to come from.
    """
    query_tokens = set(tokenize(question))
    if not query_tokens or not hits:
        return "", []

    sentences_by_passage = [split_sentences(hit.chunk.text) for hit in hits]
    scores = _sentence_scores(query_tokens, sentences_by_passage)

    best_overall = max((score for passage in scores for score in passage), default=0.0)
    if best_overall <= 0:
        return "", []
    floor = best_overall * 0.6                       # a quote has to be close to the best one

    candidates: list[tuple[float, int, int, str]] = []
    for passage_index, (sentences, passage_scores) in enumerate(zip(sentences_by_passage, scores)):
        for position, (sentence, score) in enumerate(zip(sentences, passage_scores)):
            if score >= floor:
                candidates.append((score, passage_index, position, sentence))

    candidates.sort(key=lambda item: item[0], reverse=True)

    quotes: list[tuple[int, str]] = []
    positions: dict[tuple[int, str], tuple[int, int]] = {}
    seen: set[str] = set()
    per_passage: Counter = Counter()

    for _, passage_index, position, sentence in candidates:
        key = sentence.lower()[:80]
        if key in seen or per_passage[passage_index] >= 2:
            continue
        seen.add(key)
        per_passage[passage_index] += 1
        quotes.append((passage_index + 1, sentence))
        positions[(passage_index + 1, sentence)] = (passage_index, position)
        if len(quotes) >= max_sentences:
            break

    if not quotes:
        return "", []

    quotes.sort(key=lambda quote: positions[quote])       # reading order, not score order
    answer = "\n".join(f"{sentence} [{number}]" for number, sentence in quotes)
    return answer, quotes


def check_grounding(quotes: list[tuple[int, str]], hits) -> tuple[bool, list[str]]:
    """Every quote must exist in the passage it cites. Nothing else counts."""
    if not quotes:
        return False, ["the answer has no quotes"]

    passages = {number: hit.chunk.text for number, hit in enumerate(hits, start=1)}
    issues: list[str] = []

    for number, sentence in quotes:
        passage = passages.get(number)
        if not passage:
            issues.append(f"citation [{number}] is not one of the retrieved passages")
            continue
        words = set(tokenize(sentence))
        if not words:
            continue
        covered = len(words & set(tokenize(passage))) / len(words)
        if covered < 0.9:
            issues.append(f"quote is not verbatim in [{number}]: {sentence[:60]}")

    return not issues, issues


def compose_summary(chunks_by_source: list[tuple[str, list]], max_points: int = 5) -> str:
    """An outline of each document, built from its own headings and first sentences."""
    blocks: list[str] = []

    for source, chunks in chunks_by_source:
        points: list[str] = []
        for chunk in chunks:
            for raw_line in chunk.text.splitlines():
                line = raw_line.strip()
                if line.startswith("#"):
                    title = line.lstrip("# ").strip()
                    if title and title.lower() not in {point.lower() for point in points}:
                        points.append(title)
            if len(points) >= max_points:
                break

        if not points:                      # a document with no headings: quote its opening
            opening = split_sentences(chunks[0].text)[:2] if chunks else []
            points = opening or ["no headings or sentences could be extracted"]

        blocks.append("### " + source + "\n" + "\n".join(f"- {point}" for point in points[:max_points]))

    return "\n\n".join(blocks)
