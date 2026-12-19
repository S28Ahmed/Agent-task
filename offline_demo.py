"""offline_demo.py - the same RAG logic, no web server and no model at all.

This file exists for one situation: a machine with nothing but Python installed.
No FastAPI, no numpy, no LangChain, no Ollama. It indexes the documents with a
small BM25 index, answers by quoting the passages that match, cites them, and
prints the same trace the web app shows. Use it to check the logic works before
you have the dependencies or the model.

    python offline_demo.py                       # the built-in questions
    python offline_demo.py --ask "what is chunk overlap for?"
    python offline_demo.py --ask "..." --trace   # show every step

It is not part of the submitted web app. The web app is app.py.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:            # so `python offline_demo.py` works from anywhere
    sys.path.insert(0, str(HERE))

from agent import extractive            # noqa: E402 - after the path fix
from rag.lexical import tokenize        # noqa: E402
DOCS_DIR = HERE / "data" / "docs"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 4


# — documents, chunks, index (all standard library) ————————
@dataclass
class Piece:
    source: str
    position: int
    text: str


def load_documents(folder: Path) -> list[tuple[str, str]]:
    documents = []
    for path in sorted(folder.glob("*")):
        if path.suffix.lower() in {".md", ".txt", ".markdown"}:
            documents.append((path.name, path.read_text(encoding="utf-8", errors="replace")))
    return documents


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Recursive-ish chunking: paragraphs first, then sentences, with overlap."""
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    chunks: list[str] = []
    current = ""

    for block in blocks:
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        if len(block) <= size:
            current = block
        else:
            pieces = re.split(r"(?<=[.!?])\s+", block)
            current = ""
            for piece in pieces:
                if len(current) + len(piece) + 1 > size and current:
                    chunks.append(current)
                    current = current[-overlap:] if overlap else ""
                current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_index(documents: list[tuple[str, str]]) -> list[Piece]:
    pieces: list[Piece] = []
    for source, text in documents:
        for position, chunk in enumerate(chunk_text(text)):
            pieces.append(Piece(source=source, position=position, text=chunk))
    return pieces


def bm25_search(pieces: list[Piece], question: str, k: int = TOP_K) -> list[tuple[Piece, float]]:
    """BM25 over chunk tokens: term frequency, document length and rarity."""
    tokenized = [tokenize(piece.text) for piece in pieces]
    lengths = [len(tokens) for tokens in tokenized]
    average = sum(lengths) / max(len(lengths), 1)

    document_frequency: Counter = Counter()
    for tokens in tokenized:
        for token in set(tokens):
            document_frequency[token] += 1

    total = len(pieces)
    scored = []
    query_tokens = tokenize(question)
    for piece, tokens, length in zip(pieces, tokenized, lengths):
        counts = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            if token not in counts:
                continue
            idf = math.log(1 + (total - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5))
            frequency = counts[token]
            score += idf * (frequency * 2.5) / (frequency + 1.5 * (0.25 + 0.75 * length / (average or 1)))
        if score > 0:
            scored.append((piece, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]


# — a tiny adapter so the shared extractive code can read our results —
@dataclass
class Chunk:
    text: str
    source: str
    position: int


@dataclass
class Hit:
    chunk: Chunk
    score: float


def as_hits(results: list[tuple[Piece, float]]) -> list[Hit]:
    return [Hit(chunk=Chunk(text=piece.text, source=piece.source, position=piece.position), score=score)
            for piece, score in results]


# — the demo ————————————————————————————————————————————————
QUESTIONS = [
    "How does recursive chunking keep an idea whole at a boundary?",
    "Which Ollama parameters matter for grounded answers?",
    "What has to be submitted for the project?",
    "Who won the 2018 World Cup?",
]


def answer(pieces: list[Piece], question: str, trace: bool = False) -> None:
    results = bm25_search(pieces, question)
    hits = as_hits(results)

    print("\n" + "=" * 74)
    print("Q:", question)
    print("   route   keyword rules only, no model")
    print(f"   plan    one search, k={TOP_K}")
    print(f"   tool    search_documents -> {len(hits)} passage(s)")
    for hit in hits:
        print(f"             {hit.chunk.source} #{hit.chunk.position} (score {hit.score:.2f})")

    text, quotes = extractive.compose_answer(question, hits)
    if not quotes:
        print("   answer  the documents do not cover that")
        return

    print(f"   context {sum(len(hit.chunk.text) for hit in hits)} characters")
    print("   answer  quoted from the passages above")
    print()
    for line in text.splitlines():
        print("   " + line)

    grounded, issues = extractive.check_grounding(quotes, hits)
    print(f"\n   reflect {len(quotes)} of {len(quotes)} quotes found word for word"
          if grounded else f"\n   reflect unsupported: {issues}")

    if trace:
        for number, sentence in quotes:
            print(f"\n   [{number}] {sentence}")


def main() -> int:
    if not DOCS_DIR.exists():
        print("no documents found in", DOCS_DIR)
        return 1

    documents = load_documents(DOCS_DIR)
    pieces = build_index(documents)

    print(f"offline demo: {len(documents)} documents, {len(pieces)} chunks, BM25 retrieval")
    print("no model, no web server, no third-party package")
    for source, _ in documents:
        count = sum(1 for piece in pieces if piece.source == source)
        print(f"  {source:<34} {count} chunks")

    if "--ask" in sys.argv:
        index = sys.argv.index("--ask")
        questions = [" ".join(sys.argv[index + 1:])] if index + 1 < len(sys.argv) else []
        if not questions or not questions[0].strip():
            print("usage: python offline_demo.py --ask \"your question\"")
            return 1
    else:
        questions = QUESTIONS

    for question in questions:
        answer(pieces, question, trace="--trace" in sys.argv)

    print("\n" + "=" * 74)
    print("That is the retrieval, the citations and the trace, with no model involved.")
    print("For the web app: pip install -r requirements.txt, then uvicorn app:app")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
