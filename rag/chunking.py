"""rag/chunking.py - step 2 of indexing: CHUNK.

Recursive splitting with overlap, which is what the RAG section recommends as the
starting point: split on paragraphs, then lines, then words; keep `chunk_overlap`
characters shared between neighbours so an idea cut at a boundary still appears
whole in one of the two chunks.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.loaders import LoadedDoc


@dataclass
class Chunk:
    """One passage, with the metadata needed to cite it later."""

    id: str
    source: str
    text: str
    position: int      # chunk number inside its source file, from 0
    chars: int


def chunk_documents(docs: list[LoadedDoc], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split every document into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Chunk] = []
    for doc in docs:
        pieces = splitter.split_text(doc.text)
        for position, piece in enumerate(pieces):
            text = piece.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    id=f"{doc.source}::{position}",
                    source=doc.source,
                    text=text,
                    position=position,
                    chars=len(text),
                )
            )
    return chunks
