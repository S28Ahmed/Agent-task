"""rag/store.py - steps 3-4 of indexing (EMBED, STORE) and the query-side SEARCH.

A small in-process vector store: a unit-normalised float32 matrix plus the chunk
list, saved next to each other in data/index. Dense search is one matrix-vector
product (cosine similarity, because the vectors are already unit length); the
`fetch_k` best candidates are then narrowed with MMR so the four chunks that reach
the prompt are not four near-copies of the same paragraph.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from rag.chunking import Chunk


@dataclass
class Hit:
    """One search result: the chunk plus its cosine score."""

    chunk: Chunk
    score: float


class VectorStore:
    """Vectors + chunks in memory, with save/load to disk."""

    def __init__(self) -> None:
        self._vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._chunks: list[Chunk] = []

    # — basics ————————————————————————————————————————————
    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def clear(self) -> None:
        self._vectors = np.zeros((0, 0), dtype=np.float32)
        self._chunks = []

    def remove_source(self, source: str) -> int:
        """Drop every chunk of one file (used when a file is re-indexed)."""
        keep = [i for i, chunk in enumerate(self._chunks) if chunk.source != source]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        return removed

    def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """Throw everything away and store this instead (used when the index is refitted)."""
        self.clear()
        return self.add(chunks, vectors)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """Add chunks with their vectors. Vectors are stored unit-normalised."""
        if not chunks:
            return 0

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError(f"expected {len(chunks)} vectors, got shape {matrix.shape}")

        matrix = _unit(matrix)
        if len(self._chunks) == 0:
            self._vectors = matrix
            self._chunks = list(chunks)
        else:
            if matrix.shape[1] != self._vectors.shape[1]:
                raise ValueError(
                    "embedding size changed: the index was built with a different "
                    "embedding model. Rebuild the index."
                )
            self._vectors = np.vstack([self._vectors, matrix])
            self._chunks.extend(chunks)
        return len(chunks)

    # — search ————————————————————————————————————————————
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 4,
        fetch_k: int = 12,
        mmr_lambda: float = 0.5,
        min_score: float = 0.0,
        sources: list[str] | None = None,
    ) -> list[Hit]:
        """Dense retrieval, then MMR. Returns at most `k` hits, best first."""
        if not self._chunks:
            return []

        query = _unit(np.asarray(query_vector, dtype=np.float32).reshape(1, -1))[0]
        if query.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                "the question was embedded with a different model than the index. "
                "Rebuild the index or fix EMBED_MODEL."
            )

        scores = self._vectors @ query

        candidates: list[int] = []
        for index in np.argsort(-scores):
            index = int(index)
            if sources is not None and self._chunks[index].source not in sources:
                continue
            if float(scores[index]) < min_score:
                continue
            candidates.append(index)
            if len(candidates) >= max(fetch_k, k):
                break

        if not candidates:
            return []

        picked = self._mmr(candidates, scores, k, mmr_lambda)
        return [Hit(chunk=self._chunks[i], score=float(scores[i])) for i in picked]

    def _mmr(self, candidates: list[int], scores: np.ndarray, k: int, mmr_lambda: float) -> list[int]:
        """Maximal Marginal Relevance: relevant, but different from what we already picked."""
        selected: list[int] = []
        remaining = list(candidates)
        mmr_lambda = min(max(mmr_lambda, 0.0), 1.0)

        while remaining and len(selected) < k:
            best_pos, best_value = 0, None
            for position, index in enumerate(remaining):
                relevance = float(scores[index])
                redundancy = (
                    float(np.max(self._vectors[selected] @ self._vectors[index])) if selected else 0.0
                )
                value = mmr_lambda * relevance - (1.0 - mmr_lambda) * redundancy
                if best_value is None or value > best_value:
                    best_value, best_pos = value, position
            selected.append(remaining.pop(best_pos))

        return selected

    # — inspection ————————————————————————————————————————
    def sources(self) -> list[dict]:
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            counts[chunk.source] = counts.get(chunk.source, 0) + 1
        return [
            {"source": source, "chunks": count}
            for source, count in sorted(counts.items())
        ]

    def chunks_of(self, source: str) -> list[Chunk]:
        return [chunk for chunk in self._chunks if chunk.source == source]

    def stats(self) -> dict:
        return {
            "chunks": len(self._chunks),
            "documents": len({chunk.source for chunk in self._chunks}),
            "dimensions": int(self._vectors.shape[1]) if len(self._chunks) else 0,
        }

    # — persistence ———————————————————————————————————————
    def save(self, index_dir: Path, meta: dict | None = None) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "vectors.npy", self._vectors)
        payload = [asdict(chunk) for chunk in self._chunks]
        (index_dir / "chunks.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (index_dir / "meta.json").write_text(
            json.dumps(meta or {}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, index_dir: Path) -> bool:
        vectors_path = index_dir / "vectors.npy"
        chunks_path = index_dir / "chunks.json"
        if not vectors_path.exists() or not chunks_path.exists():
            return False

        vectors = np.load(vectors_path).astype(np.float32)
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in payload]

        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            return False

        self._vectors = vectors
        self._chunks = chunks
        return True


def _unit(matrix: np.ndarray) -> np.ndarray:
    """Normalise rows to unit length, so a dot product is a cosine."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
