"""rag/pipeline.py - the whole RAG pipeline in one object.

    INDEXING  (offline, when documents change)   load -> chunk -> embed -> store
    QUERYING  (online, for every question)       embed -> search -> MMR -> context

The agent only ever talks to this class; it never touches a file. That keeps the
retrieval side testable on its own, with a fake embedder and no model at all.
"""

from __future__ import annotations

import threading
from pathlib import Path

from config import settings as default_settings
from llm import embed_texts
from rag.chunking import Chunk, chunk_documents
from rag.loaders import load_file, load_folder
from rag.store import Hit, VectorStore
import time

EMBED_BATCH = 8


class RagPipeline:
    """Owns the vector index and answers "which passages are relevant?"."""

    def __init__(self, embedder=None, store: VectorStore | None = None, settings=None) -> None:
        self.settings = settings or default_settings
        self.embedder = embedder                     # None -> build the Ollama one lazily
        self.store = store or VectorStore()
        self._lock = threading.Lock()

    # — indexing ——————————————————————————————————————————
    def index_folder(self, folder: Path, replace: bool = True) -> dict:
        """Index every supported file in a folder. Returns a small report."""
        docs, skipped = load_folder(Path(folder), self.settings.allowed_extensions)
        return self.index_documents(docs, skipped=skipped, replace=replace)

    def index_paths(self, paths: list[Path]) -> dict:
        """Index an explicit list of files (used by the upload endpoint)."""
        docs, skipped = [], []
        for path in paths:
            path = Path(path)
            try:
                doc = load_file(path)
            except ValueError:
                skipped.append(path.name)
                continue
            if doc is None:
                skipped.append(path.name)
            else:
                docs.append(doc)
        return self.index_documents(docs, skipped=skipped, replace=True)

    def index_documents(self, docs, skipped: list[str] | None = None, replace: bool = True) -> dict:
        """Chunk, embed and store a list of LoadedDoc."""
        skipped = list(skipped or [])
        chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            return {"documents": 0, "chunks": 0, "skipped": skipped, **self.store.stats()}

        with self._lock:
            if replace:
                for source in {chunk.source for chunk in chunks}:
                    self.store.remove_source(source)

            if getattr(self.embedder, "needs_fit", False):
                # A fitted embedder (the local TF-IDF one) learns its weights from the
                # whole corpus, so the index is refitted and rebuilt in one go. Corpora
                # at this size make that instant, and it keeps every vector comparable.
                all_chunks = self.store.chunks + chunks
                self.embedder.fit([chunk.text for chunk in all_chunks])
                vectors = self._embed([chunk.text for chunk in all_chunks])
                self.store.replace(all_chunks, vectors)
            else:
                vectors = self._embed([chunk.text for chunk in chunks])
                self.store.add(chunks, vectors)

            self.store.save(self.settings.index_dir, meta=self._meta())
            self._save_embedder()

        return {
            "documents": len({chunk.source for chunk in chunks}),
            "chunks": len(chunks),
            "skipped": skipped,
            **self.store.stats(),
        }

    def rebuild(self) -> dict:
        """Throw the index away and rebuild it from both document folders."""
        with self._lock:
            self.store.clear()
            if getattr(self.embedder, "needs_fit", False):
                self.embedder.idf = {}                 # refit from scratch

        report = {"documents": 0, "chunks": 0, "skipped": []}
        for folder in (self.settings.docs_dir, self.settings.uploads_dir):
            part = self.index_folder(folder, replace=False)
            report["documents"] += part["documents"]
            report["chunks"] += part["chunks"]
            report["skipped"].extend(part["skipped"])

        report.update(self.store.stats())
        return report

    def load_or_build(self) -> dict:
        """Load the saved index if it matches the current embedder, else rebuild."""
        meta = self._read_meta()
        if meta.get("embed_model") != self.embed_name or not self.store.load(self.settings.index_dir):
            return {"loaded": False, **self.rebuild()}

        if getattr(self.embedder, "needs_fit", False) and not self._load_embedder():
            return {"loaded": False, **self.rebuild()}
        return {"loaded": True, **self.store.stats()}

    # — querying ——————————————————————————————————————————
    def retrieve(self, question: str, k: int | None = None, sources: list[str] | None = None) -> list[Hit]:
        """Embed the question and return the top-k passages after MMR."""
        if not len(self.store):
            return []

        vector = self._embed([question])[0]
        return self.store.search(
            vector,
            k=k or self.settings.top_k,
            fetch_k=self.settings.fetch_k,
            mmr_lambda=self.settings.mmr_lambda,
            min_score=self.settings.min_score,
            sources=sources,
        )

    def context_block(self, hits: list[Hit], max_chars: int | None = None) -> str:
        """Build the numbered context the prompt gets, within a character budget."""
        budget = max_chars or self.settings.max_context_chars
        blocks: list[str] = []
        used = 0

        for number, hit in enumerate(hits, start=1):
            header = f"[{number}] {hit.chunk.source} (chunk {hit.chunk.position}, score {hit.score:.2f})"
            block = f"{header}\n{hit.chunk.text.strip()}"
            if blocks and used + len(block) > budget:
                break
            blocks.append(block)
            used += len(block)

        return "\n\n".join(blocks)

    def citations(self, hits: list[Hit]) -> list[dict]:
        """The same numbering the prompt uses, for the UI."""
        return [
            {
                "number": number,
                "source": hit.chunk.source,
                "chunk": hit.chunk.position,
                "score": round(hit.score, 3),
                "preview": hit.chunk.text.strip()[:220],
            }
            for number, hit in enumerate(hits, start=1)
        ]

    # — inspection ————————————————————————————————————————
    def sources(self) -> list[dict]:
        return self.store.sources()

    def chunks_of(self, source: str) -> list[Chunk]:
        return self.store.chunks_of(source)

    def stats(self) -> dict:
        return {
            **self.store.stats(),
            "chat_model": self.settings.chat_model,
            "embed_model": self.embed_name,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }

    def is_ready(self) -> bool:
        return len(self.store) > 0

    @property
    def embed_name(self) -> str:
        """Which embedder built the vectors: a model name, or 'lexical-hash'."""
        return getattr(self.embedder, "name", None) or self.settings.embed_model

    # — internals —————————————————————————————————————————
    def _embed(self, texts: list[str]) -> list[list[float]]:
        batches: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            chunk_batch = texts[start: start + EMBED_BATCH]
            for attempt in range(5):
                try:
                    batches.append(embed_texts(chunk_batch, self.embedder))
                    break
                except Exception as exc:
                    if "429" in str(exc) or "rate limit" in str(exc).lower() or "quota" in str(exc).lower():
                        print(f"Rate limit at chunk {start}: {exc} | waiting 65s...")
                        time.sleep(65)
                    else:
                        raise
            else:
                raise RuntimeError(f"Failed to embed batch starting at {start} after 5 retries")
            time.sleep(4)  #
        return [vec for batch in batches for vec in batch]

    def _embedder_path(self) -> Path:
        return self.settings.index_dir / "embedder.json"

    def _save_embedder(self) -> None:
        if hasattr(self.embedder, "save"):
            self.embedder.save(self._embedder_path())

    def _load_embedder(self) -> bool:
        if not hasattr(self.embedder, "load"):
            return True
        return bool(self.embedder.load(self._embedder_path()))

    def _meta(self) -> dict:
        return {
            "embed_model": self.embed_name,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }

    def _read_meta(self) -> dict:
        import json

        path = self.settings.index_dir / "meta.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
