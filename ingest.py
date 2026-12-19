"""ingest.py - build the index from the command line.

    python ingest.py            # rebuild from data/docs + data/uploads
    python ingest.py --stats    # show what is indexed, change nothing

Useful before a demo: it proves the embedding step works without opening a
browser, and it prints how many chunks each document produced. It works with or
without Ollama: with no model it builds a lexical index instead, which is the same
index the offline web app uses.
"""
from __future__ import annotations

import sys

from config import settings
from llm import detect_mode
from rag.pipeline import RagPipeline


def main() -> int:
    mode = detect_mode(settings)
    print(f"mode: {mode['mode']}  (embeddings: {mode['embed_reason']})")
    print(f"       answers: {mode['chat_reason']}")

    pipeline = RagPipeline(embedder=mode["embedder"], settings=settings)

    if "--stats" in sys.argv:
        pipeline.load_or_build()
        print("documents:", pipeline.stats()["documents"], "chunks:", pipeline.stats()["chunks"])
        for item in pipeline.sources():
            print(f"  {item['source']:<34} {item['chunks']} chunks")
        return 0

    result = pipeline.rebuild()
    print(f"indexed {result['chunks']} chunks from {result['documents']} documents")
    for item in pipeline.sources():
        print(f"  {item['source']:<34} {item['chunks']} chunks")
    if result["skipped"]:
        print("skipped:", ", ".join(result["skipped"]))
    print("index written to", settings.index_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
