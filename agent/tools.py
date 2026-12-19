"""agent/tools.py - the tools the agent may call (LangChain tool / function calling).

Each tool is a plain method wrapped with `StructuredTool.from_function`, so the
agent gets a name, a description and a typed argument schema from the signature.
The toolbox also keeps a trace: which tool ran, with what arguments, and what came
back. That trace is what the UI shows, and it is what makes the demo explainable.
"""

from __future__ import annotations

from langchain_core.tools import StructuredTool

from rag.pipeline import RagPipeline

TOOL_DESCRIPTIONS = {
    "search_documents": (
        "Search the indexed documents. Use short topical queries, one idea per call. "
        "Returns numbered passages with their source file and chunk number."
    ),
    "list_documents": "List the indexed files with their chunk counts. No arguments.",
    "read_document": (
        "Read the beginning of one indexed file by its exact source name "
        "(as returned by list_documents)."
    ),
}


class Toolbox:
    """Holds the pipeline and runs the tools, recording every call."""

    def __init__(self, pipeline: RagPipeline) -> None:
        self.pipeline = pipeline
        self.calls: list[dict] = []          # reset by the orchestrator on each question
        self._hits: list = []

    # — tools ————————————————————————————————————————————
    def search_documents(self, query: str, k: int = 4) -> str:
        """Search the indexed documents for passages about `query`."""
        hits = self.pipeline.retrieve(query, k=max(1, min(int(k), 8)))
        self._hits.extend(hits)
        if not hits:
            return "No passages matched that query."

        lines = []
        for hit in hits:
            lines.append(
                f"- {hit.chunk.source} (chunk {hit.chunk.position}, score {hit.score:.2f}): "
                f"{hit.chunk.text.strip()[:400]}"
            )
        return "\n".join(lines)

    def list_documents(self) -> str:
        """List every indexed file and how many chunks it produced."""
        sources = self.pipeline.sources()
        if not sources:
            return "No documents are indexed yet."
        return "\n".join(f"- {item['source']}: {item['chunks']} chunks" for item in sources)

    def read_document(self, source: str) -> str:
        """Read the first chunks of one indexed file."""
        chunks = self.pipeline.chunks_of(source)
        if not chunks:
            names = ", ".join(item["source"] for item in self.pipeline.sources()) or "none"
            return f"No document named '{source}'. Indexed files: {names}"
        text = "\n\n".join(chunk.text for chunk in chunks[:2])
        return text[:1600]

    # — wiring ————————————————————————————————————————————
    def as_langchain_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool.from_function(
                func=self.search_documents,
                name="search_documents",
                description=TOOL_DESCRIPTIONS["search_documents"],
            ),
            StructuredTool.from_function(
                func=self.list_documents,
                name="list_documents",
                description=TOOL_DESCRIPTIONS["list_documents"],
            ),
            StructuredTool.from_function(
                func=self.read_document,
                name="read_document",
                description=TOOL_DESCRIPTIONS["read_document"],
            ),
        ]

    # — running ———————————————————————————————————————————
    def call(self, name: str, arguments: dict) -> str:
        """Run one tool by name with a dict of arguments, recording the call."""
        tools = {tool.name: tool for tool in self.as_langchain_tools()}
        tool = tools.get(name)
        if tool is None:
            return f"Unknown tool '{name}'. Available: {', '.join(tools)}"
        try:
            result = tool.invoke(arguments or {})
        except Exception as exc:                      # bad arguments from the model
            result = f"Tool '{name}' failed: {exc}"

        self.calls.append(
            {
                "tool": name,
                "args": arguments or {},
                "result_preview": str(result)[:300],
                "chars": len(str(result)),
            }
        )
        return str(result)

    def reset(self) -> None:
        self.calls = []
        self._hits = []

    @property
    def collected_hits(self) -> list:
        """Every passage any tool returned during this question, best first."""
        unique = {}
        for hit in self._hits:
            unique.setdefault(hit.chunk.id, hit)
        return sorted(unique.values(), key=lambda hit: hit.score, reverse=True)
