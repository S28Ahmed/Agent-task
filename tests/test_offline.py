"""Offline tests: prove the control flow with fake models (no Ollama, no network).

Same idea as the section's test_offline.py. These tests do not judge answer
quality; they prove that chunking, retrieval, routing, planning, reflection, the
web endpoints and the memory all behave as designed when the model is scripted.

    python tests/test_offline.py        # plain run
    pytest -q                           # or through pytest
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent import chains
from agent.orchestrator import NOT_FOUND, NO_DOCUMENTS, CourseAgent
from config import settings as base_settings
from rag.chunking import chunk_documents
from rag.loaders import LoadedDoc, load_folder
from rag.pipeline import RagPipeline
from rag.store import VectorStore


# — fakes ——————————————————————————————————————————————————
class FakeEmbedder:
    """Deterministic bag-of-words embedding: same words -> similar vectors."""

    dimensions = 96

    def _vector(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", (text or "").lower()):
            vector[hash(word) % self.dimensions] += 1.0
        if not vector.any():
            vector[0] = 1.0
        return (vector / np.linalg.norm(vector)).tolist()

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class ScriptedChat(BaseChatModel):
    """A chat model that answers from a Python function instead of a real model."""

    handler: Callable[[list[BaseMessage]], str]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = self.handler(list(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def scripted(route="docs", plan=None, answer="Grounded answer [1].", critic=None, revised=None,
             summary="A short summary."):
    """Build a ScriptedChat that answers each chain according to its system prompt."""
    plan = plan if plan is not None else [
        {"tool": "search_documents", "args": {"query": "recursive chunking overlap", "k": 3}}
    ]
    critic = critic if critic is not None else {"grounded": True, "issues": []}

    def handler(messages: list[BaseMessage]) -> str:
        system = messages[0].content if messages else ""
        if "You are the router" in system:
            return route
        if "You plan the retrieval steps" in system:
            return plan if isinstance(plan, str) else json.dumps({"calls": plan})
        if "You check whether an answer is supported" in system:
            return critic if isinstance(critic, str) else json.dumps(critic)
        if "You rewrite an answer" in system:
            return revised or answer
        if "You summarise one document" in system:
            return summary
        if "You combine per-document summaries" in system:
            return "Corpus overview: " + summary
        if "You are the assistant inside" in system:
            return "Hello."
        return answer

    return ScriptedChat(handler=handler)


def tmp_settings(**overrides):
    folder = Path(tempfile.mkdtemp(prefix="rag-test-"))
    (folder / "docs").mkdir()
    (folder / "uploads").mkdir()
    values = dict(
        docs_dir=folder / "docs",
        uploads_dir=folder / "uploads",
        index_dir=folder / "index",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        fetch_k=6,
    )
    values.update(overrides)
    return dataclasses.replace(base_settings, **values)


def sample_docs():
    return [
        LoadedDoc(
            source="chunking.md",
            text=(
                "Recursive chunking splits on paragraphs first, then lines, then words. "
                "Overlap keeps the last characters of one chunk at the start of the next, "
                "so an idea that straddles a boundary still appears whole. A common "
                "starting point is 512 characters with 64 characters of overlap."
            ),
        ),
        LoadedDoc(
            source="ollama.md",
            text=(
                "Ollama serves local models on port 11434. Pull the chat model with "
                "ollama pull qwen2.5:7b-instruct and the embedding model with "
                "ollama pull nomic-embed-text. If nothing is listening, start it with "
                "ollama serve."
            ),
        ),
    ]


def build_pipeline(**overrides):
    pipeline = RagPipeline(embedder=FakeEmbedder(), settings=tmp_settings(**overrides))
    pipeline.index_documents(sample_docs())
    return pipeline


# — indexing ———————————————————————————————————————————————
def test_chunking_produces_overlapping_chunks():
    docs = sample_docs()
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert {chunk.source for chunk in chunks} == {"chunking.md", "ollama.md"}
    assert all(chunk.chars <= 200 for chunk in chunks)

    # Overlap only shows up where the splitter has to cut a single long run of
    # text (no paragraph or sentence boundary to split on first).
    long_line = LoadedDoc(source="longline.txt", text=" ".join(f"word{index}" for index in range(120)))
    pieces = chunk_documents([long_line], chunk_size=200, chunk_overlap=40)
    assert len(pieces) >= 2
    tail = pieces[0].text.split()[-4:]
    assert " ".join(tail) in pieces[1].text


def test_loaders_read_markdown_and_report_skips():
    settings = tmp_settings()
    (settings.docs_dir / "note.md").write_text("# Title\n\nSome body text.", encoding="utf-8")
    (settings.docs_dir / "binary.exe").write_bytes(b"\x00\x01")
    docs, skipped = load_folder(settings.docs_dir, settings.allowed_extensions)
    assert [doc.source for doc in docs] == ["note.md"]
    assert skipped == ["binary.exe"]


# — vector store ———————————————————————————————————————————
def test_store_returns_the_nearest_chunk():
    store = VectorStore()
    chunks = chunk_documents(sample_docs(), chunk_size=200, chunk_overlap=40)
    vectors = np.asarray([FakeEmbedder().embed_query(chunk.text) for chunk in chunks], dtype=np.float32)
    store.add(chunks, vectors)

    query = np.asarray(FakeEmbedder().embed_query("recursive chunking overlap"), dtype=np.float32)
    hits = store.search(query, k=2, fetch_k=6)
    assert hits and hits[0].chunk.source == "chunking.md"
    assert hits[0].score >= hits[-1].score


def test_store_rejects_a_different_embedding_size():
    store = VectorStore()
    chunks = chunk_documents(sample_docs()[:1], chunk_size=200, chunk_overlap=40)
    store.add(chunks, np.ones((len(chunks), 8), dtype=np.float32))
    try:
        store.add(chunks[:1], np.ones((1, 9), dtype=np.float32))
    except ValueError as exc:
        assert "embedding size changed" in str(exc)
    else:
        raise AssertionError("expected a ValueError")


def test_store_save_and_load_round_trip():
    pipeline = build_pipeline()
    reopened = RagPipeline(embedder=FakeEmbedder(), settings=pipeline.settings)
    assert reopened.store.load(pipeline.settings.index_dir)
    assert reopened.stats()["chunks"] == pipeline.stats()["chunks"]


# — parsers ————————————————————————————————————————————————
def test_extract_json_handles_fences_and_chatter():
    assert chains.extract_json('{"a": 1}') == {"a": 1}
    assert chains.extract_json('Sure!\n```json\n{"a": 2}\n```\nbye') == {"a": 2}
    for bad in ("no json here", '{"a": }'):
        try:
            chains.extract_json(bad)
        except chains.ValidationError:
            pass
        else:
            raise AssertionError("expected a ValidationError")


def test_parse_plan_drops_unknown_tools_and_caps_calls():
    raw = json.dumps({"calls": [
        {"tool": "search_documents", "args": {"query": "a"}},
        {"tool": "rm_rf", "args": {}},
        {"tool": "list_documents", "args": {}},
        {"tool": "read_document", "args": {"source": "x"}},
        {"tool": "search_documents", "args": {"query": "b"}},
    ]})
    plan = chains.parse_plan(raw, ["search_documents", "list_documents", "read_document"], max_calls=3)
    assert [call["tool"] for call in plan] == ["search_documents", "list_documents", "read_document"]


def test_parse_critic_and_labels():
    assert chains.parse_critic('{"grounded": false, "issues": "one thing"}') == {
        "grounded": False, "issues": ["one thing"]}
    assert chains.normalize_label(" docs.") == "docs"
    assert chains.normalize_label("banana") == "docs"          # safe default
    assert chains.rule_route("Summarize the documents please") == "summarize"
    assert chains.rule_route("What is chunk overlap?") is None


# — the agent ——————————————————————————————————————————————
def test_agent_answers_from_documents_with_citations():
    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted())

    result = agent.ask("How does recursive chunking keep a boundary idea whole?", "s1")

    assert result.route == "docs"
    assert result.answer.startswith("Grounded answer")
    assert result.sources and result.sources[0]["source"] == "chunking.md"
    assert any(step.name == "tool" for step in result.steps)
    assert any(step.name == "reflect" for step in result.steps)
    assert len(agent.history("s1")) == 2


def test_agent_falls_back_to_one_search_when_the_plan_is_bad():
    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted(plan="I could not decide, sorry."))

    result = agent.ask("Which port does Ollama use?", "s2")

    assert result.route == "docs"
    assert any("planner failed" in step.detail for step in result.steps)
    assert result.sources, "the fallback search should still retrieve something"


def test_agent_revises_once_when_the_critic_complains():
    pipeline = build_pipeline()
    agent = CourseAgent(
        pipeline,
        llm=scripted(
            critic={"grounded": False, "issues": ["claim about overlap is not in the context"]},
            revised="Corrected answer, still cited [1].",
        ),
    )

    result = agent.ask("What is chunk overlap?", "s3")

    assert result.revised is True
    assert result.grounded is False
    assert result.answer == "Corrected answer, still cited [1]."
    assert any(step.name == "revise" for step in result.steps)


def test_agent_abstains_on_an_empty_index():
    pipeline = RagPipeline(embedder=FakeEmbedder(), settings=tmp_settings())
    agent = CourseAgent(pipeline, llm=scripted())

    result = agent.ask("What is chunk overlap?", "s4")

    assert result.answer == NO_DOCUMENTS
    assert result.sources == []


def test_agent_says_it_does_not_know_when_nothing_matches():
    pipeline = build_pipeline(min_score=0.99)      # nothing can clear the bar
    agent = CourseAgent(pipeline, llm=scripted())

    result = agent.ask("What is the capital of Italy?", "s5")

    assert result.answer == NOT_FOUND


def test_agent_summarize_route_uses_map_reduce():
    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted(summary="Both documents are about the lab."))

    result = agent.ask("Summarize the documents", "s6")

    assert result.route == "summarize"
    assert result.answer.startswith("Corpus overview")
    assert len([step for step in result.steps if step.name == "summarize"]) >= 3


def test_agent_general_route_skips_retrieval():
    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted(route="general"))

    result = agent.ask("hi there", "s7")

    assert result.route == "general"
    assert result.answer == "Hello."
    assert result.sources == []


def test_reset_clears_the_session_memory():
    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted())
    agent.ask("What is chunk overlap?", "s8")
    assert agent.history("s8")
    agent.reset("s8")
    assert agent.history("s8") == []


def test_agent_turns_a_dead_model_into_a_clear_error():
    from llm import LLMError

    pipeline = build_pipeline()

    def handler(messages):
        system = messages[0].content if messages else ""
        if "You are the router" in system:
            return "docs"
        if "You plan the retrieval steps" in system:
            return json.dumps({"calls": [{"tool": "search_documents", "args": {"query": "chunk overlap"}}]})
        raise RuntimeError("connection refused")

    agent = CourseAgent(pipeline, llm=ScriptedChat(handler=handler))
    try:
        agent.ask("What is chunk overlap?", "s9")
    except LLMError as exc:
        assert "Ollama" in str(exc)
    else:
        raise AssertionError("expected an LLMError")


# — the Gemini provider (no key needed: the HTTP layer is faked) ————
def fake_gemini(monkeypatch_module=None, embed_dimensions=8):
    """Replace gemini._request with a function that answers like the API would."""
    import gemini

    seen: list[dict] = []

    def handler(url, payload, timeout, **kwargs):
        seen.append({"url": url, "payload": payload, "headers": kwargs.get("api_key")})
        if "batchEmbedContents" in url:
            return {"embeddings": [
                {"values": [float(index + 1)] * embed_dimensions}
                for index, _ in enumerate(payload["requests"])
            ]}
        if "embedContent" in url:
            return {"embedding": {"values": [1.0] * embed_dimensions}}

        system = ((payload.get("systemInstruction") or {}).get("parts") or [{}])[0].get("text", "")
        if "You are the router" in system:
            text = "docs"
        elif "You plan the retrieval steps" in system:
            text = json.dumps({"calls": [{"tool": "search_documents",
                                          "args": {"query": "recursive chunking overlap", "k": 3}}]})
        elif "You check whether an answer is supported" in system:
            text = json.dumps({"grounded": True, "issues": []})
        else:
            text = "Recursive chunking keeps the boundary idea in both chunks [1]."
        return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}]}

    original = gemini._request
    gemini._request = handler
    return seen, original


def test_gemini_chat_model_sends_the_langchain_prompt():
    import gemini

    seen, original = fake_gemini()
    try:
        model = gemini.GeminiChatModel(model="gemini-2.5-flash", api_key="test-key")
        reply = model.invoke([
            ("system", "answer only from the context"),
            ("human", "what is chunk overlap?"),
        ])
    finally:
        gemini._request = original

    assert reply.content.startswith("Recursive chunking")
    payload = seen[0]["payload"]
    assert payload["systemInstruction"]["parts"][0]["text"] == "answer only from the context"
    assert payload["contents"][-1]["role"] == "user"
    assert "chunk overlap" in payload["contents"][-1]["parts"][0]["text"]
    assert "test-key" in seen[0]["url"]
    assert payload["generationConfig"]["temperature"] == 0.1


def test_gemini_embeddings_batch_and_query():
    import gemini

    seen, original = fake_gemini()
    try:
        embedder = gemini.GeminiEmbeddings(model="text-embedding-004", api_key="test-key")
        vectors = embedder.embed_documents([f"chunk {index}" for index in range(25)])
        query = embedder.embed_query("chunk overlap")
    finally:
        gemini._request = original

    assert len(vectors) == 25 and len(vectors[0]) == 8
    assert len(query) == 8
    batches = [call for call in seen if "batchEmbedContents" in call["url"]]
    assert len(batches) == 2                       # 20 + 5
    assert len(batches[1]["payload"]["requests"]) == 5


def test_gemini_errors_are_explained():
    import gemini

    assert "aistudio.google.com" in gemini.explain_http_error(403, '{"error": {"message": "API key not valid"}}')
    assert "GEMINI_CHAT_MODEL" in gemini.explain_http_error(404, '{"error": {"message": "model not found"}}')
    assert "quota" in gemini.explain_http_error(429, '{"error": {"message": "quota exceeded"}}').lower()


def test_agent_runs_the_same_flow_on_gemini():
    import gemini

    seen, original = fake_gemini()
    try:
        model = gemini.GeminiChatModel(model="gemini-2.5-flash", api_key="test-key")
        pipeline = build_pipeline()
        agent = CourseAgent(pipeline, llm=model)
        result = agent.ask("How does recursive chunking keep an idea whole?", "g1")
    finally:
        gemini._request = original

    assert result.route == "docs"
    assert result.sources and result.sources[0]["source"] == "chunking.md"
    assert any(step.name == "tool" for step in result.steps)
    assert any(step.name == "reflect" for step in result.steps)
    assert len(agent.history("g1")) == 2

    # four calls: router, planner, grounded answer, critic
    prompts = [call["payload"]["contents"][-1]["parts"][0]["text"]
               for call in seen if "generateContent" in call["url"]]
    assert len(prompts) == 4
    answer_prompt = [prompt for prompt in prompts if "Question:" in prompt][0]
    assert "Context from the documents" in answer_prompt      # the passages reached the prompt
    assert "[1]" in answer_prompt                             # numbered for citations


def test_detect_mode_gemini():
    import gemini
    import llm

    without_key = dataclasses.replace(base_settings, llm_provider="gemini", gemini_api_key="")
    mode = llm.detect_mode(without_key)
    assert mode["mode"] == "offline"
    assert "GEMINI_API_KEY" in mode["chat_reason"]

    original_health, original_probe = gemini.health, gemini.probe
    gemini.health = lambda key, chat, embed, timeout=30: {
        "provider": "gemini", "ok": True, "chat_model": chat, "embed_model": embed,
        "available": [chat, embed], "missing": [], "embed_models": [embed],
        "chat_ok": True, "embed_ok": True, "error": None,
    }
    gemini.probe = lambda key, chat, embed, timeout=45: {
        "chat_ok": True, "embed_ok": True, "chat_error": None, "embed_error": None,
    }
    try:
        with_key = dataclasses.replace(base_settings, llm_provider="gemini", gemini_api_key="test-key")
        mode = llm.detect_mode(with_key)
    finally:
        gemini.health, gemini.probe = original_health, original_probe

    assert mode["mode"] == "gemini"
    assert mode["chat_ok"] is True
    assert mode["embed_name"] == "gemini"
    assert isinstance(mode["embedder"], gemini.GeminiEmbeddings)


# — the local vector space (no model at all) ——————————————
def test_local_embedder_is_a_real_vector_space():
    from rag.lexical import LocalEmbedder

    chunks = chunk_documents(sample_docs(), chunk_size=200, chunk_overlap=40)
    embedder = LocalEmbedder(dimensions=256).fit([chunk.text for chunk in chunks])

    vectors = np.asarray(embedder.embed_documents([chunk.text for chunk in chunks]), dtype=np.float32)
    assert vectors.shape == (len(chunks), 256)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)      # L2 normalised

    query = np.asarray(embedder.embed_query("recursive chunking with overlap"), dtype=np.float32)
    best = chunks[int(np.argmax(vectors @ query))]
    assert best.source == "chunking.md"
    assert abs(float(np.linalg.norm(query)) - 1.0) < 1e-4

    # character n-grams keep a word close to its own inflections
    near = np.asarray(embedder.embed_query("chunks"), dtype=np.float32)
    assert float(near @ np.asarray(embedder.embed_query("chunk"), dtype=np.float32)) > 0.4


def test_local_embedder_saves_and_loads_its_idf():
    from rag.lexical import LocalEmbedder

    folder = Path(tempfile.mkdtemp(prefix="idf-"))
    chunks = chunk_documents(sample_docs(), chunk_size=200, chunk_overlap=40)
    embedder = LocalEmbedder(dimensions=128).fit([chunk.text for chunk in chunks])
    before = embedder.embed_query("chunk overlap")
    embedder.save(folder / "embedder.json")

    reopened = LocalEmbedder(dimensions=128)
    assert reopened.load(folder / "embedder.json") is True
    assert reopened.embed_query("chunk overlap") == before
    assert LocalEmbedder(dimensions=999).load(folder / "embedder.json") is False


def test_pipeline_refits_the_local_index_on_every_change():
    from rag.lexical import LocalEmbedder

    pipeline = RagPipeline(embedder=LocalEmbedder(dimensions=256), settings=tmp_settings())
    pipeline.index_documents(sample_docs())
    first = pipeline.stats()
    assert first["chunks"] > 0 and first["dimensions"] == 256

    # a second document refits the whole corpus, so every vector stays comparable
    pipeline.index_documents([LoadedDoc(source="extra.md", text="Embeddings turn text into vectors.")])
    assert pipeline.stats()["documents"] == 3
    hits = pipeline.retrieve("embeddings vectors")
    assert hits and hits[0].chunk.source == "extra.md"

    # a reloaded index keeps the same IDF table, so queries still match
    reopened = RagPipeline(embedder=LocalEmbedder(dimensions=256), settings=pipeline.settings)
    assert reopened.load_or_build()["loaded"] is True
    assert reopened.retrieve("recursive chunking")[0].chunk.source == "chunking.md"


def test_gemini_health_separates_chat_from_embeddings():
    import gemini

    original = gemini.list_models
    gemini.list_models = lambda key, timeout=30: ["gemini-4-hydrogen", "gemini-4-carbon", "gemma-3-4b"]
    try:
        report = gemini.health("test-key", "gemini-4-hydrogen", "text-embedding-004")
    finally:
        gemini.list_models = original

    assert report["chat_ok"] is True
    assert report["embed_ok"] is False
    assert report["embed_models"] == []
    assert report["error"] is None                      # the key is fine, only embeddings are missing
    assert report["ok"] is False


def test_detect_mode_uses_local_vectors_when_the_key_has_no_embedding_model():
    import gemini
    import llm
    from rag.lexical import LocalEmbedder

    original_health, original_probe = gemini.health, gemini.probe
    gemini.health = lambda key, chat, embed, timeout=30: {
        "provider": "gemini", "ok": False, "chat_model": chat, "embed_model": embed,
        "available": [chat], "missing": [embed], "embed_models": [],
        "chat_ok": True, "embed_ok": False, "error": None,
    }
    gemini.probe = lambda key, chat, embed, timeout=45: {
        "chat_ok": True, "embed_ok": False,
        "chat_error": None,
        "embed_error": "Gemini has no model by that name (404 NOT_FOUND).",
    }
    try:
        hosted = dataclasses.replace(base_settings, llm_provider="gemini", gemini_api_key="test-key")
        mode = llm.detect_mode(hosted)
    finally:
        gemini.health, gemini.probe = original_health, original_probe

    assert mode["mode"] == "hybrid"                     # answers written, index local
    assert mode["chat_ok"] is True
    assert mode["embed_name"] == "local-tfidf"
    assert isinstance(mode["embedder"], LocalEmbedder)
    assert "TF-IDF" in mode["embed_reason"]


def test_detect_mode_reports_the_real_reason_when_the_chat_call_is_refused():
    import gemini
    import llm

    refusal = "Gemini refused the request (403): Method doesn't allow unregistered callers."
    original_health, original_probe = gemini.health, gemini.probe
    gemini.health = lambda key, chat, embed, timeout=30: {
        "provider": "gemini", "ok": False, "chat_model": chat, "embed_model": embed,
        "available": [chat], "missing": [], "embed_models": [],
        "chat_ok": True, "embed_ok": False, "error": None,
    }
    gemini.probe = lambda key, chat, embed, timeout=45: {
        "chat_ok": False, "embed_ok": False, "chat_error": refusal, "embed_error": "404",
    }
    try:
        hosted = dataclasses.replace(base_settings, llm_provider="gemini", gemini_api_key="test-key")
        mode = llm.detect_mode(hosted)
    finally:
        gemini.health, gemini.probe = original_health, original_probe

    assert mode["mode"] == "offline"
    assert "403" in mode["chat_reason"]                 # the API's own words, not a guess
    assert "not available to this key" not in mode["chat_reason"]


def test_agent_answers_on_a_local_index_with_a_hosted_model():
    import gemini
    from rag.lexical import LocalEmbedder

    seen, original = fake_gemini()
    try:
        model = gemini.GeminiChatModel(model="gemini-4-hydrogen", api_key="test-key")
        pipeline = RagPipeline(embedder=LocalEmbedder(dimensions=256), settings=tmp_settings())
        pipeline.index_documents(sample_docs())
        agent = CourseAgent(pipeline, llm=model)
        result = agent.ask("How does recursive chunking keep a boundary idea whole?", "h1")
    finally:
        gemini._request = original

    assert result.route == "docs"
    assert result.sources and result.sources[0]["source"] == "chunking.md"
    assert any(step.name == "reflect" for step in result.steps)


# — the web layer ——————————————————————————————————————————
def test_web_endpoints():
    from fastapi.testclient import TestClient

    import app as app_module

    pipeline = build_pipeline()
    agent = CourseAgent(pipeline, llm=scripted())
    state = app_module.AppState(pipeline=pipeline, agent=agent)

    # the upload endpoint reads the module-level settings; point them at the
    # temporary folders so the tests never write into the real data/ directory
    real_settings = app_module.settings
    app_module.settings = pipeline.settings
    try:
        client = TestClient(app_module.create_app(state))
        _exercise_endpoints(client)
    finally:
        app_module.settings = real_settings


def _exercise_endpoints(client):
    assert client.get("/").status_code == 200

    documents = client.get("/api/documents").json()
    assert len(documents["documents"]) == 2

    answer = client.post("/api/chat", json={"message": "What is chunk overlap?", "session_id": "web"})
    assert answer.status_code == 200
    assert answer.json()["sources"]

    history = client.get("/api/history/web").json()
    assert len(history["messages"]) == 2

    assert client.post("/api/reset", json={"session_id": "web"}).status_code == 200

    upload = client.post(
        "/api/upload",
        files={"files": ("extra.txt", b"Embeddings turn text into vectors.", "text/plain")},
    )
    assert upload.status_code == 200
    assert upload.json()["saved"] == ["extra.txt"]
    assert upload.json()["report"]["chunks"] >= 1
    assert client.post("/api/reindex").status_code == 200


def test_web_chat_returns_503_when_the_model_is_down():
    from fastapi.testclient import TestClient

    import app as app_module
    from llm import LLMError

    pipeline = build_pipeline()

    class DeadAgent:
        def ask(self, message, session_id="default"):
            raise LLMError("Could not reach Ollama at http://localhost:11434.")

        def reset(self, session_id):
            return None

        def history(self, session_id):
            return []

    state = app_module.AppState(pipeline=pipeline, agent=DeadAgent())
    response = TestClient(app_module.create_app(state)).post("/api/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_app_starts_even_when_the_index_cannot_be_built():
    from fastapi.testclient import TestClient

    import app as app_module
    from llm import LLMError

    class BrokenPipeline(app_module.RagPipeline):
        def load_or_build(self):
            raise LLMError("Could not reach Ollama at http://localhost:11434.")

    real_pipeline = app_module.RagPipeline
    app_module.RagPipeline = BrokenPipeline
    try:
        state = app_module.AppState()
        body = TestClient(app_module.create_app(state)).get("/api/health").json()
    finally:
        app_module.RagPipeline = real_pipeline

    assert body["ready"] is False
    assert "Ollama" in body["index_error"]


def test_web_health_reports_the_index():
    from fastapi.testclient import TestClient

    import app as app_module

    pipeline = build_pipeline()
    state = app_module.AppState(pipeline=pipeline, agent=CourseAgent(pipeline, llm=scripted()))
    body = TestClient(app_module.create_app(state)).get("/api/health").json()

    assert body["ready"] is True
    assert body["index"]["chunks"] > 0


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print("PASS", test.__name__)
        except Exception as exc:                     # noqa: BLE001 - a test runner
            failed += 1
            print("FAIL", test.__name__, "->", exc.__class__.__name__, exc)
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
