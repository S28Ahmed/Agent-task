# AI Agents Lab - RAG assistant with a LangChain agent

A Python web application that answers questions about a folder of documents. It
retrieves the relevant passages (RAG), routes each request, calls retrieval tools,
answers only from what it retrieved, checks its own answer, and remembers the
conversation.

Two model providers, one line apart in `.env`. **Gemini** (the hosted API) needs
nothing installed and no download. **Ollama** (local models) is the default for
anyone who already has it. The guidelines allow "Ollama or an API with clean
configuration", so both paths are first class: same chains, same tools, same
trace, same tests.

| | |
|---|---|
| Name | *Ahmed Embaby* |
| Student ID | *(fill in)* |
| Group / section | *(fill in)* |
| Course | 4th year, AI Agents Lab |
| Submitted archive | `ai_agents_rag_project.zip` |

---

## 1. What it does

Open the page, ask a question, and the answer comes back with the passages it was
built from and a trace of the steps the agent took. The flow for one question:

```
question
  -> ROUTE      keyword rule first, then the router chain: docs | summarize | general
  -> PLAN       the planner chain turns the question into JSON tool calls
  -> ACT        the calls run as LangChain tools against the vector index
  -> ANSWER     a grounded chain answers from the numbered passages only
  -> REFLECT    a critic chain checks every claim against those passages,
                and the answer is rewritten once if it finds an invented claim
  -> STATE      the exchange is appended to the session's message history
```

Three example questions to try once it runs:

- "How does recursive chunking keep an idea whole at a boundary?"
- "Which Ollama parameters matter for grounded answers, and why?"
- "Summarize the documents" (this one takes the map-reduce path)

---

## 2. How the project meets the specification

| Requirement in the guidelines | Where it lives |
|---|---|
| RAG pipeline: ingestion, chunking, embeddings, vector retrieval, grounded answers | `rag/loaders.py`, `rag/chunking.py`, `rag/store.py`, `rag/pipeline.py`; the embedder comes from the provider, or from `rag/lexical.py` (a real TF-IDF vector space) when the provider has no embedding model |
| Ingestion through the UI **and** from a local folder | `POST /api/upload` in `app.py`, plus `data/docs/` and `POST /api/reindex` |
| LLM integration (Ollama **or** an external API) with clean configuration | `llm.py` picks the provider, `gemini.py` is the hosted API, `config.py` and `.env.example` hold every setting, the key is read from `.env` only |
| LangChain orchestration and agentic patterns | `agent/chains.py` (LCEL chains), `agent/tools.py`, `agent/orchestrator.py` |
| Python web backend exposing the agent pipeline | `app.py` (FastAPI, six JSON endpoints) |
| Minimal functional UI, queries and document upload | `templates/index.html`, `static/app.js`, `static/style.css` |
| Compressed archive with `requirements.txt` and a setup README | this file, `requirements.txt`, and the submitted `.zip` |

The required concepts, mapped to code:

| Concept | How it is demonstrated |
|---|---|
| Context engineering and prompting | `agent/prompts.py`: one job per prompt, rules separated from evidence, a numbered context block, a character budget in `RagPipeline.context_block`, history trimmed to the last N turns |
| Embeddings and vector retrieval | `rag/store.py`: unit-normalised vectors, cosine search, `fetch_k` candidates narrowed by MMR; the same embedder indexes chunks and questions, whether that is Gemini, Ollama or the local TF-IDF space in `rag/lexical.py` |
| LangChain orchestration | `agent/chains.py`: `ChatPromptTemplate`, LCEL composition with `|`, `StrOutputParser`, `RunnableLambda` parsers, `MessagesPlaceholder` for memory, JSON structured output between steps |
| Agentic design patterns | routing (`_route`), tool calling (`agent/tools.py` with `StructuredTool`), self-reflection (`_reflect`), multi-step planning (`_plan`), map-reduce summarising (`_summarize`) |
| LLM inference and configuration | `config.py` + `.env`: provider, model names, base URL, temperature, `num_ctx`, `num_predict`; error handling in `llm.explain_error` and `gemini.explain_http_error`, `/api/health` reports a missing key or model by name |
| Backend and UI integration | FastAPI serves the page and the API; the browser is a thin client and never decides anything about the agent |

---

## 3. Setup

### Prerequisites

- Python 3.10 or newer
- Either a Gemini API key (no model download), or [Ollama](https://ollama.com)
  with the two models pulled

### Option A: Gemini, the hosted API (no local model)

```bash
# 1. get a key (free tier) at https://aistudio.google.com/apikey

# 2. a virtual environment and the dependencies
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. configuration
cp .env.example .env
# then edit .env:
#   LLM_PROVIDER=gemini
#   GEMINI_API_KEY=your-key-here

# 4. build the index (embeds through the Gemini API)
python ingest.py

# 5. run
uvicorn app:app --reload
```

Open <http://127.0.0.1:8000>. The header chip should read
`Gemini ok: gemini-2.5-flash`. The Gemini path needs no extra package: the client
in `gemini.py` is written against the REST API with `urllib`.

Before anything else, run the diagnostic. It prints the exact URL, HTTP status and
raw response body for the two calls the app makes, so a refusal is never a guess:

```bash
python check.py
```

If the chip reads `Gemini unavailable`, open its tooltip: a wrong or missing key
says so and links to the key page, a wrong model name tells you how to list the
model names your key can use:

```bash
python -c "import gemini, config; print(gemini.list_models(config.settings.gemini_api_key))"
```

Set the name you want in `.env` as `GEMINI_CHAT_MODEL` or `GEMINI_EMBED_MODEL`.

### Option B: Ollama, local models

```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env                # the defaults already use Ollama
python ingest.py
uvicorn app:app --reload
```

### Which embedding path is active, and what it means

There are three, and the app tells you which one it is using in the header and in
the sidebar. This is a graded requirement, so it is stated rather than hidden.

| Path | When it is used | What retrieval does |
|---|---|---|
| Gemini embeddings (`text-embedding-004` or another model the key lists) | the key exposes an embedding model | semantic: "money back" can find "refund policy" |
| Ollama embeddings (`nomic-embed-text`) | `LLM_PROVIDER=ollama` with the model pulled | semantic, same idea, local |
| Local TF-IDF vectors (`rag/lexical.py`) | no embedding model is available at all | lexical: matches words and word shapes, not synonyms |

The third path is a real vector space, not a keyword filter dressed up: TF-IDF
over word unigrams and character n-grams (3 to 5), hashed into 1024 dimensions,
L2-normalised, ranked by cosine similarity and narrowed by MMR. It is the same
index, the same `VectorStore`, the same retrieval API and the same citations; only
the numbers come from the corpus instead of a model. It is fitted on the corpus
(so a word that appears in every chunk weighs less than a word that appears once)
and its IDF table is saved next to the vectors, so a query is always embedded with
the same weights as the chunks. What it cannot do is match a synonym, and the
README says so instead of pretending otherwise.

Some Gemini keys list no embedding model. That is a real case, not a corner case:
the app then keeps the chat model for answers and builds the index locally, and
the header banner says exactly that.

### Either way The two chips in the header tell you whether Ollama
is answering and how many chunks are indexed. If the index chip says "index
empty", press **Rebuild index**.

`ingest.py` is optional. The app builds the index on first start if it is missing,
and `POST /api/reindex` does the same from the UI. Running `python ingest.py`
first is the quickest way to prove the embedding model works before a demo.

Nothing about the app changes between providers: `LLM_PROVIDER` only decides which
two objects `llm.build_llm()` and `llm.build_embedder()` return. The chains, the
tools, the JSON parsers, the memory and the UI do not know the difference.

### If no model is reachable at all

With no key and no Ollama, the app still starts and still retrieves. It switches
to offline mode: lexical (hashed word) vectors for the index and answers quoted
word for word from the retrieved passages, each with its citation. The header
says so. That is a safety net, not the intended mode, but it means the UI, the
upload, the index and the trace can always be demonstrated.

---

## 4. Architecture

```
                        browser (static/app.js)
                                   |
                                   | JSON over HTTP
                                   v
+-------------------------------------------------------------+
| app.py  FastAPI                                             |
|   GET  /            the page                                |
|   GET  /api/health  Ollama + index status                   |
|   GET  /api/documents, POST /api/upload, POST /api/reindex  |
|   POST /api/chat, POST /api/reset, GET /api/history/{id}    |
+-------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------+
| agent/orchestrator.py  CourseAgent                          |
|   route -> plan -> act (tools) -> answer -> reflect -> state |
|     agent/prompts.py   every prompt                         |
|     agent/chains.py    LCEL chains + JSON parsers           |
|     agent/tools.py     search_documents, list_documents,    |
|                        read_document                        |
|     agent/memory.py    one message history per session      |
+-------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------+
| rag/pipeline.py  RagPipeline                                |
|   indexing: load -> chunk -> embed -> store                 |
|   querying: embed -> search -> MMR -> numbered context      |
|     rag/loaders.py   PDF, HTML, Markdown, text              |
|     rag/chunking.py  recursive splitter with overlap        |
|     rag/store.py     numpy vectors, cosine + MMR, save/load |
+-------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------+
| llm.py   picks the provider from LLM_PROVIDER                |
|   gemini -> gemini.py    GeminiChatModel + GeminiEmbeddings  |
|   ollama -> ChatOllama   + OllamaEmbeddings                  |
| config.py / .env    every setting in one place               |
+-------------------------------------------------------------+
```

### Module responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Reads `.env` once, exposes one frozen `Settings` object |
| `llm.py` | Chooses the provider, builds the LangChain model and embedder, health check, error messages |
| `gemini.py` | The Gemini API: a LangChain chat model, embeddings, model listing, HTTP error messages |
| `rag/lexical.py` | Local TF-IDF vector space (words + character n-grams), so retrieval works with no embedding model |
| `agent/extractive.py` | Offline answering: quotes from the passages, and the grounding check for them |
| `check.py` | Diagnostic: the exact URL, status and raw body of the chat and embedding calls |
| `offline_demo.py` | The same retrieval and quoting with no web server and no package at all |
| `rag/loaders.py` | Reads `.pdf`, `.html`, `.md`, `.txt` into text and reports what it skipped |
| `rag/chunking.py` | Recursive chunking with overlap; each chunk carries its source and position |
| `rag/store.py` | Vectors and chunks, cosine search, MMR, save/load, per-source stats |
| `rag/pipeline.py` | The whole index and the retrieval API the agent uses |
| `agent/prompts.py` | The prompts, one job each |
| `agent/chains.py` | The LCEL chains and the parsers that make model output machine readable |
| `agent/tools.py` | The three tools, their descriptions and the call trace |
| `agent/memory.py` | Conversation memory per session, trimmed per turn |
| `agent/orchestrator.py` | The agent: routing, planning, tool runs, reflection, fallbacks |
| `app.py` | FastAPI app, request models, error mapping, upload handling |
| `ingest.py` | Command line index builder, useful before a demo |
| `tests/test_offline.py` | 21 tests that prove the control flow without a model |

### The three agentic patterns, and why these three

**Routing** is the pattern that makes a document assistant usable: not every
message should hit the index. A greeting does not need retrieval, and "summarize
these files" is a different job from "what does the document say about chunk
overlap". The router is a hybrid: a keyword rule answers the obvious cases with no
model call, and the router chain handles the rest. An unreadable router reply
falls back to `docs`, which is the branch that can still produce a grounded
answer.

**Tool calling** is how the agent decides what to look up. The planner asks the
model for JSON, not prose: `{"calls": [{"tool": "search_documents", "args": {...}}]}`.
The application validates every call against the real tool list and caps it at
three, then runs them through `StructuredTool.invoke`. A model that returns
something unusable gets one plain search instead, so a weak reply cannot empty the
answer.

**Reflection** is what keeps the answer honest. The critic call reads the answer
and the passages and reports unsupported claims as JSON. If it finds any, the
answer is rewritten once with those problems attached. One revision only: more
rounds cost time and rarely change the outcome.

---

## 5. Configuration

Every value has a default in `config.py`; `.env` overrides it.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `gemini` for the hosted API, `ollama` for local models |
| `GEMINI_API_KEY` | empty | The key from aistudio.google.com, read from `.env` only |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | Chat model for the Gemini provider |
| `GEMINI_EMBED_MODEL` | `text-embedding-004` | Embedding model for the Gemini provider |
| `GEMINI_API_BASE` | the public API root | Only change it behind a proxy |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama listens |
| `CHAT_MODEL` | `qwen2.5:7b-instruct` | Chat model for the Ollama provider |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model for the Ollama provider, used for chunks and questions |
| `TEMPERATURE` | `0.1` | Low, because grounded answers should not be creative |
| `NUM_CTX` | `4096` | Context window in tokens |
| `NUM_PREDICT` | `700` | Cap on the reply length |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Characters shared between neighbours |
| `TOP_K` | `4` | Passages that reach the prompt |
| `FETCH_K` | `12` | Candidates retrieved before MMR narrows them |
| `MMR_LAMBDA` | `0.5` | 1.0 is pure relevance, 0.0 is pure diversity |
| `MAX_CONTEXT_CHARS` | `6000` | Budget for the context block |
| `HISTORY_TURNS` | `6` | Exchanges replayed into the prompt |
| `MAX_UPLOAD_MB` | `10` | Upload limit per file |
| `LEXICAL_DIMENSIONS` | `1024` | Dimensions of the local TF-IDF vector space |

If you change provider or embedding model, rebuild the index. Vectors from two different models
are not comparable, and the app refuses to mix them on purpose (`rag/store.py`
raises a clear error).

---

## 6. API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | The page |
| `GET` | `/api/health` | provider status, missing key or model, active mode, index size |
| `GET` | `/api/documents` | Indexed files with chunk counts |
| `POST` | `/api/upload` | Multipart upload, then index the new files |
| `POST` | `/api/reindex` | Rebuild the whole index from `data/docs` and `data/uploads` |
| `POST` | `/api/chat` | `{"message": "...", "session_id": "..."}` returns answer, route, sources, steps |
| `POST` | `/api/reset` | Forget one session's conversation |
| `GET` | `/api/history/{session_id}` | The stored messages of one session |

```bash
curl -s localhost:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"What is chunk overlap for?","session_id":"demo"}' | python -m json.tool
```

---

## 7. Demo script

For the live evaluation, in this order. Each step has a file to point at.

1. **Show the index.** `GET /api/documents` or the sidebar: four documents, 33 chunks. Mention chunking is recursive with 64 characters of overlap
   (`rag/chunking.py`).
2. **Ask a question that is answered in one document.** The answer arrives with
   `[1]` citations. Open the agent trace: route, one planned tool call, the
   passage count, and the reflection result. Point at the source chips.
3. **Ask a question the documents do not answer**, for example "Who won the 2018
   World Cup?". The answer says the documents do not cover it. That is the
   grounding rule in `ANSWER_SYSTEM`, and the critic call is what enforces it.
4. **Upload a PDF** in the sidebar and ask something that only exists in that PDF.
   This shows ingestion through the UI, the PDF loader and incremental indexing.
5. **Ask "Summarize the documents".** The route is `summarize`, and the trace shows
   one summary per document followed by a combined overview, which is prompt
   chaining (map-reduce) rather than retrieval.
6. **Ask a follow-up** like "and the second one?" to show the session memory
   (`agent/memory.py`).
7. **Show the code paths** in this order: `llm.py`, `gemini.py` (or the Ollama
   path in the same file), `rag/pipeline.py`, `agent/chains.py`,
   `agent/orchestrator.py`, `app.py`. That is the walkthrough the guidelines ask
   for: pipeline, LangChain setup, agentic pattern.

Every step works with either provider. If the machine has a key, run the demo on
Gemini; if it has Ollama, run it there. Nothing in steps 1 to 6 changes.

---

## 8. Tests

```bash
python tests/test_offline.py     # or: pytest -q
```

Thirty-three tests, no model, no key and no network needed. A scripted chat model
stands in for the model, and the Gemini HTTP layer is replaced by a fake, so the
tests check control flow and request shape rather than answer quality: chunking
and overlap, the vector store (nearest chunk, embedding-size guard, save and
load), the JSON parsers, every route including the map-reduce path, the reflection
revision, the abstain paths, the memory reset, all the HTTP endpoints, the 503 you
get when the model is unreachable, that the app still starts when the index cannot
be built yet, the Gemini request payloads (system instruction, contents,
generationConfig), the Gemini embedding batches, the API error messages, and a
full agent run on the Gemini provider, the local TF-IDF space (norms, ranking,
inflections, save and load of its IDF table, refit on every index change), and the
provider decision when a key lists chat models but no embedding model.

What the tests cannot cover is the live API: no key was available while building
this, so the Gemini path was verified against a local stand-in that speaks the
same REST shapes. The first run with a real key is the real test.

---

## 9. Project layout

```
ai_agents_rag_project/
├── app.py                  FastAPI app and endpoints
├── ingest.py               command line index builder
├── check.py                diagnostic for the provider calls (URL, status, raw body)
├── offline_demo.py         same logic, no server and no package (plain python)
├── config.py               settings, read from .env
├── llm.py                  provider choice, models, embedder, health, errors
├── gemini.py               the hosted Gemini API (chat + embeddings, stdlib HTTP)
├── requirements.txt
├── .env.example
├── README.md
├── agent/
│   ├── prompts.py          every prompt
│   ├── extractive.py       offline answering from quoted passages
│   ├── chains.py           LCEL chains and JSON parsers
│   ├── tools.py            search_documents, list_documents, read_document
│   ├── memory.py           per-session message history
│   └── orchestrator.py     routing, planning, tools, reflection
├── rag/
│   ├── loaders.py          PDF, HTML, Markdown, text
│   ├── lexical.py          local TF-IDF vectors (no model needed)
│   ├── chunking.py         recursive splitter with overlap
│   ├── store.py            numpy vectors, cosine + MMR
│   └── pipeline.py         indexing and retrieval
├── templates/index.html    the page
├── static/app.js           the front end
├── static/style.css
├── data/docs/              the corpus that ships with the project
├── data/uploads/           files uploaded through the UI
├── data/index/             saved vectors and chunks
└── tests/test_offline.py
```

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Chip says "Gemini unavailable" | key missing or rejected | create one at aistudio.google.com/apikey, put it in `.env` as `GEMINI_API_KEY` |
| Gemini error mentions a model name | the configured model is not in your key's list | list the names with `python -c "import gemini, config; print(gemini.list_models(config.settings.gemini_api_key))"` and set `GEMINI_CHAT_MODEL` |
| Gemini 429 | free-tier quota or rate limit | wait a minute, or switch to Ollama |
| Chip says "offline mode: no model" | no key and no Ollama | set `GEMINI_API_KEY`, or start Ollama |
| Gemini lists models but the app says offline | the key lists a model and still refuses to call it | run `python check.py`: it prints the status and the API's own message |
| Banner says local TF-IDF vectors | this key exposes no embedding model | expected: answers still come from the model, retrieval is lexical. `python check.py` section 5 shows whether any embedding model answers |
| `python check.py` shows 403 on generateContent | the key cannot use that model | pick another name from the list, or use Ollama |
| Header chip says "Ollama unreachable" | the server is not running | `ollama serve` |
| Chip says "missing model: ..." | the model was never pulled | `ollama pull qwen2.5:7b-instruct` and `ollama pull nomic-embed-text` |
| Chat returns 503 with a model name | same as above, seen from the API | pull the model, no restart needed |
| "index empty" | no documents found, or the index was never built | press Rebuild index, or run `python ingest.py` |
| Answer says the documents do not cover it | the passages were not retrieved | raise `TOP_K` or `FETCH_K`, or check the trace to see what the planner searched for |
| The planner keeps falling back to one search | the model is not returning valid JSON | try a larger model, or a different `CHAT_MODEL`; the fallback keeps the app working either way |
| "embedding size changed" | `EMBED_MODEL` was changed after indexing | press Rebuild index |
| First answer is slow | the model is loading into memory | ask a second question; subsequent calls are faster |

---

## 11. Known limits

- The vector store is a numpy matrix in memory, saved to `data/index`. That is
  exact and instant for a few thousand chunks, and the wrong tool past that. The
  store is one class, so swapping in Chroma or pgvector touches one file.
- Conversation memory lives in the process. Restarting the server clears it, which
  is fine for a lab demo and would need Redis or a database in production.
- The sample corpus is in English. The answer prompt tells the model to reply in
  the language of the question, so Arabic questions work with the same index.
- The Gemini client talks to `v1beta`. If Google moves an endpoint, `GEMINI_API_BASE`
  and the two model names in `.env` are the only things to change.
- Free-tier Gemini keys have rate limits. Indexing makes one batch call per 20
  chunks, and each question makes three or four calls.
- Retrieval is dense only. The RAG section also covers BM25 and hybrid fusion;
  they would slot in beside `VectorStore.search`.
