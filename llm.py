"""llm.py - the only file that talks to a model provider, and the switch to offline mode.

Same shape as the section code (hf_llm.py): one `get_client()` and one `chat()`
helper, so the model provider lives in a single file. The LangChain side builds
`ChatOllama` / `OllamaEmbeddings` from the same settings, so the chains and the
plain helper always agree on the model.

Two providers, chosen by `LLM_PROVIDER` in .env:

  ollama   local models through langchain-ollama (the default, works offline)
  gemini   the hosted Gemini API through gemini.py (needs GEMINI_API_KEY)

`detect_mode()` decides what this machine can actually do right now (hosted API,
local models, lexical embeddings only, or nothing at all) and hands back the
objects the pipeline and the agent need. Nothing else in the project asks which
provider is in use.

The provider imports are lazy on purpose: if `langchain-ollama` or `ollama` is not
installed, importing this module still works and the app runs in offline mode
instead of refusing to start.
"""

from __future__ import annotations

import numpy as np

import gemini
from config import settings as default_settings
from rag.lexical import LexicalEmbedder

OLLAMA_EMBED_NAME = "ollama"
GEMINI_EMBED_NAME = "gemini"
LOCAL_EMBED_NAME = "local-tfidf"


class LLMError(RuntimeError):
    """Raised when a model is needed and is not available."""


# — LangChain objects (imported only when used) ————————————
def build_llm(**overrides):
    """The chat model used by every chain in agent/chains.py."""
    s = default_settings
    if s.llm_provider == "gemini":
        params = {
            "model": s.gemini_chat_model,
            "api_key": s.gemini_api_key,
            "temperature": s.temperature,
            "max_output_tokens": s.num_predict,
        }
        params.update(overrides)
        return gemini.GeminiChatModel(**params)

    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise LLMError(
            "langchain-ollama is not installed, so the app runs without a chat model. "
            "Install it with `pip install langchain-ollama` to get model-written answers."
        ) from exc

    params = {
        "model": s.chat_model,
        "base_url": s.ollama_base_url,
        "temperature": s.temperature,
        "num_ctx": s.num_ctx,
        "num_predict": s.num_predict,
    }
    params.update(overrides)
    return ChatOllama(**params)


def build_embedder(settings=None):
    """The embedding model. The SAME object must embed chunks and questions."""
    s = settings or default_settings
    if s.llm_provider == "gemini":
        return gemini.GeminiEmbeddings(model=s.gemini_embed_model, api_key=s.gemini_api_key)

    try:
        from langchain_ollama import OllamaEmbeddings
    except ImportError as exc:
        raise LLMError("langchain-ollama is not installed, so Ollama embeddings are unavailable.") from exc

    return OllamaEmbeddings(model=s.embed_model, base_url=s.ollama_base_url)


def lexical_embedder(settings=None) -> LexicalEmbedder:
    """The local TF-IDF embedder: a real vector space, no model, no download."""
    s = settings or default_settings
    return LexicalEmbedder(dimensions=s.lexical_dimensions)


# — plain helpers (used by the tools, the CLI and the health check) —
def get_client():
    try:
        import ollama
    except ImportError as exc:
        raise LLMError("the `ollama` package is not installed, so there is no local model to talk to.") from exc

    s = default_settings
    return ollama.Client(host=s.ollama_base_url)


def chat(client, system: str | None, user: str, *, temperature: float | None = None,
         max_tokens: int | None = None) -> str:
    """One stateless call, exactly like the section's hf_llm.chat()."""
    s = default_settings
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    try:
        response = client.chat(
            model=s.chat_model,
            messages=messages,
            options={
                "temperature": s.temperature if temperature is None else temperature,
                "num_predict": s.num_predict if max_tokens is None else max_tokens,
                "num_ctx": s.num_ctx,
            },
        )
    except Exception as exc:  # connection refused, model missing, timeout...
        raise LLMError(explain_error(exc)) from exc

    return response["message"]["content"].strip()


def embed_texts(texts: list[str], embedder=None) -> np.ndarray:
    """Text -> (n, d) float32 matrix. Works with Ollama or with the lexical stand-in."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    embedder = embedder or build_embedder()
    try:
        vectors = embedder.embed_documents(list(texts))
    except Exception as exc:
        raise LLMError(explain_error(exc)) from exc

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise LLMError("the embedding model returned an unexpected shape")
    return matrix


def health(settings=None) -> dict:
    """Is the configured provider usable, and are the models it needs there?"""
    s = settings or default_settings
    if s.llm_provider == "gemini":
        return gemini.health(s.gemini_api_key, s.gemini_chat_model, s.gemini_embed_model)

    report = {
        "provider": "ollama",
        "ok": False,
        "chat_ok": False,
        "embed_ok": False,
        "base_url": s.ollama_base_url,
        "chat_model": s.chat_model,
        "embed_model": s.embed_model,
        "available": [],
        "missing": [],
        "error": None,
    }
    try:
        listing = get_client().list()
    except Exception as exc:
        report["error"] = explain_error(exc)
        return report

    models = listing.get("models", []) if isinstance(listing, dict) else getattr(listing, "models", [])
    names = []
    for item in models:
        name = item.get("model") or item.get("name") if isinstance(item, dict) else getattr(item, "model", None)
        if name:
            names.append(str(name))

    report["available"] = sorted(names)

    def listed(wanted: str) -> bool:
        return any(
            name == wanted or name.split(":")[0] == wanted.split(":")[0]
            for name in names
        )

    report["chat_ok"] = listed(s.chat_model)
    report["embed_ok"] = listed(s.embed_model)
    for needed, present in ((s.chat_model, report["chat_ok"]), (s.embed_model, report["embed_ok"])):
        if not present:
            report["missing"].append(needed)

    report["ok"] = report["chat_ok"] and report["embed_ok"]
    return report


def _gemini_embeddings(s, report: dict, probe_result: dict):
    """Pick the Gemini embedding model, or fall back to the local vector space.

    Some keys list no embedding model at all. That is not an error to hide: the
    reason is returned and shown in the UI and the README, and the index is built
    with the local TF-IDF embedder instead.
    """
    if probe_result.get("embed_ok"):
        return build_embedder(s), GEMINI_EMBED_NAME, f"Gemini embeddings ({s.gemini_embed_model})"

    # the configured model was refused: try the first embedding model the key does list
    for candidate in report.get("embed_models", []):
        try:
            gemini.GeminiEmbeddings(model=candidate, api_key=s.gemini_api_key).embed_query("ok")
        except Exception:
            continue
        embedder = gemini.GeminiEmbeddings(model=candidate, api_key=s.gemini_api_key)
        return (
            embedder,
            GEMINI_EMBED_NAME,
            f"Gemini embeddings ({candidate}); {s.gemini_embed_model} is not available to this key",
        )

    reason = (
        "this key exposes no embedding model, so the index uses local TF-IDF vectors "
        f"({s.lexical_dimensions} dimensions, words plus character n-grams)"
    )
    if probe_result.get("embed_error"):
        reason += f". Gemini said: {probe_result['embed_error']}"
    return lexical_embedder(s), LOCAL_EMBED_NAME, reason


def detect_mode(settings=None) -> dict:
    """Decide what this machine can do, once, at startup.

    Returns the embedder to use, whether a chat model is available, and a short
    reason the UI can show. Modes:
      gemini   the hosted API answers and embeds
      ollama   local models answer and embed
      hybrid   a chat model is available but the embedding model is not
      offline  no model: lexical retrieval and extractive answers
    """
    s = settings or default_settings
    report = health(s)

    # — the hosted provider: a listing is not proof, so make the two real calls —
    probe_result = {}
    if s.llm_provider == "gemini":
        probe_result = gemini.probe(s.gemini_api_key, s.gemini_chat_model, s.gemini_embed_model)

    # — chat —
    if s.chat_provider == "extractive":
        chat_ok, chat_reason = False, "CHAT_PROVIDER=extractive"
    elif s.llm_provider == "gemini":
        chat_ok = bool(s.gemini_api_key) and probe_result.get("chat_ok", False)
        chat_reason = (
            f"Gemini ({s.gemini_chat_model})" if chat_ok
            else probe_result.get("chat_error") or report.get("error")
            or f"model {s.gemini_chat_model} did not answer"
        )
    else:
        chat_ok = bool(report.get("chat_ok"))
        chat_reason = (
            f"Ollama ({s.chat_model})" if chat_ok
            else report.get("error") or f"model {s.chat_model} is not pulled"
        )

    # — embeddings —
    if s.embed_provider == "lexical":
        embedder, embed_name = lexical_embedder(s), LOCAL_EMBED_NAME
        embed_reason = "EMBED_PROVIDER=lexical"
    elif s.llm_provider == "gemini":
        embedder, embed_name, embed_reason = _gemini_embeddings(s, report, probe_result)
    elif report.get("embed_ok"):
        embedder, embed_name = build_embedder(s), OLLAMA_EMBED_NAME
        embed_reason = f"Ollama embeddings ({s.embed_model})"
    else:
        embedder, embed_name = lexical_embedder(s), LOCAL_EMBED_NAME
        embed_reason = (
            report.get("error")
            or f"Ollama is not answering, so the index uses local TF-IDF vectors "
               f"({s.lexical_dimensions} dimensions)"
        )

    if not chat_ok:
        mode = "offline"
    elif embed_name == LOCAL_EMBED_NAME:
        mode = "hybrid"
    else:
        mode = s.llm_provider

    return {
        "mode": mode,
        "provider": s.llm_provider,
        "chat_ok": chat_ok,
        "probe": probe_result,
        "embedder": embedder,
        "embed_name": embed_name,
        "embed_reason": embed_reason,
        "chat_reason": chat_reason,
        "provider_info": report,
    }


def explain_error(exc: Exception) -> str:
    """Turn a client exception into a message a student can act on."""
    text = str(exc).strip() or exc.__class__.__name__
    lowered = text.lower()

    # a message that already names the provider and the fix is better than anything
    # this function can build, so leave it alone
    if "no module named" in lowered or "is not installed" in lowered:
        return text
    if "gemini" in lowered or "api key" in lowered or "quota" in lowered:
        return text
    if "connection" in lowered or "refused" in lowered or "connect" in lowered:
        return (
            f"Could not reach Ollama at {default_settings.ollama_base_url}. "
            "Start it with `ollama serve`, or set OLLAMA_BASE_URL in .env."
        )
    if "not found" in lowered or "pull" in lowered or "404" in lowered:
        return (
            f"Ollama is running but a model is missing ({text}). "
            f"Run `ollama pull {default_settings.chat_model}` and "
            f"`ollama pull {default_settings.embed_model}`."
        )
    return text
