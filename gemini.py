"""gemini.py - the Gemini API behind the same interfaces as Ollama.

The project talks to Ollama through `ChatOllama` and `OllamaEmbeddings`, which are
LangChain runnables. For the hosted API we need exactly the same two things:

  GeminiChatModel    a LangChain chat model, so every chain in agent/chains.py
                     works unchanged (`prompt | llm | StrOutputParser()`)
  GeminiEmbeddings   embed_documents / embed_query, so rag/store.py works unchanged

Both are written against the REST API with `urllib` from the standard library, so
switching provider needs no extra package: `LLM_PROVIDER=gemini` and a key.

Endpoints (v1beta):
  POST {root}/models/{model}:generateContent
  POST {root}/models/{model}:embedContent
  POST {root}/models/{model}:batchEmbedContents
  GET  {root}/models                    used by the health check
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from config import settings as default_settings

API_ROOT = "https://generativelanguage.googleapis.com/v1beta"     # the real endpoint
EMBED_BATCH = 20


class GeminiError(RuntimeError):
    """Raised when the Gemini API refuses or cannot be reached."""


# — HTTP ————————————————————————————————————————————————————
def _request(url: str, payload: dict | None, timeout: int, api_key: str | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        # the documented way to authenticate, sent alongside ?key= because some
        # gateways only accept the header and some only the query parameter
        headers["x-goog-api-key"] = api_key
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise GeminiError(explain_http_error(exc.code, body)) from exc
    except urllib.error.URLError as exc:
        raise GeminiError(
            f"Could not reach the Gemini API ({exc.reason}). Check the internet connection "
            "or set LLM_PROVIDER=ollama to use a local model."
        ) from exc
    except TimeoutError as exc:
        raise GeminiError("The Gemini API did not answer in time. Try again.") from exc


def explain_http_error(status: int, body: str) -> str:
    """Turn an API error body into something a student can act on."""
    message = body
    try:
        parsed = json.loads(body)
        message = parsed.get("error", {}).get("message", body)
    except (ValueError, AttributeError):
        pass

    if status in (400, 401, 403):
        if "api key" in message.lower() or "API_KEY" in message:
            return (
                "Gemini rejected the API key. Create one at https://aistudio.google.com/apikey "
                "and put it in .env as GEMINI_API_KEY=..."
            )
        return f"Gemini refused the request ({status}): {message}"
    if status == 404:
        return (
            f"Gemini has no model by that name ({message}). Run "
            "`python -c \"import gemini; print(gemini.list_models())\"` to see the model "
            "names your key can use, then set GEMINI_CHAT_MODEL or GEMINI_EMBED_MODEL."
        )
    if status == 429:
        return f"Gemini rate limit or quota reached: {message}. Wait a moment and retry."
    if status >= 500:
        return f"Gemini had a server error ({status}): {message}. Retry in a moment."
    return f"Gemini error {status}: {message}"


def api_root() -> str:
    """The endpoint to call. Overridable for a proxy or a local stand-in in tests."""
    return (default_settings.gemini_api_base or API_ROOT).rstrip("/")


def list_models(api_key: str, timeout: int = 30) -> list[str]:
    """The model names this key can use, without the `models/` prefix."""
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is empty.")
    data = _request(f"{api_root()}/models?key={api_key}", None, timeout, api_key=api_key)
    names = []
    for item in data.get("models", []):
        name = str(item.get("name", "")).replace("models/", "")
        if name:
            names.append(name)
    return sorted(names)


# — chat ————————————————————————————————————————————————————
class GeminiChatModel(BaseChatModel):
    """A LangChain chat model over the Gemini generateContent endpoint."""

    model: str = "gemini-2.5-flash"
    api_key: str = ""
    temperature: float = 0.1
    max_output_tokens: int = 700
    timeout: int = 90

    @property
    def _llm_type(self) -> str:
        return "gemini"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is empty. Add it to .env to use the Gemini provider.")

        system_parts = [message.content for message in messages if isinstance(message, SystemMessage)]
        contents = []
        for message in messages:
            if isinstance(message, SystemMessage):
                continue
            role = "model" if isinstance(message, AIMessage) else "user"
            text = message.content if isinstance(message.content, str) else str(message.content)
            if not text.strip():
                continue
            contents.append({"role": role, "parts": [{"text": text}]})

        if not contents:                                  # a chain must always send something
            contents = [{"role": "user", "parts": [{"text": "(empty)"}]}]

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if stop:
            payload["generationConfig"]["stopSequences"] = list(stop)

        url = f"{api_root()}/models/{self.model}:generateContent?key={self.api_key}"
        data = _request(url, payload, self.timeout, api_key=self.api_key)

        text = _extract_text(data)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


def _extract_text(data: dict) -> str:
    """Collect the text parts of the first candidate."""
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback") or {}
        reason = feedback.get("blockReason") or "no candidates returned"
        raise GeminiError(f"Gemini returned no answer ({reason}). Try rephrasing the question.")

    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(str(part.get("text", "")) for part in parts).strip()

    if not text:
        finish = candidates[0].get("finishReason", "unknown")
        raise GeminiError(f"Gemini returned an empty answer (finishReason: {finish}).")
    return text


# — embeddings ——————————————————————————————————————————————
class GeminiEmbeddings:
    """embed_documents / embed_query over the Gemini embedding endpoints."""

    name = "gemini"

    def __init__(self, model: str = "text-embedding-004", api_key: str = "", timeout: int = 60) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is empty. Add it to .env to embed with Gemini.")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            batch = texts[start : start + EMBED_BATCH]
            payload = {
                "requests": [
                    {"model": f"models/{self.model}", "content": {"parts": [{"text": text}]}}
                    for text in batch
                ]
            }
            url = f"{api_root()}/models/{self.model}:batchEmbedContents?key={self.api_key}"
            data = _request(url, payload, self.timeout, api_key=self.api_key)
            for item in data.get("embeddings", []):
                vectors.append([float(value) for value in item.get("values", [])])

        if len(vectors) != len(texts):
            raise GeminiError(
                f"Gemini returned {len(vectors)} embeddings for {len(texts)} texts."
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not self.api_key:
            raise GeminiError("GEMINI_API_KEY is empty. Add it to .env to embed with Gemini.")

        payload = {"model": f"models/{self.model}", "content": {"parts": [{"text": text}]}}
        url = f"{api_root()}/models/{self.model}:embedContent?key={self.api_key}"
        data = _request(url, payload, self.timeout, api_key=self.api_key)
        values = (data.get("embedding") or {}).get("values") or []
        if not values:
            raise GeminiError("Gemini returned an empty embedding.")
        return [float(value) for value in values]

    def __repr__(self) -> str:
        return f"GeminiEmbeddings(model={self.model!r})"


def _lists(names: list[str], wanted: str) -> bool:
    """Does this list contain the model, allowing for an alias either way?"""
    return any(
        name == wanted or name.startswith(wanted) or wanted.startswith(name)
        for name in names
    )


def health(api_key: str, chat_model: str, embed_model: str, timeout: int = 30) -> dict:
    """One cheap call: is the key valid, and which models does it list?

    Listing is not proof that a model answers. `probe()` makes the real calls; this
    function is what the health endpoint runs on every page load.
    """
    report = {
        "ok": False,
        "provider": "gemini",
        "chat_model": chat_model,
        "embed_model": embed_model,
        "available": [],
        "missing": [],
        "embed_models": [],
        "chat_ok": False,
        "embed_ok": False,
        "error": None,
    }
    if not api_key:
        report["error"] = (
            "GEMINI_API_KEY is not set. Create a key at https://aistudio.google.com/apikey "
            "and put it in .env."
        )
        return report

    try:
        names = list_models(api_key, timeout=timeout)
    except GeminiError as exc:
        report["error"] = str(exc)
        return report

    report["available"] = names
    report["embed_models"] = [name for name in names if "embed" in name.lower()]
    report["chat_ok"] = _lists(names, chat_model)
    report["embed_ok"] = _lists(names, embed_model) or bool(report["embed_models"])

    if not report["chat_ok"]:
        report["missing"].append(chat_model)
        report["error"] = (
            f"the key works, but it does not list the chat model '{chat_model}'. "
            f"It lists {len(names)} models, including: {', '.join(names[:6])}. "
            "Set GEMINI_CHAT_MODEL in .env to one of them."
        )
    if not report["embed_ok"]:
        report["missing"].append(embed_model)

    report["ok"] = report["chat_ok"] and report["embed_ok"]
    return report


def probe(api_key: str, chat_model: str, embed_model: str, timeout: int = 45) -> dict:
    """Make one real generateContent call and one real embedContent call.

    A key can list a model and still be refused when it is used, so the app checks
    the two endpoints it actually calls, once, at startup.
    """
    result = {
        "chat_ok": False,
        "embed_ok": False,
        "chat_error": None,
        "embed_error": None,
    }
    if not api_key:
        result["chat_error"] = "GEMINI_API_KEY is not set."
        result["embed_error"] = result["chat_error"]
        return result

    try:
        _request(
            f"{api_root()}/models/{chat_model}:generateContent?key={api_key}",
            {
                "contents": [{"role": "user", "parts": [{"text": "ok"}]}],
                "generationConfig": {"maxOutputTokens": 1, "temperature": 0},
            },
            timeout,
            api_key=api_key,
        )
        result["chat_ok"] = True
    except GeminiError as exc:
        result["chat_error"] = str(exc)

    try:
        _request(
            f"{api_root()}/models/{embed_model}:embedContent?key={api_key}",
            {"model": f"models/{embed_model}", "content": {"parts": [{"text": "ok"}]}},
            timeout,
            api_key=api_key,
        )
        result["embed_ok"] = True
    except GeminiError as exc:
        result["embed_error"] = str(exc)

    return result
