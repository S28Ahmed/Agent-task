"""check.py - what does Google actually answer? One script, no guessing.

    python check.py

It prints, for the two calls the app really makes, the exact URL, the HTTP status
and the raw response body. Nothing is caught and hidden, nothing falls back. Paste
the whole output and the failure is no longer a mystery.

Read-only: it makes a one-token chat call and a one-word embedding call, and it
lists models. It never writes to the index, the .env or the database.

The API key is masked in everything it prints, so the output is safe to paste.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import settings          # noqa: E402 - after the path fix
import gemini                        # noqa: E402

TIMEOUT = 45
BODY_LIMIT = 1600
EMBED_CANDIDATES = [
    "text-embedding-004",
    "text-embedding-005",
    "gemini-embedding-001",
    "gemini-embedding-exp-03-07",
    "embedding-001",
    "text-embedding-large-exp-03-07",
]


def mask(text: str) -> str:
    key = settings.gemini_api_key
    if key:
        text = text.replace(key, "***KEY***")
    return text


def show(label: str, url: str, status, body: str) -> None:
    print(f"\n  {label}")
    print(f"    URL     {mask(url)}")
    print(f"    status  {status}")
    body = (body or "").strip()
    if len(body) > BODY_LIMIT:
        body = body[:BODY_LIMIT] + f"\n    ... ({len(body)} characters in total)"
    for line in (body or "(empty body)").splitlines():
        print(f"    {line}")


def call(url: str, payload: dict | None = None, timeout: int = TIMEOUT, header_key: str | None = None):
    """Send the request and return (status, body text). Errors are returned, not raised."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if header_key:
        headers["x-goog-api-key"] = header_key
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:                     # network, DNS, TLS, timeout
        return type(exc).__name__, str(exc)


def pretty(body: str) -> str:
    try:
        return json.dumps(json.loads(body), indent=2, ensure_ascii=False)
    except (ValueError, TypeError):
        return body


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main() -> int:
    key = settings.gemini_api_key
    base = gemini.api_root()
    chat = settings.gemini_chat_model
    embed = settings.gemini_embed_model

    section("1. What this project is configured to call")
    print(f"  folder          {HERE}")
    print(f"  python          {platform.python_version()} on {platform.system()} {platform.release()}")
    print(f"  LLM_PROVIDER    {settings.llm_provider}")
    print(f"  API base        {base}")
    print(f"  chat model      {chat}")
    print(f"  embed model     {embed}")
    print(f"  key             {'set, ending ' + key[-4:] if key else 'MISSING'}")
    proxies = {name: os.environ.get(name) for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy") if os.environ.get(name)}
    print(f"  proxies         {proxies or 'none in the environment'}")

    if not key:
        print("\n  No key, so there is nothing to test. Put GEMINI_API_KEY in .env.")
        return 0

    # — 2. the list call (this one works for you) —
    section("2. GET /models  (the list call the health check uses)")
    status, body = call(f"{base}/models?key={key}")
    print("\n  list models")
    print(f"    URL     {mask(f'{base}/models?key={key}')}")
    print(f"    status  {status}")
    if status != 200:
        for line in pretty(body).splitlines()[:40]:
            print(f"    {line}")

    names: list[str] = []
    if status == 200:
        try:
            names = [str(item.get("name", "")).replace("models/", "") for item in json.loads(body).get("models", [])]
        except ValueError:
            names = []
    print(f"    {len(names)} models listed")
    print(f"    chat model '{chat}' listed: {'YES' if chat in names else 'NO'}")
    embedding_like = [name for name in names if "embed" in name.lower()]
    print(f"    names containing 'embed': {embedding_like or 'NONE'}")
    if names:
        head = ", ".join(names[:25])
        more = f" ... and {len(names) - 25} more" if len(names) > 25 else ""
        print(f"    names: {head}{more}")

    # — 3. the chat call, on both API versions —
    section("3. POST generateContent  (the call that fails for you)")
    payload = {
        "contents": [{"role": "user", "parts": [{"text": "Reply with the single word: ok"}]}],
        "generationConfig": {"maxOutputTokens": 8, "temperature": 0},
    }
    status, body = call(f"{base}/models/{chat}:generateContent?key={key}", payload)
    show(f"generateContent on {base.rsplit('/', 1)[-1]} (this is what the app uses)", f"{base}/models/{chat}:generateContent?key={key}", status, pretty(body))

    status_hdr, body_hdr = call(
        f"{base}/models/{chat}:generateContent",
        payload,
        header_key=key,
    )
    show("generateContent with the key in the x-goog-api-key header (no ?key=)",
         f"{base}/models/{chat}:generateContent", status_hdr, pretty(body_hdr))

    v1 = base.replace("/v1beta", "/v1")
    if v1 != base:
        status_v1, body_v1 = call(f"{v1}/models/{chat}:generateContent?key={key}", payload)
        show("generateContent on v1 (same model, other API version)", f"{v1}/models/{chat}:generateContent?key={key}", status_v1, pretty(body_v1))

    # — 4. the embedding calls —
    section("4. POST embedContent  (the call the index needs)")
    embed_payload = {"model": f"models/{embed}", "content": {"parts": [{"text": "chunk overlap"}]}}
    status, body = call(f"{base}/models/{embed}:embedContent?key={key}", embed_payload)
    show(f"embedContent on {embed}", f"{base}/models/{embed}:embedContent?key={key}", status, pretty(body))

    status, body = call(
        f"{base}/models/{embed}:batchEmbedContents?key={key}",
        {"requests": [embed_payload]},
    )
    show(f"batchEmbedContents on {embed}", f"{base}/models/{embed}:batchEmbedContents?key={key}", status, pretty(body))

    # — 5. does any embedding model work with this key? —
    section("5. embedContent against the usual embedding model names")
    working: list[str] = []
    for candidate in EMBED_CANDIDATES:
        status, body = call(
            f"{base}/models/{candidate}:embedContent?key={key}",
            {"model": f"models/{candidate}", "content": {"parts": [{"text": "chunk overlap"}]}},
            timeout=30,
        )
        note = ""
        if status == 200:
            working.append(candidate)
            note = "  -> 200"
            try:
                data = json.loads(body)
                if isinstance(data, dict):
                    values = (data.get("embedding") or {}).get("values") or []
                    note = f"  -> {len(values)} dimensions" if values else "  -> 200"
            except (ValueError, TypeError):
                note = "  -> 200"
        else:
            note = "  -> " + (body.strip().splitlines()[0][:120] if body.strip() else "")
        print(f"  {candidate:<34} {status}{note}")

    # — 6. what this means —
    section("6. Summary")
    print(f"  list models works ............ {status is not None and bool(names)}")
    print(f"  chat model listed ............ {chat in names}")
    print(f"  embedding model listed ....... {bool(embedding_like)}")
    print(f"  embedding models that answered {working or 'NONE'}")
    print(f"  generateContent ?key= ........ {status}")
    print(f"  generateContent header ....... {status_hdr}")
    print("\n  If a call above shows 404, the model name is wrong for that endpoint.")
    print("  If it shows 403 with a quota or permission message, the key cannot use that model.")
    print("  If it shows 429, wait a minute: free-tier rate limit.")
    print("\n  Paste this whole output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
