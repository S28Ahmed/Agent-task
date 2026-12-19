"""app.py - the FastAPI backend and the entry point of the project.

    python -m uvicorn app:app --reload      then open http://127.0.0.1:8000

The backend exposes the agent pipeline over HTTP; the UI in templates/ and
static/ is a thin client of these endpoints. Nothing about the agent is decided
in the browser.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

import llm as llm_module
from agent.orchestrator import CourseAgent
from config import BASE_DIR, settings
from llm import LLMError
from rag.pipeline import RagPipeline


# — request/response models ————————————————————————————————
class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


class ResetRequest(BaseModel):
    session_id: str = "default"


# — shared state ————————————————————————————————————————————
class AppState:
    """The pipeline and the agent, built once and shared by every request."""

    def __init__(self, pipeline: RagPipeline | None = None, agent: CourseAgent | None = None) -> None:
        self.pipeline = pipeline
        self.agent = agent
        self.lock = threading.Lock()
        self.started_at = time.time()
        self.index_error: str | None = None
        self.mode: dict = {}

    def ensure(self) -> "AppState":
        """Build the pipeline and the agent once, on the first request.

        If the index cannot be built because Ollama is not answering yet, the app
        still starts: the health endpoint reports why, and the chat endpoint says
        the same thing instead of the server refusing to boot.
        """
        with self.lock:
            if self.pipeline is None:
                mode = llm_module.detect_mode(settings)
                self.mode = {key: value for key, value in mode.items() if key != "embedder"}
                pipeline = RagPipeline(embedder=mode["embedder"], settings=settings)
                try:
                    pipeline.load_or_build()
                except LLMError as exc:
                    self.index_error = str(exc)
                self.pipeline = pipeline
                if self.agent is None:
                    self.agent = CourseAgent(pipeline, settings=settings, offline=not mode["chat_ok"])
            if self.agent is None:
                self.agent = CourseAgent(self.pipeline, settings=settings,
                                         offline=not self.mode.get("chat_ok", True))
        return self


def _guarded(state: AppState) -> AppState:
    """Build the state, mapping a dead model to a 503 instead of a 500."""
    try:
        return state.ensure()
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def create_app(state: AppState | None = None) -> FastAPI:
    state = state or AppState()

    app = FastAPI(title="AI Agents Lab - RAG project", version="1.0.0")
    app.state.app_state = state

    templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
    static_dir = BASE_DIR / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # — UI ————————————————————————————————————————————————
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        hosted = settings.llm_provider == "gemini"
        mode = state.ensure().mode
        chat_configured = settings.gemini_chat_model if hosted else settings.chat_model
        embed_configured = settings.gemini_embed_model if hosted else settings.embed_model

        # show what is actually in use, not what .env asks for
        chat_label = chat_configured if mode.get("chat_ok") else "none (offline mode)"
        embed_label = "local TF-IDF" if mode.get("embed_name") == "local-tfidf" else embed_configured

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "title": "AI Agents Lab - RAG Assistant",
                "settings": settings,
                "provider": settings.llm_provider,
                "chat_label": chat_label,
                "embed_label": embed_label,
            },
        )

    # — health ————————————————————————————————————————————
    @app.get("/api/health")
    def health():
        try:
            current = state.ensure()
        except Exception as exc:
            return {"ok": False, "error": str(exc), "provider_info": llm_module.health(settings), "index": {}}

        return {
            "ok": True,
            "mode": state.mode.get("mode", "unknown"),
            "chat_ok": state.mode.get("chat_ok", False),
            "mode_reason": state.mode.get("chat_reason", ""),
            "embedder": state.mode.get("embed_name", ""),
            "embed_reason": state.mode.get("embed_reason", ""),
            "provider": settings.llm_provider,
            "provider_info": llm_module.health(settings),
            "index": current.pipeline.stats(),
            "ready": current.pipeline.is_ready(),
            "index_error": state.index_error,
            "uptime_s": int(time.time() - state.started_at),
        }

    # — documents ————————————————————————————————————————
    @app.get("/api/documents")
    def documents():
        current = _guarded(state)
        return {"documents": current.pipeline.sources(), "stats": current.pipeline.stats()}

    @app.post("/api/reindex")
    def reindex():
        current = _guarded(state)
        try:
            report = current.pipeline.rebuild()
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"ok": True, "report": report, "documents": current.pipeline.sources()}

    # — upload ———————————————————————————————————————————
    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)):
        current = _guarded(state)
        saved: list[Path] = []
        rejected: list[str] = []
        limit = settings.max_upload_mb * 1024 * 1024

        settings.uploads_dir.mkdir(parents=True, exist_ok=True)

        for upload_file in files:
            name = Path(upload_file.filename or "upload").name
            suffix = Path(name).suffix.lower()
            if suffix not in settings.allowed_extensions:
                rejected.append(f"{name}: unsupported type")
                continue

            data = await upload_file.read()
            if len(data) > limit:
                rejected.append(f"{name}: larger than {settings.max_upload_mb} MB")
                continue

            target = settings.uploads_dir / name
            if target.exists():                      # keep both versions
                target = settings.uploads_dir / f"{target.stem}-{uuid.uuid4().hex[:6]}{suffix}"
            target.write_bytes(data)
            saved.append(target)

        if not saved:
            return {"ok": False, "rejected": rejected, "documents": current.pipeline.sources()}

        try:
            report = current.pipeline.index_paths(saved)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {
            "ok": True,
            "saved": [path.name for path in saved],
            "rejected": rejected,
            "report": report,
            "documents": current.pipeline.sources(),
        }

    # — chat —————————————————————————————————————————————
    @app.post("/api/chat")
    def chat(payload: ChatRequest):
        try:
            current = _guarded(state)
            result = current.agent.ask(payload.message, session_id=payload.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:                      # keep the UI usable on odd failures
            raise HTTPException(status_code=500, detail=f"{exc.__class__.__name__}: {exc}") from exc

        body = asdict(result)
        return body

    @app.post("/api/reset")
    def reset(payload: ResetRequest):
        current = _guarded(state)
        current.agent.reset(payload.session_id)
        return {"ok": True}

    @app.get("/api/history/{session_id}")
    def history(session_id: str):
        current = _guarded(state)
        return {"session_id": session_id, "messages": current.agent.history(session_id)}

    return app


app = create_app()
