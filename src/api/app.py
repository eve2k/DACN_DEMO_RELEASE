"""FastAPI application for local demo (predict, compare, LIME, dashboard, history)."""
from typing import Literal
from urllib.parse import urlsplit
from src.xai.gemini import explain_result, reader_result
import csv
import os
import threading
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .history import HistoryStore
from .service import (
    DEFAULT_MODEL, DEMO_MODELS,
    MODELS,
    DemoError,
    InferenceService,
    MissingWeightsError,
)

ROOT = Path(__file__).resolve().parents[2]


class TextRequest(BaseModel):
    text: str = ""
    model: str = DEFAULT_MODEL


class ExplainRequest(BaseModel):
    use_gemini: bool = False
    reader_mode: bool = False
    share_marker: bool = False
    version: str | None = None
    text: str = ""
    model: str = DEFAULT_MODEL
    num_samples: int = Field(default=1000, ge=2, le=5000)
    num_features: int = Field(default=10, ge=1, le=30)


class DemoText(TextRequest):
    model: Literal["M5"] = "M5"
    version: Literal["expanded_104"] = "expanded_104"


class DemoExplanation(ExplainRequest):
    model: Literal["M5"] = "M5"
    version: Literal["expanded_104"] = "expanded_104"
    reader_mode: Literal[True] = True


class HistorySettings(BaseModel):
    enabled: bool


def create_app(service=None, history=None, static_dir=None, root=None):
    root = Path(root) if root else ROOT
    app = FastAPI(title="Demo phân loại thông tin y tế tiếng Việt",
                  description="PhoBERT + CNN đa tỉ lệ + Attention", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    service = service or InferenceService(project_root=root)
    history = history or HistoryStore()
    app.state.service = service
    app.state.history = history

    @app.exception_handler(DemoError)
    async def demo_error_handler(request: Request, exc: DemoError):
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    inference_lock = threading.RLock()
    @app.get("/challenge")
    def challenge():
        path = root / "data/demo_challenge/challenge_set_vi.csv"
        cases = []
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                cases = list(csv.DictReader(stream))
        return {"cases": cases, "versions": {"expanded_104": service.health()["models"]["M5"]["available"]}}

    @app.get("/health")
    def health():
        return service.health()

    @app.post("/predict")
    def predict(body: DemoText):
        with inference_lock:
            result = service.predict(body.text, body.model)
        history.add("predict", body.text, result)
        return result

    @app.post("/explain")
    def explain(body: DemoExplanation, request: Request):
        with inference_lock:
            result = service.explain(body.text, body.model, body.num_samples, body.num_features)
        if body.model in DEMO_MODELS:
            hosts = {"localhost", "127.0.0.1", "::1"}
            try:
                origin = urlsplit(request.headers.get("origin", str(request.base_url))).hostname
                local = (request.client is not None and request.client.host in hosts
                         and request.url.hostname in hosts and origin in hosts)
            except ValueError:
                local = False
            if body.reader_mode:
                result["explanation"] = reader_result(result, body.use_gemini and body.share_marker, local)
            else:
                result["explanation"] = explain_result(result, body.use_gemini, local)
        history.add("explain", body.text, {
            k: v for k, v in result.items()
            if k in ("model", "variant", "label", "label_name", "probabilities",
                     "truncated", "tokens", "max_length", "processing_ms",
                     "r2", "num_samples", "batch_size", "id", "html_url", "png_url")
        })
        return result

    @app.get("/api/explanations/{explanation_id}/{kind}")
    def explanation_file(explanation_id: str, kind: str, download: bool = False):
        try:
            path = service.explanation_file(explanation_id, kind)
        except FileNotFoundError:
            return JSONResponse(status_code=404, content={"detail": "Không tìm thấy tệp giải thích."})
        filename = f"lime_{explanation_id[:8]}.{kind}"
        media = "text/html; charset=utf-8" if kind == "html" else "image/png"
        # Mở trực tiếp (tab mới) phải hiển thị inline; chỉ ép tải khi có ?download=1.
        options = {"filename": filename} if download else {}
        return FileResponse(path, media_type=media, **options)

    @app.get("/history")
    def get_history():
        items = history.list()
        return {"enabled": history.enabled(), "items": items}

    @app.put("/history/settings")
    def history_settings(body: HistorySettings):
        return {"enabled": history.set_enabled(body.enabled)}

    @app.delete("/history")
    def clear_history():
        deleted = history.clear()
        return {"deleted": deleted, "enabled": history.enabled()}

    static = Path(static_dir) if static_dir else root / "frontend/dist"
    if static.is_dir() and (static / "index.html").is_file():
        assets = static / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(static / "index.html")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            candidate = static / path
            if path and ".." not in Path(path).parts and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(static / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def index_placeholder():
            return {
                "message": "Frontend chưa được build. Chạy: cd frontend && npm install && npm run build",
                "docs": "/docs",
                "health": "/health",
            }

    return app


app = create_app()
