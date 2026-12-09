from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import get_settings
from .conversation import ConversationStore
from .inference import InferenceEngine
from .models import ErrorResponse
from .routers import chat, health

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("aura")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    logger.info("Model: %s | quantization=%s | demo_mode=%s", settings.model_id, settings.quantization, settings.demo_mode)

    engine = InferenceEngine(settings)
    store = ConversationStore(
        max_turns=settings.max_history_turns,
        ttl_seconds=settings.session_ttl_seconds,
        max_sessions=settings.max_session_count,
    )

    app.state.engine = engine
    app.state.store = store
    app.state.settings = settings
    app.state.started_at = time.time()

    # Load the model at startup. In demo mode this is a no-op.
    try:
        engine.load()
    except Exception as e:
        # Don't crash the whole process; health will report degraded.
        logger.exception("Model failed to load at startup: %s", e)

    yield

    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Aura",
        description=(
            "Aura is a self-hosted LLM inference backend built with FastAPI. "
            "It serves quantized Qwen2.5-1.5B-Instruct inference over low-latency REST APIs "
            "with structured prompting, conversation context management, and schema-checked responses."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error="validation_error",
                detail=str(exc),
                request_id=getattr(request.state, "request_id", None),
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error",
                detail="An unexpected error occurred.",
                request_id=getattr(request.state, "request_id", None),
            ).model_dump(),
        )

    @app.get("/api", tags=["meta"])
    async def api_info():
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "status": "running",
            "docs": "/docs",
            "health": "/health",
            "chat": "/api/v1/chat",
        }

    app.include_router(health.router)
    app.include_router(chat.router)

    # Serve the frontend (for local dev / single-port deployment).
    # The Vercel deployment uses vercel.json routing instead, so this is optional.
    frontend_dir = Path(__file__).resolve().parent.parent.parent / "frontend"
    if frontend_dir.is_dir():
        from fastapi.responses import FileResponse
        from fastapi.staticfiles import StaticFiles

        @app.get("/", include_in_schema=False)
        async def serve_frontend_root():
            index = frontend_dir / "index.html"
            if index.is_file():
                return FileResponse(index)
            return {
                "name": settings.app_name,
                "version": settings.app_version,
                "status": "running",
                "docs": "/docs",
                "health": "/health",
                "chat": "/api/v1/chat",
            }

        # Mount static assets (styles.css, app.js, etc.)
        # Mount after API routes so /api/* and /health take precedence.
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
    else:
        @app.get("/", tags=["meta"])
        async def root():
            return {
                "name": settings.app_name,
                "version": settings.app_version,
                "status": "running",
                "docs": "/docs",
                "health": "/health",
                "chat": "/api/v1/chat",
            }

    return app


app = create_app()
