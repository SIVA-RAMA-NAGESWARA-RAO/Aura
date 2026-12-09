from fastapi import APIRouter, Request

from ..config import get_settings
from ..models import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    engine = getattr(request.app.state, "engine", None)
    model_loaded = bool(engine and engine.is_loaded)
    device = engine.device if engine else None
    status = "ok" if (model_loaded or settings.demo_mode) else "degraded"
    return HealthResponse(
        status=status,
        app=settings.app_name,
        version=settings.app_version,
        model_id=settings.model_id,
        model_loaded=model_loaded,
        device=device,
        quantization=settings.quantization,
        demo_mode=settings.demo_mode,
    )
