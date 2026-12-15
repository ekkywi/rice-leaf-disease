from fastapi import APIRouter

from app.services.predictor import get_predictor

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    p = get_predictor()
    return {
        "status": "ok" if p.ready else "degraded",
        "model": "ready" if p.ready else (p.error or "not ready"),
    }