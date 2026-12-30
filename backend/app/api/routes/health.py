"""
PhishGuard AI - Health Check Endpoint

Provides basic API availability information.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.services.model_service import readiness_model


# ============================================================
# ROUTER
# ============================================================

router = APIRouter()


# ============================================================
# HEALTH CHECK
# ============================================================

@router.get("/health")
async def health_check():
    """
    Check whether the API is running.
    """

    return {
        "status": "healthy",
        "service": "PhishGuard AI API",
        "version": "0.1.0",
    }


@router.get("/readiness")
async def readiness_check():
    """Last serving integrity state; never loads, scores or rechecks disk."""
    model = readiness_model()
    ready = model in {"preflight_verified", "loaded_verified"}
    return JSONResponse({"status": "ready" if ready else "not_ready", "model": model},
                        status_code=200 if ready else 503,
                        headers={"Cache-Control": "no-store"})
