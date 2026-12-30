"""
PhishGuard AI - URL Analysis Endpoint

REST endpoint for phishing URL detection using
the trained Machine Learning model.
"""

import asyncio
import logging

from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from app.request_guard import INVALID_ANALYSIS_DETAIL

from app.schemas.analysis import (
    AnalysisRequest,
    AnalysisResponse,
)

from app.services.model_service import analyze_url, validate_url
from app.services.analysis_capacity import CapacityUnavailable, RETRY_AFTER_SECONDS, capacity
from app.services.model_integrity import ModelUnavailableError


# ============================================================
# ROUTER CONFIGURATION
# ============================================================

router = APIRouter()

logger = logging.getLogger(__name__)


# ============================================================
# URL ANALYSIS ENDPOINT
# ============================================================

@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Analyze URL",
    description=(
        "Analyze an HTTP or HTTPS URL using the "
        "experimental PhishGuard AI Machine Learning model. "
        "No target website is visited."
    ),
)
async def analyze(request: AnalysisRequest) -> AnalysisResponse:
    # Maintain V27 structural validation precedence before capacity admission.
    if validate_url(request.url)[0] != "valid_structure":
        raise HTTPException(status_code=422, detail=INVALID_ANALYSIS_DETAIL)
    try:
        future = capacity.submit(lambda: _analyze(request))
    except CapacityUnavailable as exc:
        raise HTTPException(status_code=503, detail="Analysis capacity temporarily unavailable.",
                            headers={"Retry-After": str(RETRY_AFTER_SECONDS)}) from exc
    # The concurrent Future, not the ASGI request, owns its admission slot.
    return await asyncio.wrap_future(future)


def _analyze(request: AnalysisRequest) -> AnalysisResponse:
    """
    Analyze a URL for potential phishing.

    Returns:
        AnalysisResponse: Model prediction and metadata.

    Raises:
        HTTPException:
            422 - Invalid URL.
            503 - Model unavailable.
            500 - Internal prediction error.
    """

    # --------------------------------------------------------
    # EXECUTE MODEL PREDICTION
    # --------------------------------------------------------

    try:

        result = analyze_url(
            url=request.url
        )

    # --------------------------------------------------------
    # INVALID URL
    # --------------------------------------------------------

    except ValueError as exc:

        logger.warning(
            "URL analysis validation or model error: %s",
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=422,
            detail=INVALID_ANALYSIS_DETAIL,
        ) from exc

    # --------------------------------------------------------
    # MODEL NOT FOUND
    # --------------------------------------------------------

    except (FileNotFoundError, ModelUnavailableError) as exc:

        logger.error(
            "Machine Learning model is unavailable."
        )

        raise HTTPException(
            status_code=503,
            detail="Machine Learning model is unavailable.",
        ) from exc

    # --------------------------------------------------------
    # UNEXPECTED ERRORS
    # --------------------------------------------------------

    except Exception as exc:

        logger.error(
            "Unexpected error during URL analysis."
        )

        raise HTTPException(
            status_code=500,
            detail="An unexpected analysis error occurred.",
        ) from exc

    # --------------------------------------------------------
    # RETURN PREDICTION
    # --------------------------------------------------------

    try:
        # Validate trusted-model output without Pydantic coercing strings or booleans.
        response = AnalysisResponse.model_validate(result, strict=True)
        if response.url != request.url.strip() or not response.model_version.strip() or response.features_analyzed <= 0:
            raise ValueError("Invalid analysis output metadata")
    except (ValidationError, ValueError) as exc:
        # Validation errors can contain the input URL or other private fields.
        logger.error("Analysis output did not match the response contract.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected analysis error occurred.",
        ) from exc
    return response