"""
PhishGuard AI - FastAPI Application

Main entry point for the phishing detection REST API.
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.request_guard import AnalysisBodyLimit, INVALID_ANALYSIS_DETAIL, is_analysis_request

from app.services import model_service
from app.services.model_integrity import ModelUnavailableError

from app.api.routes import (
    health,
    analyze,
)


# ============================================================
# APPLICATION
# ============================================================

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Check the serving artifact before accepting requests; no unpickling at
    # startup. Keep liveness independent of model readiness. The lazy loader
    # verifies again before each cold load, permitting recovery of the same pin.
    try:
        await run_in_threadpool(model_service.preflight_model)
    except ModelUnavailableError:
        logger.warning("Machine Learning model startup preflight failed.")
    yield


app = FastAPI(
    lifespan=lifespan,
    title="PhishGuard AI API",
    description=(
        "REST API for phishing URL detection "
        "powered by Machine Learning."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

# Allowed frontend origins

ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


# Firefox extensions use dynamically assigned UUID origins.
#
# Example:
# moz-extension://a31f8b20-5b52-44e1-a518-2c789a124abc
#
# This regex allows Firefox extension origins for
# local development.
#
# For production, restrict access to explicitly
# approved origins.

FIREFOX_EXTENSION_ORIGIN_REGEX = (
    r"^moz-extension://"
    r"[0-9a-fA-F]{8}-"
    r"(?:[0-9a-fA-F]{4}-){3}"
    r"[0-9a-fA-F]{12}$"
)


app.add_middleware(AnalysisBodyLimit)

app.add_middleware(
    CORSMiddleware,

    allow_origins=ALLOWED_ORIGINS,

    allow_origin_regex=FIREFOX_EXTENSION_ORIGIN_REGEX,

    allow_credentials=False,
    expose_headers=["Retry-After"],

    allow_methods=[
        "GET",
        "POST",
    ],

    allow_headers=[
        "Content-Type",
    ],
)


@app.exception_handler(RequestValidationError)
async def analysis_validation_error(request: Request, exc: RequestValidationError):
    if is_analysis_request(request.scope):
        # Default validation errors include rejected input. In particular an
        # unpaired surrogate can make their JSON response fail to serialize.
        # Keep the existing 422 contract without echoing private request data.
        return JSONResponse({"detail": INVALID_ANALYSIS_DETAIL}, status_code=422)
    return await request_validation_exception_handler(request, exc)


# ============================================================
# API ROUTERS
# ============================================================

# Health check endpoint

app.include_router(
    health.router,
    prefix="/api/v1",
    tags=["Health"],
)


# Phishing analysis endpoint

app.include_router(
    analyze.router,
    prefix="/api/v1",
    tags=["Analysis"],
)


# ============================================================
# ROOT ENDPOINT
# ============================================================

@app.get("/", tags=["Root"])
def root():
    """
    Return basic API information.
    """

    return {
        "name": "PhishGuard AI API",
        "version": "0.1.0",
        "status": "running",
        "documentation": "/docs",
    }