"""
PhishGuard AI - Machine Learning Service

Service responsible for loading the trained model
and performing URL phishing predictions.

The model is loaded once and cached for subsequent requests.
"""

from functools import lru_cache
from threading import Lock


from app.services.model_integrity import (
    ModelUnavailableError,
    load_model,
    preflight_model as _integrity_preflight,
)
from predict_url import predict_url, validate_url


# ============================================================
# MODEL LOADING
# ============================================================

_model_lock = Lock()
# Independent from the model load lock: readiness remains constant-time even
# while deserialization is in progress. This is the last verified state, not a
# live disk probe or prediction guarantee.
_state_lock = Lock()
_state = "unknown"
_state_epoch = object()


def readiness_model() -> str:
    with _state_lock:
        return _state


def _set_state(state: str) -> None:
    global _state, _state_epoch
    with _state_lock:
        _state = state
        _state_epoch = object()


def preflight_model() -> None:
    """Publish the startup preflight result, without loading the model."""
    with _state_lock:
        epoch = _state_epoch

    def publish(state: str) -> None:
        global _state, _state_epoch
        with _state_lock:
            # Never overwrite a newer cold-load/cache decision or an already
            # loaded verified package with a disk-only observation.
            if _state_epoch is epoch and _state != "loaded_verified":
                _state = state
                _state_epoch = object()

    try:
        _integrity_preflight()
    except ModelUnavailableError:
        publish("unavailable")
        raise
    publish("preflight_verified")


@lru_cache(maxsize=1)
def _cached_model() -> dict:
    """
    Load the trained ML model.

    The model is cached to avoid loading it from disk
    for every incoming request.

    Returns:
        dict: Trained model package and metadata.
    """

    return load_model()


def get_model() -> dict:
    # lru_cache guards its internal state but allows concurrent pending misses.
    # Lock around the lookup and load so only one successful cold load occurs
    # per process. Prediction itself is not serialized by this lock.
    with _model_lock:
        try:
            package = _cached_model()
        except (FileNotFoundError, ModelUnavailableError):
            _set_state("unavailable")
            raise
        _set_state("loaded_verified")
        return package


def _clear_model_cache() -> None:
    with _model_lock:
        _cached_model.cache_clear()
        _set_state("unknown")


# Keep the existing internal test/diagnostic accessors. Errors are not cached.
get_model.cache_clear = _clear_model_cache
get_model.cache_info = _cached_model.cache_info


# ============================================================
# URL PREDICTION
# ============================================================

def analyze_url(url: str) -> dict:
    """
    Analyze a URL using the trained phishing detection model.

    Args:
        url (str): HTTP or HTTPS URL to analyze.

    Returns:
        dict: Prediction result and model metadata.

    Raises:
        ValueError: If the URL is invalid.
        FileNotFoundError: If the model artifact is missing.
    """

    # Reject invalid input before touching the model artifact, even if it is
    # unavailable. Reuse the predictor's existing structural validator.
    if validate_url(url)[0] != "valid_structure":
        raise ValueError("Invalid URL")

    model_package = get_model()

    result = predict_url(
        url=url,
        package=model_package,
    )

    return result
