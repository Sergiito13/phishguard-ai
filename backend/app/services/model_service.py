"""
PhishGuard AI - Machine Learning Service

Service responsible for loading the trained model
and performing URL phishing predictions.

The model is loaded once and cached for subsequent requests.
"""

from functools import lru_cache
from threading import Lock


from app.services.model_integrity import load_model, preflight_model
from predict_url import predict_url, validate_url


# ============================================================
# MODEL LOADING
# ============================================================

_model_lock = Lock()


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
        return _cached_model()


def _clear_model_cache() -> None:
    with _model_lock:
        _cached_model.cache_clear()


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