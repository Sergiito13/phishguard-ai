"""Trust pin for the routine, tracked serving package (not the private E0).

Only bytes matching this reviewed manifest are passed to joblib. A checksum
protects against replacement/corruption relative to the trusted code; it is
not a signature or a sandbox for an untrusted pickle.
"""

from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import math
import re
import sys
import warnings

import joblib
import numpy as np

# Resolve the existing shared predictor consistently, including direct preflight tools.
ML_SRC = Path(__file__).resolve().parents[3] / "ml" / "src"
if str(ML_SRC) not in sys.path:
    sys.path.insert(0, str(ML_SRC))

import predict_url as predictor  # noqa: E402


class ModelUnavailableError(RuntimeError):
    """The artifact or serving environment does not match the reviewed pin."""


@dataclass(frozen=True)
class ArtifactManifest:
    schema_version: int
    size: int
    sha256: str
    sklearn_version: str
    model_name: str
    model_version: str
    estimator_type: str
    features: tuple[str, ...]
    threshold: float
    calibrated: bool


# Exact blob e65ff61b60169df37ebc1c8ba4e7c4d4d241e512 from reviewed develop.
# Runtime and package identity are intentionally explicit, never learned
# automatically from whatever file happens to be present at startup.
TRUSTED_ARTIFACT = ArtifactManifest(
    schema_version=1,
    size=112422,
    sha256="8e105680d2962f5eb6fd998a857126404e5831fae5f2c885bf8cced9fbc1a608",
    sklearn_version="1.9.1",
    model_name="HistGradientBoosting",
    model_version="0.1.0-experimental",
    estimator_type="sklearn.ensemble._hist_gradient_boosting.gradient_boosting.HistGradientBoostingClassifier",
    features=("url_length", "hostname_length", "path_length", "query_length", "digit_count",
              "letter_count", "dot_count", "hyphen_count", "at_count", "percent_count",
              "slash_count", "question_mark_count", "query_param_count", "subdomain_count",
              "is_https", "has_ip", "has_punycode", "url_entropy", "digit_ratio", "special_char_ratio"),
    threshold=0.5,
    calibrated=False,
)
MAX_PINNED_BYTES = 16 * 1024 * 1024


def _check(condition: bool) -> None:
    if not condition:
        raise ModelUnavailableError("Model artifact or runtime does not match the trusted manifest.")


def _verified_bytes(path: Path, manifest: ArtifactManifest) -> bytes:
    """Bound the read and hash the exact byte buffer that will be deserialized."""
    _check(type(manifest.schema_version) is int and manifest.schema_version == 1)
    _check(type(manifest.size) is int and 0 < manifest.size <= MAX_PINNED_BYTES)
    _check(isinstance(manifest.sha256, str) and re.fullmatch(r"[a-f0-9]{64}", manifest.sha256) is not None)
    _check(manifest.features == tuple(predictor.FEATURE_COLUMNS))
    _check(version("scikit-learn") == manifest.sklearn_version)
    with path.open("rb") as stream:
        raw = stream.read(manifest.size + 1)
    _check(len(raw) == manifest.size)
    _check(compare_digest(sha256(raw).hexdigest(), manifest.sha256))
    return raw


def _check_package(package: dict, manifest: ArtifactManifest) -> None:
    _check(type(package) is dict)
    _check({"model", "model_name", "model_version", "feature_columns", "threshold", "calibrated"} <= package.keys())
    _check(type(package["model_name"]) is str and package["model_name"] == manifest.model_name)
    _check(type(package["model_version"]) is str and package["model_version"] == manifest.model_version)
    _check(type(package["feature_columns"]) is list and package["feature_columns"] == list(manifest.features))
    threshold = package["threshold"]
    _check(type(threshold) in (float, int) and math.isfinite(threshold)
           and 0 <= threshold <= 1 and threshold == manifest.threshold)
    _check(type(package["calibrated"]) is bool and package["calibrated"] is manifest.calibrated)
    model = package["model"]
    _check(f"{type(model).__module__}.{type(model).__qualname__}" == manifest.estimator_type)
    _check(callable(getattr(model, "predict_proba", None)))
    classes = np.asarray(getattr(model, "classes_", ()))
    _check(classes.dtype.kind in "iu" and np.array_equal(classes, [0, 1]))
    count = getattr(model, "n_features_in_", None)
    _check(isinstance(count, (int, np.integer)) and not isinstance(count, (bool, np.bool_))
           and count == len(manifest.features))
    # Estimators trained from arrays need not expose feature_names_in_.
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        _check(np.array_equal(names, manifest.features))


def preflight_model() -> None:
    """Startup preflight: verify manifest, runtime metadata, and exact file bytes."""
    try:
        _verified_bytes(predictor.MODEL_FILE, TRUSTED_ARTIFACT)
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise ModelUnavailableError("Model artifact unavailable.") from exc


def load_model() -> dict:
    """Verified serving load; no deserialization before digest/runtime checks."""
    # Capture the same immutable manifest for all checks in this load.
    manifest = TRUSTED_ARTIFACT
    try:
        raw = _verified_bytes(predictor.MODEL_FILE, manifest)
        import sklearn
        from sklearn.exceptions import InconsistentVersionWarning

        _check(sklearn.__version__ == manifest.sklearn_version)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            # Never reopen the path after verification (file substitution or
            # truncation between verification and load cannot change raw).
            package = joblib.load(BytesIO(raw))
        _check_package(package, manifest)
        return package
    except ModelUnavailableError:
        raise
    except Exception as exc:
        # Avoid publishing parser details, artifact paths, or metadata through
        # API errors/logs. An incompatible/corrupt artifact is unavailable.
        raise ModelUnavailableError("Model artifact unavailable.") from exc
