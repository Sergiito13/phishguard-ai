"""V35: one-case, offline diagnostic of coarse model-signal sensitivity.

Operator-only tool; not an API, benchmark, probability or URL recommendation.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
import sys
import unicodedata
from urllib.parse import urlsplit


MAX_URL_CHARS = 2048
MAX_INPUT_BYTES = 4 * MAX_URL_CHARS + 2
MODEL_SHA = "8e105680d2962f5eb6fd998a857126404e5831fae5f2c885bf8cced9fbc1a608"
PROTOCOL = "v35-group-sensitivity-1"
# Fixed, disjoint groups. Never emit individual feature values, contributions,
# direction, exact scores, a candidate URL or any ordered list of changes.
GROUPS = {
    "structure": ("url_length", "hostname_length", "path_length", "query_length",
                  "dot_count", "slash_count", "question_mark_count",
                  "query_param_count", "subdomain_count"),
    "composition": ("digit_count", "letter_count", "hyphen_count", "at_count",
                    "percent_count", "url_entropy", "digit_ratio", "special_char_ratio"),
    "representation": ("is_https", "has_ip", "has_punycode"),
}
# No data learned from TRAIN/VALIDATION/TEST/E0 or any bank.
_REFERENCES = ("https://example.com/", "https://example.net/sample",
               "http://example.org/a?x=1")
_SENSITIVITY_FLOOR = .05  # descriptive score-space band only, not a decision threshold
BANDS = ("limited", "reference_dependent", "consistent_sensitivity")
INTERPRETATION = (
    "Descriptive group sensitivity to fixed synthetic references only. "
    "Mixed feature vectors may be unrealizable; no causal explanation, safety "
    "guarantee, calibrated probability or accuracy measurement."
)


def require(condition):
    if not condition:
        raise ValueError("Invalid or incompatible V35 input")


def _validate_case(url):
    require(type(url) is str and 0 < len(url) <= MAX_URL_CHARS)
    require(not any(c.isspace() or unicodedata.category(c).startswith("C") for c in url))
    # Do not accept inline credentials in this optional diagnostic.
    parsed = urlsplit(url)
    require(parsed.username is None and parsed.password is None)
    from app.services import model_integrity  # sets shared ML module lookup
    require(model_integrity.predictor.validate_url(url)[0] == "valid_structure")
    return url


def read_case(stream):
    """One bounded UTF-8 URL, an optional terminal newline, no path or batch API."""
    raw = stream.read(MAX_INPUT_BYTES + 1)
    require(type(raw) is bytes and 0 < len(raw) <= MAX_INPUT_BYTES)
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith(b"\n"):
        raw = raw[:-1]
    return _validate_case(raw.decode("utf-8", errors="strict"))


def _feature_vector(url, columns):
    import numpy as np
    from extract_features import extract_url_features

    features = extract_url_features(url)
    values = np.asarray([features[name] for name in columns], dtype=np.float64)
    require(values.shape == (len(columns),) and np.isfinite(values).all())
    return values


def summarize_sensitivity(model, source, references, columns):
    """Return coarse absolute sensitivity labels; no score differences leave here.

    For each group, replace its entries in a vector with the entries from each
    fixed reference vector. Other groups remain constant. This creates model
    inputs, not modified URLs, and the mixtures can be out of distribution.
    """
    import numpy as np

    columns = tuple(columns)
    names = [name for fields in GROUPS.values() for name in fields]
    require(len(columns) == len(names) == len(set(columns)) and set(columns) == set(names))
    source = np.asarray(source, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    require(source.shape == (len(columns),) and references.shape == (len(_REFERENCES), len(columns)))
    require(np.isfinite(source).all() and np.isfinite(references).all())
    rows = [source.copy()]
    for group in GROUPS.values():
        idx = [columns.index(name) for name in group]
        for reference in references:
            row = source.copy()
            row[idx] = reference[idx]
            rows.append(row)
    scores = np.asarray(model.predict_proba(np.asarray(rows)), dtype=np.float64)
    require(scores.shape == (len(rows), 2) and np.isfinite(scores).all())
    require(((0 <= scores) & (scores <= 1)).all() and np.allclose(scores.sum(axis=1), 1.0))
    result = {}
    cursor = 1
    for name in GROUPS:
        # Absolute only, fixed order, no ranking, direction or alternative verdict.
        material = np.abs(scores[cursor:cursor + len(references), 1] - scores[0, 1]) >= _SENSITIVITY_FLOOR
        result[name] = (
            "consistent_sensitivity" if material.all() else
            "reference_dependent" if material.any() else "limited"
        )
        cursor += len(references)
    return result


def _local_model():
    # Existing verified routine artifact only, no path or pin override.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from app.services.model_integrity import TRUSTED_ARTIFACT, load_model
    require(TRUSTED_ARTIFACT.sha256 == MODEL_SHA and TRUSTED_ARTIFACT.calibrated is False)
    return load_model()


def inspect_case(url, package):
    """Locally describe sensitivity of the ordinary serving decision."""
    _validate_case(url)
    from app.services.model_integrity import TRUSTED_ARTIFACT
    from predict_url import predict_url

    columns = tuple(package["feature_columns"])
    require(columns == TRUSTED_ARTIFACT.features and package["calibrated"] is False
            and package["threshold"] == TRUSTED_ARTIFACT.threshold
            and package["model_version"] == TRUSTED_ARTIFACT.model_version)
    prediction = predict_url(url, package)
    require(prediction["prediction"] in ("potential_phishing", "not_flagged")
            and prediction["calibrated"] is False)
    description = summarize_sensitivity(
        package["model"], _feature_vector(url, columns),
        [_feature_vector(reference, columns) for reference in _REFERENCES], columns,
    )
    return {"schema_version": 1, "protocol": PROTOCOL, "model_sha256": MODEL_SHA,
            "calibrated": False, "prediction": prediction["prediction"],
            "groups": description, "interpretation": INTERPRETATION}


class _PrivateParser(argparse.ArgumentParser):
    def error(self, message):
        # argparse's default error can reproduce a supplied private URL.
        raise ValueError("Invalid V35 arguments")


class _Discard:
    """Suppress unexpected library text in this isolated CLI, retain nothing."""
    def write(self, text):
        return len(text)

    def flush(self):
        pass


def main(argv=None, stdin=None):
    parser = _PrivateParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    case = commands.add_parser("inspect", help="Inspect one explicitly approved operator case")
    case.add_argument("--approved-case", action="store_true", required=True,
                      help="Confirm a permitted single case, not protected or evaluation data")
    commands.add_parser("smoke", help="Unlabeled synthetic contract smoke only")
    try:
        args = parser.parse_args(argv)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        with redirect_stdout(_Discard()), redirect_stderr(_Discard()):
            if args.command == "inspect":
                url = read_case(sys.stdin.buffer if stdin is None else stdin)
                report = inspect_case(url, _local_model())
            else:
                package = _local_model()
                for url in _REFERENCES:
                    inspect_case(url, package)
                report = {"scope": "unlabeled_contract_smoke", "protocol": PROTOCOL,
                          "verified_model_sha256": MODEL_SHA, "completed": len(_REFERENCES),
                          "accuracy_measured": False}
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except Exception:
        print("V35 blocked: invalid, unauthorized or unavailable input/model.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
