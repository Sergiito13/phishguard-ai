"""Independent reviewer inputs, never derived from inventory claims."""
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from .processing import is_digest


class Purpose(Enum):
    ACCESS = "access"
    EVALUATION = "private_evaluation"
    TRAINING = "private_training"
    REDISTRIBUTION = "redistribution"
    MODEL_PUBLICATION = "model_publication"


class State(Enum):
    PENDING = "pending"
    EXCLUDED = "excluded"
    READY = "ready_for_review"


def utc(value):
    return type(value) is datetime and value.tzinfo is timezone.utc and value.microsecond == 0


@dataclass(frozen=True, slots=True, repr=False)
class Finding:
    reference: str
    observed: datetime
    expires: datetime
    affirmed: bool

    def __post_init__(self):
        if (type(self.reference) is not str or not re.fullmatch("[A-Za-z0-9_-]{1,96}", self.reference)
                or not utc(self.observed) or not utc(self.expires) or self.expires <= self.observed
                or type(self.affirmed) is not bool):
            raise ValueError("invalid review finding")


@dataclass(frozen=True, slots=True, repr=False)
class Permissions:
    access: Finding | None = None
    private_evaluation: Finding | None = None
    private_training: Finding | None = None
    redistribution: Finding | None = None
    model_publication: Finding | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Evidence:
    exact: str
    publication: Finding | None = None
    operator: Finding | None = None
    function: Finding | None = None
    independent_lineage: Finding | None = None
    privacy: Finding | None = None
    rights: Permissions = Permissions()


@dataclass(frozen=True, slots=True)
class Review:
    state: State
    missing: tuple[str, ...]
    denied: tuple[str, ...]


def review(evidence: Evidence, exact: str, purpose: Purpose, now: datetime) -> Review:
    if (type(evidence) is not Evidence or not is_digest(exact) or not is_digest(evidence.exact)
            or exact != evidence.exact or type(purpose) is not Purpose or not utc(now)):
        return Review(State.PENDING, ("context",), ())
    checks = {name: getattr(evidence, name) for name in
              ("publication", "operator", "function", "independent_lineage", "privacy")}
    for name in ("access", purpose.value):
        checks[name] = getattr(evidence.rights, name) if type(evidence.rights) is Permissions else None
    missing, denied = [], []
    for name, finding in checks.items():
        if type(finding) is not Finding or not finding.observed <= now < finding.expires:
            missing.append(name)
        elif not finding.affirmed:
            denied.append(name)
    state = State.EXCLUDED if denied else State.PENDING if missing else State.READY
    return Review(state, tuple(missing), tuple(denied))
