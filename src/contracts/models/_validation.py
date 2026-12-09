"""Internal structural validation helpers of the model contracts.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.

The credential checks are bounded structural heuristics, not a secret scanner:
they catch credential-named options, URL userinfo, ``name=value`` credential
pairs and bearer tokens, and nothing else.
"""

import math
import re
from typing import Any, TypeVar

from ...domain import FrozenMap, StructuredValue

T = TypeVar("T")

_CREDENTIAL_NAME_PARTS = (
    "accesskey",
    "accesstoken",
    "apikey",
    "apitoken",
    "authorization",
    "authtoken",
    "bearertoken",
    "cookie",
    "credential",
    "hftoken",
    "passwd",
    "password",
    "privatekey",
    "refreshtoken",
    "secret",
    "sessiontoken",
)
# Matched only as a whole name: "token" is part of ordinary options such as
# "eos_token_id".
_CREDENTIAL_NAMES = ("auth", "bearer", "pwd", "token")
_CREDENTIAL_TEXT = re.compile(
    r"(?<![A-Za-z0-9])(?:password|passwd|secret|api[_-]?key|access[_-]?key|"
    r"access[_-]?token|auth[_-]?token|authorization)\s*[=:]\s*\S"
    r"|\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"
    r"|[a-z][a-z0-9+.-]*://[^/\s?#]*@",
    re.IGNORECASE,
)


def require_identifier(value: Any, name: str) -> str:
    """Return a non-empty, printable string without surrounding whitespace."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value or value != value.strip() or not value.isprintable():
        raise ValueError(
            f"{name} must be a non-empty printable string without surrounding whitespace"
        )
    return value


def optional_identifier(value: Any, name: str) -> str | None:
    """Like :func:`require_identifier`, but ``None`` is allowed."""
    return None if value is None else require_identifier(value, name)


def require_instance(value: Any, cls: type[T], name: str) -> T:
    """Return ``value`` if it is an instance of ``cls``; never coerce."""
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    return value


def freeze_instances(value: Any, cls: type[T], name: str) -> tuple[T, ...]:
    """Copy a list or tuple of ``cls`` instances into a tuple."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    items = tuple(value)
    for item in items:
        require_instance(item, cls, f"{name} item")
    return items


def require_unique(values: Any, name: str) -> None:
    """Reject duplicate values, naming the first duplicate."""
    seen: set[Any] = set()
    for item in values:
        if item in seen:
            raise ValueError(f"{name} contains the duplicate {item!r}")
        seen.add(item)


def require_int(value: Any, name: str) -> int:
    """Return an integer; booleans are not integers here."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def require_number(value: Any, name: str) -> int | float:
    """Return a finite ``int`` or ``float`` unchanged; booleans are rejected."""
    if type(value) not in (int, float):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return value


def require_description(value: Any, name: str) -> str:
    """Return non-blank explanatory text without visible credentials."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")
    reject_credential_text(value, name)
    return value


def reject_credential_text(value: str, name: str) -> None:
    """Reject text that visibly embeds a credential. The text is never echoed."""
    if _CREDENTIAL_TEXT.search(value):
        raise ValueError(f"{name} must not embed credentials")


def reject_credential_options(value: StructuredValue, name: str) -> None:
    """Reject frozen provider options that visibly carry credentials."""
    if isinstance(value, str):
        reject_credential_text(value, name)
    elif isinstance(value, tuple):
        for item in value:
            reject_credential_options(item, name)
    elif isinstance(value, FrozenMap):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", key.lower())
            if normalized in _CREDENTIAL_NAMES or any(
                part in normalized for part in _CREDENTIAL_NAME_PARTS
            ):
                raise ValueError(f"{name} must not carry credentials (option {key!r})")
            reject_credential_options(item, name)


def values_match(left: StructuredValue, right: StructuredValue) -> bool:
    """Structural equality that keeps booleans distinct from numbers.

    ``0`` and ``0.0`` match; ``False`` and ``0`` do not.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(map(values_match, left, right))
    if isinstance(left, FrozenMap) and isinstance(right, FrozenMap):
        return left.keys() == right.keys() and all(values_match(left[k], right[k]) for k in left)
    return left == right
