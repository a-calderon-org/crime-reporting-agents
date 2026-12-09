"""Internal structural validation helpers shared by the domain entities.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.
"""

import re
from typing import Any, TypeVar
from urllib.parse import urlsplit

T = TypeVar("T")

_SENSITIVE_NAME = (
    r"(?:password|passwd|pwd|secret|token|api[_-]?key|access[_-]?key|"
    r"authorization|auth|credentials?|signature|sig|session[_-]?id)"
)
_CREDENTIAL_PAIR = re.compile(rf"(?<![A-Za-z0-9]){_SENSITIVE_NAME}s?\s*[=:]", re.IGNORECASE)
_BEARER_TOKEN = re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_MEDIA_TYPE = re.compile(r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+(\s*;.*)?$")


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


def require_text(value: Any, name: str, *, allow_blank: bool = False) -> str:
    """Return a string preserved verbatim; blank text is rejected unless allowed."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not allow_blank and not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value


def optional_text(value: Any, name: str) -> str | None:
    """Like :func:`require_text`, but ``None`` is allowed."""
    return None if value is None else require_text(value, name)


def require_instance(value: Any, cls: type[T], name: str) -> T:
    """Return ``value`` if it is an instance of ``cls``; never coerce."""
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    return value


def require_revision(value: Any, name: str) -> int:
    """Return a non-negative integer revision; booleans are not integers here."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def freeze_sequence(value: Any, name: str) -> tuple[Any, ...]:
    """Copy a list or tuple into a tuple; any other input is rejected."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    return tuple(value)


def freeze_identifiers(value: Any, name: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    """Copy a sequence of unique identifiers into a tuple."""
    items = freeze_sequence(value, name)
    if not items and not allow_empty:
        raise ValueError(f"{name} must contain at least one identifier")
    for item in items:
        require_identifier(item, f"{name} item")
    require_unique(items, name)
    return items  # type: ignore[return-value]


def freeze_instances(value: Any, cls: type[T], name: str) -> tuple[T, ...]:
    """Copy a sequence of ``cls`` instances into a tuple."""
    items = freeze_sequence(value, name)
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


def reject_credentials(value: str, name: str) -> str:
    """Reject references that visibly embed credentials.

    This is a structural heuristic, not a secret scanner: it rejects URL
    userinfo, ``key=value`` / ``key: value`` pairs naming a credential, and
    bearer tokens.
    """
    if "://" in value and "@" in urlsplit(value).netloc:
        raise ValueError(f"{name} must not embed credentials (URL userinfo)")
    if _CREDENTIAL_PAIR.search(value) or _BEARER_TOKEN.search(value):
        raise ValueError(f"{name} must not embed credentials")
    return value


def require_media_type(value: Any, name: str) -> str:
    """Return a ``type/subtype`` media type string."""
    value = require_text(value, name)
    if not _MEDIA_TYPE.match(value):
        raise ValueError(f"{name} must look like 'type/subtype', got {value!r}")
    return value
