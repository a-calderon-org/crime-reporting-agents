"""Internal structural validation helpers of the conversation contracts.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.
"""

import re
from dataclasses import fields, is_dataclass
from typing import Any, TypeVar

from ...domain import FrozenMap

T = TypeVar("T")

# A bounded heuristic, not a secret scanner.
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


def require_text(value: Any, name: str) -> str:
    """Return a non-blank string preserved verbatim."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value


def require_description(value: Any, name: str) -> str:
    """Return non-blank text that visibly embeds no credential; it is never echoed."""
    require_text(value, name)
    if _CREDENTIAL_TEXT.search(value):
        raise ValueError(f"{name} must not embed credentials")
    return value


def require_instance(value: Any, cls: type[T], name: str) -> T:
    """Return ``value`` if it is an instance of ``cls``; never coerce."""
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    return value


def require_count(value: Any, name: str) -> int:
    """Return a non-negative integer; booleans are not counts."""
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


def freeze_instances(value: Any, cls: type[T], name: str) -> tuple[T, ...]:
    """Copy a sequence of ``cls`` instances into a tuple."""
    items = freeze_sequence(value, name)
    for item in items:
        require_instance(item, cls, f"{name} item")
    return items


def freeze_identifiers(value: Any, name: str) -> tuple[str, ...]:
    """Copy a sequence of unique identifiers into a tuple."""
    items = freeze_sequence(value, name)
    for item in items:
        require_identifier(item, f"{name} item")
    require_unique(items, name)
    return items


def require_unique(values: Any, name: str) -> None:
    """Reject duplicate values, naming the first duplicate."""
    seen: set[Any] = set()
    for item in values:
        if item in seen:
            raise ValueError(f"{name} contains the duplicate {item!r}")
        seen.add(item)


def same(left: object, right: object) -> bool:
    """Whether two values are unchanged: equal content *and* equal types, at any depth.

    ``True``, ``1`` and ``1.0`` all differ. Dataclass instances are compared
    field by field, so an object with equal identifiers but other content
    differs.
    """
    if type(left) is not type(right):
        return False
    if is_dataclass(left):
        return all(same(getattr(left, f.name), getattr(right, f.name)) for f in fields(left))
    if isinstance(left, tuple):
        return len(left) == len(right) and all(map(same, left, right))
    if isinstance(left, FrozenMap):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    return left == right
