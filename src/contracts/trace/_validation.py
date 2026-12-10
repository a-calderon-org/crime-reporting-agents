"""Internal structural validation helpers of the trace contracts.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.
"""

from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, TypeVar

from ...domain import FrozenMap

T = TypeVar("T")

MAX_IDENTIFIER_LENGTH = 256


def require_identifier(value: Any, name: str) -> str:
    """Return a short, printable string without surrounding whitespace."""
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if (
        not value
        or value != value.strip()
        or not value.isprintable()
        or len(value) > MAX_IDENTIFIER_LENGTH
    ):
        raise ValueError(
            f"{name} must be a non-empty printable string of at most "
            f"{MAX_IDENTIFIER_LENGTH} characters without surrounding whitespace"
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


def optional_instance(value: Any, cls: type[T], name: str) -> T | None:
    """Like :func:`require_instance`, but ``None`` is allowed."""
    return None if value is None else require_instance(value, cls, name)


def require_count(value: Any, name: str) -> int:
    """Return a non-negative integer; booleans are not counts."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def optional_count(value: Any, name: str) -> int | None:
    """Like :func:`require_count`, but ``None`` is allowed."""
    return None if value is None else require_count(value, name)


def freeze_instances(value: Any, cls: type[T], name: str) -> tuple[T, ...]:
    """Copy a list or tuple of ``cls`` instances into a tuple."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    items = tuple(value)
    for item in items:
        require_instance(item, cls, f"{name} item")
    return items


def freeze_identifiers(value: Any, name: str) -> tuple[str, ...]:
    """Copy a list or tuple of unique identifiers into a tuple."""
    items = freeze_instances(value, str, name)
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
    """Structural equality that keeps booleans distinct from numbers at any depth."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, Enum) or isinstance(right, Enum):
        return type(left) is type(right) and left == right
    if is_dataclass(left) and not isinstance(left, type):
        return type(left) is type(right) and all(
            same(getattr(left, item.name), getattr(right, item.name)) for item in fields(left)
        )
    if is_dataclass(right) and not isinstance(right, type):
        return False
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(map(same, left, right))
    if isinstance(left, FrozenMap) and isinstance(right, FrozenMap):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    return left == right
