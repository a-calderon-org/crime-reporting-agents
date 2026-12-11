"""Internal structural validation helpers of the error contracts.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.
"""

from typing import Any, TypeVar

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


def require_instance(value: Any, cls: type[T], name: str) -> T:
    """Return ``value`` if it is an instance of ``cls``; never coerce."""
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    return value


def freeze_identifiers(value: Any, name: str) -> tuple[str, ...]:
    """Copy a list or tuple of unique identifiers into a tuple."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    items = tuple(value)
    for item in items:
        require_identifier(item, f"{name} item")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} contains a duplicate")
    return items
