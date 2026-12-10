"""Internal structural validation helpers of the skill contracts.

Wrong types raise ``TypeError``. Well-typed but structurally invalid values
raise ``ValueError``. Nothing is silently coerced.
"""

from typing import Any, TypeVar

T = TypeVar("T")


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


def require_instance(value: Any, cls: type[T], name: str) -> T:
    """Return ``value`` if it is an instance of ``cls``; never coerce."""
    if not isinstance(value, cls):
        raise TypeError(f"{name} must be a {cls.__name__}, got {type(value).__name__}")
    return value


def freeze_sequence(value: Any, name: str) -> tuple[Any, ...]:
    """Copy a list or tuple into a tuple; any other input is rejected."""
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple, got {type(value).__name__}")
    return tuple(value)
