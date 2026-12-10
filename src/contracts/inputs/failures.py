"""Structured failures of the input processing boundary.

This is not a cross-component error framework. It holds no exception object,
raw payload or operational secret, and implies no retry or recovery.
"""

from dataclasses import dataclass

from ._validation import require_description, require_instance
from .enums import InputProcessingFailureCategory


@dataclass(frozen=True)
class InputProcessingFailure:
    """One input processing failure.

    Attributes:
        category: Failure category.
        description: Non-blank, sanitized description; visibly embedded
            credentials are rejected, sanitizing remains the caller's duty.
    """

    category: InputProcessingFailureCategory
    description: str

    def __post_init__(self) -> None:
        require_instance(self.category, InputProcessingFailureCategory, "category")
        require_description(self.description, "description")
