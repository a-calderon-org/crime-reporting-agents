"""Structured failures of the conversation handling boundary.

This is not a cross-component error framework. It holds no exception object,
raw payload or operational secret, and implies no retry or recovery.
"""

from dataclasses import dataclass

from ..inputs import InputProcessingFailure
from ._validation import require_description, require_instance
from .enums import ConversationFailureCategory


@dataclass(frozen=True)
class ConversationFailure:
    """One conversation handling failure.

    Attributes:
        category: Failure category.
        description: Non-blank, sanitized description; visibly embedded
            credentials are rejected, sanitizing remains the caller's duty.
        input_failure: The original input processing failure, allowed only for
            ``INPUT_PROCESSING_FAILURE``.
    """

    category: ConversationFailureCategory
    description: str
    input_failure: InputProcessingFailure | None = None

    def __post_init__(self) -> None:
        require_instance(self.category, ConversationFailureCategory, "category")
        require_description(self.description, "description")
        if self.input_failure is not None:
            require_instance(self.input_failure, InputProcessingFailure, "input_failure")
            if self.category is not ConversationFailureCategory.INPUT_PROCESSING_FAILURE:
                raise ValueError(f"input_failure is not allowed for {self.category.value}")
