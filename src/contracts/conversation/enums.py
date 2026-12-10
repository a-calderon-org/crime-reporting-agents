"""Controlled categories of the conversation contracts.

Stages and clarification statuses are the domain enumerations; they are not
redefined here.
"""

from enum import StrEnum


class ConversationRole(StrEnum):
    """Participant of the user-facing interaction (not a model message role)."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ClarificationTerminationReason(StrEnum):
    """Declared circumstance under which a clarification process ended."""

    NO_CLARIFICATION_NEEDED = "no_clarification_needed"
    INFORMATION_RESOLVED = "information_resolved"
    USER_UNABLE_TO_PROVIDE = "user_unable_to_provide"
    LIMIT_REACHED = "limit_reached"
    CLARIFICATION_DISABLED = "clarification_disabled"
    CANCELLED = "cancelled"


class ConversationOutcome(StrEnum):
    """Structural outcome of handling one conversation request."""

    AWAITING_INPUT = "awaiting_input"
    CLARIFICATION_REQUIRED = "clarification_required"
    READY_FOR_GENERATION = "ready_for_generation"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ConversationFailureCategory(StrEnum):
    """Why handling failed, scoped to conversation handling."""

    INVALID_INPUT = "invalid_input"
    INPUT_PROCESSING_FAILURE = "input_processing_failure"
    HANDLING_FAILURE = "handling_failure"
    UNKNOWN = "unknown"
