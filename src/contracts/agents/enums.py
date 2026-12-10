"""Controlled categories of the agent contracts.

Agent identifiers and section types are deliberately not enumerated: they remain
extensible strings.
"""

from enum import StrEnum


class AgentOutcome(StrEnum):
    """Structural outcome of one agent execution.

    ``SUCCESS`` says nothing about factual accuracy, legal correctness or report
    quality.
    """

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class AgentFailureCategory(StrEnum):
    """Category of a failure at the agent boundary."""

    INVALID_CONTEXT = "invalid_context"
    SKILL_UNAVAILABLE = "skill_unavailable"
    SKILL_INPUT_MISSING = "skill_input_missing"
    MODEL_FAILURE = "model_failure"
    INVALID_OUTPUT = "invalid_output"
    EXECUTION_FAILURE = "execution_failure"
    UNKNOWN = "unknown"
