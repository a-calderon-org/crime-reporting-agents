"""Controlled categories of the input contracts.

Input modalities are the domain ``InputKind``; they are not redefined here.
"""

from enum import StrEnum


class InputProcessingOutcome(StrEnum):
    """Structural outcome of processing one input artifact."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"


class InputProcessingFailureCategory(StrEnum):
    """Why processing was incomplete or failed, scoped to input processing."""

    INVALID_INPUT = "invalid_input"
    UNSUPPORTED_INPUT = "unsupported_input"
    PROCESSING_FAILURE = "processing_failure"
    UNKNOWN = "unknown"
