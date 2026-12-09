"""Controlled categories of the model abstraction contracts.

All members carry stable lowercase string values suitable for future
serialization. Provider, model and consumer identifiers are deliberately not
enumerated: they remain extensible strings.
"""

from enum import StrEnum


class MessageRole(StrEnum):
    """Role of one textual inference message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Modality(StrEnum):
    """Input or output modality a model may declare.

    Declaring a modality does not mean an inference request can carry it:
    requests are textual.
    """

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    DOCUMENT = "document"


class SupportStatus(StrEnum):
    """Declared support for one technical capability."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class ParameterStatus(StrEnum):
    """What happened to one inference parameter."""

    APPLIED = "applied"
    ADJUSTED = "adjusted"
    UNSUPPORTED = "unsupported"
    UNCONFIRMED = "unconfirmed"
    NOT_APPLICABLE = "not_applicable"


class InferenceOutcome(StrEnum):
    """Outcome of one inference execution.

    ``SUCCESS`` says the execution succeeded. It says nothing about factual
    correctness, completeness or quality of the generated text.
    """

    SUCCESS = "success"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


class FinishReason(StrEnum):
    """Why generation stopped."""

    STOP = "stop"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    UNKNOWN = "unknown"


class MeasurementSource(StrEnum):
    """Who produced a measurement."""

    PROVIDER_REPORTED = "provider_reported"
    LOCALLY_OBSERVED = "locally_observed"


class MeasurementScope(StrEnum):
    """What a measurement covers."""

    PROVIDER_EXECUTION = "provider_execution"
    END_TO_END_REQUEST = "end_to_end_request"
    UNKNOWN = "unknown"


class InferenceFailureCategory(StrEnum):
    """Category of a failure at the inference boundary."""

    UNSUPPORTED_CAPABILITY = "unsupported_capability"
    UNSUPPORTED_PARAMETER = "unsupported_parameter"
    CONTEXT_LIMIT_EXCEEDED = "context_limit_exceeded"
    MODEL_UNAVAILABLE = "model_unavailable"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    PROVIDER_ERROR = "provider_error"
    UNKNOWN = "unknown"
