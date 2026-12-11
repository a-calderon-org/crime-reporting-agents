"""Controlled categories of the error contracts.

Error codes are deliberately not enumerated: a code keeps the category of the
component failure it comes from, so no existing distinction is merged.
"""

from enum import StrEnum


class ErrorOrigin(StrEnum):
    """Where a failure originated."""

    CONFIGURATION = "configuration"
    INPUT_PROCESSING = "input_processing"
    CONVERSATION = "conversation"
    MODEL_INFERENCE = "model_inference"
    SKILL_RESOLUTION = "skill_resolution"
    AGENT_EXECUTION = "agent_execution"
    ORCHESTRATION = "orchestration"
    REPORT_ASSEMBLY = "report_assembly"
    DOCUMENT_EXPORT = "document_export"
    EXPERIMENT_EXECUTION = "experiment_execution"
    TRACE_HANDLING = "trace_handling"
    UNKNOWN = "unknown"


class OperationKind(StrEnum):
    """Kind of the operation an error is attributed to.

    ``INFERENCE``, ``AGENT_EXECUTION`` and ``ORCHESTRATION_DECISION`` name
    records of an execution and are resolved there. The others name operations
    for which no execution evidence is defined; they are kept as supplied.
    """

    INFERENCE = "inference"
    AGENT_EXECUTION = "agent_execution"
    ORCHESTRATION_DECISION = "orchestration_decision"
    INPUT_PROCESSING = "input_processing"
    CONVERSATION = "conversation"
    REPORT_ASSEMBLY = "report_assembly"
    EXPORT = "export"
