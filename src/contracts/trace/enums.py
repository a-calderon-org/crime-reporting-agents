"""Controlled categories of the trace contracts.

Inference, agent and orchestration outcomes are those of their own boundaries
and are not redefined here. All members carry stable lowercase string values.
"""

from enum import StrEnum


class ExecutionOutcome(StrEnum):
    """Overall technical outcome of one execution.

    ``SUCCESS`` says nothing about factual accuracy, legal correctness or report
    quality. ``CANCELLED`` is not a technical failure.
    """

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CLARIFICATION_REQUIRED = "clarification_required"


class ConsumerRole(StrEnum):
    """What one inference served.

    The configuration contracts authorize models for report generation and
    coordination only. The other two roles record observed activity for which no
    authorized assignment exists.
    """

    REPORT_GENERATION = "report_generation"
    COORDINATION = "coordination"
    INPUT_PROCESSING = "input_processing"
    CONVERSATION_HANDLING = "conversation_handling"


class MeasurementCoverage(StrEnum):
    """How much of what a value should cover was observed."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class TokenDimension(StrEnum):
    """Which per-inference token measurement an aggregate covers.

    Each value is the name of the matching ``InferenceUsage`` field.
    ``TOTAL`` is the independently observed total, never input plus output.
    """

    INPUT = "input_tokens"
    OUTPUT = "output_tokens"
    TOTAL = "total_tokens"


class TotalBasis(StrEnum):
    """What a token total rests on.

    ``PER_CALL``: the recorded per-inference measurements. ``INDEPENDENT``: an
    aggregate observed as such by a provider or execution environment.
    """

    PER_CALL = "per_call"
    INDEPENDENT = "independent"


class BudgetCompliance(StrEnum):
    """What the evidence shows about one configured limit."""

    WITHIN_LIMIT = "within_limit"
    EXCEEDED = "exceeded"
    UNCONFIRMED = "unconfirmed"


class ArtifactFormat(StrEnum):
    """Planned report formats."""

    PDF = "pdf"
    DOCX = "docx"
    JSON = "json"


class DeviationCode(StrEnum):
    """A structural difference between authorized conditions and evidence."""

    UNAUTHORIZED_CONSUMER = "unauthorized_consumer"
    REQUESTED_MODEL_DIFFERS = "requested_model_differs"
    EFFECTIVE_MODEL_DIFFERS = "effective_model_differs"
    REQUESTED_PARAMETERS_DIFFER = "requested_parameters_differ"
    PARAMETER_ADJUSTED = "parameter_adjusted"
    PARAMETER_UNSUPPORTED = "parameter_unsupported"
    UNAUTHORIZED_COORDINATION_INFERENCE = "unauthorized_coordination_inference"
    COORDINATION_LIMIT_EXCEEDED = "coordination_limit_exceeded"
    DECISION_ON_UNSUCCESSFUL_INFERENCE = "decision_on_unsuccessful_inference"
    ORCHESTRATOR_DIFFERS = "orchestrator_differs"
    UNAUTHORIZED_AGENT = "unauthorized_agent"
    AGENT_CONFIGURATION_DIFFERS = "agent_configuration_differs"
    UNASSIGNED_SKILL_USED = "unassigned_skill_used"
    REPEATED_AGENT_EXECUTION = "repeated_agent_execution"
    SECTION_TYPE_DIFFERS = "section_type_differs"
    AGENT_EXECUTION_LIMIT_EXCEEDED = "agent_execution_limit_exceeded"
    EXECUTION_ORDER_DIFFERS = "execution_order_differs"
    AGENT_DEPENDENCY_VIOLATED = "agent_dependency_violated"
    FAIL_FAST_VIOLATED = "fail_fast_violated"
    CONTEXT_DIFFERS_FROM_DECISION = "context_differs_from_decision"
    UNAUTHORIZED_SECTION_SOURCE = "unauthorized_section_source"
    UNAUTHORIZED_FACT = "unauthorized_fact"
    AUTHORIZED_FACT_MISSING = "authorized_fact_missing"
    CLARIFICATION_LIMIT_EXCEEDED = "clarification_limit_exceeded"
    CLARIFICATION_POLICY_VIOLATED = "clarification_policy_violated"
    BUDGET_EXCEEDED = "budget_exceeded"
