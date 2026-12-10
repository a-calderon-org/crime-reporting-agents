"""Controlled categories of the orchestration contracts.

All members carry stable lowercase string values suitable for future
serialization. Agent, step, decision and run identifiers are deliberately not
enumerated: they remain extensible strings.
"""

from enum import StrEnum


class OrchestrationStrategy(StrEnum):
    """Identity of a coordination strategy. Neither member is mandatory."""

    DETERMINISTIC = "deterministic"
    LLM_BASED = "llm_based"


class FactProjection(StrEnum):
    """How the authorized facts of one agent may be projected.

    ``FIXED``: exactly the authorized facts, in the authorized order.
    ``SUBSET``: any subset of them, keeping the authorized relative order.
    """

    FIXED = "fixed"
    SUBSET = "subset"


class DependencyCondition(StrEnum):
    """What a dependent agent requires of its predecessor.

    ``EXECUTED``: the predecessor executed earlier, whatever its outcome.
    ``SUCCEEDED``: the predecessor executed earlier with ``SUCCESS``; a
    ``PARTIAL`` or ``FAILED`` result does not satisfy it.
    """

    EXECUTED = "executed"
    SUCCEEDED = "succeeded"


class ClarificationPolicy(StrEnum):
    """How open clarification requests affect section generation."""

    WAIT_FOR_CLARIFICATION = "wait_for_clarification"
    PROCEED_WITH_UNRESOLVED_FACTS = "proceed_with_unresolved_facts"


class FailurePropagationPolicy(StrEnum):
    """What may follow an agent result of ``PARTIAL`` or ``FAILED``.

    Neither member implies a retry, correction or recovery.
    """

    FAIL_FAST = "fail_fast"
    CONTINUE_INDEPENDENT = "continue_independent"


class DecisionType(StrEnum):
    """Category of one observable coordination decision."""

    EXECUTE_AGENT = "execute_agent"
    REQUEST_CLARIFICATION = "request_clarification"
    STOP = "stop"


class OrchestrationFailureCategory(StrEnum):
    """Category of a failure at the orchestration boundary."""

    AGENT_FAILURE = "agent_failure"
    SKILL_LOOKUP_FAILURE = "skill_lookup_failure"
    MODEL_FAILURE = "model_failure"
    INVALID_DECISION = "invalid_decision"
    BUDGET_EXCEEDED = "budget_exceeded"
    EXECUTION_FAILURE = "execution_failure"
    UNKNOWN = "unknown"


class OrchestrationOutcome(StrEnum):
    """Structural outcome of one orchestration request.

    ``SUCCESS`` says nothing about factual accuracy, legal correctness or report
    quality. ``CLARIFICATION_REQUIRED`` is awaiting information, not a failure.
    """

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    CLARIFICATION_REQUIRED = "clarification_required"


class OrchestrationEventCategory(StrEnum):
    """Category of one emitted orchestration trace event."""

    DECISION = "decision"
    AGENT_EXECUTION = "agent_execution"
    CLARIFICATION_REQUIRED = "clarification_required"
    FAILURE = "failure"
    COMPLETION = "completion"
