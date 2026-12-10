"""Protocol tests for orchestrators and trace sinks.

The implementations below are test-only stand-ins that return prebuilt synthetic
results. They coordinate nothing, call no model and are not strategies.
"""

import pytest
from synthetic_orchestration import (
    RUN,
    STEP_A,
    agent_failure_for,
    clarification,
    execute,
    full_run,
    llm_request,
    llm_success_result,
    record,
    request,
    success_result,
)

from src.contracts.agents import AgentOutcome
from src.contracts.orchestration import (
    OrchestrationEvent,
    OrchestrationEventCategory,
    OrchestrationOutcome,
    OrchestrationRequest,
    OrchestrationResult,
    OrchestrationTraceSink,
    Orchestrator,
    validate_orchestration_result,
)
from src.domain import ClarificationStatus

EVENT = OrchestrationEventCategory


class _PrebuiltDeterministic:
    """Test-only stand-in; no shared base class."""

    def execute(self, request_: OrchestrationRequest) -> OrchestrationResult:
        return success_result()


class _PrebuiltLlmBased:
    """Test-only stand-in returning synthetic fixture responses, not model executions."""

    def execute(self, request_: OrchestrationRequest) -> OrchestrationResult:
        return llm_success_result()


class _ListSink:
    """Test-only sink that only collects events."""

    def __init__(self) -> None:
        self.events: list[OrchestrationEvent] = []

    def emit(self, event: OrchestrationEvent) -> None:
        self.events.append(event)


def _run(orchestrator: Orchestrator, request_: OrchestrationRequest) -> OrchestrationResult:
    return orchestrator.execute(request_)


@pytest.mark.parametrize(
    ("orchestrator", "request_"),
    [(_PrebuiltDeterministic(), request()), (_PrebuiltLlmBased(), llm_request())],
    ids=["deterministic", "llm_based"],
)
def test_both_strategies_satisfy_the_common_protocol(orchestrator, request_):
    produced = _run(orchestrator, request_)
    validate_orchestration_result(request_, produced)
    assert produced.outcome is OrchestrationOutcome.SUCCESS


def test_sink_receives_typed_events_one_way():
    sink: OrchestrationTraceSink = _ListSink()
    records, decisions = full_run()
    events = (
        OrchestrationEvent("event-1", RUN, EVENT.DECISION, decision=decisions[0]),
        OrchestrationEvent("event-2", RUN, EVENT.AGENT_EXECUTION, execution=records[0]),
        OrchestrationEvent("event-3", RUN, EVENT.COMPLETION, outcome=OrchestrationOutcome.SUCCESS),
    )
    for event in events:
        assert sink.emit(event) is None
    assert tuple(sink.events) == events


def test_events_carry_exactly_their_category_information():
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    failure = OrchestrationEvent("e", RUN, EVENT.FAILURE, failure=agent_failure_for(failed))
    assert failure.failure.agent_request_id == "step-a-request"
    with pytest.raises(ValueError, match="decision is required"):
        OrchestrationEvent("e", RUN, EVENT.DECISION)
    with pytest.raises(ValueError, match="outcome is not allowed"):
        OrchestrationEvent("e", RUN, EVENT.DECISION, decision=execute(STEP_A),
                           outcome=OrchestrationOutcome.SUCCESS)
    with pytest.raises(TypeError):
        OrchestrationEvent("e", RUN, EVENT.COMPLETION, outcome="success")


def test_clarification_events_carry_open_requests_of_the_run():
    event = OrchestrationEvent("e", RUN, EVENT.CLARIFICATION_REQUIRED,
                               clarification_requests=[clarification()])
    assert event.clarification_requests == (clarification(),)
    cancelled = clarification(status=ClarificationStatus.CANCELLED)
    with pytest.raises(ValueError, match="open requests only"):
        OrchestrationEvent("e", RUN, EVENT.CLARIFICATION_REQUIRED,
                           clarification_requests=(cancelled,))
    with pytest.raises(ValueError, match="another run"):
        OrchestrationEvent("e", "run-2", EVENT.AGENT_EXECUTION, execution=record(STEP_A))
