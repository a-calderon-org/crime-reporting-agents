"""INT-08: component failures, structured execution errors and their attribution."""

from dataclasses import replace

import pytest
from synthetic_integration import (
    RUN,
    TIMEOUT,
    failed_execution_record,
    failed_orchestration_result,
    failure_errors,
)

from src.contracts.errors import ErrorOrigin, ExecutionError, OperationKind, validate_error_causes


@pytest.fixture
def errors():
    return failure_errors(failed_orchestration_result())


def test_component_failures_become_attributed_structured_errors(errors):
    validate_error_causes(errors)
    inference, agent, orchestration = errors
    result = failed_orchestration_result()
    failed = result.agent_executions[1]

    assert inference.component_failure == failed.result.inference_responses[0].failure
    assert agent.component_failure == failed.result.failure
    assert orchestration.component_failure == result.failures[0]
    assert agent.component_failure.inference_request_id == inference.operation_id
    assert orchestration.component_failure.agent_request_id == agent.operation_id
    # The record accepts errors whose operations resolve to its own evidence.
    record = failed_execution_record()
    assert record.errors == errors
    assert record.inference(inference.operation_id).failure == inference.component_failure
    assert record.agent(agent.operation_id).agent_request_id == agent.operation_id


def test_failure_must_fit_its_origin_code_and_operation():
    with pytest.raises(ValueError, match="does not fit the origin"):
        ExecutionError(
            "e", RUN, ErrorOrigin.AGENT_EXECUTION, TIMEOUT.category.value, "Synthetic.",
            component_failure=TIMEOUT,
        )
    with pytest.raises(ValueError, match="category"):
        ExecutionError(
            "e", RUN, ErrorOrigin.MODEL_INFERENCE, "other_code", "Synthetic.",
            component_failure=TIMEOUT,
        )
    with pytest.raises(ValueError, match="cannot name"):
        ExecutionError(
            "e", RUN, ErrorOrigin.MODEL_INFERENCE, TIMEOUT.category.value, "Synthetic.",
            OperationKind.AGENT_EXECUTION, "agent-request-development", TIMEOUT,
        )


def test_record_rejects_errors_naming_unknown_or_successful_operations(errors):
    inference, *rest = errors
    unknown = replace(inference, operation_id="inference-absent")
    with pytest.raises(ValueError, match="unknown inference"):
        failed_execution_record(errors=(unknown, *rest))
    successful = replace(inference, operation_id="inference-introduction")
    with pytest.raises(ValueError, match="successful inference"):
        failed_execution_record(errors=(successful, *rest))


def test_failed_agent_requires_an_attributed_error(errors):
    inference, _, orchestration = errors
    with pytest.raises(ValueError, match="without an attributed error"):
        failed_execution_record(errors=(inference, replace(orchestration, cause_ids=())))


def test_causal_relationships_must_resolve_without_cycles(errors):
    inference, agent, orchestration = errors
    with pytest.raises(ValueError, match="unknown cause"):
        validate_error_causes((agent, orchestration))
    with pytest.raises(ValueError, match="cyclic"):
        cyclic = replace(inference, cause_ids=("error-orchestration",))
        validate_error_causes((cyclic, agent, orchestration))
    with pytest.raises(ValueError, match="different runs"):
        validate_error_causes((replace(inference, run_id="run-other"), agent, orchestration))
