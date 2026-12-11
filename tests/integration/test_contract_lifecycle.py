"""INT-10: one synthetic case carried through every contract boundary.

A test-only composition of existing contracts, not a generation pipeline: each
stage's evidence is supplied by the scenario and checked against the next.
"""

from dataclasses import fields, replace

import pytest
from synthetic_integration import (
    ARCHITECTURE,
    ASKED,
    CASE,
    CATALOG,
    COLLECTED,
    CONTEXT_POLICY,
    CONVERSATION_STATE,
    EXPERIMENT,
    PROCESSING_REQUEST,
    PROCESSING_RESULT,
    SECTION_TYPES,
    execution_record,
    failed_execution_record,
    failed_orchestration_result,
    orchestration_request,
    orchestration_result,
    report,
)

from src.contracts.agents import validate_agent_result
from src.contracts.configuration import validate_context_policy, validate_model_assignments
from src.contracts.conversation import validate_conversation_progression
from src.contracts.errors import validate_error_causes
from src.contracts.inputs import validate_input_processing_result
from src.contracts.orchestration import (
    ClarificationPolicy,
    DecisionType,
    OrchestrationDecision,
    OrchestrationOutcome,
    validate_orchestration_result,
)
from src.contracts.trace import (
    BudgetCompliance,
    ExecutionOutcome,
    InferenceEvidence,
    find_deviations,
    validate_execution_record,
)
from src.domain import ReportStatus


def test_successful_lifecycle_is_consistent_across_contracts():
    # 1-3. Input, case context and conversation.
    validate_input_processing_result(PROCESSING_REQUEST, PROCESSING_RESULT)
    validate_conversation_progression(COLLECTED, ASKED)
    # 4-5. Authorized configuration and the orchestration request derived from it.
    request = orchestration_request()
    validate_context_policy(ARCHITECTURE.context, CASE, CONTEXT_POLICY)
    validate_model_assignments(CATALOG, [a.model_assignment for a in request.agent_assignments])
    # 6-7. Agent and orchestration results with simulated model evidence.
    result = orchestration_result()
    for execution in result.agent_executions:
        validate_agent_result(execution.request, execution.result)
    validate_orchestration_result(request, result)
    # 8. Report structure.
    document = report(tuple(e.result.section for e in result.agent_executions))
    assert document.status is ReportStatus.COMPLETE
    # 9-10. Execution trace, consistency and deviations.
    record = execution_record(result)
    validate_execution_record(record, EXPERIMENT, (CASE,), (CONVERSATION_STATE,))
    assert find_deviations(record, (CASE,)) == ()
    assert record.outcome is ExecutionOutcome.SUCCESS
    assert [a.compliance for a in record.budget_assessments()] == [BudgetCompliance.WITHIN_LIMIT]

    # References agree end to end.
    assert record.report_id == document.report_id
    assert {s.section_id for s in record.sections} == {s.section_id for s in document.sections}
    assert {s.section_type for s in record.sections} == set(SECTION_TYPES)
    assert record.orchestration.decisions == result.decisions
    for context in record.contexts:
        assert (context.case_id, context.context_revision) == (CASE.case_id, CASE.revision)
        assert context.conversation_id == CONVERSATION_STATE.conversation_id
    # The trace keeps metadata only; generated text never enters it.
    assert "content" not in {item.name for item in fields(InferenceEvidence)}


def test_unsuccessful_lifecycle_keeps_partial_results_and_their_causes():
    request = orchestration_request()
    result = failed_orchestration_result()
    validate_orchestration_result(request, result)
    assert result.outcome is OrchestrationOutcome.PARTIAL

    usable = tuple(e.result.section for e in result.agent_executions if e.result.section)
    with pytest.raises(ValueError, match="lacks the required section type"):
        report(usable)
    assert report(usable, ReportStatus.PARTIAL).sections == usable

    record = failed_execution_record()
    validate_execution_record(record, EXPERIMENT, (CASE,), (CONVERSATION_STATE,))
    validate_error_causes(record.errors)
    assert record.outcome is ExecutionOutcome.PARTIAL
    # Without usage from the failed call, compliance cannot be confirmed.
    assert [a.compliance for a in record.budget_assessments()] == [BudgetCompliance.UNCONFIRMED]
    with pytest.raises(ValueError, match="success"):
        failed_execution_record(outcome=ExecutionOutcome.SUCCESS, report_id="report-int-1")


def test_open_clarification_blocks_generation_when_the_policy_waits():
    waiting = replace(
        ARCHITECTURE.execution_policy,
        clarification_policy=ClarificationPolicy.WAIT_FOR_CLARIFICATION,
    )
    request = orchestration_request(execution_policy=waiting)
    with pytest.raises(ValueError, match="block generation"):
        validate_orchestration_result(request, orchestration_result())

    ask = OrchestrationDecision(
        "decision-clarify",
        DecisionType.REQUEST_CLARIFICATION,
        clarification_request_ids=tuple(r.request_id for r in CONVERSATION_STATE.open_requests),
    )
    validate_orchestration_result(
        request,
        orchestration_result((), (ask,), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED),
    )


def test_contradictory_trace_references_are_rejected():
    record = execution_record()
    other_revision = replace(CASE, revision=CASE.revision + 1)
    with pytest.raises(ValueError, match="unsupplied case revision"):
        validate_execution_record(record, case_contexts=(other_revision,))

    other_case = replace(CONVERSATION_STATE, case_id="case-other", clarification_requests=())
    with pytest.raises(ValueError, match="another case"):
        validate_execution_record(record, conversation_states=(other_case,))

    unknown = execution_record(clarification_request_ids=("clar-unknown",))
    with pytest.raises(ValueError, match="unknown clarification"):
        validate_execution_record(unknown, conversation_states=(CONVERSATION_STATE,))
