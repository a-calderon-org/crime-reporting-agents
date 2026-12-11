"""Agent, skill, orchestration and context evidence."""

import pytest
from synthetic_trace import (
    CASE,
    COORDINATOR,
    GENERATOR,
    ORCHESTRATOR,
    agent,
    agent_error,
    authorized,
    context,
    decision,
    error,
    failed,
    inference,
    llm_based,
    monolithic_record,
    multi_agent,
    orchestration,
    record,
    resources,
    skill_reference,
)
from synthetic_configuration import context as context_rules
from synthetic_configuration import policy, rule

from src.contracts.agents import AgentFailure, AgentFailureCategory, AgentOutcome
from src.contracts.configuration import ContextConfiguration, FactAccess
from src.contracts.errors import ErrorOrigin, OperationKind
from src.contracts.models import (
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
)
from src.contracts.orchestration import (
    DecisionType,
    OrchestrationDecision,
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
)
from src.contracts.trace import (
    ConsumerRole,
    DeviationCode,
    ExecutionOutcome,
    find_deviations,
    validate_execution_record,
)
from src.domain import ConversationStage, ConversationState


def codes(subject, *cases):
    return {item.code for item in find_deviations(subject, cases)}


def two_agents(**changes):
    values = {
        "inferences": (inference(), inference("inf-2", "development")),
        "agents": (agent(), agent("development", 2)),
    }
    return record(**{**values, **changes})


def test_assigned_and_used_skills_keep_exact_versions_and_stay_distinct():
    evidence = agent(assigned_skills=[skill_reference("2.0.0")], used_skills=())
    assert evidence.assigned_skills == (skill_reference("2.0.0"),)
    assert evidence.used_skills == ()
    unknown = agent(used_skills=None, outcome=None)
    assert "agents.agent-request-1.used_skills" in failed(
        agents=(unknown,), inferences=(inference(),)
    ).unavailable_evidence()

    other_version = agent(
        assigned_skills=(skill_reference("1.0.0"),), used_skills=(skill_reference("2.0.0"),)
    )
    found = codes(record(agents=(other_version,)))
    assert DeviationCode.UNASSIGNED_SKILL_USED in found
    assert DeviationCode.AGENT_CONFIGURATION_DIFFERS in found


def test_agent_inferences_must_exist_and_belong_to_that_agent():
    with pytest.raises(ValueError, match="unknown inference"):
        record(agents=(agent(inference_request_ids=("missing",)),))
    with pytest.raises(ValueError, match="another consumer"):
        record(inferences=(inference(consumer_id="development"),))
    with pytest.raises(ValueError, match="unsuccessful or cut-off"):
        record(inferences=(inference(finish_reason=FinishReason.LENGTH),))


def test_partial_and_failed_agents_are_preserved_with_their_errors():
    broken = agent(
        outcome=AgentOutcome.FAILED, section_id=None, inference_request_ids=("inf-1",)
    )
    subject = failed(
        inferences=(inference(outcome=InferenceOutcome.FAILED),),
        agents=(broken,),
        errors=(agent_error(),),
    )
    assert subject.agents[0].section_id is None
    with pytest.raises(ValueError, match="without an attributed error"):
        failed(inferences=(inference(),), agents=(broken,))
    with pytest.raises(ValueError, match="no generated section"):
        agent(outcome=AgentOutcome.FAILED)
    with pytest.raises(ValueError, match="successful execution"):
        failed(inferences=(inference(),), agents=(agent(),), errors=(agent_error(),))


def test_monolithic_execution_needs_no_agent():
    subject = monolithic_record()
    assert subject.agents == () and subject.agent_executions().value == 0
    assert subject.inference_calls().value == 1
    assert find_deviations(subject) == ()

    with_agent = monolithic_record(
        inferences=(inference(consumer_id=GENERATOR), inference("inf-2")),
        agents=(agent(number=2),),
    )
    assert DeviationCode.UNAUTHORIZED_AGENT in codes(with_agent)


def test_deterministic_decisions_are_recorded_in_order_with_their_executions():
    subject = two_agents(
        agents=(agent(step_id="step-1"), agent("development", 2, step_id="step-2")),
        orchestration=orchestration(decision(), decision(2, "development")),
    )
    assert [d.decision_id for d in subject.orchestration.decisions] == ["decision-1", "decision-2"]
    assert find_deviations(subject) == ()

    reordered = two_agents(
        agents=(agent(step_id="step-1"), agent("development", 2, step_id="step-2")),
        orchestration=orchestration(decision(2, "development"), decision()),
    )
    assert DeviationCode.EXECUTION_ORDER_DIFFERS in codes(reordered)


def test_decision_and_execution_references_must_be_consistent():
    with pytest.raises(ValueError, match="no recorded execution decision"):
        record(agents=(agent(step_id="step-1"),))
    with pytest.raises(ValueError, match="another agent"):
        record(
            agents=(agent(step_id="step-1"),),
            orchestration=orchestration(decision(1, "development")),
        )
    with pytest.raises(ValueError, match="coordination inference"):
        record(orchestration=orchestration(decision(inference_request_id="inf-1")))


def test_unexecuted_decisions_are_kept_without_inventing_executions():
    subject = failed(
        orchestration=orchestration(decision(), outcome=OrchestrationOutcome.FAILED),
    )
    assert len(subject.orchestration.decisions) == 1 and subject.agents == ()


def llm_run(**changes):
    architecture = multi_agent(
        orchestrator=llm_based(), execution_policy=policy(max_coordination_inferences=1)
    )
    coordination = inference(
        "coordination-1", ORCHESTRATOR, role=ConsumerRole.COORDINATION,
        requested_model=COORDINATOR,
    )
    values = {
        "configuration": authorized(architecture),
        "inferences": (coordination, inference()),
        "agents": (agent(step_id="step-1"),),
        "orchestration": orchestration(
            decision(inference_request_id="coordination-1"), orchestrator=llm_based()
        ),
    }
    return record(**{**values, **changes})


def test_llm_coordination_is_separately_attributed():
    subject = llm_run()
    assert subject.inference_calls(ConsumerRole.COORDINATION).value == 1
    assert subject.inference_calls(ConsumerRole.REPORT_GENERATION).value == 1
    assert subject.agent_executions().value == 1
    assert find_deviations(subject) == ()


def test_coordination_under_deterministic_orchestration_is_marked_unauthorized():
    extra = inference(
        "coordination-1", ORCHESTRATOR, role=ConsumerRole.COORDINATION,
        requested_model=COORDINATOR,
    )
    subject = record(inferences=(extra, inference()))
    assert DeviationCode.UNAUTHORIZED_COORDINATION_INFERENCE in codes(subject)


def test_actual_context_order_is_kept_and_is_not_an_authorization_deviation():
    supplied = context(fact_ids=("fact-2", "fact-1"), agent_request_id="agent-request-1")
    subject = record(contexts=(supplied,))
    assert subject.contexts[0].fact_ids == ("fact-2", "fact-1")
    validate_execution_record(subject, case_contexts=(CASE,))
    assert find_deviations(subject, (CASE,)) == ()


def test_authorized_and_supplied_context_are_compared_without_rejecting():
    narrow = ContextConfiguration(
        (
            rule(
                "introduction",
                fact_access=FactAccess.SELECTED_KEYS,
                fact_keys=("synthetic_location",),
            ),
            rule("development"),
            rule("conclusion"),
        )
    )
    held = authorized(multi_agent(context=narrow))
    over = record(configuration=held, contexts=(context(),))
    assert DeviationCode.UNAUTHORIZED_FACT in codes(over, CASE)
    under = record(configuration=held, contexts=(context(fact_ids=()),))
    assert DeviationCode.AUTHORIZED_FACT_MISSING in codes(under, CASE)
    assert codes(over) == set()  # keys cannot be checked without the case

    sourced = two_agents(
        configuration=authorized(multi_agent(context=context_rules())),
        contexts=(context("development", previous_section_ids=("section-1",)),),
    )
    assert DeviationCode.UNAUTHORIZED_SECTION_SOURCE in codes(sourced)


def test_supplied_context_that_differs_from_the_decision_is_recorded():
    subject = record(
        agents=(agent(step_id="step-1"),),
        orchestration=orchestration(decision()),
        contexts=(context(fact_ids=("fact-1",), agent_request_id="agent-request-1"),),
    )
    assert DeviationCode.CONTEXT_DIFFERS_FROM_DECISION in codes(subject)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"case_id": "case-2"}, "another case"),
        ({"agent_request_id": "missing"}, "does not match an execution"),
        ({"previous_section_ids": ("section-of-another-run",)}, "not produced earlier"),
        (
            {"agent_request_id": "agent-request-1", "previous_section_ids": ("section-1",)},
            "not produced earlier",
        ),
    ],
)
def test_unresolved_context_references_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        record(contexts=(context(**changes),))


def test_context_references_resolve_against_supplied_snapshots():
    with pytest.raises(ValueError, match="duplicate"):
        context(fact_ids=("fact-1", "fact-1"))
    with pytest.raises(ValueError, match="unknown facts"):
        validate_execution_record(
            record(contexts=(context(fact_ids=("fact-9",)),)), case_contexts=(CASE,)
        )
    with pytest.raises(ValueError, match="unsupplied case revision"):
        validate_execution_record(
            record(contexts=(context(context_revision=2),)), case_contexts=(CASE,)
        )
    state = ConversationState("conversation-1", "case-1", 1, ConversationStage.CLARIFYING)
    referring = context(conversation_id="conversation-1", clarification_request_ids=("clar-9",))
    with pytest.raises(ValueError, match="unknown clarification"):
        validate_execution_record(record(contexts=(referring,)), conversation_states=(state,))
    asking = OrchestrationDecision(
        "decision-1", DecisionType.REQUEST_CLARIFICATION, clarification_request_ids=("clar-9",)
    )
    with pytest.raises(ValueError, match="unknown clarification"):
        validate_execution_record(
            failed(
                orchestration=orchestration(asking, outcome=None),
            ),
            conversation_states=(state,),
        )


def test_cross_run_agent_orchestration_and_context_are_rejected():
    for changes in (
        {"agents": (agent(run_id="run-2"),)},
        {"orchestration": orchestration(run_id="run-2")},
        {"contexts": (context(run_id="run-2"),)},
        {"errors": (error(run_id="run-2"),), "outcome": ExecutionOutcome.FAILED},
    ):
        with pytest.raises(ValueError, match="another run"):
            record(**changes)


def test_errors_must_name_recorded_operations():
    for kind, origin in (
        (OperationKind.INFERENCE, ErrorOrigin.MODEL_INFERENCE),
        (OperationKind.AGENT_EXECUTION, ErrorOrigin.AGENT_EXECUTION),
        (OperationKind.ORCHESTRATION_DECISION, ErrorOrigin.ORCHESTRATION),
    ):
        dangling = error(origin=origin, operation_kind=kind, operation_id="missing")
        with pytest.raises(ValueError, match="unknown"):
            failed(errors=(dangling,))


def test_component_failure_references_are_checked_against_the_evidence():
    other = InferenceFailure(InferenceFailureCategory.PROVIDER_ERROR, "Another synthetic.")
    broken = agent(outcome=AgentOutcome.FAILED, section_id=None)
    wrong = AgentFailure(
        AgentFailureCategory.MODEL_FAILURE,
        "Synthetic.",
        inference_failure=other,
        inference_request_id="inf-1",
    )
    with pytest.raises(ValueError, match="differs from the failure"):
        failed(
            inferences=(inference(outcome=InferenceOutcome.FAILED),),
            agents=(broken,),
            errors=(agent_error(code="model_failure", component_failure=wrong),),
        )

    claimed = OrchestrationFailure(
        OrchestrationFailureCategory.AGENT_FAILURE,
        "Synthetic.",
        agent_request_id="agent-request-1",
        agent_failure=AgentFailure(AgentFailureCategory.EXECUTION_FAILURE, "Synthetic."),
    )
    reported = error(
        origin=ErrorOrigin.ORCHESTRATION, code="agent_failure", component_failure=claimed
    )
    with pytest.raises(ValueError, match="successful execution"):
        failed(inferences=(inference(),), agents=(agent(),), errors=(reported,))


def test_a_trace_handling_error_does_not_explain_an_agent_failure():
    note = error(
        origin=ErrorOrigin.TRACE_HANDLING,
        operation_kind=OperationKind.AGENT_EXECUTION,
        operation_id="agent-request-1",
    )
    assert record(errors=(note,))
    with pytest.raises(ValueError, match="without an attributed error"):
        failed(
            inferences=(inference(),),
            agents=(agent(outcome=AgentOutcome.FAILED, section_id=None),),
            errors=(note,),
        )


def test_limit_and_orchestrator_departures_are_recorded():
    repeated = record(
        configuration=authorized(multi_agent(execution_policy=policy(max_agent_executions=3))),
        inferences=tuple(inference(f"inf-{n}") for n in range(1, 5)),
        agents=tuple(agent(number=n) for n in range(1, 5)),
        resources=resources(clarification_questions=1),
        orchestration=orchestration(orchestrator=llm_based()),
    )
    assert {
        DeviationCode.REPEATED_AGENT_EXECUTION,
        DeviationCode.AGENT_EXECUTION_LIMIT_EXCEEDED,
        DeviationCode.CLARIFICATION_LIMIT_EXCEEDED,
        DeviationCode.ORCHESTRATOR_DIFFERS,
    } <= codes(repeated)


def test_coordination_beyond_its_limit_or_after_failure_is_recorded():
    coordination = tuple(
        inference(
            f"coordination-{n}",
            ORCHESTRATOR,
            InferenceOutcome.FAILED,
            ConsumerRole.COORDINATION,
            COORDINATOR,
        )
        for n in (1, 2)
    )
    subject = llm_run(
        inferences=(*coordination, inference()),
        outcome=ExecutionOutcome.FAILED,
        errors=(error(),),
    )
    assert {
        DeviationCode.COORDINATION_LIMIT_EXCEEDED,
        DeviationCode.DECISION_ON_UNSUCCESSFUL_INFERENCE,
    } <= codes(subject)


def test_context_of_an_auxiliary_consumer_has_unavailable_authorization():
    call = inference("inf-aux", "handler", role=ConsumerRole.CONVERSATION_HANDLING)
    subject = record(inferences=(inference(), call), contexts=(context("handler"),))
    assert "contexts.context-handler.authorization" in subject.unavailable_evidence()
    assert DeviationCode.UNAUTHORIZED_CONSUMER not in codes(subject)
    stranger = record(contexts=(context("stranger"),))
    assert DeviationCode.UNAUTHORIZED_CONSUMER in codes(stranger)
