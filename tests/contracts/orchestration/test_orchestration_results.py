"""Contract tests for executions, decisions, failures and results (synthetic data only)."""

from dataclasses import replace

import pytest
from synthetic_orchestration import (
    AGENT_FAILED,
    STEP_A,
    STEP_B,
    STEP_C,
    STOP,
    TIMEOUT,
    agent_failure_for,
    agent_request,
    agent_result,
    clarification,
    coordination_response,
    execute,
    failed_coordination_response,
    full_run,
    record,
    result,
    skill,
    success_result,
)

from src.contracts.agents import AgentOutcome
from src.contracts.orchestration import (
    AgentExecutionRecord,
    DecisionType,
    OrchestrationDecision,
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
)
from src.domain import ClarificationStatus

FAILED = OrchestrationOutcome.FAILED
PARTIAL = OrchestrationOutcome.PARTIAL
CATEGORY = OrchestrationFailureCategory


# --- execution records --------------------------------------------------------------


def test_execution_record_reuses_agent_request_result_validation():
    built = agent_request(STEP_A)
    other = agent_result(agent_request(STEP_B))
    with pytest.raises(ValueError, match="request_id does not match"):
        AgentExecutionRecord("step-a", built, other)


def test_execution_record_preserves_agent_inference_evidence():
    record_a = record(STEP_A)
    assert record_a.result.inference_responses[0].request_id == "step-a-request-inference"
    assert record_a.agent_id == "agent_a"


# --- decisions ----------------------------------------------------------------------


def test_decision_fields_depend_on_the_decision_type():
    with pytest.raises(ValueError, match="step is required"):
        OrchestrationDecision("d", DecisionType.EXECUTE_AGENT)
    with pytest.raises(ValueError, match="step is not allowed"):
        OrchestrationDecision("d", DecisionType.STOP, STEP_A)
    with pytest.raises(ValueError, match="clarification_request_ids are required"):
        OrchestrationDecision("d", DecisionType.REQUEST_CLARIFICATION)
    decision = execute(STEP_A)
    assert (decision.step_id, decision.agent_id) == ("step-a", "agent_a")


def test_decision_reason_rejects_embedded_credentials():
    with pytest.raises(ValueError, match="credentials"):
        OrchestrationDecision("d", DecisionType.STOP, reason="api_key=abc123")


def test_decisions_and_executions_must_correspond():
    records, decisions = full_run()
    with pytest.raises(ValueError, match="decision identifiers"):
        result(records, decisions + (STOP,))
    with pytest.raises(ValueError, match="has no execution decision"):
        result(records, decisions[1:])
    swapped = (decisions[1], decisions[0]) + decisions[2:]
    with pytest.raises(ValueError, match="order of their decisions"):
        result(records, swapped)


def test_execution_decision_without_execution_needs_an_explaining_failure():
    records, decisions = full_run()
    with pytest.raises(ValueError, match="neither an execution nor an explaining failure"):
        result(records[:2], decisions, outcome=PARTIAL, failures=(
            OrchestrationFailure(CATEGORY.EXECUTION_FAILURE, "Synthetic stop."),
        ))
    lookup = OrchestrationFailure(
        CATEGORY.SKILL_LOOKUP_FAILURE,
        "Synthetic: skill not resolvable.",
        step_id="step-c",
        agent_id="agent_c",
        skill=skill("skill_three").reference,
    )
    assert result(records[:2], decisions, outcome=PARTIAL, failures=(lookup,)).sections


# --- context integrity inside the result -------------------------------------------


def test_previous_sections_must_resolve_to_earlier_unmodified_sections():
    record_a, record_b, _ = full_run()[0]
    modified = replace(record_a.result.section, content="Altered narrative.")
    record_c = record(STEP_C, (modified, record_b.result.section))
    with pytest.raises(ValueError, match="modified section"):
        result((record_a, record_b, record_c), (execute(STEP_A), execute(STEP_B), execute(STEP_C)))

    future_step = replace(STEP_A, previous_section_ids=("section-b",))
    early = record(future_step, (record_b.result.section,))
    with pytest.raises(ValueError, match="which no earlier execution produced"):
        result((early, record_b), (execute(future_step), execute(STEP_B)))


def test_execution_must_receive_exactly_its_step_context():
    narrow = record(STEP_B, facts=())
    with pytest.raises(ValueError, match="other facts than its step"):
        result((narrow,), (execute(STEP_B),))


# --- identifiers --------------------------------------------------------------------


def test_inference_identifiers_are_unambiguous_within_the_run():
    records, decisions = full_run()
    clash = coordination_response("step-a-request-inference")
    with pytest.raises(ValueError, match="inference request identifiers"):
        result(records, decisions, coordination_responses=(clash,))


def test_section_identifiers_are_unique_within_the_run():
    first = record(STEP_A)
    renamed_step = replace(STEP_B, step_id="step-b")
    second_request = agent_request(renamed_step)
    second_result = replace(
        agent_result(second_request),
        section=replace(first.result.section, section_type="section_b"),
    )
    second = AgentExecutionRecord("step-b", second_request, second_result)
    with pytest.raises(ValueError, match="section identifiers"):
        result((first, second), (execute(STEP_A), execute(renamed_step)))


# --- outcomes -----------------------------------------------------------------------


def test_success_derives_sections_from_agent_results():
    built = success_result()
    assert [s.section_id for s in built.sections] == ["section-a", "section-b", "section-c"]


def test_success_rejects_failures_and_unsuccessful_coordination():
    records, decisions = full_run()
    with pytest.raises(ValueError, match="must not carry failures"):
        result(records, decisions, failures=(OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic."),))
    with pytest.raises(ValueError, match="unsuccessful coordination inference"):
        result(records, decisions, coordination_responses=(failed_coordination_response(),))
    with pytest.raises(ValueError, match="at least one agent execution"):
        result((), (STOP,))


def test_partial_keeps_usable_sections_and_all_failures():
    record_a = record(STEP_A)
    record_b = record(STEP_B, outcome=AgentOutcome.PARTIAL)
    built = result(
        (record_a, record_b),
        (execute(STEP_A), execute(STEP_B)),
        outcome=PARTIAL,
        failures=(agent_failure_for(record_b),),
    )
    assert [s.section_id for s in built.sections] == ["section-a", "section-b"]
    with pytest.raises(ValueError, match="partial requires at least one failure"):
        result((record_a,), (execute(STEP_A),), outcome=PARTIAL)


def test_failed_has_no_usable_section_and_at_least_one_failure():
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    failures = (agent_failure_for(failed),)
    built = result((failed,), (execute(STEP_A),), outcome=FAILED, failures=failures)
    assert built.sections == ()
    with pytest.raises(ValueError, match="failed must not contain usable sections"):
        result((record(STEP_A),), (execute(STEP_A),), outcome=FAILED,
               failures=(OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic."),))
    with pytest.raises(ValueError, match="failed requires at least one failure"):
        result((), (), outcome=FAILED)


def test_failed_may_keep_inference_evidence_without_usable_content():
    rejected = OrchestrationFailure(
        CATEGORY.INVALID_DECISION,
        "Synthetic: proposal named no agent.",
        inference_request_id="coord-1",
    )
    built = result((), (), outcome=FAILED, coordination_responses=(coordination_response(),),
                   failures=(rejected,))
    assert built.coordination_responses[0].request_id == "coord-1"


def test_clarification_required_is_not_an_execution_failure():
    open_request = clarification()
    decision = OrchestrationDecision(
        "decision-clarify",
        DecisionType.REQUEST_CLARIFICATION,
        clarification_request_ids=("clar-1",),
    )
    built = result((), (decision,), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED,
                   clarification_requests=(open_request,))
    assert built.failures == ()
    with pytest.raises(ValueError, match="needs an open clarification request"):
        result((), (), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED)
    with pytest.raises(ValueError, match="permits no execution"):
        result((), (), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED,
               clarification_requests=(open_request,),
               failures=(OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic."),))


def test_result_carries_only_existing_open_clarification_requests():
    closed = clarification(status=ClarificationStatus.CANCELLED)
    with pytest.raises(ValueError, match="is not open"):
        result((), (), outcome=FAILED, clarification_requests=(closed,),
               failures=(OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic."),))
    decision = OrchestrationDecision(
        "decision-clarify",
        DecisionType.REQUEST_CLARIFICATION,
        clarification_request_ids=("clar-9",),
    )
    with pytest.raises(ValueError, match="not an outstanding open request"):
        result((), (decision,), outcome=OrchestrationOutcome.CLARIFICATION_REQUIRED,
               clarification_requests=(clarification(),))


# --- failure attribution ------------------------------------------------------------


def test_failure_category_specific_fields():
    with pytest.raises(ValueError, match="agent_failure is required"):
        OrchestrationFailure(CATEGORY.AGENT_FAILURE, "Synthetic.", agent_request_id="r")
    with pytest.raises(ValueError, match="agent_request_id it belongs to"):
        OrchestrationFailure(CATEGORY.AGENT_FAILURE, "Synthetic.", agent_failure=AGENT_FAILED)
    with pytest.raises(ValueError, match="skill is required"):
        OrchestrationFailure(CATEGORY.SKILL_LOOKUP_FAILURE, "Synthetic.", agent_id="agent_a")
    with pytest.raises(ValueError, match="precedes any agent request"):
        OrchestrationFailure(CATEGORY.SKILL_LOOKUP_FAILURE, "Synthetic.", agent_id="agent_a",
                             agent_request_id="r", skill=skill("skill_one").reference)
    with pytest.raises(ValueError, match="inference_failure is not allowed"):
        OrchestrationFailure(CATEGORY.BUDGET_EXCEEDED, "Synthetic.", inference_failure=TIMEOUT)
    lookup = OrchestrationFailure(
        CATEGORY.MODEL_FAILURE, "Synthetic lookup.", inference_failure=TIMEOUT
    )
    assert lookup.inference_request_id is None


def test_every_agent_failure_is_represented_exactly_once():
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    with pytest.raises(ValueError, match="is not represented"):
        result((failed,), (execute(STEP_A),), outcome=FAILED,
               failures=(OrchestrationFailure(CATEGORY.UNKNOWN, "Synthetic."),))
    duplicate = agent_failure_for(failed)
    with pytest.raises(ValueError, match="agent failure representations"):
        result((failed,), (execute(STEP_A),), outcome=FAILED, failures=(duplicate, duplicate))


def test_agent_failure_must_match_the_preserved_result_failure():
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    other = replace(AGENT_FAILED, description="Other.")
    altered = replace(agent_failure_for(failed), agent_failure=other)
    with pytest.raises(ValueError, match="differs from the failure of its agent result"):
        result((failed,), (execute(STEP_A),), outcome=FAILED, failures=(altered,))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"agent_request_id": "missing-request"}, "unknown agent request"),
        ({"decision_id": "missing-decision"}, "unknown decision"),
        ({"inference_request_id": "missing-inference"}, "not preserved"),
        ({"inference_request_id": "step-a-request-inference"}, "not preserved"),
    ],
)
@pytest.mark.parametrize(
    "category",
    [
        CATEGORY.INVALID_DECISION,
        CATEGORY.BUDGET_EXCEEDED,
        CATEGORY.EXECUTION_FAILURE,
        CATEGORY.UNKNOWN,
    ],
)
def test_dangling_references_are_rejected_for_every_category(category, changes, message):
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    failure = OrchestrationFailure(category, "Synthetic.", **changes)
    with pytest.raises(ValueError, match=message):
        result((failed,), (execute(STEP_A),), outcome=FAILED,
               failures=(agent_failure_for(failed), failure))


def test_coordination_model_failure_must_match_an_unsuccessful_response():
    named = OrchestrationFailure(
        CATEGORY.MODEL_FAILURE,
        "Synthetic.",
        inference_request_id="coord-1",
        inference_failure=TIMEOUT,
    )
    built = result((), (), outcome=FAILED, coordination_responses=(failed_coordination_response(),),
                   failures=(named,))
    assert built.failures == (named,)
    with pytest.raises(ValueError, match="cannot name a successful inference"):
        result((), (), outcome=FAILED, coordination_responses=(coordination_response(),),
               failures=(named,))
    other = replace(named, inference_failure=replace(TIMEOUT, description="Other timeout."))
    with pytest.raises(ValueError, match="differs from the named response"):
        result((), (), outcome=FAILED, coordination_responses=(failed_coordination_response(),),
               failures=(other,))


def test_failure_step_and_agent_references_must_agree():
    failed = record(STEP_A, outcome=AgentOutcome.FAILED)
    mismatched = replace(agent_failure_for(failed), agent_id="agent_b")
    with pytest.raises(ValueError, match="agent_id does not match"):
        result((failed,), (execute(STEP_A),), outcome=FAILED, failures=(mismatched,))


# --- failure-to-decision attribution (P2 regression) --------------------------------


def _failed_a_with_pending_b():
    failed_a = record(STEP_A, outcome=AgentOutcome.FAILED)
    return failed_a, (execute(STEP_A), execute(STEP_B))


@pytest.mark.parametrize(
    ("make_failure", "message"),
    [
        (lambda a: replace(agent_failure_for(a), decision_id="decision-step-b"),
         "does not match its decision"),
        (lambda a: replace(agent_failure_for(a), step_id=None, agent_id=None,
                           decision_id="decision-step-b"),
         "agent request does not match its decision"),
        (lambda a: OrchestrationFailure(CATEGORY.EXECUTION_FAILURE, "Synthetic.",
                                        step_id="step-a", decision_id="decision-step-b"),
         "step_id does not match its decision"),
        (lambda a: OrchestrationFailure(CATEGORY.EXECUTION_FAILURE, "Synthetic.",
                                        agent_id="agent_a", decision_id="decision-step-b"),
         "agent_id does not match its decision"),
    ],
    ids=["agent-failure-names-other-decision", "agent-request-only", "explicit-step",
         "explicit-agent"],
)
def test_failure_must_agree_with_its_execution_decision(make_failure, message):
    failed_a, decisions = _failed_a_with_pending_b()
    extra = () if make_failure(failed_a).category is CATEGORY.AGENT_FAILURE else (
        agent_failure_for(failed_a),)
    with pytest.raises(ValueError, match=message):
        result((failed_a,), decisions, outcome=FAILED, failures=(make_failure(failed_a),) + extra)


def test_consistent_decision_attribution_is_accepted():
    failed_a, decisions = _failed_a_with_pending_b()
    own_decision = replace(agent_failure_for(failed_a), decision_id="decision-step-a")
    pre_execution_b = OrchestrationFailure(
        CATEGORY.EXECUTION_FAILURE, "Synthetic: not started.", step_id="step-b",
        agent_id="agent_b", decision_id="decision-step-b",
    )
    built = result((failed_a,), decisions, outcome=FAILED, failures=(own_decision, pre_execution_b))
    assert built.failures == (own_decision, pre_execution_b)
    stopped = replace(agent_failure_for(failed_a), decision_id="decision-stop")
    assert result((failed_a,), (execute(STEP_A), STOP), outcome=FAILED, failures=(stopped,))
