"""INT-03 to INT-06: configuration, orchestration, agent, model, skill and report contracts."""

from dataclasses import replace

import pytest
from synthetic_integration import (
    ARCHITECTURE,
    ASSIGNMENTS,
    CASE,
    CATALOG,
    CONTEXT_POLICY,
    FACT_IDS,
    OTHER_MODEL,
    PARAMETERS,
    SECTION_TYPES,
    SKILL,
    agent_assignment,
    agent_request,
    agent_result,
    model_response,
    orchestration_request,
    orchestration_result,
    report,
    section,
    successful_executions,
)

from src.contracts.agents import (
    AgentFailure,
    AgentFailureCategory,
    AgentOutcome,
    AgentResult,
    validate_agent_result,
)
from src.contracts.configuration import (
    validate_context_policy,
    validate_model_assignments,
    validate_skill_definitions,
)
from src.contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    InferenceUsage,
    ModelAssignment,
    ModelReference,
    ParameterOutcome,
    ParameterStatus,
)
from src.contracts.orchestration import (
    AgentContextConstraint,
    ContextDistributionPolicy,
    FactProjection,
    OrchestrationDescriptor,
    OrchestrationStrategy,
    validate_orchestration_result,
)
from src.contracts.skills import SkillReference
from src.contracts.trace import AgentEvidence
from src.domain import ReportStatus

TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")


def _introduction_request():
    return agent_request(ASSIGNMENTS[0])


# --- INT-03: configuration and orchestration compatibility ---------------------------


def test_authorized_architecture_yields_a_consistent_orchestration_request():
    request = orchestration_request()
    validate_context_policy(ARCHITECTURE.context, CASE, request.context_policy)
    validate_model_assignments(CATALOG, [a.model_assignment for a in request.agent_assignments])
    validate_skill_definitions(request.agent_assignments)

    assert request.orchestrator == ARCHITECTURE.orchestrator
    assert request.execution_policy == ARCHITECTURE.execution_policy
    assert tuple(a.agent_id for a in request.agent_assignments) == ARCHITECTURE.agent_ids
    assert request.required_section_types == ARCHITECTURE.required_section_types
    for assignment in request.agent_assignments:
        assert assignment.model_assignment.consumer_id == assignment.agent_id
        assert assignment.agent.section_type in request.required_section_types


def test_context_policy_must_authorize_exactly_the_declared_facts():
    narrowed = ContextDistributionPolicy(
        (
            AgentContextConstraint("introduction", FACT_IDS[:1], FactProjection.FIXED, ()),
            *CONTEXT_POLICY.constraints[1:],
        )
    )
    with pytest.raises(ValueError, match="differ from the declaration"):
        validate_context_policy(ARCHITECTURE.context, CASE, narrowed)


def test_assignment_to_a_model_outside_the_catalog_is_rejected():
    unknown = ModelAssignment("introduction", ModelReference("synthetic", "absent"), PARAMETERS)
    with pytest.raises(ValueError, match="not in the catalog"):
        validate_model_assignments(CATALOG, [unknown])


def test_deterministic_and_llm_based_strategies_stay_distinct():
    deterministic = orchestration_request()
    assert deterministic.orchestrator.strategy is OrchestrationStrategy.DETERMINISTIC
    assert deterministic.orchestrator.model_assignment is None

    # Deterministic orchestration has no coordination inference to report.
    coordination = model_response("coord-1", ASSIGNMENTS[0].model_assignment)
    with pytest.raises(ValueError, match="deterministic"):
        validate_orchestration_result(
            deterministic, orchestration_result(coordination_responses=(coordination,))
        )

    # An LLM-based strategy requires its own model assignment.
    with pytest.raises(ValueError, match="requires a coordination model"):
        OrchestrationDescriptor("orchestrator", "1", OrchestrationStrategy.LLM_BASED, None)


# --- INT-04: orchestration, agent and model compatibility ----------------------------


def test_agent_and_orchestration_results_preserve_cross_references():
    request = orchestration_request()
    result = orchestration_result()
    validate_orchestration_result(request, result)

    for execution in result.agent_executions:
        validate_agent_result(execution.request, execution.result)
        assignment = execution.request.model_assignment
        assert assignment.consumer_id == execution.agent_id
        for response in execution.result.inference_responses:
            assert response.requested_model == assignment.model
            assert response.requested_parameters == assignment.parameters
    decided = [d.step.agent_id for d in result.decisions if d.step is not None]
    assert decided == [e.agent_id for e in result.agent_executions] == list(SECTION_TYPES)


def test_requested_model_must_be_the_assigned_model():
    request = _introduction_request()
    other = replace(request.model_assignment, model=OTHER_MODEL)
    result = agent_result(request, (model_response("inference-x", other),))
    with pytest.raises(ValueError, match="requested model"):
        validate_agent_result(request, result)


def test_requested_and_effective_inference_conditions_remain_distinguishable():
    request = _introduction_request()
    assignment = request.model_assignment
    adjusted = model_response(
        "inference-introduction",
        assignment,
        effective_model=OTHER_MODEL,
        effective_parameters=InferenceParameters(temperature=0.0),
        parameter_outcomes=(
            ParameterOutcome("temperature", ParameterStatus.ADJUSTED, 0.2, 0.0),
            ParameterOutcome("max_output_tokens", ParameterStatus.UNCONFIRMED, 64),
        ),
    )
    # The agent contract keeps differences visible instead of rejecting them.
    validate_agent_result(request, agent_result(request, (adjusted,)))
    assert adjusted.requested_model == assignment.model != adjusted.effective_model
    assert adjusted.requested_parameters == PARAMETERS != adjusted.effective_parameters


def test_unsuccessful_inference_is_attributed_to_the_failed_agent():
    request = _introduction_request()
    failed = model_response(
        "inference-introduction",
        request.model_assignment,
        outcome=InferenceOutcome.FAILED,
        content=None,
        finish_reason=None,
        parameter_outcomes=(),
        usage=InferenceUsage(),
        failure=TIMEOUT,
    )
    failure = AgentFailure(
        AgentFailureCategory.MODEL_FAILURE,
        "Synthetic model failure.",
        inference_failure=TIMEOUT,
        inference_request_id="inference-introduction",
    )
    result = AgentResult(
        request.request_id, "introduction", "1", AgentOutcome.FAILED, None, (), (failed,), failure
    )
    validate_agent_result(request, result)

    other = InferenceFailure(InferenceFailureCategory.PROVIDER_ERROR, "Synthetic error.")
    with pytest.raises(ValueError, match="differs"):
        validate_agent_result(
            request, replace(result, failure=replace(failure, inference_failure=other))
        )
    successful = model_response("inference-introduction", request.model_assignment)
    with pytest.raises(ValueError, match="successful inference"):
        validate_agent_result(request, replace(result, inference_responses=(successful,)))


def test_orchestration_rejects_an_execution_with_a_changed_model_assignment():
    executions = list(successful_executions())
    first = executions[0]
    changed_request = replace(
        first.request, model_assignment=replace(first.request.model_assignment, model=OTHER_MODEL)
    )
    executions[0] = replace(
        first, request=changed_request, result=agent_result(changed_request)
    )
    with pytest.raises(ValueError, match="changes the assigned"):
        validate_orchestration_result(
            orchestration_request(), orchestration_result(tuple(executions))
        )


# --- INT-05: agent and skill compatibility -------------------------------------------


def test_used_skills_are_attributable_to_assignments():
    executions = successful_executions()
    for execution in executions:
        evidence = AgentEvidence.from_execution(execution)
        assert evidence.assigned_skills == tuple(s.reference for s in execution.request.skills)
        assert set(evidence.used_skills) <= set(evidence.assigned_skills)
    assert AgentEvidence.from_execution(executions[0]).used_skills == (SKILL.reference,)


def test_used_skill_with_another_version_is_rejected():
    request = _introduction_request()
    result = replace(
        agent_result(request), used_skills=(SkillReference(SKILL.reference.skill_id, "2.0.0"),)
    )
    with pytest.raises(ValueError, match="was not assigned"):
        validate_agent_result(request, result)


def test_one_skill_version_cannot_stand_for_different_definitions():
    divergent = replace(SKILL, instructions="Different synthetic instructions.")
    assignments = (ASSIGNMENTS[0], agent_assignment("development", skills=(divergent,)))
    with pytest.raises(ValueError, match="ambiguous"):
        validate_skill_definitions(assignments)


# --- INT-06: agent and report compatibility ------------------------------------------


def test_produced_sections_form_a_structurally_complete_report():
    sections = tuple(e.result.section for e in successful_executions())
    document = report(sections)
    assert tuple(s.section_type for s in document.sections) == SECTION_TYPES
    fact_ids = {fact.fact_id for fact in CASE.facts}
    for item in document.sections:
        assert set(item.source_fact_ids) <= fact_ids
    assert {s.section_id for s in sections} == {s.section_id for s in document.sections}


def test_missing_section_allows_only_a_partial_report():
    sections = tuple(e.result.section for e in successful_executions())[:2]
    with pytest.raises(ValueError, match="lacks the required section type"):
        report(sections)
    assert report(sections, ReportStatus.PARTIAL).status is ReportStatus.PARTIAL


def test_section_identity_type_and_sources_are_checked_against_the_agent():
    request = _introduction_request()
    with pytest.raises(ValueError, match="section_type"):
        validate_agent_result(
            request, agent_result(request, section_=section("development"))
        )
    with pytest.raises(ValueError, match="unassigned fact"):
        validate_agent_result(
            request, agent_result(request, section_=section("introduction", ("fact-absent",)))
        )


def test_structural_completeness_does_not_establish_report_quality():
    # Placeholder narrative that says nothing still completes the structure: the
    # contracts assess structure, not quality or faithfulness.
    placeholder = tuple(
        replace(section(section_type), content="-") for section_type in SECTION_TYPES
    )
    assert report(placeholder).status is ReportStatus.COMPLETE
