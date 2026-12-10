"""Contract tests for orchestration requests (synthetic data only)."""

import pytest
from synthetic_orchestration import (
    ASSIGNMENTS,
    CONTEXT_POLICY,
    STEP_A,
    STEP_B,
    STEP_C,
    assignment,
    clarification,
    constraint,
    conversation,
    llm_based,
    policy,
    request,
)

from src.contracts.agents import AgentDescriptor
from src.contracts.orchestration import (
    AgentDependency,
    OrchestrationDescriptor,
    OrchestrationStrategy,
    ContextDistributionPolicy,
    DependencyCondition,
    OrchestrationPlan,
    OrchestrationStep,
)
from src.domain import ClarificationStatus


def test_single_and_multi_model_assignments_share_the_contract():
    single = tuple(assignment(letter) for letter in "abc")
    def models(request_):
        return {item.model_assignment.model for item in request_.agent_assignments}

    assert len(models(request(agent_assignments=single))) == 1
    assert len(models(request())) == 2


def test_request_requires_assignments_with_unique_agents():
    with pytest.raises(ValueError, match="at least one assignment"):
        request(agent_assignments=())
    with pytest.raises(ValueError, match="agent identifiers"):
        request(agent_assignments=ASSIGNMENTS + (ASSIGNMENTS[0],))


def test_orchestrator_and_agent_identities_stay_distinct():
    clash = OrchestrationDescriptor("agent_a", "1.0.0", OrchestrationStrategy.DETERMINISTIC, None)
    with pytest.raises(ValueError, match="orchestrator_id must differ"):
        request(orchestrator=clash)


def test_required_section_types_must_be_present_unique_and_producible():
    with pytest.raises(ValueError, match="at least one section type"):
        request(required_section_types=())
    with pytest.raises(ValueError, match="required_section_types"):
        request(required_section_types=("section_a", "section_a"))
    with pytest.raises(ValueError, match="no authorized agent produces"):
        request(required_section_types=("section_z",))


def test_coordination_budget_must_match_the_strategy():
    with pytest.raises(ValueError, match="deterministic orchestration allows no"):
        request(execution_policy=policy(max_coordination_inferences=1))
    with pytest.raises(ValueError, match="positive coordination budget"):
        request(orchestrator=llm_based())


def test_every_assigned_agent_needs_its_own_context_constraint():
    with pytest.raises(ValueError, match="have no context constraint"):
        request(context_policy=ContextDistributionPolicy(CONTEXT_POLICY.constraints[:2]))
    with pytest.raises(ValueError, match="unassigned agents"):
        extra = CONTEXT_POLICY.constraints + (constraint("z", ()),)
        request(context_policy=ContextDistributionPolicy(extra))


def test_context_policy_references_must_resolve():
    with pytest.raises(ValueError, match="unknown fact"):
        request(context_policy=ContextDistributionPolicy(
            (constraint("a", ("fact-9",)),) + CONTEXT_POLICY.constraints[1:]
        ))
    with pytest.raises(ValueError, match="unassigned source"):
        request(context_policy=ContextDistributionPolicy(
            CONTEXT_POLICY.constraints[:2] + (constraint("c", (), sources=("agent_z",)),)
        ))


def test_execution_policy_names_only_assigned_agents():
    with pytest.raises(ValueError, match="unassigned agents"):
        request(execution_policy=policy(
            dependencies=(AgentDependency("agent_c", "agent_z", DependencyCondition.EXECUTED),)
        ))


def test_conversation_state_must_match_case_and_revision():
    with pytest.raises(ValueError, match="another case or context revision"):
        request(conversation_state=conversation(context_revision=1))
    assert request(conversation_state=conversation(clarification())).conversation_state is not None


def test_clarification_references_must_resolve_in_the_case_context():
    with pytest.raises(ValueError, match="targets unknown fact"):
        request(conversation_state=conversation(clarification(target_fact_ids=("fact-9",))))
    resolved = clarification(
        status=ClarificationStatus.RESOLVED, response_artifact_ids=("artifact-9",)
    )
    with pytest.raises(ValueError, match="cites unknown artifact"):
        request(conversation_state=conversation(resolved))


def test_non_interactive_request_needs_no_conversation_state():
    assert request().conversation_state is None


def plan(*steps):
    return OrchestrationPlan(steps)


def test_initial_plan_must_conform_to_assignments_and_policies():
    assert request(initial_plan=OrchestrationPlan((STEP_A, STEP_B, STEP_C))).initial_plan
    with pytest.raises(ValueError, match="unassigned agent"):
        request(initial_plan=OrchestrationPlan((OrchestrationStep("s", "agent_z", (), ()),)))
    with pytest.raises(ValueError, match="exactly its authorized facts"):
        request(initial_plan=plan(OrchestrationStep("s", "agent_a", ("fact-1",), ())))
    with pytest.raises(ValueError, match="authorized subset or order"):
        reversed_subset = OrchestrationStep("s", "agent_b", ("fact-3", "fact-1"), ())
        request(initial_plan=plan(STEP_A, reversed_subset))
    with pytest.raises(ValueError, match="not authorized"):
        sequential = OrchestrationStep("s", "agent_a", STEP_A.fact_ids, ("section-x",))
        request(initial_plan=plan(sequential))
    with pytest.raises(ValueError, match="required predecessor"):
        request(initial_plan=OrchestrationPlan((STEP_C, STEP_A)))
    with pytest.raises(ValueError, match="must not precede"):
        request(initial_plan=OrchestrationPlan((STEP_B, STEP_A)))
    with pytest.raises(ValueError, match="exceeds max_agent_executions"):
        request(
            execution_policy=policy(max_agent_executions=2),
            initial_plan=OrchestrationPlan((STEP_A, STEP_B, STEP_C)),
        )


# --- fixed-plan section coverage ----------------------------------------------------

STEP_D = OrchestrationStep("step-d", "agent_d", ("fact-1",), ())


def _with_alternative_for_section_b(**changes):
    """Adds agent_d, an alternative authorized agent that also produces section_b."""
    alternative = assignment(
        "d", agent=AgentDescriptor("agent_d", "Agent D", "1.0.0", ("Synthetic.",), "section_b")
    )
    constraints = CONTEXT_POLICY.constraints + (constraint("d", ("fact-1",)),)
    return request(
        agent_assignments=ASSIGNMENTS + (alternative,),
        context_policy=ContextDistributionPolicy(constraints),
        **changes,
    )


def test_fixed_plan_must_cover_every_required_section_type():
    assert request(initial_plan=plan(STEP_A, STEP_B, STEP_C)).initial_plan
    missing_b = r"cannot produce the required section types \['section_b'\]"
    with pytest.raises(ValueError, match=missing_b):
        request(initial_plan=plan(STEP_A, STEP_C))
    with pytest.raises(ValueError, match=r"\['section_b', 'section_c'\]"):
        request(initial_plan=plan(STEP_A))


def test_planned_agent_count_does_not_replace_section_coverage():
    with pytest.raises(ValueError, match=r"\['section_b'\]"):
        two_required = ("section_a", "section_b")
        request(required_section_types=two_required, initial_plan=plan(STEP_A, STEP_C))


def test_alternative_agent_producing_a_required_section_is_accepted():
    assert _with_alternative_for_section_b(initial_plan=plan(STEP_A, STEP_D, STEP_C)).initial_plan


def test_optional_agents_may_be_omitted_or_included():
    required = ("section_a", "section_c")
    assert request(required_section_types=required, initial_plan=plan(STEP_A, STEP_C)).initial_plan
    assert request(required_section_types=required, initial_plan=plan(STEP_A, STEP_B, STEP_C))


def test_dynamic_coordination_needs_no_initial_plan():
    assert request(initial_plan=None).initial_plan is None
