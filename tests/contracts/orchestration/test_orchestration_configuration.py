"""Contract tests for descriptors, assignments, plans and policies (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_orchestration import (
    COORDINATION_MODEL,
    COORDINATION_PARAMETERS,
    MODEL_A,
    ORCHESTRATOR,
    PARAMETERS,
    STEP_A,
    agent,
    assignment,
    constraint,
    llm_based,
    policy,
    skill,
)

from src.contracts.models import ModelAssignment
from src.contracts.orchestration import (
    AgentDependency,
    ContextDistributionPolicy,
    DecisionType,
    DependencyCondition,
    FactProjection,
    OrchestrationDescriptor,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrchestrationPlan,
    OrchestrationStep,
    OrchestrationStrategy,
    OrderingConstraint,
)

# --- strategy identity ------------------------------------------------------------


def test_strategy_and_outcome_values_are_stable_lowercase_strings():
    assert [s.value for s in OrchestrationStrategy] == ["deterministic", "llm_based"]
    assert OrchestrationOutcome.CLARIFICATION_REQUIRED.value == "clarification_required"
    assert DecisionType.EXECUTE_AGENT.value == "execute_agent"
    assert OrchestrationFailureCategory.SKILL_LOOKUP_FAILURE.value == "skill_lookup_failure"


def test_deterministic_descriptor_rejects_a_coordination_model():
    assignment_ = ModelAssignment(ORCHESTRATOR, COORDINATION_MODEL, COORDINATION_PARAMETERS)
    with pytest.raises(ValueError, match="must not carry a model assignment"):
        OrchestrationDescriptor(ORCHESTRATOR, "1", OrchestrationStrategy.DETERMINISTIC, assignment_)


def test_llm_based_descriptor_requires_its_own_coordination_model():
    with pytest.raises(ValueError, match="requires a coordination model"):
        OrchestrationDescriptor(ORCHESTRATOR, "1", OrchestrationStrategy.LLM_BASED, None)
    foreign = ModelAssignment("agent_a", COORDINATION_MODEL, COORDINATION_PARAMETERS)
    with pytest.raises(ValueError, match="consumer_id must equal orchestrator_id"):
        OrchestrationDescriptor(ORCHESTRATOR, "1", OrchestrationStrategy.LLM_BASED, foreign)
    assert llm_based().model_assignment.consumer_id == ORCHESTRATOR


def test_descriptor_rejects_strategy_strings():
    with pytest.raises(TypeError):
        OrchestrationDescriptor(ORCHESTRATOR, "1", "deterministic", None)


# --- agent assignments ------------------------------------------------------------


def test_assignment_preserves_skills_in_order_and_is_immutable():
    skills = [skill("skill_two"), skill("skill_one")]
    built = assignment("a", skills=skills)
    skills.append(skill("skill_three"))
    assert [s.reference.skill_id for s in built.skills] == ["skill_two", "skill_one"]
    with pytest.raises(FrozenInstanceError):
        built.instructions = "Changed."


def test_assignment_permits_no_skills():
    assert assignment("a", skills=()).skills == ()


def test_assignment_rejects_different_versions_of_one_skill():
    with pytest.raises(ValueError, match="skill identifiers"):
        assignment("a", skills=(skill("skill_one", "1.0.0"), skill("skill_one", "2.0.0")))


def test_assignment_requires_matching_model_consumer():
    with pytest.raises(ValueError, match="consumer_id must equal agent.agent_id"):
        assignment("a", model_assignment=ModelAssignment("agent_b", MODEL_A, PARAMETERS))


def test_assignment_requires_non_blank_instructions_preserved_exactly():
    with pytest.raises(ValueError, match="blank"):
        assignment("a", instructions="   ")
    assert assignment("a", instructions="  Keep spacing.\n").instructions == "  Keep spacing.\n"
    assert agent("a").agent_id == "agent_a"


# --- plans --------------------------------------------------------------------------


def test_plan_preserves_order_and_rejects_duplicates():
    second = OrchestrationStep("step-b", "agent_b", (), ())
    assert OrchestrationPlan([STEP_A, second]).steps == (STEP_A, second)
    with pytest.raises(ValueError, match="step identifiers"):
        OrchestrationPlan((STEP_A, OrchestrationStep("step-a", "agent_b", (), ())))
    with pytest.raises(ValueError, match="planned agent identifiers"):
        OrchestrationPlan((STEP_A, OrchestrationStep("step-x", "agent_a", (), ())))
    with pytest.raises(ValueError, match="at least one step"):
        OrchestrationPlan(())


def test_step_rejects_duplicate_fact_or_section_references():
    with pytest.raises(ValueError, match="fact_ids"):
        OrchestrationStep("s", "agent_a", ("fact-1", "fact-1"), ())
    with pytest.raises(ValueError, match="previous_section_ids"):
        OrchestrationStep("s", "agent_a", (), ("section-a", "section-a"))


# --- context distribution ---------------------------------------------------------


def test_context_constraint_separates_facts_from_section_sources():
    full = constraint("a", ("fact-1", "fact-2"))
    sequential = constraint("c", ("fact-1",), FactProjection.SUBSET, ("agent_a",))
    assert full.previous_section_sources == ()
    assert sequential.previous_section_sources == ("agent_a",)
    with pytest.raises(ValueError, match="own previous sections"):
        constraint("a", (), sources=("agent_a",))


def test_context_policy_requires_unique_agents():
    with pytest.raises(ValueError, match="constraint agent identifiers"):
        ContextDistributionPolicy((constraint("a", ()), constraint("a", ("fact-1",))))


# --- execution policy ---------------------------------------------------------------


@pytest.mark.parametrize("budget", [True, 1.0, "1"])
def test_policy_budgets_are_strict_integers(budget):
    with pytest.raises(TypeError):
        policy(max_agent_executions=budget)
    with pytest.raises(TypeError):
        policy(max_coordination_inferences=budget)


def test_policy_requires_positive_execution_and_non_negative_coordination_budgets():
    with pytest.raises(ValueError, match="positive"):
        policy(max_agent_executions=0)
    with pytest.raises(ValueError, match="non-negative"):
        policy(max_coordination_inferences=-1)


def test_policy_rejects_self_duplicate_and_cyclic_dependencies():
    with pytest.raises(ValueError, match="depend on itself"):
        AgentDependency("agent_a", "agent_a", DependencyCondition.EXECUTED)
    dependency = AgentDependency("agent_b", "agent_a", DependencyCondition.SUCCEEDED)
    with pytest.raises(ValueError, match="dependencies contains the duplicate"):
        policy(dependencies=(dependency, dependency), ordering_constraints=())
    with pytest.raises(ValueError, match="cyclic"):
        policy(
            dependencies=(
                dependency,
                AgentDependency("agent_a", "agent_b", DependencyCondition.EXECUTED),
            ),
            ordering_constraints=(),
        )


def test_policy_rejects_cycles_through_ordering_constraints():
    with pytest.raises(ValueError, match="cyclic"):
        policy(
            dependencies=(AgentDependency("agent_c", "agent_a", DependencyCondition.EXECUTED),),
            ordering_constraints=(OrderingConstraint("agent_c", "agent_a"),),
        )
    with pytest.raises(ValueError, match="two different agents"):
        OrderingConstraint("agent_a", "agent_a")
