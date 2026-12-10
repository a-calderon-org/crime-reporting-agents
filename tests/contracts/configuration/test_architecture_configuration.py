"""Contract tests for architecture variants, skills and orchestration (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_configuration import (
    AGENTS,
    COORDINATOR,
    GENERATOR,
    MODEL_A,
    MODEL_B,
    ORCHESTRATOR,
    PARAMETERS,
    agent_assignment,
    assignments,
    context,
    deterministic,
    generation,
    llm_based,
    monolithic,
    multi_agent,
    multi_model,
    policy,
    rule,
    skill,
)

from src.contracts.configuration import (
    ArchitectureVariant,
    ContextConfiguration,
    MonolithicGeneration,
    SkillMode,
)
from src.contracts.models import InferenceParameters, ModelAssignment, ModelReference
from src.contracts.orchestration import AgentDependency, DependencyCondition
from src.contracts.skills import SkillReference

# --- variants -----------------------------------------------------------------------


def test_each_variant_has_a_complete_form():
    for architecture in (monolithic(), multi_agent(), multi_model()):
        assert architecture.unresolved() == ()
    assert [a.consumer_id for a in monolithic().model_assignments] == [GENERATOR]
    assert [a.consumer_id for a in multi_agent().model_assignments] == list(AGENTS)


@pytest.mark.parametrize(
    "changes",
    [
        {"agent_ids": AGENTS},
        {"agent_assignments": assignments()},
        {"orchestrator": deterministic()},
        {"execution_policy": policy()},
        {"skill_mode": SkillMode.ENABLED},
        {"context": context()},
    ],
)
def test_monolithic_rejects_multi_agent_components(changes):
    with pytest.raises(ValueError):
        monolithic(**changes)


def test_monolithic_context_names_the_generator_and_has_no_previous_sections():
    with pytest.raises(ValueError, match="monolithic generator"):
        monolithic(context=context("someone_else"))
    with pytest.raises(ValueError, match="no previous sections"):
        monolithic(
            context=ContextConfiguration((rule(GENERATOR, previous_section_sources=("x",)),))
        )


def test_multi_agent_rejects_a_monolithic_generation_and_a_single_agent():
    with pytest.raises(ValueError, match="no monolithic generation"):
        multi_agent(generation=generation())
    with pytest.raises(ValueError, match="at least two agents"):
        multi_agent(agent_ids=("introduction",))


def test_single_model_requires_one_exact_model_reference():
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=assignments(MODEL_A, MODEL_B, MODEL_A))
    other_revision = ModelReference(MODEL_A.provider_id, MODEL_A.model_id, "rev-2")
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=assignments(MODEL_A, other_revision, MODEL_A))
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=assignments(MODEL_A, MODEL_B)[:2])


def test_multi_model_needs_two_models_not_two_parameter_sets():
    different_temperature = (
        agent_assignment("introduction", parameters=InferenceParameters(temperature=0.9)),
        agent_assignment("development"),
        agent_assignment("conclusion"),
    )
    assert multi_agent(agent_assignments=different_temperature).unresolved() == ()
    with pytest.raises(ValueError, match="at least two different models"):
        multi_model(agent_assignments=different_temperature)


# --- revision-aware identity ----------------------------------------------------------


def revision(value):
    return ModelReference(MODEL_A.provider_id, MODEL_A.model_id, value)


UNKNOWN = revision(None)


def revision_paths(*agent_ids):
    return tuple(f"agent_assignments.{a}.model_assignment.model.revision" for a in agent_ids)


def test_distinct_known_revisions_of_one_model_are_multi_model():
    mixed = assignments(MODEL_A, revision("rev-2"), MODEL_A)
    assert multi_model(agent_assignments=mixed).unresolved() == ()
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=mixed)


def test_a_shared_known_revision_is_single_model():
    for value in ("rev-1", "rev-2"):
        shared = assignments(*(revision(value),) * 3)
        assert multi_agent(agent_assignments=shared).unresolved() == ()
        with pytest.raises(ValueError, match="at least two different models"):
            multi_model(agent_assignments=shared)


def test_unknown_revisions_do_not_show_that_one_model_is_shared():
    draft = multi_agent(agent_assignments=assignments(*(UNKNOWN,) * 3))
    assert draft.unresolved() == revision_paths(*AGENTS)
    mixed = multi_agent(agent_assignments=assignments(MODEL_A, UNKNOWN, MODEL_A))
    assert mixed.unresolved() == revision_paths("development")


def test_unknown_revisions_do_not_show_that_models_differ():
    all_unknown = multi_model(agent_assignments=assignments(*(UNKNOWN,) * 3))
    assert all_unknown.unresolved() == revision_paths(*AGENTS)
    mixed = multi_model(agent_assignments=assignments(MODEL_A, UNKNOWN, MODEL_A))
    assert mixed.unresolved() == revision_paths("development")


def test_established_differences_do_not_depend_on_unknown_revisions():
    other_model = multi_model(agent_assignments=assignments(UNKNOWN, MODEL_B, UNKNOWN))
    assert other_model.unresolved() == ()
    known_pair = multi_model(agent_assignments=assignments(MODEL_A, revision("rev-2"), UNKNOWN))
    assert known_pair.unresolved() == ()
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=assignments(MODEL_A, revision("rev-2"), UNKNOWN))
    with pytest.raises(ValueError, match="one model to every agent"):
        multi_agent(agent_assignments=assignments(UNKNOWN, MODEL_B)[:2])


def test_skill_versions_and_the_coordinator_do_not_affect_the_classification():
    versions = tuple(
        agent_assignment(a, skills=(skill(version=str(n)),)) for n, a in enumerate(AGENTS, 1)
    )
    single = multi_agent(skill_mode=SkillMode.ENABLED, agent_assignments=versions)
    assert single.unresolved() == ()
    with pytest.raises(ValueError, match="at least two different models"):
        multi_model(skill_mode=SkillMode.ENABLED, agent_assignments=versions)
    coordinated = multi_agent(
        orchestrator=llm_based(model=revision("rev-9")),
        execution_policy=policy(max_coordination_inferences=1),
    )
    assert coordinated.unresolved() == ()


def test_the_monolithic_baseline_accepts_an_unknown_revision():
    assert monolithic(generation=generation(model=UNKNOWN)).unresolved() == ()


def test_coordination_model_does_not_change_the_classification():
    coordinated = multi_agent(
        orchestrator=llm_based(), execution_policy=policy(max_coordination_inferences=2)
    )
    assert coordinated.variant is ArchitectureVariant.SINGLE_MODEL_MULTI_AGENT
    assert coordinated.coordination_assignment.model == COORDINATOR
    assert [a.consumer_id for a in coordinated.model_assignments][-1] == ORCHESTRATOR
    assert coordinated.coordination_assignment not in coordinated.generation_assignments
    with pytest.raises(ValueError, match="at least two different models"):
        multi_model(
            agent_assignments=assignments(),
            orchestrator=llm_based(),
            execution_policy=policy(max_coordination_inferences=2),
        )


def test_consumer_attribution_is_enforced():
    with pytest.raises(ValueError, match="consumer_id must equal generator_id"):
        MonolithicGeneration(GENERATOR, ModelAssignment("agent", MODEL_A, PARAMETERS), "Do it.")
    with pytest.raises(ValueError, match="undeclared agents"):
        multi_agent(agent_assignments=assignments() + (agent_assignment("extra"),))
    with pytest.raises(ValueError, match="duplicate"):
        multi_agent(agent_assignments=assignments() + (agent_assignment("introduction"),))
    with pytest.raises(ValueError, match="differ from every agent"):
        multi_agent(agent_ids=AGENTS + (ORCHESTRATOR,), agent_assignments=())


def test_complete_assignments_must_cover_the_required_report_structure():
    with pytest.raises(ValueError, match="section types"):
        multi_agent(required_section_types=("introduction", "annex"))
    with pytest.raises(ValueError, match="cannot produce every required section"):
        multi_agent(execution_policy=policy(max_agent_executions=2))


# --- skills -------------------------------------------------------------------------


def test_skills_keep_exact_versions_order_and_separate_instructions():
    skills = (skill("beta", "2.0.0"), skill("alpha", "1.0.0"))
    enabled = multi_agent(
        skill_mode=SkillMode.ENABLED, agent_assignments=assignments(skills=skills)
    )
    first = enabled.agent_assignments[0]
    assert [s.reference for s in first.skills] == [
        SkillReference("beta", "2.0.0"),
        SkillReference("alpha", "1.0.0"),
    ]
    assert first.instructions == "Synthetic base instructions."
    assert first.skills[0].instructions == "Synthetic skill instructions."


def test_contradictory_skill_declarations_are_rejected():
    with pytest.raises(ValueError, match="skills are disabled"):
        multi_agent(agent_assignments=assignments(skills=(skill(),)))
    with pytest.raises(ValueError, match="duplicate"):
        agent_assignment("introduction", skills=(skill(version="1"), skill(version="2")))
    ambiguous = (
        agent_assignment("introduction", skills=(skill(instructions="One."),)),
        agent_assignment("development", skills=(skill(instructions="Two."),)),
        agent_assignment("conclusion"),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        multi_agent(skill_mode=SkillMode.ENABLED, agent_assignments=ambiguous)


def test_enabled_skills_without_any_assigned_skill_are_incomplete():
    assert multi_agent(skill_mode=SkillMode.ENABLED).unresolved() == ("skills",)


# --- orchestration ------------------------------------------------------------------


def test_coordination_allowance_must_match_the_strategy():
    with pytest.raises(ValueError, match="allows no coordination inference"):
        multi_agent(execution_policy=policy(max_coordination_inferences=1))
    with pytest.raises(ValueError, match="positive coordination budget"):
        multi_agent(orchestrator=llm_based())


def test_dependencies_are_preserved_and_must_name_declared_agents():
    dependency = AgentDependency("conclusion", "development", DependencyCondition.SUCCEEDED)
    configured = multi_agent(execution_policy=policy(dependencies=(dependency,)))
    assert configured.execution_policy.dependencies == (dependency,)
    unknown = AgentDependency("conclusion", "ghost", DependencyCondition.EXECUTED)
    with pytest.raises(ValueError, match="undeclared agents"):
        multi_agent(execution_policy=policy(dependencies=(unknown,)))


# --- drafts, immutability and credentials -------------------------------------------


def test_open_decisions_are_listed_and_nothing_is_filled_in():
    draft = multi_agent(
        agent_assignments=(),
        skill_mode=None,
        orchestrator=None,
        execution_policy=None,
        context=None,
        required_section_types=(),
    )
    assert draft.unresolved() == (
        "required_section_types",
        "agent_assignments.introduction",
        "agent_assignments.development",
        "agent_assignments.conclusion",
        "orchestrator",
        "execution_policy",
        "skill_mode",
        "context",
    )
    assert draft.model_assignments == ()
    open_baseline = monolithic(generation=MonolithicGeneration(GENERATOR, None, None))
    assert open_baseline.unresolved() == (
        "generation.model_assignment",
        "generation.instructions",
    )


def test_configuration_is_immutable_and_versioned():
    ids = list(AGENTS)
    configured = multi_agent(agent_ids=ids)
    ids.append("late")
    assert configured.agent_ids == AGENTS
    with pytest.raises(FrozenInstanceError):
        configured.variant = ArchitectureVariant.MONOLITHIC
    with pytest.raises(ValueError):
        multi_agent(version=" ")


def test_visible_credentials_in_instructions_are_rejected():
    secret = "Use api_key=abc123 to continue."
    with pytest.raises(ValueError, match="credentials"):
        generation(instructions=secret)
    with pytest.raises(ValueError, match="credentials"):
        multi_agent(agent_assignments=assignments(instructions=secret))
