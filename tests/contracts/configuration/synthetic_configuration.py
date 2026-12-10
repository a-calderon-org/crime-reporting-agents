"""Synthetic builders shared by the configuration and experiment contract tests.

No real data. No model is selected, loaded or executed, and every numeric value
is an arbitrary fixture, not an experimental decision.
"""

from src.contracts.agents import AgentDescriptor
from src.contracts.configuration import (
    ArchitectureConfiguration,
    ArchitectureVariant,
    BudgetComparisonMode,
    BudgetConfiguration,
    ContextConfiguration,
    ContextRule,
    ConversationConditions,
    FactAccess,
    ModelCatalog,
    ModelCatalogEntry,
    MonolithicGeneration,
    ResourceDimension,
    ResourceLimits,
    SkillMode,
)
from src.contracts.conversation import ClarificationLimits
from src.contracts.inputs import LanguagePolicy
from src.contracts.models import InferenceParameters, ModelAssignment, ModelReference
from src.contracts.orchestration import (
    AgentAssignment,
    ClarificationPolicy,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationDescriptor,
    OrchestrationPolicy,
    OrchestrationStrategy,
)
from src.contracts.skills import SkillDefinition, SkillReference

AGENTS = ("introduction", "development", "conclusion")
GENERATOR = "monolithic_generator"
ORCHESTRATOR = "orchestrator"
MODEL_A = ModelReference("synthetic", "model-a", "rev-1")
MODEL_B = ModelReference("synthetic", "model-b")
COORDINATOR = ModelReference("synthetic", "coordinator")
DISABLED_MODEL = ModelReference("synthetic", "model-off")
PARAMETERS = InferenceParameters(temperature=0.2, max_output_tokens=64)


def catalog(**changes):
    entries = (
        ModelCatalogEntry("a", MODEL_A, True),
        ModelCatalogEntry("b", MODEL_B, True),
        ModelCatalogEntry("coordinator", COORDINATOR, True),
        ModelCatalogEntry("off", DISABLED_MODEL, False),
    )
    values = {"catalog_id": "catalog", "version": "1", "entries": entries}
    return ModelCatalog(**{**values, **changes})


def skill(skill_id="skill-1", version="1.0.0", instructions="Synthetic skill instructions."):
    return SkillDefinition(
        SkillReference(skill_id, version),
        "Synthetic skill",
        "Synthetic description.",
        ("Synthetic responsibility.",),
        (),
        instructions,
    )


def agent_assignment(
    agent_id,
    model=MODEL_A,
    parameters=PARAMETERS,
    skills=(),
    instructions="Synthetic base instructions.",
):
    descriptor = AgentDescriptor(agent_id, agent_id, "1", ("Synthetic.",), agent_id)
    return AgentAssignment(
        descriptor, ModelAssignment(agent_id, model, parameters), skills, instructions
    )


def assignments(*models, **changes):
    """One assignment per agent; ``models`` follows the order of ``AGENTS``."""
    chosen = models or (MODEL_A,) * len(AGENTS)
    return tuple(agent_assignment(a, m, **changes) for a, m in zip(AGENTS, chosen))


def rule(consumer_id, **changes):
    values = {
        "consumer_id": consumer_id,
        "fact_access": FactAccess.ALL_FACTS,
        "fact_keys": (),
        "fact_projection": FactProjection.FIXED,
        "previous_section_sources": (),
    }
    return ContextRule(**{**values, **changes})


def context(*consumer_ids):
    return ContextConfiguration(tuple(rule(c) for c in (consumer_ids or AGENTS)))


def deterministic():
    return OrchestrationDescriptor(ORCHESTRATOR, "1", OrchestrationStrategy.DETERMINISTIC, None)


def llm_based(model=COORDINATOR, parameters=PARAMETERS):
    return OrchestrationDescriptor(
        ORCHESTRATOR,
        "1",
        OrchestrationStrategy.LLM_BASED,
        ModelAssignment(ORCHESTRATOR, model, parameters),
    )


def policy(**changes):
    values = {
        "max_agent_executions": 3,
        "max_coordination_inferences": 0,
        "clarification_policy": ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS,
        "failure_policy": FailurePropagationPolicy.FAIL_FAST,
        "dependencies": (),
        "ordering_constraints": (),
    }
    return OrchestrationPolicy(**{**values, **changes})


def multi_agent(**changes):
    """A complete single-model, deterministic architecture unless changed."""
    values = {
        "configuration_id": "multi",
        "version": "1",
        "variant": ArchitectureVariant.SINGLE_MODEL_MULTI_AGENT,
        "required_section_types": AGENTS,
        "generation": None,
        "agent_ids": AGENTS,
        "agent_assignments": assignments(),
        "skill_mode": SkillMode.DISABLED,
        "orchestrator": deterministic(),
        "execution_policy": policy(),
        "context": context(),
    }
    return ArchitectureConfiguration(**{**values, **changes})


def multi_model(**changes):
    values = {
        "configuration_id": "multi-model",
        "variant": ArchitectureVariant.MULTI_MODEL_MULTI_AGENT,
        "agent_assignments": assignments(MODEL_A, MODEL_B, MODEL_A),
    }
    return multi_agent(**{**values, **changes})


def generation(model=MODEL_A, parameters=PARAMETERS, instructions="Synthetic: write it all."):
    return MonolithicGeneration(
        GENERATOR, ModelAssignment(GENERATOR, model, parameters), instructions
    )


def monolithic(**changes):
    values = {
        "configuration_id": "monolithic",
        "variant": ArchitectureVariant.MONOLITHIC,
        "generation": generation(),
        "agent_ids": (),
        "agent_assignments": (),
        "orchestrator": None,
        "execution_policy": None,
        "context": context(GENERATOR),
    }
    return multi_agent(**{**values, **changes})


def limits(calls=None, input_tokens=None, output_tokens=None):
    return ResourceLimits(calls, input_tokens, output_tokens)


def equivalent_budget(**changes):
    values = {
        "configuration_id": "equivalent",
        "version": "1",
        "mode": BudgetComparisonMode.EQUIVALENT,
        "matched_dimensions": (ResourceDimension.TOTAL_OUTPUT_TOKENS,),
        "limits": limits(output_tokens=300),
        "includes_coordination_inferences": True,
        "includes_failed_inferences": True,
    }
    return BudgetConfiguration(**{**values, **changes})


def natural_budget(**changes):
    values = {
        "configuration_id": "natural",
        "mode": BudgetComparisonMode.NATURAL,
        "matched_dimensions": (),
        "limits": limits(),
    }
    return equivalent_budget(**{**values, **changes})


def conversation(**changes):
    values = {
        "language_policy": LanguagePolicy(("es", "en"), "es", "en"),
        "interactive": False,
        "clarification_limits": ClarificationLimits(0),
        "clarification_policy": ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS,
    }
    return ConversationConditions(**{**values, **changes})
