"""Synthetic builders shared by the agent contract tests. No real data."""

from src.contracts.agents import (
    AgentContext,
    AgentDescriptor,
    AgentFailure,
    AgentFailureCategory,
    AgentOutcome,
    AgentRequest,
    AgentResult,
)
from src.contracts.models import (
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    ModelAssignment,
    ModelReference,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
)
from src.contracts.skills import (
    SkillDefinition,
    SkillInputKind,
    SkillInputRequirement,
    SkillReference,
)
from src.domain import (
    CaseFact,
    EvidenceStatus,
    FactObservation,
    InformationStatus,
    ReportSection,
)

MODEL = ModelReference("synthetic", "model-a", "rev-1")
PARAMETERS = InferenceParameters(temperature=0.3, provider_options={"beam": 1})
TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")
INCOMPLETE = AgentFailure(AgentFailureCategory.EXECUTION_FAILURE, "Synthetic: incomplete.")


def descriptor(**changes):
    values = {
        "agent_id": "example_agent",
        "name": "Example Agent",
        "version": "1.0.0",
        "responsibilities": ("Declared responsibility.",),
        "section_type": "example_section",
    }
    return AgentDescriptor(**(values | changes))


def supplied_fact(fact_id="fact-1", key="synthetic_location"):
    observation = FactObservation(
        f"{fact_id}-obs",
        "Synthetic value",
        "artifact-1",
        EvidenceStatus.REPORTED,
        source_locator="line 3",
    )
    return CaseFact(fact_id, key, InformationStatus.SUPPLIED, (observation,))


def unknown_fact(fact_id="fact-2", key="synthetic_time"):
    return CaseFact(fact_id, key, InformationStatus.UNKNOWN)


def previous_section(section_id="section-0", content="Synthetic earlier narrative."):
    return ReportSection(section_id, "earlier_section", content)


def context(**changes):
    values = {
        "case_id": "case-1",
        "context_revision": 0,
        "report_type": "synthetic_report",
        "facts": (supplied_fact(), unknown_fact()),
        "previous_sections": (previous_section(),),
    }
    return AgentContext(**(values | changes))


def skill(skill_id="skill_one", version="1.0.0"):
    return SkillDefinition(
        reference=SkillReference(skill_id, version),
        name="Synthetic Skill",
        description="Synthetic description.",
        responsibilities=("Declared responsibility.",),
        inputs=(
            SkillInputRequirement(
                "synthetic_location", SkillInputKind.CASE_FACT, "Where.", required=True
            ),
            SkillInputRequirement(
                "report_type", SkillInputKind.CONTEXT_FIELD, "Type.", required=False
            ),
        ),
        instructions="Synthetic instruction.",
    )


SKILLS = (skill("skill_one"), skill("skill_two"), skill("skill_three"))
REFERENCES = tuple(item.reference for item in SKILLS)


def request(**changes):
    values = {
        "request_id": "agent-request-1",
        "run_id": "run-1",
        "agent": descriptor(),
        "context": context(),
        "model_assignment": ModelAssignment("example_agent", MODEL, PARAMETERS),
        "skills": SKILLS,
        "language": "en",
        "instructions": "Synthetic base instructions.",
    }
    return AgentRequest(**(values | changes))


def response(request_id="inference-1", *, parameters=PARAMETERS, model=MODEL, **changes):
    values = {
        "request_id": request_id,
        "requested_model": model,
        "outcome": InferenceOutcome.SUCCESS,
        "requested_parameters": parameters,
        "content": "Synthetic output.",
        "finish_reason": FinishReason.STOP,
        "parameter_outcomes": [
            ParameterOutcome(
                name,
                ParameterStatus.UNCONFIRMED,
                parameters.value_of(name, provider_specific=specific),
                provider_specific=specific,
            )
            for name, specific in parameters.stated()
        ],
    }
    return ModelResponse(**(values | changes))


def failed_response(request_id="inference-2", failure=TIMEOUT):
    return response(
        request_id,
        outcome=InferenceOutcome.FAILED,
        content=None,
        finish_reason=None,
        parameter_outcomes=(),
        failure=failure,
    )


def section(**changes):
    values = {
        "section_id": "section-1",
        "section_type": "example_section",
        "content": "Synthetic narrative.",
        "source_fact_ids": ("fact-1",),
    }
    return ReportSection(**(values | changes))


def result(**changes):
    values = {
        "request_id": "agent-request-1",
        "agent_id": "example_agent",
        "agent_version": "1.0.0",
        "outcome": AgentOutcome.SUCCESS,
        "section": section(),
        "used_skills": REFERENCES,
        "inference_responses": (response(),),
        "failure": None,
    }
    return AgentResult(**(values | changes))


def failed_result(**changes):
    values = {
        "outcome": AgentOutcome.FAILED,
        "section": None,
        "used_skills": (),
        "inference_responses": (),
        "failure": INCOMPLETE,
    }
    return result(**(values | changes))
