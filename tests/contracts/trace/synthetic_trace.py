"""Synthetic builders for the trace contract tests. No real data.

Nothing here executed a model: all identities, measurements and outcomes are
arbitrary fixtures.
"""

import sys
from pathlib import Path

# The architecture, budget and experiment builders are shared with those suites.
for suite in ("configuration", "experiments"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / suite))

from synthetic_configuration import (  # noqa: E402
    COORDINATOR,
    GENERATOR,
    MODEL_A,
    ORCHESTRATOR,
    PARAMETERS,
    conversation,
    equivalent_budget,
    llm_based,
    monolithic,
)
from synthetic_configuration import multi_agent as full_multi_agent  # noqa: E402
from synthetic_experiments import (  # noqa: E402
    TEST_SPLIT,
    compatibility,
    experiment,
    repetition,
)

from src.contracts.agents import AgentOutcome  # noqa: E402
from src.contracts.errors import ErrorOrigin, ExecutionError, OperationKind  # noqa: E402
from src.contracts.models import (  # noqa: E402
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    ModelAssignment,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
    TokenMeasurement,
)
from src.contracts.orchestration import (  # noqa: E402
    DecisionType,
    OrchestrationDecision,
    OrchestrationOutcome,
    OrchestrationStep,
)
from src.contracts.skills import SkillReference  # noqa: E402
from src.contracts.trace import (  # noqa: E402
    AgentEvidence,
    AuthorizedConfiguration,
    ConsumerRole,
    ContextEvidence,
    ExecutionIdentity,
    ExecutionOutcome,
    ExecutionRecord,
    InferenceEvidence,
    MeasurementCoverage,
    OrchestrationEvidence,
    ResourceEvidence,
    SectionEvidence,
    SoftwareProvenance,
    TokenDimension,
    TokenTotal,
    TotalBasis,
)
from src.domain import CaseContext, CaseFact, InformationStatus  # noqa: E402

RUN = "run-1"
CASE_ID = "case-1"
SOURCE = MeasurementSource.PROVIDER_REPORTED
SCOPE = MeasurementScope.PROVIDER_EXECUTION
TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")
CASE = CaseContext(
    CASE_ID,
    "synthetic_report",
    1,
    (),
    (
        CaseFact("fact-1", "synthetic_location", InformationStatus.UNKNOWN),
        CaseFact("fact-2", "synthetic_time", InformationStatus.UNKNOWN),
    ),
)
SOFTWARE = SoftwareProvenance("0.0.0", "9f98c53")


def multi_agent(**changes):
    """The shared architecture, requiring only the section the default run produces."""
    return full_multi_agent(**{"required_section_types": ("introduction",), **changes})


def section(section_id="section-1", section_type="introduction", **changes):
    values = {
        "run_id": RUN,
        "section_id": section_id,
        "section_type": section_type,
        "inference_request_ids": ("inf-1",),
        "agent_request_id": "agent-request-1",
    }
    return SectionEvidence(**{**values, **changes})


def sections_for(agents, inferences):
    """Section evidence for the agents of a fixture that produced a section."""
    successful = {
        item.inference_request_id
        for item in inferences
        if getattr(item, "outcome", None) is InferenceOutcome.SUCCESS
    }
    return tuple(
        section(
            item.section_id,
            item.agent_id,
            inference_request_ids=item.inference_request_ids,
            agent_request_id=item.agent_request_id,
        )
        for item in agents
        if item.section_id is not None
        and item.outcome in (AgentOutcome.SUCCESS, AgentOutcome.PARTIAL)
        and set(item.inference_request_ids) <= successful
    )


def authorized(architecture=None, **changes):
    values = {
        "architecture": multi_agent() if architecture is None else architecture,
        "budget": equivalent_budget(),
        "conversation": conversation(),
        "compatibility": compatibility(),
    }
    return AuthorizedConfiguration(**{**values, **changes})


def tokens(count, source=SOURCE, scope=SCOPE):
    return TokenMeasurement(count, source, scope)


def inference(
    request_id="inf-1",
    consumer_id="introduction",
    outcome=InferenceOutcome.SUCCESS,
    role=ConsumerRole.REPORT_GENERATION,
    requested_model=MODEL_A,
    parameters=PARAMETERS,
    **changes,
):
    values = {
        "run_id": RUN,
        "inference_request_id": request_id,
        "consumer_id": consumer_id,
        "role": role,
        "requested_model": requested_model,
        "outcome": outcome,
        "requested_parameters": parameters,
    }
    if outcome is InferenceOutcome.SUCCESS:
        values["finish_reason"] = FinishReason.STOP
        values["parameter_outcomes"] = tuple(
            ParameterOutcome(
                name,
                ParameterStatus.UNCONFIRMED,
                parameters.value_of(name, provider_specific=specific),
                provider_specific=specific,
            )
            for name, specific in parameters.stated()
        )
    else:
        values["failure"] = TIMEOUT
    return InferenceEvidence(**{**values, **changes})


def usage(input_count=None, output_count=None, total=None):
    return InferenceUsage(
        *(None if item is None else tokens(item) for item in (input_count, output_count, total))
    )


def response(**changes):
    values = {
        "request_id": "inf-1",
        "requested_model": MODEL_A,
        "outcome": InferenceOutcome.SUCCESS,
        "requested_parameters": PARAMETERS,
        "content": "Synthetic generated text.",
        "finish_reason": FinishReason.UNKNOWN,
        "parameter_outcomes": (
            ParameterOutcome("temperature", ParameterStatus.UNCONFIRMED, 0.2),
            ParameterOutcome("max_output_tokens", ParameterStatus.UNCONFIRMED, 64),
        ),
    }
    return ModelResponse(**{**values, **changes})


def agent(agent_id="introduction", number=1, **changes):
    values = {
        "run_id": RUN,
        "agent_request_id": f"agent-request-{number}",
        "agent_id": agent_id,
        "agent_version": "1",
        "assigned_model": ModelAssignment(agent_id, MODEL_A, PARAMETERS),
        "assigned_skills": (),
        "used_skills": (),
        "inference_request_ids": (f"inf-{number}",),
        "outcome": AgentOutcome.SUCCESS,
        "section_id": f"section-{number}",
    }
    return AgentEvidence(**{**values, **changes})


def skill_reference(version="1.0.0"):
    return SkillReference("skill-1", version)


def context(consumer_id="introduction", **changes):
    values = {
        "run_id": RUN,
        "context_id": f"context-{consumer_id}",
        "consumer_id": consumer_id,
        "case_id": CASE_ID,
        "context_revision": 1,
        "fact_ids": ("fact-1", "fact-2"),
        "previous_section_ids": (),
    }
    return ContextEvidence(**{**values, **changes})


def step(agent_id="introduction", number=1, facts=("fact-1", "fact-2")):
    return OrchestrationStep(f"step-{number}", agent_id, facts, ())


def decision(number=1, agent_id="introduction", **changes):
    return OrchestrationDecision(
        f"decision-{number}", DecisionType.EXECUTE_AGENT, step(agent_id, number), **changes
    )


def orchestration(*decisions, **changes):
    values = {
        "run_id": RUN,
        "orchestrator": multi_agent().orchestrator,
        "decisions": decisions,
        "outcome": OrchestrationOutcome.SUCCESS,
    }
    return OrchestrationEvidence(**{**values, **changes})


def resources(**changes):
    values = {
        "inference_coverage": MeasurementCoverage.COMPLETE,
        "agent_coverage": MeasurementCoverage.COMPLETE,
    }
    return ResourceEvidence(**{**values, **changes})


def token_total(dimension=TokenDimension.OUTPUT, coverage=MeasurementCoverage.COMPLETE, **changes):
    values = {
        "dimension": dimension,
        "coverage": coverage,
        "basis": TotalBasis.PER_CALL,
        "roles": (ConsumerRole.REPORT_GENERATION, ConsumerRole.COORDINATION),
        "includes_unsuccessful": True,
        "count": 10,
        "calls_observed": 1,
        "calls_in_scope": 1,
        "source": SOURCE,
        "measurement_scope": SCOPE,
    }
    return TokenTotal(**{**values, **changes})


def error(error_id="error-1", origin=ErrorOrigin.EXPERIMENT_EXECUTION, **changes):
    values = {
        "error_id": error_id,
        "run_id": RUN,
        "origin": origin,
        "code": "synthetic_code",
        "description": "Synthetic failure.",
    }
    return ExecutionError(**{**values, **changes})


def agent_error(number=1, **changes):
    return error(
        f"agent-error-{number}",
        ErrorOrigin.AGENT_EXECUTION,
        operation_kind=OperationKind.AGENT_EXECUTION,
        operation_id=f"agent-request-{number}",
        **changes,
    )


def record(**changes):
    """A successful multi-agent run with one recorded agent."""
    values = {
        "identity": ExecutionIdentity(RUN, CASE_ID),
        "configuration": authorized(),
        "software": SOFTWARE,
        "outcome": ExecutionOutcome.SUCCESS,
        "resources": resources(),
        "inferences": (inference(),),
        "agents": (agent(),),
        "report_id": "report-1",
    }
    values.update(changes)
    values.setdefault("sections", sections_for(values["agents"], values["inferences"]))
    return ExecutionRecord(**values)


def failed(**changes):
    """A run that failed before any inference."""
    values = {
        "outcome": ExecutionOutcome.FAILED,
        "inferences": (),
        "agents": (),
        "report_id": None,
        "errors": (error(),),
    }
    return record(**{**values, **changes})


def monolithic_record(**changes):
    values = {
        "configuration": authorized(monolithic()),
        "inferences": (inference(consumer_id=GENERATOR),),
        "agents": (),
        "sections": tuple(
            section(f"report-section-{name}", name, agent_request_id=None)
            for name in ("introduction", "development", "conclusion")
        ),
    }
    return record(**{**values, **changes})


__all__ = [
    "SCOPE",
    "SOURCE",
    "COORDINATOR",
    "GENERATOR",
    "MODEL_A",
    "ORCHESTRATOR",
    "PARAMETERS",
    "TEST_SPLIT",
    "equivalent_budget",
    "experiment",
    "llm_based",
    "monolithic",
    "multi_agent",
    "repetition",
]
