"""Synthetic builders shared by the orchestration contract tests. No real data.

Inference responses built here are synthetic fixtures; no model was executed.
"""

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
from src.contracts.orchestration import (
    AgentAssignment,
    AgentContextConstraint,
    AgentDependency,
    AgentExecutionRecord,
    ClarificationPolicy,
    ContextDistributionPolicy,
    DecisionType,
    DependencyCondition,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationDecision,
    OrchestrationDescriptor,
    OrchestrationFailure,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrchestrationPolicy,
    OrchestrationRequest,
    OrchestrationResult,
    OrchestrationStep,
    OrchestrationStrategy,
    OrderingConstraint,
)
from src.contracts.skills import SkillDefinition, SkillReference
from src.domain import (
    CaseContext,
    CaseFact,
    ClarificationRequest,
    ClarificationStatus,
    ConversationStage,
    ConversationState,
    EvidenceStatus,
    FactObservation,
    InformationStatus,
    InputArtifact,
    InputKind,
    ReportSection,
)

RUN = "run-1"
ORCHESTRATOR = "orchestrator"
MODEL_A = ModelReference("synthetic", "model-a", "rev-1")
MODEL_B = ModelReference("synthetic", "model-b")
COORDINATION_MODEL = ModelReference("synthetic", "coordinator")
PARAMETERS = InferenceParameters(temperature=0.2, provider_options={"beam": 1})
COORDINATION_PARAMETERS = InferenceParameters(temperature=0.0, seed=7)
TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")
AGENT_FAILED = AgentFailure(AgentFailureCategory.EXECUTION_FAILURE, "Synthetic: failed.")


# --- case information ----------------------------------------------------------------


def observation(observation_id="obs-1", value=None, status=EvidenceStatus.REPORTED, **changes):
    value = {"flag": True, "count": 1} if value is None else value
    return FactObservation(observation_id, value, "artifact-1", status, **changes)


FACTS = (
    CaseFact("fact-1", "synthetic_location", InformationStatus.SUPPLIED, (observation(),)),
    CaseFact("fact-2", "synthetic_time", InformationStatus.UNKNOWN),
    CaseFact(
        "fact-3",
        "synthetic_vehicle",
        InformationStatus.PENDING_CLARIFICATION,
        (observation("obs-3", "Synthetic vehicle"),),
    ),
)
ARTIFACT = InputArtifact("artifact-1", InputKind.TEXT, "synthetic-source", "en", "Synthetic text.")
CASE = CaseContext("case-1", "synthetic_report", 2, (ARTIFACT,), FACTS)


def clarification(request_id="clar-1", status=ClarificationStatus.OPEN, **changes):
    values = {
        "request_id": request_id,
        "case_id": "case-1",
        "target_fact_ids": ("fact-3",),
        "question": "Synthetic question?",
        "status": status,
    }
    return ClarificationRequest(**(values | changes))


def conversation(*requests, **changes):
    values = {
        "conversation_id": "conversation-1",
        "case_id": "case-1",
        "context_revision": 2,
        "stage": ConversationStage.CLARIFYING,
        "collected_artifact_ids": ("artifact-1",),
        "clarification_requests": requests,
    }
    return ConversationState(**(values | changes))


# --- configuration ------------------------------------------------------------------


def skill(skill_id, version="1.0.0"):
    return SkillDefinition(
        SkillReference(skill_id, version),
        "Synthetic Skill",
        "Synthetic description.",
        ("Declared responsibility.",),
        (),
        "Synthetic skill instruction.",
    )


def agent(letter):
    return AgentDescriptor(
        f"agent_{letter}", f"Agent {letter.upper()}", "1.0.0", ("Synthetic.",), f"section_{letter}"
    )


def assignment(letter, model=MODEL_A, skills=(), parameters=PARAMETERS, **changes):
    values = {
        "agent": agent(letter),
        "model_assignment": ModelAssignment(f"agent_{letter}", model, parameters),
        "skills": skills,
        "instructions": f"Synthetic base instructions {letter}.",
    }
    return AgentAssignment(**(values | changes))


ASSIGNMENTS = (
    assignment("a", skills=(skill("skill_one"), skill("skill_two"))),
    assignment("b", model=MODEL_B),
    assignment("c", skills=(skill("skill_three"),)),
)


def deterministic():
    return OrchestrationDescriptor(ORCHESTRATOR, "1.0.0", OrchestrationStrategy.DETERMINISTIC, None)


def llm_based(parameters=COORDINATION_PARAMETERS):
    return OrchestrationDescriptor(
        ORCHESTRATOR,
        "1.0.0",
        OrchestrationStrategy.LLM_BASED,
        ModelAssignment(ORCHESTRATOR, COORDINATION_MODEL, parameters),
    )


def constraint(letter, fact_ids, projection=FactProjection.FIXED, sources=()):
    return AgentContextConstraint(f"agent_{letter}", fact_ids, projection, sources)


CONTEXT_POLICY = ContextDistributionPolicy(
    (
        constraint("a", ("fact-1", "fact-2", "fact-3")),
        constraint("b", ("fact-1", "fact-3"), FactProjection.SUBSET),
        constraint("c", ("fact-1",), sources=("agent_a", "agent_b")),
    )
)


def policy(**changes):
    values = {
        "max_agent_executions": 3,
        "max_coordination_inferences": 0,
        "clarification_policy": ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS,
        "failure_policy": FailurePropagationPolicy.CONTINUE_INDEPENDENT,
        "dependencies": (AgentDependency("agent_c", "agent_a", DependencyCondition.EXECUTED),),
        "ordering_constraints": (OrderingConstraint("agent_a", "agent_b"),),
    }
    return OrchestrationPolicy(**(values | changes))


def request(**changes):
    values = {
        "run_id": RUN,
        "orchestrator": deterministic(),
        "case_context": CASE,
        "conversation_state": None,
        "agent_assignments": ASSIGNMENTS,
        "context_policy": CONTEXT_POLICY,
        "execution_policy": policy(),
        "initial_plan": None,
        "required_section_types": ("section_a", "section_b", "section_c"),
        "language": "en",
    }
    return OrchestrationRequest(**(values | changes))


def llm_request(**changes):
    return request(
        orchestrator=llm_based(), execution_policy=policy(max_coordination_inferences=2), **changes
    )


# --- execution ----------------------------------------------------------------------

STEP_A = OrchestrationStep("step-a", "agent_a", ("fact-1", "fact-2", "fact-3"), ())
STEP_B = OrchestrationStep("step-b", "agent_b", ("fact-1",), ())
STEP_C = OrchestrationStep("step-c", "agent_c", ("fact-1",), ("section-a", "section-b"))


def response(request_id, model=MODEL_A, parameters=PARAMETERS, **changes):
    values = {
        "request_id": request_id,
        "requested_model": model,
        "outcome": InferenceOutcome.SUCCESS,
        "requested_parameters": parameters,
        "content": "Synthetic fixture output.",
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


def failed_response(request_id, model=MODEL_A, parameters=PARAMETERS, failure=TIMEOUT):
    return response(
        request_id,
        model,
        parameters,
        outcome=InferenceOutcome.FAILED,
        content=None,
        finish_reason=None,
        parameter_outcomes=(),
        failure=failure,
    )


def coordination_response(request_id="coord-1"):
    return response(request_id, COORDINATION_MODEL, COORDINATION_PARAMETERS)


def failed_coordination_response(request_id="coord-1"):
    return failed_response(request_id, COORDINATION_MODEL, COORDINATION_PARAMETERS)


def _assignment_for(agent_id):
    return next(item for item in ASSIGNMENTS if item.agent_id == agent_id)


def agent_request(step, previous_sections=(), facts=None, **changes):
    chosen = _assignment_for(step.agent_id)
    by_id = {fact.fact_id: fact for fact in FACTS}
    facts = tuple(by_id[fact_id] for fact_id in step.fact_ids) if facts is None else facts
    values = {
        "request_id": f"{step.step_id}-request",
        "run_id": RUN,
        "agent": chosen.agent,
        "context": AgentContext("case-1", 2, "synthetic_report", facts, previous_sections),
        "model_assignment": chosen.model_assignment,
        "skills": chosen.skills,
        "language": "en",
        "instructions": chosen.instructions,
    }
    return AgentRequest(**(values | changes))


def agent_result(agent_request_, outcome=AgentOutcome.SUCCESS, failure=AGENT_FAILED):
    letter = agent_request_.agent.agent_id.removeprefix("agent_")
    assigned = agent_request_.model_assignment
    inference_id = f"{agent_request_.request_id}-inference"
    inference = response(inference_id, assigned.model, assigned.parameters)
    section = ReportSection(
        f"section-{letter}", agent_request_.agent.section_type, f"Synthetic narrative {letter}."
    )
    if outcome is AgentOutcome.SUCCESS:
        used = tuple(item.reference for item in agent_request_.skills)
        return AgentResult(
            agent_request_.request_id, agent_request_.agent.agent_id, "1.0.0", outcome,
            section, used, (inference,), None,
        )
    if outcome is AgentOutcome.PARTIAL:
        return AgentResult(
            agent_request_.request_id, agent_request_.agent.agent_id, "1.0.0", outcome,
            section, (), (inference,), failure,
        )
    return AgentResult(
        agent_request_.request_id, agent_request_.agent.agent_id, "1.0.0", outcome,
        None, (), (), failure,
    )


def record(step, previous_sections=(), outcome=AgentOutcome.SUCCESS, **request_changes):
    built = agent_request(step, previous_sections, **request_changes)
    return AgentExecutionRecord(step.step_id, built, agent_result(built, outcome))


def execute(step, inference_request_id=None):
    return OrchestrationDecision(
        f"decision-{step.step_id}",
        DecisionType.EXECUTE_AGENT,
        step,
        inference_request_id=inference_request_id,
    )


STOP = OrchestrationDecision("decision-stop", DecisionType.STOP, reason="Plan completed.")


def agent_failure_for(record_):
    return OrchestrationFailure(
        OrchestrationFailureCategory.AGENT_FAILURE,
        "Synthetic agent failure.",
        step_id=record_.step_id,
        agent_id=record_.agent_id,
        agent_request_id=record_.request.request_id,
        agent_failure=record_.result.failure,
    )


def result(records, decisions=None, **changes):
    decisions = () if decisions is None else decisions
    values = {
        "run_id": RUN,
        "orchestrator_id": ORCHESTRATOR,
        "orchestrator_version": "1.0.0",
        "outcome": OrchestrationOutcome.SUCCESS,
        "decisions": decisions,
        "agent_executions": records,
        "coordination_responses": (),
        "clarification_requests": (),
        "failures": (),
    }
    return OrchestrationResult(**(values | changes))


def full_run(coordination=None):
    """Records and decisions of a complete synthetic run over steps A, B and C."""
    record_a = record(STEP_A)
    record_b = record(STEP_B)
    record_c = record(STEP_C, (record_a.result.section, record_b.result.section))
    ids = [None] * 3 if coordination is None else [coordination] * 3
    decisions = (
        execute(STEP_A, ids[0]),
        execute(STEP_B, ids[1]),
        execute(STEP_C, ids[2]),
        STOP,
    )
    return (record_a, record_b, record_c), decisions


def success_result(**changes):
    records, decisions = full_run()
    return result(records, decisions, **changes)


def llm_success_result(**changes):
    records, decisions = full_run("coord-1")
    values = {"coordination_responses": (coordination_response(),)}
    return result(records, decisions, **(values | changes))
