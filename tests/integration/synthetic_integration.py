"""One synthetic case composed from the public contracts, for the integration tests.

Test-only composition. Nothing here processes input, handles a conversation,
orchestrates, runs an agent or a model, assembles a report, or collects a trace:
every request, response and record is written by hand as the evidence such
components would supply. All identities, texts and numbers are arbitrary and
synthetic. No other test suite's helpers are imported.

The story:

1. An audio statement ``audio-1`` is processed into the transcript
   ``transcript-1``, which yields candidate observations.
2. The case context consolidates them into facts: the location is supplied, the
   time is explicitly unknown and the vehicle awaits clarification.
3. The conversation asks one clarification question about the vehicle.
4. An experiment authorizes one multi-agent condition with a deterministic
   orchestrator and an equivalent output-token budget.
5. The orchestration request is derived from that condition; three agents each
   produce one section through one simulated inference.
6. The sections form a report document, and the run is described by one
   execution record.
"""

from dataclasses import replace

from src.contracts.agents import (
    AgentContext,
    AgentDescriptor,
    AgentFailure,
    AgentFailureCategory,
    AgentOutcome,
    AgentRequest,
    AgentResult,
)
from src.contracts.configuration import (
    ArchitectureConfiguration,
    ArchitectureVariant,
    BudgetComparisonMode,
    BudgetConfiguration,
    CompatibilityPolicy,
    ConfigurationStatus,
    ContextConfiguration,
    ContextRule,
    ConversationConditions,
    FactAccess,
    ModelCatalog,
    ModelCatalogEntry,
    ResourceDimension,
    ResourceLimits,
    SkillMode,
    UnsupportedParameterAction,
)
from src.contracts.conversation import (
    ClarificationLimits,
    ClarificationProgress,
    ConversationHistory,
    ConversationMessage,
    ConversationRole,
    ConversationSnapshot,
)
from src.contracts.errors import ErrorOrigin, ExecutionError, OperationKind
from src.contracts.experiments import (
    DatasetSplit,
    ExperimentCondition,
    ExperimentDefinition,
    RepetitionPolicy,
    SeedApplication,
    SyntheticDatasetReference,
)
from src.contracts.inputs import (
    CandidateObservation,
    InputProcessingOutcome,
    InputProcessingRequest,
    InputProcessingResult,
    LanguagePolicy,
)
from src.contracts.models import (
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    ModelAssignment,
    ModelReference,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
    TokenMeasurement,
)
from src.contracts.orchestration import (
    AgentAssignment,
    AgentContextConstraint,
    AgentExecutionRecord,
    ClarificationPolicy,
    ContextDistributionPolicy,
    DecisionType,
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
)
from src.contracts.skills import SkillDefinition, SkillReference
from src.contracts.trace import (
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
    ReportDocument,
    ReportSection,
    ReportStatus,
)

RUN = "run-int-1"
CASE_ID = "case-int-1"
REVISION = 1
REPORT_TYPE = "synthetic_report"
CONVERSATION_ID = "conversation-int-1"
SECTION_TYPES = ("introduction", "development", "conclusion")
LANGUAGES = LanguagePolicy(("es", "en"), "es", "en")

MODEL = ModelReference("synthetic", "model-int", "rev-1")
OTHER_MODEL = ModelReference("synthetic", "model-other", "rev-1")
PARAMETERS = InferenceParameters(temperature=0.2, max_output_tokens=64)
SOURCE = MeasurementSource.PROVIDER_REPORTED
SCOPE = MeasurementScope.PROVIDER_EXECUTION
OUTPUT_TOKENS = 40  # per simulated agent inference
OUTPUT_LIMIT = 300

# --- 1. original input and its processing --------------------------------------------

AUDIO = InputArtifact(
    "audio-1",
    InputKind.AUDIO,
    "synthetic-officer",
    "es",
    content_reference="synthetic://audio-1",
    media_type="audio/wav",
)
TRANSCRIPT = InputArtifact(
    "transcript-1",
    InputKind.TEXT,
    "synthetic-processor",
    "es",
    "Transcripción sintética.",
    derived_from=("audio-1",),
)
LOCATION_OBSERVATION = FactObservation(
    "obs-location", "Synthetic street", "transcript-1", EvidenceStatus.REPORTED
)
PROCESSING_REQUEST = InputProcessingRequest("processing-1", CASE_ID, AUDIO, LANGUAGES)
PROCESSING_RESULT = InputProcessingResult(
    "processing-1",
    InputProcessingOutcome.SUCCESS,
    (TRANSCRIPT,),
    (CandidateObservation("synthetic_location", LOCATION_OBSERVATION),),
    None,
)

# --- 2. case context -----------------------------------------------------------------

FACTS = (
    CaseFact(
        "fact-location", "synthetic_location", InformationStatus.SUPPLIED, (LOCATION_OBSERVATION,)
    ),
    CaseFact("fact-time", "synthetic_time", InformationStatus.UNKNOWN),
    CaseFact("fact-vehicle", "synthetic_vehicle", InformationStatus.PENDING_CLARIFICATION),
)
FACT_IDS = tuple(fact.fact_id for fact in FACTS)
CASE = CaseContext(CASE_ID, REPORT_TYPE, REVISION, (AUDIO, TRANSCRIPT), FACTS)

# --- 3. conversation -----------------------------------------------------------------

CLARIFICATION = ClarificationRequest(
    "clar-1", CASE_ID, ("fact-vehicle",), "¿Pregunta sintética?", ClarificationStatus.OPEN
)


def conversation_snapshot(messages, requests, stage, asked, revision=REVISION, case=CASE):
    return ConversationSnapshot(
        ConversationHistory(CONVERSATION_ID, CASE_ID, messages),
        ConversationState(
            CONVERSATION_ID,
            CASE_ID,
            revision,
            stage,
            tuple(a.artifact_id for a in case.artifacts if not a.derived_from),
            requests,
        ),
        case,
        LANGUAGES,
        ClarificationProgress(ClarificationLimits(1), asked, None),
    )


STATEMENT_MESSAGE = ConversationMessage(
    "m-1", ConversationRole.USER, None, ("audio-1",), ()
)
QUESTION_MESSAGE = ConversationMessage(
    "m-2", ConversationRole.ASSISTANT, "¿Pregunta sintética?", (), ("clar-1",)
)
COLLECTED = conversation_snapshot((STATEMENT_MESSAGE,), (), ConversationStage.COLLECTING_INPUT, 0)
ASKED = conversation_snapshot(
    (STATEMENT_MESSAGE, QUESTION_MESSAGE), (CLARIFICATION,), ConversationStage.CLARIFYING, 1
)
CONVERSATION_STATE = ASKED.state

# --- 4. authorized experimental configuration ----------------------------------------


def descriptor(section_type):
    return AgentDescriptor(section_type, section_type, "1", ("Synthetic.",), section_type)


SKILL = SkillDefinition(
    SkillReference("synthetic_skill", "1.0.0"),
    "Synthetic skill",
    "Synthetic description.",
    ("Synthetic responsibility.",),
    (),
    "Synthetic skill instructions.",
)


def agent_assignment(section_type, model=MODEL, skills=()):
    return AgentAssignment(
        descriptor(section_type),
        ModelAssignment(section_type, model, PARAMETERS),
        skills,
        f"Synthetic base instructions for {section_type}.",
    )


ASSIGNMENTS = (
    agent_assignment("introduction", skills=(SKILL,)),
    agent_assignment("development"),
    agent_assignment("conclusion"),
)
CONCLUSION_SOURCES = ("introduction", "development")


def context_rule(consumer_id, sources=()):
    return ContextRule(consumer_id, FactAccess.ALL_FACTS, (), FactProjection.FIXED, sources)


EXECUTION_POLICY = OrchestrationPolicy(
    max_agent_executions=3,
    max_coordination_inferences=0,
    clarification_policy=ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS,
    failure_policy=FailurePropagationPolicy.FAIL_FAST,
    dependencies=(),
    ordering_constraints=(),
)
DETERMINISTIC = OrchestrationDescriptor(
    "orchestrator", "1", OrchestrationStrategy.DETERMINISTIC, None
)
ARCHITECTURE = ArchitectureConfiguration(
    configuration_id="multi-int",
    version="1",
    variant=ArchitectureVariant.SINGLE_MODEL_MULTI_AGENT,
    required_section_types=SECTION_TYPES,
    generation=None,
    agent_ids=SECTION_TYPES,
    agent_assignments=ASSIGNMENTS,
    skill_mode=SkillMode.ENABLED,
    orchestrator=DETERMINISTIC,
    execution_policy=EXECUTION_POLICY,
    context=ContextConfiguration(
        (
            context_rule("introduction"),
            context_rule("development"),
            context_rule("conclusion", CONCLUSION_SOURCES),
        )
    ),
)
BUDGET = BudgetConfiguration(
    configuration_id="equivalent-int",
    version="1",
    mode=BudgetComparisonMode.EQUIVALENT,
    matched_dimensions=(ResourceDimension.TOTAL_OUTPUT_TOKENS,),
    limits=ResourceLimits(None, None, OUTPUT_LIMIT),
    includes_coordination_inferences=True,
    includes_failed_inferences=True,
)
CATALOG = ModelCatalog(
    "catalog-int",
    "1",
    (ModelCatalogEntry("int", MODEL, True), ModelCatalogEntry("other", OTHER_MODEL, True)),
)
TEST_SPLIT = SyntheticDatasetReference("synthetic-cases", "1", DatasetSplit.TEST, True)
CONDITION = ExperimentCondition(
    condition_id="base",
    configuration_status=ConfigurationStatus.READY,
    architecture=ARCHITECTURE,
    budget=BUDGET,
    conversation=ConversationConditions(
        LANGUAGES, True, ClarificationLimits(1), ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS
    ),
    dataset=TEST_SPLIT,
    repetition=RepetitionPolicy((11,), 1, SeedApplication.NOT_APPLIED),
    compatibility=CompatibilityPolicy(UnsupportedParameterAction.FAIL, False, False),
    parameter_selection=None,
)
EXPERIMENT = ExperimentDefinition(
    "experiment-int",
    "1",
    "Synthetic integration experiment",
    ConfigurationStatus.READY,
    CATALOG,
    (CONDITION,),
    (),
)
AUTHORIZED = AuthorizedConfiguration.from_condition(CONDITION, CATALOG)
IDENTITY = ExecutionIdentity(RUN, CASE_ID, "experiment-int", "1", "base", TEST_SPLIT, 11, 0)

# --- 5. orchestration request derived from the authorized condition -----------------

CONTEXT_POLICY = ContextDistributionPolicy(
    (
        AgentContextConstraint("introduction", FACT_IDS, FactProjection.FIXED, ()),
        AgentContextConstraint("development", FACT_IDS, FactProjection.FIXED, ()),
        AgentContextConstraint("conclusion", FACT_IDS, FactProjection.FIXED, CONCLUSION_SOURCES),
    )
)


def orchestration_request(architecture=ARCHITECTURE, **changes):
    values = {
        "run_id": RUN,
        "orchestrator": architecture.orchestrator,
        "case_context": CASE,
        "conversation_state": CONVERSATION_STATE,
        "agent_assignments": architecture.agent_assignments,
        "context_policy": CONTEXT_POLICY,
        "execution_policy": architecture.execution_policy,
        "initial_plan": None,
        "required_section_types": architecture.required_section_types,
        "language": LANGUAGES.report_language,
    }
    return OrchestrationRequest(**(values | changes))


# --- 6. agent requests and simulated model evidence ---------------------------------


def step(section_type, previous_section_ids=()):
    return OrchestrationStep(f"step-{section_type}", section_type, FACT_IDS, previous_section_ids)


def agent_request(assignment, previous_sections=()):
    return AgentRequest(
        request_id=f"agent-request-{assignment.agent_id}",
        run_id=RUN,
        agent=assignment.agent,
        context=AgentContext(CASE_ID, REVISION, REPORT_TYPE, FACTS, previous_sections),
        model_assignment=assignment.model_assignment,
        skills=assignment.skills,
        language=LANGUAGES.report_language,
        instructions=assignment.instructions,
    )


def model_response(request_id, assignment, output_tokens=OUTPUT_TOKENS, **changes):
    """Simulated evidence of one inference; no model was executed."""
    parameters = assignment.parameters
    values = {
        "request_id": request_id,
        "requested_model": assignment.model,
        "outcome": InferenceOutcome.SUCCESS,
        "requested_parameters": parameters,
        "effective_model": assignment.model,
        "content": "Synthetic generated text.",
        "finish_reason": FinishReason.STOP,
        "parameter_outcomes": tuple(
            ParameterOutcome(
                name,
                ParameterStatus.UNCONFIRMED,
                parameters.value_of(name, provider_specific=specific),
                provider_specific=specific,
            )
            for name, specific in parameters.stated()
        ),
        "usage": InferenceUsage(output_tokens=TokenMeasurement(output_tokens, SOURCE, SCOPE)),
    }
    return ModelResponse(**(values | changes))


def section(section_type, source_fact_ids=("fact-location",)):
    return ReportSection(
        f"section-{section_type}", section_type, f"Synthetic {section_type}.", source_fact_ids
    )


def agent_result(request, responses=None, section_=None):
    responses = (
        (model_response(f"inference-{request.agent.agent_id}", request.model_assignment),)
        if responses is None
        else responses
    )
    produced = section(request.agent.section_type) if section_ is None else section_
    return AgentResult(
        request.request_id,
        request.agent.agent_id,
        request.agent.version,
        AgentOutcome.SUCCESS,
        produced,
        tuple(skill.reference for skill in request.skills),
        responses,
        None,
    )


def successful_executions():
    """Agent executions of the full plan, each with one simulated inference."""
    by_id = {item.agent_id: item for item in ASSIGNMENTS}
    executions = []
    produced = []
    for section_type in SECTION_TYPES:
        previous = tuple(produced) if section_type == "conclusion" else ()
        request = agent_request(by_id[section_type], previous)
        result = agent_result(request)
        executions.append(AgentExecutionRecord(f"step-{section_type}", request, result))
        produced.append(result.section)
    return tuple(executions)


def _previous_ids(record):
    return tuple(item.section_id for item in record.request.context.previous_sections)


def decisions_for(executions):
    execute = tuple(
        OrchestrationDecision(
            f"decision-{record.agent_id}",
            DecisionType.EXECUTE_AGENT,
            step(record.agent_id, _previous_ids(record)),
        )
        for record in executions
    )
    return execute + (OrchestrationDecision("decision-stop", DecisionType.STOP, reason="Done."),)


# --- 7. orchestration result ---------------------------------------------------------


def orchestration_result(executions=None, decisions=None, **changes):
    executions = successful_executions() if executions is None else executions
    values = {
        "run_id": RUN,
        "orchestrator_id": DETERMINISTIC.orchestrator_id,
        "orchestrator_version": DETERMINISTIC.version,
        "outcome": OrchestrationOutcome.SUCCESS,
        "decisions": decisions_for(executions) if decisions is None else decisions,
        "agent_executions": executions,
        "coordination_responses": (),
        # Open requests are reported even when generation proceeds without them.
        "clarification_requests": CONVERSATION_STATE.open_requests,
        "failures": (),
    }
    return OrchestrationResult(**(values | changes))


# --- 8. report structure -------------------------------------------------------------


def report(sections, status=ReportStatus.COMPLETE):
    return ReportDocument(
        "report-int-1",
        CASE_ID,
        REVISION,
        REPORT_TYPE,
        LANGUAGES.report_language,
        sections,
        SECTION_TYPES,
        status,
    )


# --- 9. execution trace --------------------------------------------------------------

SOFTWARE = SoftwareProvenance("0.0.0", "537fdcf")


def output_total(
    count, coverage=MeasurementCoverage.COMPLETE, calls=3, scope=SCOPE, calls_in_scope=3
):
    return TokenTotal(
        dimension=TokenDimension.OUTPUT,
        coverage=coverage,
        basis=TotalBasis.PER_CALL,
        roles=(ConsumerRole.REPORT_GENERATION, ConsumerRole.COORDINATION),
        includes_unsuccessful=True,
        count=count,
        calls_observed=calls,
        calls_in_scope=calls_in_scope,
        source=SOURCE,
        measurement_scope=scope,
    )


def evidence_of(result):
    """Trace evidence kept from an orchestration result, without generated content."""
    inferences = tuple(
        InferenceEvidence.from_response(
            response,
            run_id=RUN,
            consumer_id=record.agent_id,
            role=ConsumerRole.REPORT_GENERATION,
            model_alias="int",
        )
        for record in result.agent_executions
        for response in record.result.inference_responses
    )
    agents = tuple(AgentEvidence.from_execution(record) for record in result.agent_executions)
    contexts = tuple(
        ContextEvidence(
            run_id=RUN,
            context_id=f"context-{record.agent_id}",
            consumer_id=record.agent_id,
            case_id=record.request.context.case_id,
            context_revision=record.request.context.context_revision,
            fact_ids=tuple(fact.fact_id for fact in record.request.context.facts),
            previous_section_ids=tuple(
                s.section_id for s in record.request.context.previous_sections
            ),
            agent_request_id=record.request.request_id,
            conversation_id=CONVERSATION_ID,
        )
        for record in result.agent_executions
    )
    sections = tuple(
        SectionEvidence(
            RUN,
            record.result.section.section_id,
            record.result.section.section_type,
            tuple(r.request_id for r in record.result.inference_responses),
            record.request.request_id,
        )
        for record in result.agent_executions
        if record.result.section is not None
    )
    orchestration = OrchestrationEvidence(RUN, DETERMINISTIC, result.decisions, result.outcome)
    return inferences, agents, contexts, sections, orchestration


def execution_record(result=None, **changes):
    result = orchestration_result() if result is None else result
    inferences, agents, contexts, sections, orchestration = evidence_of(result)
    values = {
        "identity": IDENTITY,
        "configuration": AUTHORIZED,
        "software": SOFTWARE,
        "outcome": ExecutionOutcome.SUCCESS,
        "inferences": inferences,
        "agents": agents,
        "orchestration": orchestration,
        "contexts": contexts,
        "report_id": "report-int-1",
        "sections": sections,
    }
    values |= changes
    if "resources" not in values:
        values["resources"] = ResourceEvidence(
            MeasurementCoverage.COMPLETE,
            MeasurementCoverage.COMPLETE,
            (output_total(OUTPUT_TOKENS * len(inferences), calls=len(inferences)),),
        )
    return ExecutionRecord(**values)


def replace_fact(case, fact_id, **changes):
    return replace(
        case,
        facts=tuple(
            replace(fact, **changes) if fact.fact_id == fact_id else fact for fact in case.facts
        ),
    )


# --- 10. an unsuccessful run ---------------------------------------------------------

TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")


def failed_response(request_id, assignment):
    return model_response(
        request_id,
        assignment,
        outcome=InferenceOutcome.FAILED,
        content=None,
        finish_reason=None,
        parameter_outcomes=(),
        usage=InferenceUsage(),
        failure=TIMEOUT,
    )


def failing_executions():
    """The introduction succeeds; the development inference times out."""
    introduction = successful_executions()[0]
    request = agent_request(ASSIGNMENTS[1])
    response = failed_response("inference-development", request.model_assignment)
    failure = AgentFailure(
        AgentFailureCategory.MODEL_FAILURE,
        "Synthetic model failure.",
        inference_failure=TIMEOUT,
        inference_request_id=response.request_id,
    )
    result = AgentResult(
        request.request_id,
        "development",
        "1",
        AgentOutcome.FAILED,
        None,
        (),
        (response,),
        failure,
    )
    return introduction, AgentExecutionRecord("step-development", request, result)


def failed_orchestration_result():
    """Fail-fast stops the plan after the failed development step; one section is usable."""
    executions = failing_executions()
    failed = executions[1]
    orchestration_failure = OrchestrationFailure(
        OrchestrationFailureCategory.AGENT_FAILURE,
        "Synthetic agent failure.",
        step_id=failed.step_id,
        agent_id=failed.agent_id,
        agent_request_id=failed.request.request_id,
        agent_failure=failed.result.failure,
    )
    return orchestration_result(
        executions,
        decisions_for(executions)[:-1],
        outcome=OrchestrationOutcome.PARTIAL,
        failures=(orchestration_failure,),
    )


def failure_errors(result):
    """Structured errors of the failed run, linked from inference to orchestration."""
    failed = result.agent_executions[1]
    (response,) = failed.result.inference_responses
    (orchestration_failure,) = result.failures
    return (
        ExecutionError(
            "error-inference",
            RUN,
            ErrorOrigin.MODEL_INFERENCE,
            response.failure.category.value,
            "Synthetic inference failure.",
            OperationKind.INFERENCE,
            response.request_id,
            response.failure,
        ),
        ExecutionError(
            "error-agent",
            RUN,
            ErrorOrigin.AGENT_EXECUTION,
            failed.result.failure.category.value,
            "Synthetic agent failure.",
            OperationKind.AGENT_EXECUTION,
            failed.request.request_id,
            failed.result.failure,
            cause_ids=("error-inference",),
        ),
        ExecutionError(
            "error-orchestration",
            RUN,
            ErrorOrigin.ORCHESTRATION,
            orchestration_failure.category.value,
            "Synthetic orchestration failure.",
            OperationKind.ORCHESTRATION_DECISION,
            "decision-development",
            orchestration_failure,
            cause_ids=("error-agent",),
        ),
    )


def failed_execution_record(**changes):
    result = failed_orchestration_result()
    inferences, _, _, _, _ = evidence_of(result)
    values = {
        "outcome": ExecutionOutcome.PARTIAL,
        "errors": failure_errors(result),
        "report_id": None,
        "resources": ResourceEvidence(
            MeasurementCoverage.COMPLETE,
            MeasurementCoverage.COMPLETE,
            # The failed call reported no usage, so the per-call sum is only partial.
            (
                output_total(
                    OUTPUT_TOKENS,
                    MeasurementCoverage.PARTIAL,
                    calls=1,
                    calls_in_scope=len(inferences),
                ),
            ),
        ),
    }
    return execution_record(result, **(values | changes))
