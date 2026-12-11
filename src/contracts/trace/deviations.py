"""Structural differences between authorized conditions and evidence.

A deviation is reported, never rejected or repaired, and the configuration is
not changed to match. Finding none does not show compliance: missing evidence
cannot reveal a departure.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from ...domain import CaseContext
from ..agents import AgentOutcome
from ..configuration import FactAccess
from ..experiments import SeedApplication
from ..models import InferenceOutcome, ModelReference, ParameterStatus
from ..orchestration import (
    ClarificationPolicy,
    DependencyCondition,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationOutcome,
    OrchestrationPolicy,
    OrchestrationStrategy,
)
from ._validation import freeze_instances, require_instance, same
from .configuration import AuthorizedConfiguration
from .enums import BudgetCompliance, ConsumerRole, DeviationCode, MeasurementCoverage
from .record import ExecutionRecord

_Code = DeviationCode
_UNSUCCESSFUL = (AgentOutcome.PARTIAL, AgentOutcome.FAILED)


@dataclass(frozen=True)
class Deviation:
    """One difference and the identifier of what it concerns."""

    code: DeviationCode
    subject_id: str


def find_deviations(
    record: ExecutionRecord, case_contexts: Sequence[CaseContext] = ()
) -> tuple[Deviation, ...]:
    """List what the evidence shows to differ from the authorized configuration.

    Input processing and conversation inferences have no authorized assignment,
    so their consumer, model and parameters are not compared; this is not
    compliance, and ``unavailable_evidence`` names them. Observed differences
    between their requested and effective conditions are still reported.

    Fact authorization is by fact key, so it is checked only for contexts whose
    case snapshot is supplied. Presentation order of facts is not a deviation
    from a context rule. Without a configuration nothing can be compared.
    """
    require_instance(record, ExecutionRecord, "record")
    cases = freeze_instances(case_contexts, CaseContext, "case_contexts")
    configuration = record.configuration
    if configuration is None:
        return ()
    found = [
        *_inferences(record, configuration),
        *_agents(record, configuration),
        *_sections(record, configuration),
        *_orchestration(record, configuration),
        *_contexts(record, configuration, cases),
    ]
    conversation = configuration.conversation
    asked = record.resources.clarification_questions
    if conversation is not None and asked is not None:
        if asked > conversation.clarification_limits.max_questions:
            found.append(Deviation(_Code.CLARIFICATION_LIMIT_EXCEEDED, record.identity.run_id))
    found += [
        Deviation(_Code.BUDGET_EXCEEDED, item.dimension.value)
        for item in record.budget_assessments()
        if item.compliance is BudgetCompliance.EXCEEDED
    ]
    return tuple(dict.fromkeys(found))


def _different_model(requested: ModelReference, effective: ModelReference) -> bool:
    if (requested.provider_id, requested.model_id) != (effective.provider_id, effective.model_id):
        return True
    known = (requested.revision, effective.revision)
    return None not in known and known[0] != known[1]


def _expected_parameters(record, configuration, assignment, role):
    """The assigned parameters, with the experiment seed where the policy applies it."""
    repetition, seed = configuration.repetition, record.identity.experiment_seed
    if repetition is None or seed is None:
        return assignment.parameters
    application = repetition.seed_application
    applies = application is SeedApplication.ALL_MODEL_CONSUMERS or (
        application is SeedApplication.REPORT_GENERATION
        and role is ConsumerRole.REPORT_GENERATION
    )
    return replace(assignment.parameters, seed=seed) if applies else assignment.parameters


def _inferences(record: ExecutionRecord, configuration: AuthorizedConfiguration):
    orchestrator = configuration.architecture.orchestrator
    policy = configuration.architecture.execution_policy
    llm_based = (
        orchestrator is not None and orchestrator.strategy is OrchestrationStrategy.LLM_BASED
    )
    coordination = 0
    for item in record.inferences:
        key = item.inference_request_id
        if item.role is ConsumerRole.COORDINATION:
            coordination += 1
            if not llm_based:
                yield Deviation(_Code.UNAUTHORIZED_COORDINATION_INFERENCE, key)
        assignment = configuration.assignment_for(item.consumer_id)
        if assignment is None:
            if item.role in (ConsumerRole.REPORT_GENERATION, ConsumerRole.COORDINATION):
                yield Deviation(_Code.UNAUTHORIZED_CONSUMER, key)
        else:
            if item.requested_model != assignment.model:
                yield Deviation(_Code.REQUESTED_MODEL_DIFFERS, key)
            expected = _expected_parameters(record, configuration, assignment, item.role)
            if not same(item.requested_parameters, expected):
                yield Deviation(_Code.REQUESTED_PARAMETERS_DIFFER, key)
        if item.effective_model is not None and _different_model(
            item.requested_model, item.effective_model
        ):
            yield Deviation(_Code.EFFECTIVE_MODEL_DIFFERS, key)
        statuses = {outcome.status for outcome in item.parameter_outcomes}
        if ParameterStatus.ADJUSTED in statuses:
            yield Deviation(_Code.PARAMETER_ADJUSTED, key)
        if ParameterStatus.UNSUPPORTED in statuses:
            yield Deviation(_Code.PARAMETER_UNSUPPORTED, key)
    if llm_based and policy is not None and coordination > policy.max_coordination_inferences:
        yield Deviation(_Code.COORDINATION_LIMIT_EXCEEDED, record.identity.run_id)


def _agents(record: ExecutionRecord, configuration: AuthorizedConfiguration):
    architecture = configuration.architecture
    declared = {item.agent_id: item for item in architecture.agent_assignments}
    executed: set[str] = set()
    for item in record.agents:
        key = item.agent_request_id
        assignment = declared.get(item.agent_id)
        if item.agent_id not in architecture.agent_ids:
            yield Deviation(_Code.UNAUTHORIZED_AGENT, key)
        elif assignment is not None and not (
            item.agent_version == assignment.agent.version
            and same(item.assigned_model, assignment.model_assignment)
            and item.assigned_skills == tuple(s.reference for s in assignment.skills)
        ):
            yield Deviation(_Code.AGENT_CONFIGURATION_DIFFERS, key)
        if item.used_skills and set(item.used_skills) - set(item.assigned_skills):
            yield Deviation(_Code.UNASSIGNED_SKILL_USED, key)
        if item.agent_id in executed:
            yield Deviation(_Code.REPEATED_AGENT_EXECUTION, key)
        executed.add(item.agent_id)
    policy = architecture.execution_policy
    if policy is None:
        return
    if len(record.agents) > policy.max_agent_executions:
        yield Deviation(_Code.AGENT_EXECUTION_LIMIT_EXCEEDED, record.identity.run_id)
    first: dict[str, int] = {}
    for index, item in enumerate(record.agents):
        first.setdefault(item.agent_id, index)
    if any(
        order.before_agent_id in first
        and order.after_agent_id in first
        and first[order.after_agent_id] < first[order.before_agent_id]
        for order in policy.ordering_constraints
    ):
        yield Deviation(_Code.EXECUTION_ORDER_DIFFERS, record.identity.run_id)
    yield from _dependencies(record, policy)
    if policy.failure_policy is FailurePropagationPolicy.FAIL_FAST:
        yield from _fail_fast(record)


def _dependencies(record: ExecutionRecord, policy: OrchestrationPolicy):
    """Executions whose predecessor requirement the evidence shows to be unmet.

    Only executions recorded earlier count. A predecessor recorded nowhere is
    missing only when agent coverage is complete, and an earlier predecessor
    without an observed result is not shown to have failed.
    """
    complete = record.resources.agent_coverage is MeasurementCoverage.COMPLETE
    recorded = {item.agent_id for item in record.agents}
    for index, item in enumerate(record.agents):
        for dependency in policy.dependencies_of(item.agent_id):
            earlier = [
                other.outcome
                for other in record.agents[:index]
                if other.agent_id == dependency.predecessor_id
            ]
            if not earlier:
                unmet = complete or dependency.predecessor_id in recorded
            else:
                unmet = dependency.condition is DependencyCondition.SUCCEEDED and all(
                    outcome in _UNSUCCESSFUL for outcome in earlier
                )
            if unmet:
                yield Deviation(_Code.AGENT_DEPENDENCY_VIOLATED, item.agent_request_id)


def _fail_fast(record: ExecutionRecord):
    """Executions that followed an agent observed to be partial or failed."""
    stopped = False
    for item in record.agents:
        if stopped:
            yield Deviation(_Code.FAIL_FAST_VIOLATED, item.agent_request_id)
        stopped = stopped or item.outcome in _UNSUCCESSFUL


def _sections(record: ExecutionRecord, configuration: AuthorizedConfiguration):
    declared = {
        item.agent_id: item.agent.section_type
        for item in configuration.architecture.agent_assignments
    }
    for section in record.sections:
        if section.agent_request_id is None:
            continue
        expected = declared.get(record.agent(section.agent_request_id).agent_id)
        if expected is not None and section.section_type != expected:
            yield Deviation(_Code.SECTION_TYPE_DIFFERS, section.section_id)


def _orchestration(record: ExecutionRecord, configuration: AuthorizedConfiguration):
    orchestration = record.orchestration
    if orchestration is None:
        return
    if not same(orchestration.orchestrator, configuration.architecture.orchestrator):
        yield Deviation(_Code.ORCHESTRATOR_DIFFERS, orchestration.orchestrator.orchestrator_id)
    # Only this contradiction is shown: the trace does not time clarification requests.
    policy = configuration.architecture.execution_policy
    if (
        policy is not None
        and policy.clarification_policy is ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS
        and orchestration.outcome is OrchestrationOutcome.CLARIFICATION_REQUIRED
    ):
        yield Deviation(_Code.CLARIFICATION_POLICY_VIOLATED, record.identity.run_id)
    decided = [d.step_id for d in orchestration.decisions if d.step is not None]
    positions = [decided.index(a.step_id) for a in record.agents if a.step_id is not None]
    if positions != sorted(positions):
        yield Deviation(_Code.EXECUTION_ORDER_DIFFERS, record.identity.run_id)
    executed = {a.step_id for a in record.agents} - {None}
    for decision in orchestration.decisions:
        if decision.step_id in executed and decision.inference_request_id is not None:
            inference = record.inference(decision.inference_request_id)
            if inference.outcome is not InferenceOutcome.SUCCESS:
                yield Deviation(_Code.DECISION_ON_UNSUCCESSFUL_INFERENCE, decision.decision_id)


def _contexts(record, configuration, cases):
    declaration = configuration.architecture.context
    producers = {a.section_id: a.agent_id for a in record.agents if a.section_id is not None}
    steps = (
        {}
        if record.orchestration is None
        else {d.step_id: d.step for d in record.orchestration.decisions if d.step is not None}
    )
    snapshots = {(case.case_id, case.revision): case for case in cases}
    unavailable = set(record.unavailable_evidence())
    for item in record.contexts:
        key = item.context_id
        agent = None if item.agent_request_id is None else record.agent(item.agent_request_id)
        step = None if agent is None else steps.get(agent.step_id)
        if step is not None and (item.fact_ids, item.previous_section_ids) != (
            step.fact_ids,
            step.previous_section_ids,
        ):
            yield Deviation(_Code.CONTEXT_DIFFERS_FROM_DECISION, key)
        if declaration is None:
            continue
        rule = declaration.rule_for(item.consumer_id)
        if rule is None:
            if f"contexts.{key}.authorization" not in unavailable:
                yield Deviation(_Code.UNAUTHORIZED_CONSUMER, key)
            continue
        if any(
            producers[s] not in rule.previous_section_sources for s in item.previous_section_ids
        ):
            yield Deviation(_Code.UNAUTHORIZED_SECTION_SOURCE, key)
        case = snapshots.get((item.case_id, item.context_revision))
        if case is None:
            continue
        authorized = {
            fact.fact_id
            for fact in case.facts
            if rule.fact_access is FactAccess.ALL_FACTS or fact.key in rule.fact_keys
        }
        if set(item.fact_ids) - authorized:
            yield Deviation(_Code.UNAUTHORIZED_FACT, key)
        if rule.fact_projection is FactProjection.FIXED and authorized - set(item.fact_ids):
            yield Deviation(_Code.AUTHORIZED_FACT_MISSING, key)
