"""Structural consistency between an orchestration request and its result."""

from ..agents import AgentOutcome
from ._validation import require_instance, same
from .enums import (
    ClarificationPolicy,
    DependencyCondition,
    FailurePropagationPolicy,
    OrchestrationFailureCategory,
    OrchestrationOutcome,
    OrchestrationStrategy,
)
from .executions import AgentExecutionRecord
from .planning import OrchestrationStep
from .requests import OrchestrationRequest, check_fact_selection, check_orderings
from .results import OrchestrationResult


def validate_orchestration_result(
    request: OrchestrationRequest,
    result: OrchestrationResult,
) -> None:
    """Check that ``result`` is structurally consistent with ``request``.

    Only declared information is compared, with booleans kept distinct from
    numbers at any depth. Differences between requested and effective inference
    conditions are not rejected; they stay visible in the responses. Passing
    does not show that every call was recorded, that coordination decisions
    were semantically appropriate, or that narrative is faithful to its sources.
    It is not evaluation and corrects nothing.

    Raises:
        TypeError: when an argument has the wrong type.
        ValueError: for the first inconsistency found.
    """
    require_instance(request, OrchestrationRequest, "request")
    require_instance(result, OrchestrationResult, "result")

    _check_identity(request, result)
    _check_clarification(request, result)
    _check_steps(request, result)
    for index, record in enumerate(result.agent_executions):
        _check_execution(request, result, index, record)
    check_orderings(request.execution_policy, [r.agent_id for r in result.agent_executions])
    _check_failure_propagation(request, result)
    _check_coordination(request, result)
    _check_failures(request, result)
    _check_success(request, result)


def _check_identity(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    if result.run_id != request.run_id:
        raise ValueError("result.run_id does not match the request")
    descriptor = request.orchestrator
    if (result.orchestrator_id, result.orchestrator_version) != (
        descriptor.orchestrator_id,
        descriptor.version,
    ):
        raise ValueError("result orchestrator identity or version does not match the request")


def _check_clarification(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    state = request.conversation_state
    outstanding = () if state is None else state.open_requests
    if not same(result.clarification_requests, outstanding):
        raise ValueError(
            "clarification_requests must be exactly the open requests of the conversation state"
        )
    waits = request.execution_policy.clarification_policy is (
        ClarificationPolicy.WAIT_FOR_CLARIFICATION
    )
    required = result.outcome is OrchestrationOutcome.CLARIFICATION_REQUIRED
    if required and not waits:
        raise ValueError("clarification_required is only valid under wait_for_clarification")
    if waits and outstanding and not required:
        raise ValueError(
            "open clarification requests block generation under wait_for_clarification"
        )


def _check_steps(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    steps = [d.step for d in result.execute_decisions if d.step is not None]
    if len(result.agent_executions) > request.execution_policy.max_agent_executions:
        raise ValueError("agent executions exceed max_agent_executions")
    plan = request.initial_plan
    if plan is not None:
        if len(steps) > len(plan.steps) or not same(tuple(steps), plan.steps[: len(steps)]):
            raise ValueError("execution decisions must follow a prefix of the fixed plan")
        # Decisions may form a prefix while executions skip a step; check executions too.
        executed = [(r.step_id, r.agent_id) for r in result.agent_executions]
        planned = [(s.step_id, s.agent_id) for s in plan.steps[: len(executed)]]
        if len(executed) > len(plan.steps) or executed != planned:
            raise ValueError("agent executions must follow a prefix of the fixed plan")
    for step in steps:
        _check_step(request, step)


def _check_step(request: OrchestrationRequest, step: OrchestrationStep) -> None:
    if request.assignment_for(step.agent_id) is None:
        raise ValueError(f"step {step.step_id!r} selects the unassigned agent {step.agent_id!r}")
    constraint = request.context_policy.constraint_for(step.agent_id)
    assert constraint is not None
    check_fact_selection(constraint, step.fact_ids)
    if step.previous_section_ids and not constraint.previous_section_sources:
        raise ValueError(f"step {step.step_id!r} supplies unauthorized previous sections")


def _check_execution(
    request: OrchestrationRequest,
    result: OrchestrationResult,
    index: int,
    record: AgentExecutionRecord,
) -> None:
    name = f"execution {record.step_id!r}"
    assignment = request.assignment_for(record.agent_id)
    if assignment is None:
        raise ValueError(f"{name} runs the unassigned agent {record.agent_id!r}")
    agent_request = record.request
    for label, given, assigned in (
        ("agent descriptor", agent_request.agent, assignment.agent),
        ("model assignment", agent_request.model_assignment, assignment.model_assignment),
        ("skills", agent_request.skills, assignment.skills),
    ):
        if not same(given, assigned):
            raise ValueError(f"{name} changes the assigned {label}")
    if agent_request.instructions != assignment.instructions:
        raise ValueError(f"{name} changes the base instructions")
    if agent_request.language != request.language:
        raise ValueError(f"{name} uses another output language")

    case = request.case_context
    context = agent_request.context
    if (context.case_id, context.context_revision, context.report_type) != (
        case.case_id,
        case.revision,
        case.report_type,
    ):
        raise ValueError(f"{name} uses another case, context revision or report type")
    originals = {fact.fact_id: fact for fact in case.facts}
    for fact in context.facts:
        original = originals.get(fact.fact_id)
        if original is None or not same(fact, original):
            raise ValueError(f"{name} receives a substituted or modified fact {fact.fact_id!r}")

    constraint = request.context_policy.constraint_for(record.agent_id)
    assert constraint is not None
    producers = {
        r.result.section.section_id: r.agent_id
        for r in result.agent_executions[:index]
        if r.result.section is not None
    }
    for section in context.previous_sections:
        if producers.get(section.section_id) not in constraint.previous_section_sources:
            raise ValueError(
                f"{name} receives section {section.section_id!r} from an unauthorized source"
            )

    earlier = {r.agent_id: r.result.outcome for r in result.agent_executions[:index]}
    for dependency in request.execution_policy.dependencies_of(record.agent_id):
        outcome = earlier.get(dependency.predecessor_id)
        if outcome is None:
            raise ValueError(f"{name} runs before its predecessor {dependency.predecessor_id!r}")
        requires_success = dependency.condition is DependencyCondition.SUCCEEDED
        if requires_success and outcome is not AgentOutcome.SUCCESS:
            raise ValueError(
                f"{name} requires the successful predecessor {dependency.predecessor_id!r}"
            )


def _check_failure_propagation(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    if request.execution_policy.failure_policy is not FailurePropagationPolicy.FAIL_FAST:
        return
    for record in result.agent_executions[:-1]:
        if record.result.outcome is not AgentOutcome.SUCCESS:
            raise ValueError(
                f"fail_fast permits no execution after {record.step_id!r} "
                f"({record.result.outcome.value})"
            )


def _check_coordination(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    descriptor = request.orchestrator
    if descriptor.strategy is OrchestrationStrategy.DETERMINISTIC:
        if result.coordination_responses or any(
            d.inference_request_id is not None for d in result.decisions
        ):
            raise ValueError("deterministic orchestration has no coordination inference evidence")
        return
    if len(result.coordination_responses) > request.execution_policy.max_coordination_inferences:
        raise ValueError("coordination inferences exceed max_coordination_inferences")
    assignment = descriptor.model_assignment
    assert assignment is not None
    for response in result.coordination_responses:
        if not same(response.requested_model, assignment.model):
            raise ValueError(
                f"coordination inference {response.request_id!r} records another requested model"
            )
        if not same(response.requested_parameters, assignment.parameters):
            raise ValueError(
                f"coordination inference {response.request_id!r} records other requested parameters"
            )
    executed = {r.step_id for r in result.agent_executions}
    for decision in result.execute_decisions:
        if decision.step_id in executed and decision.inference_request_id is None:
            raise ValueError(
                f"executed LLM-based decision {decision.decision_id!r} has no coordination evidence"
            )


def _check_failures(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    steps: dict[str, OrchestrationStep] = {
        d.step.step_id: d.step for d in result.execute_decisions if d.step is not None
    }
    if request.initial_plan is not None:
        for step in request.initial_plan.steps:
            steps.setdefault(step.step_id, step)
    for failure in result.failures:
        if failure.step_id is not None:
            step = steps.get(failure.step_id)
            if step is None:
                raise ValueError(f"failure names the unknown step {failure.step_id!r}")
            if failure.agent_id is not None and failure.agent_id != step.agent_id:
                raise ValueError("failure agent_id does not match its step")
        if failure.agent_id is not None:
            assignment = request.assignment_for(failure.agent_id)
            if assignment is None:
                raise ValueError(f"failure names the unassigned agent {failure.agent_id!r}")
            if failure.category is OrchestrationFailureCategory.SKILL_LOOKUP_FAILURE and not any(
                same(skill.reference, failure.skill) for skill in assignment.skills
            ):
                raise ValueError("a skill lookup failure must name an assigned skill and version")


def _check_success(request: OrchestrationRequest, result: OrchestrationResult) -> None:
    if result.outcome is not OrchestrationOutcome.SUCCESS:
        return
    produced = {section.section_type for section in result.sections}
    missing = [t for t in request.required_section_types if t not in produced]
    if missing:
        raise ValueError(f"success lacks the required section types {missing}")
    plan = request.initial_plan
    if plan is not None and len(result.agent_executions) != len(plan.steps):
        raise ValueError("success requires the fixed plan to be completed")
