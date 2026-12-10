"""Structural consistency between an agent request and its result."""

from dataclasses import fields

from ...domain import FrozenMap
from ..models import InferenceOutcome, InferenceParameters
from ._validation import require_instance
from .enums import AgentFailureCategory, AgentOutcome
from .requests import AgentRequest
from .results import AgentResult


def _same(left: object, right: object) -> bool:
    """Equality that keeps booleans distinct from numbers at any depth."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, FrozenMap) and isinstance(right, FrozenMap):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    return left == right


def validate_agent_result(request: AgentRequest, result: AgentResult) -> None:
    """Check that ``result`` is structurally consistent with ``request``.

    Only declared information is compared. Passing does not show that a skill
    was actually applied, that the narrative is faithful to its sources or free
    of invented content, or that every inference was reported. Differences
    between requested and effective model conditions are not rejected; they stay
    visible in the responses.

    Raises:
        TypeError: when an argument has the wrong type.
        ValueError: for the first inconsistency found.
    """
    require_instance(request, AgentRequest, "request")
    require_instance(result, AgentResult, "result")

    if result.request_id != request.request_id:
        raise ValueError("result.request_id does not match the request")
    if (result.agent_id, result.agent_version) != (request.agent.agent_id, request.agent.version):
        raise ValueError("result agent identity or version does not match the request")

    if result.section is not None:
        if result.section.section_type != request.agent.section_type:
            raise ValueError("section_type does not match the agent's section_type")
        assigned_facts = {fact.fact_id for fact in request.context.facts}
        for fact_id in result.section.source_fact_ids:
            if fact_id not in assigned_facts:
                raise ValueError(f"section cites the unassigned fact {fact_id!r}")

    _check_used_skills(request, result)
    _check_inference_records(request, result)
    _check_failure_attribution(request, result)


def _check_used_skills(request: AgentRequest, result: AgentResult) -> None:
    assigned = [skill.reference for skill in request.skills]
    for reference in result.used_skills:
        if reference not in assigned:
            raise ValueError(
                f"used skill {reference.skill_id!r} version {reference.version!r} "
                "was not assigned"
            )
    positions = [assigned.index(reference) for reference in result.used_skills]
    if positions != sorted(positions):
        raise ValueError("used_skills must preserve the assignment order")
    # Partial and failed results may report a subset.
    if result.outcome is AgentOutcome.SUCCESS and len(result.used_skills) != len(assigned):
        raise ValueError("success must report every assigned skill as used")


def _check_inference_records(request: AgentRequest, result: AgentResult) -> None:
    assignment = request.model_assignment
    for response in result.inference_responses:
        if response.requested_model != assignment.model:
            raise ValueError(
                f"inference {response.request_id!r} records a different requested model"
            )
        for item in fields(InferenceParameters):
            if not _same(
                getattr(response.requested_parameters, item.name),
                getattr(assignment.parameters, item.name),
            ):
                raise ValueError(
                    f"inference {response.request_id!r} records a different requested "
                    f"{item.name}"
                )


def _check_failure_attribution(request: AgentRequest, result: AgentResult) -> None:
    failure = result.failure
    if failure is None:
        return
    if failure.skill is not None:
        skill = next((s for s in request.skills if s.reference == failure.skill), None)
        if skill is None:
            raise ValueError("a skill failure must name an assigned skill and exact version")
        if failure.category is AgentFailureCategory.SKILL_INPUT_MISSING and not any(
            i.name == failure.missing_input and i.required for i in skill.inputs
        ):
            raise ValueError("missing_input must be a required input declared by the skill")
    if (
        failure.category is AgentFailureCategory.MODEL_FAILURE
        and failure.inference_request_id is not None
    ):
        response = next(
            (
                item
                for item in result.inference_responses
                if item.request_id == failure.inference_request_id
            ),
            None,
        )
        if response is None:
            raise ValueError("the failed inference response must be preserved in the result")
        if response.outcome is InferenceOutcome.SUCCESS:
            raise ValueError("a model failure cannot be attributed to a successful inference")
        if response.failure != failure.inference_failure:
            raise ValueError("inference_failure differs from the attributed response")
