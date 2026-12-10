"""Contract tests for agent results (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.agents import AgentOutcome
from src.contracts.models import FinishReason
from src.contracts.skills import SkillReference
from synthetic_agents import (
    INCOMPLETE,
    REFERENCES,
    failed_response,
    failed_result,
    response,
    result,
    section,
)


def test_outcomes_have_stable_values():
    assert [item.value for item in AgentOutcome] == ["success", "partial", "failed"]


def test_a_successful_result():
    item = result()
    assert item.section.content == "Synthetic narrative."
    assert item.used_skills == REFERENCES
    assert item.failure is None


@pytest.mark.parametrize("reason", [FinishReason.STOP, FinishReason.UNKNOWN])
def test_success_accepts_complete_or_unreported_finish(reason):
    item = result(inference_responses=(response(finish_reason=reason),))
    # An unreported finish reason is kept as such, never turned into "stop".
    assert item.inference_responses[0].finish_reason is reason


@pytest.mark.parametrize("reason", [FinishReason.LENGTH, FinishReason.CONTENT_FILTER])
def test_cut_or_filtered_output_is_not_success_but_can_be_partial(reason):
    responses = (response(finish_reason=reason),)
    with pytest.raises(ValueError, match=reason.value):
        result(inference_responses=responses)
    partial = result(
        outcome=AgentOutcome.PARTIAL, inference_responses=responses, failure=INCOMPLETE
    )
    assert partial.inference_responses[0].finish_reason is reason


def test_success_cannot_conceal_an_unsuccessful_inference():
    with pytest.raises(ValueError, match="unsuccessful"):
        result(inference_responses=(response(), failed_response()))


@pytest.mark.parametrize(
    "earlier",
    [
        failed_response(),
        response("inference-0", finish_reason=FinishReason.LENGTH),
        response("inference-0", finish_reason=FinishReason.CONTENT_FILTER),
    ],
)
def test_a_later_successful_inference_does_not_erase_an_earlier_one(earlier):
    with pytest.raises(ValueError):
        result(inference_responses=(earlier, response()))


@pytest.mark.parametrize(
    ("outcome", "failure"),
    [(AgentOutcome.SUCCESS, None), (AgentOutcome.PARTIAL, INCOMPLETE)],
)
@pytest.mark.parametrize("responses", [(), (failed_response(),)])
def test_a_usable_section_requires_a_successful_inference(outcome, failure, responses):
    with pytest.raises(ValueError, match="inference"):
        result(outcome=outcome, failure=failure, inference_responses=responses)


@pytest.mark.parametrize("responses", [(), (failed_response(),), (response(),)])
def test_failed_results_need_no_particular_inference_evidence(responses):
    item = failed_result(inference_responses=responses)
    assert item.inference_responses == responses and item.section is None


def test_partial_and_failed_results_keep_the_inference_evidence_in_order():
    responses = (response(), failed_response())
    partial = result(
        outcome=AgentOutcome.PARTIAL, inference_responses=responses, failure=INCOMPLETE
    )
    failed = failed_result(inference_responses=responses)
    assert partial.inference_responses == responses
    assert failed.inference_responses == responses
    assert failed.section is None


@pytest.mark.parametrize(
    "changes",
    [
        {"section": None},
        {"section": section(content="  \n")},
        {"failure": INCOMPLETE},
        {"outcome": AgentOutcome.PARTIAL},
        {"outcome": AgentOutcome.PARTIAL, "failure": INCOMPLETE, "section": None},
        {"outcome": AgentOutcome.PARTIAL, "failure": INCOMPLETE, "section": section(content="")},
        {"outcome": AgentOutcome.FAILED, "failure": INCOMPLETE},
        {"outcome": AgentOutcome.FAILED, "section": None},
        {"inference_responses": (response("same"), response("same"))},
        {"used_skills": (SkillReference("a", "1"), SkillReference("a", "2"))},
    ],
)
def test_invalid_results(changes):
    with pytest.raises(ValueError):
        result(**changes)


@pytest.mark.parametrize(
    "changes",
    [
        {"outcome": "success"},
        {"section": "text"},
        {"used_skills": ("skill_one",)},
        {"inference_responses": ("text",)},
        {"failure": "boom"},
        {"agent_version": 1},
    ],
)
def test_wrong_types_are_rejected(changes):
    with pytest.raises(TypeError):
        result(**changes)


def test_results_are_immutable_and_copy_their_collections():
    used, responses = list(REFERENCES), [response()]
    item = result(used_skills=used, inference_responses=responses)
    used.clear()
    responses.clear()
    assert item.used_skills == REFERENCES and len(item.inference_responses) == 1
    with pytest.raises(FrozenInstanceError):
        item.section = None
    hash(item)
