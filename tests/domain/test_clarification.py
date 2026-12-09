"""Contract tests for ClarificationRequest (synthetic data only)."""

import dataclasses

import pytest

from src.domain import ClarificationRequest, ClarificationStatus


def request(status=ClarificationStatus.OPEN, **overrides):
    fields = dict(
        request_id="clar-1",
        case_id="case-1",
        target_fact_ids=["fact-1"],
        question="What color was the vehicle?",
        status=status,
    )
    fields.update(overrides)
    return ClarificationRequest(**fields)


def test_open_request_is_open_and_has_no_resolution():
    open_request = request()
    assert open_request.status is ClarificationStatus.OPEN
    assert open_request.is_open
    assert open_request.response_artifact_ids == ()
    assert open_request.resolution_note is None


def test_resolved_request_references_the_supplied_answer():
    resolved = request(
        ClarificationStatus.RESOLVED, response_artifact_ids=["art-9"], resolution_note="Answered by the officer."
    )
    assert resolved.response_artifact_ids == ("art-9",)
    assert resolved.resolution_note == "Answered by the officer."
    assert not resolved.is_open


def test_resolved_request_requires_a_response_reference():
    with pytest.raises(ValueError):
        request(ClarificationStatus.RESOLVED)
    with pytest.raises(ValueError):
        request(ClarificationStatus.RESOLVED, resolution_note="No reference given.")


@pytest.mark.parametrize("status", [ClarificationStatus.UNRESOLVED, ClarificationStatus.CANCELLED])
def test_unresolved_and_cancelled_do_not_require_a_response(status):
    closed = request(status, resolution_note="Ended without an answer.")
    assert closed.status is status
    assert not closed.is_open


def test_unresolved_remains_distinct_from_cancelled():
    unresolved = request(ClarificationStatus.UNRESOLVED)
    cancelled = request(ClarificationStatus.CANCELLED)
    assert unresolved.status is not cancelled.status
    assert unresolved != cancelled


def test_open_request_must_not_carry_a_resolution_note():
    with pytest.raises(ValueError):
        request(ClarificationStatus.OPEN, resolution_note="Premature note.")


def test_all_four_statuses_are_representable():
    built = {
        ClarificationStatus.OPEN: request(),
        ClarificationStatus.RESOLVED: request(ClarificationStatus.RESOLVED, response_artifact_ids=["art-1"]),
        ClarificationStatus.UNRESOLVED: request(ClarificationStatus.UNRESOLVED),
        ClarificationStatus.CANCELLED: request(ClarificationStatus.CANCELLED),
    }
    assert set(built) == set(ClarificationStatus)
    assert all(r.status is status for status, r in built.items())


def test_status_is_required_and_never_coerced():
    with pytest.raises(TypeError):
        request(status="open")


def test_request_requires_at_least_one_target_fact():
    with pytest.raises(ValueError):
        request(target_fact_ids=[])


def test_target_references_must_be_unique_identifiers():
    with pytest.raises(ValueError):
        request(target_fact_ids=["fact-1", "fact-1"])
    with pytest.raises(ValueError):
        request(target_fact_ids=[""])
    with pytest.raises(TypeError):
        request(target_fact_ids="fact-1")


def test_multiple_targets_keep_their_order():
    assert request(target_fact_ids=["fact-2", "fact-1"]).target_fact_ids == ("fact-2", "fact-1")


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_question_must_not_be_empty(question):
    with pytest.raises(ValueError):
        request(question=question)


def test_question_is_preserved_verbatim():
    assert request(question="  Where exactly?  ").question == "  Where exactly?  "


def test_response_references_must_be_unique_identifiers():
    with pytest.raises(ValueError):
        request(ClarificationStatus.RESOLVED, response_artifact_ids=["art-1", "art-1"])


def test_identifiers_must_not_be_blank():
    with pytest.raises(ValueError):
        request(request_id="")
    with pytest.raises(ValueError):
        request(case_id=" ")


def test_request_is_immutable_and_copies_its_inputs():
    targets = ["fact-1"]
    responses = ["art-1"]
    built = request(ClarificationStatus.RESOLVED, target_fact_ids=targets, response_artifact_ids=responses)
    targets.append("fact-2")
    responses.append("art-2")
    assert built.target_fact_ids == ("fact-1",)
    assert built.response_artifact_ids == ("art-1",)
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.status = ClarificationStatus.OPEN  # type: ignore[misc]


def test_closing_a_request_requires_a_new_instance_and_keeps_the_original():
    original = request()
    closed = dataclasses.replace(
        original, status=ClarificationStatus.RESOLVED, response_artifact_ids=("art-1",)
    )
    assert original.status is ClarificationStatus.OPEN
    assert closed.target_fact_ids == original.target_fact_ids
    assert closed.question == original.question
