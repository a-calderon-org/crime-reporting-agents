"""Contract tests for ConversationState (synthetic data only)."""

import dataclasses

import pytest

from src.domain import (
    TERMINAL_STAGES,
    ClarificationRequest,
    ClarificationStatus,
    ConversationStage,
    ConversationState,
)

TERMINAL = [ConversationStage.COMPLETED, ConversationStage.FAILED, ConversationStage.CANCELLED]
NON_TERMINAL = [stage for stage in ConversationStage if stage not in TERMINAL]


def clarification(request_id="clar-1", status=ClarificationStatus.OPEN, case_id="case-1"):
    responses = ["art-9"] if status is ClarificationStatus.RESOLVED else []
    return ClarificationRequest(
        request_id, case_id, ["fact-1"], "Synthetic question?", status, response_artifact_ids=responses
    )


def state(stage=ConversationStage.COLLECTING_INPUT, requests=(), **overrides):
    fields = dict(
        conversation_id="conv-1",
        case_id="case-1",
        context_revision=1,
        stage=stage,
        collected_artifact_ids=["art-1"],
        clarification_requests=list(requests),
    )
    fields.update(overrides)
    return ConversationState(**fields)


def test_every_stage_is_representable():
    assert {state(stage).stage for stage in ConversationStage} == set(ConversationStage)
    assert {s.value for s in ConversationStage} == {
        "collecting_input", "consolidating_context", "clarifying", "generating_sections",
        "assembling_report", "completed", "failed", "cancelled",
    }


def test_state_holds_references_not_content():
    built = state()
    assert built.collected_artifact_ids == ("art-1",)
    assert built.context_revision == 1
    assert not hasattr(built, "history")
    assert not hasattr(built, "case_context")


def test_open_requests_are_distinguishable_from_closed_requests():
    open_request = clarification("clar-open")
    closed = [
        clarification("clar-resolved", ClarificationStatus.RESOLVED),
        clarification("clar-unresolved", ClarificationStatus.UNRESOLVED),
        clarification("clar-cancelled", ClarificationStatus.CANCELLED),
    ]
    built = state(ConversationStage.CLARIFYING, [open_request, *closed])
    assert built.open_requests == (open_request,)
    assert len(built.clarification_requests) == 4


def test_request_status_is_not_inferred_from_the_stage():
    open_request = clarification()
    for stage in NON_TERMINAL:
        assert state(stage, [open_request]).clarification_requests[0].status is ClarificationStatus.OPEN
    closed = clarification(status=ClarificationStatus.UNRESOLVED)
    assert state(ConversationStage.CLARIFYING, [closed]).open_requests == ()


def test_clarifying_stage_does_not_require_open_requests():
    assert state(ConversationStage.CLARIFYING).open_requests == ()


@pytest.mark.parametrize("stage", TERMINAL)
def test_terminal_states_reject_open_requests(stage):
    with pytest.raises(ValueError):
        state(stage, [clarification()])
    with pytest.raises(ValueError):
        state(stage, [clarification("clar-a", ClarificationStatus.CANCELLED), clarification("clar-b")])


@pytest.mark.parametrize("stage", TERMINAL)
def test_terminal_states_accept_closed_requests(stage):
    closed = [
        clarification("clar-1", ClarificationStatus.RESOLVED),
        clarification("clar-2", ClarificationStatus.UNRESOLVED),
        clarification("clar-3", ClarificationStatus.CANCELLED),
    ]
    built = state(stage, closed)
    assert built.is_terminal
    assert built.open_requests == ()


def test_terminal_classification_matches_the_published_set():
    assert TERMINAL_STAGES == frozenset(TERMINAL)
    assert not any(state(stage).is_terminal for stage in NON_TERMINAL)


def test_requests_must_belong_to_the_associated_case():
    with pytest.raises(ValueError):
        state(requests=[clarification(case_id="case-other")])


def test_duplicate_request_identifiers_are_rejected():
    with pytest.raises(ValueError):
        state(requests=[clarification("clar-1"), clarification("clar-1", ClarificationStatus.CANCELLED)])


def test_duplicate_collected_artifacts_are_rejected():
    with pytest.raises(ValueError):
        state(collected_artifact_ids=["art-1", "art-1"])


def test_collected_artifacts_keep_their_order_and_may_be_empty():
    assert state(collected_artifact_ids=["art-2", "art-1"]).collected_artifact_ids == ("art-2", "art-1")
    assert state(collected_artifact_ids=[]).collected_artifact_ids == ()


def test_stage_is_required_and_never_coerced():
    with pytest.raises(TypeError):
        state(stage="clarifying")


def test_context_revision_must_be_a_non_negative_integer():
    with pytest.raises(ValueError):
        state(context_revision=-1)
    for bad in (True, 1.5, "1"):
        with pytest.raises(TypeError):
            state(context_revision=bad)


def test_identifiers_must_not_be_blank():
    with pytest.raises(ValueError):
        state(conversation_id="")
    with pytest.raises(ValueError):
        state(case_id="  ")


def test_requests_must_be_clarification_requests():
    with pytest.raises(TypeError):
        state(requests=["clar-1"])


def test_state_is_immutable_and_copies_its_inputs():
    artifacts = ["art-1"]
    requests = [clarification()]
    built = state(collected_artifact_ids=artifacts, requests=requests)
    artifacts.append("art-2")
    requests.clear()
    assert built.collected_artifact_ids == ("art-1",)
    assert len(built.clarification_requests) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        built.stage = ConversationStage.COMPLETED  # type: ignore[misc]
    with pytest.raises(AttributeError):
        built.clarification_requests.append(clarification("clar-2"))  # type: ignore[attr-defined]


def test_no_transition_enforcement_is_modeled():
    # Any stage can be constructed directly; transitions belong to later work.
    assert state(ConversationStage.COMPLETED).stage is ConversationStage.COMPLETED
    assert state(ConversationStage.ASSEMBLING_REPORT).stage is ConversationStage.ASSEMBLING_REPORT
