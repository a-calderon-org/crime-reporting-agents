"""Messages, history and the cross-contract rules of one snapshot."""

from dataclasses import FrozenInstanceError, replace

import pytest
from synthetic_conversation import (
    ANSWER,
    LOCATION,
    STATEMENT,
    TRANSCRIPT,
    answered_snapshot,
    asked_snapshot,
    assistant,
    audio_artifact,
    clarification,
    notice,
    observation,
    snapshot,
    text_artifact,
    user,
)

from src.contracts.conversation import ConversationHistory, ConversationMessage, ConversationRole
from src.domain import (
    CaseFact,
    ClarificationStatus,
    InformationStatus,
    InputArtifact,
    InputKind,
)

_ROLE = ConversationRole
_STATUS = ClarificationStatus


def test_empty_and_populated_histories():
    assert snapshot().history.messages == ()
    messages = [user(), assistant(asks=()), notice()]
    history = ConversationHistory("conversation-1", "case-1", messages)
    messages.clear()
    assert [m.role for m in history.messages] == list(ConversationRole)
    with pytest.raises(FrozenInstanceError):
        history.messages = ()


def test_user_message_references_every_input_kind():
    artifacts = (
        STATEMENT,
        audio_artifact(),
        InputArtifact("form-1", InputKind.FORM, "synthetic-officer", content={"flag": False}),
        InputArtifact(
            "document-1",
            InputKind.DOCUMENT,
            "synthetic-officer",
            content_reference="synthetic://document",
        ),
    )
    identifiers = tuple(a.artifact_id for a in artifacts)
    result = snapshot(messages=(user(artifacts=identifiers),), artifacts=artifacts)
    assert result.history.messages[0].artifact_ids == identifiers


def test_message_text_is_verbatim():
    assert assistant(content="  Texto.\n").content == "  Texto.\n"


@pytest.mark.parametrize(
    ("role", "content", "artifacts", "requests"),
    [
        (_ROLE.USER, "copied text", ("artifact-1",), ()),
        (_ROLE.USER, None, (), ()),
        (_ROLE.USER, None, ("artifact-1", "artifact-1"), ()),
        (_ROLE.ASSISTANT, " ", (), ()),
        (_ROLE.ASSISTANT, "Text.", ("artifact-1",), ()),
        (_ROLE.ASSISTANT, "Text.", (), ("clar-1", "clar-1")),
        (_ROLE.SYSTEM, "", (), ()),
        (_ROLE.SYSTEM, "Text.", ("artifact-1",), ()),
        (_ROLE.SYSTEM, "Text.", (), ("clar-1",)),
    ],
)
def test_role_and_content_inconsistencies(role, content, artifacts, requests):
    with pytest.raises(ValueError):
        ConversationMessage("m-1", role, content, artifacts, requests)


def test_assistant_requires_text():
    with pytest.raises(TypeError):
        ConversationMessage("m-1", _ROLE.ASSISTANT, None, (), ())


def test_duplicate_message_identifiers_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        ConversationHistory("conversation-1", "case-1", (user(), assistant("m-1")))


def test_valid_question_and_answer_attribution():
    assert asked_snapshot().clarification_progress.questions_asked == 1
    assert answered_snapshot().state.clarification_requests[0].response_artifact_ids == (
        "transcript-1",
    )


@pytest.mark.parametrize(
    ("part", "changes", "message"),
    [
        ("history", {"case_id": "case-2"}, "one case"),
        ("history", {"conversation_id": "conversation-2"}, "different conversations"),
        ("state", {"context_revision": 2}, "context_revision"),
        ("state", {"collected_artifact_ids": ("missing-1",)}, "not in the case context"),
    ],
)
def test_identity_revision_and_collection_must_agree(part, changes, message):
    base = snapshot()
    with pytest.raises(ValueError, match=message):
        replace(base, **{part: replace(getattr(base, part), **changes)})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"messages": (user(artifacts=("missing-1",)),)}, "original collected"),
        ({"messages": (user(),), "collected": ()}, "original collected"),
        (
            {
                "messages": (user(artifacts=("transcript-1",)),),
                "artifacts": (STATEMENT, ANSWER, TRANSCRIPT),
            },
            "original collected",
        ),
        ({"requests": (clarification(target_fact_ids=("fact-9",)),)}, "unknown fact"),
        (
            {"requests": (clarification(response_artifact_ids=("missing-1",)),)},
            "unknown artifact",
        ),
        ({"messages": (assistant(asks=("clar-9",)),)}, "unknown clarification"),
        ({"artifacts": (text_artifact(language="fr"),)}, "not an accepted input language"),
    ],
)
def test_unresolvable_or_inadmissible_references(changes, message):
    with pytest.raises(ValueError, match=message):
        snapshot(**changes)


def test_answer_before_the_question_is_rejected():
    messages = (user("m-3", ("audio-1",), ("clar-1",)), assistant(), user())
    with pytest.raises(ValueError, match="before it was communicated"):
        answered_snapshot(messages=messages)


@pytest.mark.parametrize(
    ("responses", "message"),
    [
        # The answer is recorded nowhere.
        ((), "records no response"),
        # An existing artifact that was not the answer.
        (("artifact-1",), "records no response"),
        # The right answer plus an artifact nobody supplied in answer to it.
        (("audio-1", "artifact-1"), "no user message supplied"),
        # A derivative that mixes the answer with another source.
        (("audio-1", "mixed-1"), "no user message supplied"),
    ],
)
def test_response_attribution_must_agree(responses, message):
    mixed = text_artifact("mixed-1", derived_from=("audio-1", "artifact-1"))
    request = clarification(status=_STATUS.UNRESOLVED, response_artifact_ids=responses)
    with pytest.raises(ValueError, match=message):
        answered_snapshot(artifacts=(STATEMENT, ANSWER, TRANSCRIPT, mixed), requests=(request,))


def test_response_without_a_linked_user_message_is_rejected():
    request = clarification(status=_STATUS.RESOLVED, response_artifact_ids=("artifact-1",))
    with pytest.raises(ValueError, match="no user message supplied"):
        asked_snapshot(requests=(request,))


def test_closed_requests_stay_represented():
    with pytest.raises(ValueError, match="unknown clarification"):
        answered_snapshot(requests=())


def test_contradictory_and_unknown_facts_need_no_resolution():
    contradictory = CaseFact(
        "fact-2",
        "synthetic_time",
        InformationStatus.CONTRADICTORY,
        (observation("obs-2", "early"), observation("obs-3", "late")),
    )
    result = snapshot(facts=(LOCATION, contradictory), reason=None)
    assert len(result.case_context.facts[1].observations) == 2
    assert snapshot().case_context.facts[1].status is InformationStatus.UNKNOWN
