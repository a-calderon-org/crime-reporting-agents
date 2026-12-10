"""Progression across immutable snapshots."""

from dataclasses import replace

import pytest
from synthetic_conversation import (
    LOCATION,
    STATEMENT,
    TIME,
    answered_snapshot,
    asked_snapshot,
    assistant,
    clarification,
    observation,
    snapshot,
    text_artifact,
    user,
)

from src.contracts.conversation import validate_conversation_progression
from src.contracts.inputs import LanguagePolicy
from src.domain import (
    CaseFact,
    ClarificationStatus,
    ConversationStage,
    InformationStatus,
    InputArtifact,
    InputKind,
)

_STAGE = ConversationStage
_STATUS = ClarificationStatus


def test_valid_progression_through_question_and_answer():
    first = snapshot(messages=(user(),))
    second = asked_snapshot()
    third = answered_snapshot()
    validate_conversation_progression(first, second)
    validate_conversation_progression(second, third)
    validate_conversation_progression(third, third)


def test_conversation_only_changes_keep_the_revision():
    validate_conversation_progression(snapshot(), snapshot(messages=(user(),)))


def test_additional_observation_may_change_status_and_keeps_the_earlier_one():
    contradictory = replace(
        LOCATION,
        status=InformationStatus.CONTRADICTORY,
        observations=(observation(), observation("obs-9", "Another place")),
    )
    validate_conversation_progression(
        snapshot(), snapshot(facts=(contradictory, TIME), revision=2)
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_STAGE.COMPLETED, _STAGE.COLLECTING_INPUT),
        (_STAGE.FAILED, _STAGE.COLLECTING_INPUT),
        (_STAGE.CANCELLED, _STAGE.COLLECTING_INPUT),
        (_STAGE.COMPLETED, _STAGE.FAILED),
        (_STAGE.COMPLETED, _STAGE.CANCELLED),
        (_STAGE.FAILED, _STAGE.COMPLETED),
        (_STAGE.FAILED, _STAGE.CANCELLED),
        (_STAGE.CANCELLED, _STAGE.COMPLETED),
        (_STAGE.CANCELLED, _STAGE.FAILED),
    ],
)
def test_terminal_stage_cannot_change(before, after):
    with pytest.raises(ValueError, match="terminal conversation stage"):
        validate_conversation_progression(snapshot(stage=before), snapshot(stage=after))


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_STAGE.COMPLETED, _STAGE.COMPLETED),
        (_STAGE.FAILED, _STAGE.FAILED),
        (_STAGE.CANCELLED, _STAGE.CANCELLED),
        (_STAGE.COLLECTING_INPUT, _STAGE.COMPLETED),
        (_STAGE.COLLECTING_INPUT, _STAGE.FAILED),
        (_STAGE.COLLECTING_INPUT, _STAGE.CANCELLED),
        (_STAGE.GENERATING_SECTIONS, _STAGE.COLLECTING_INPUT),
    ],
)
def test_other_stage_progressions_remain_valid(before, after):
    # The appended message shows that a kept terminal stage freezes nothing else.
    validate_conversation_progression(
        snapshot(stage=before), snapshot(stage=after, messages=(user(),))
    )


def _location(**changes):
    return (replace(LOCATION, **changes), TIME)


@pytest.mark.parametrize(
    ("previous", "current", "message"),
    [
        (
            snapshot(messages=(user(),)),
            snapshot(),
            "unchanged prefix",
        ),
        (
            snapshot(messages=(assistant(asks=(), content="One."),)),
            snapshot(messages=(assistant(asks=(), content="Two."),)),
            "unchanged prefix",
        ),
        (
            snapshot(),
            snapshot(artifacts=(text_artifact(content="Rewritten."),), revision=2),
            "removed or modified",
        ),
        (snapshot(), snapshot(collected=()), "references disappeared"),
        (snapshot(), snapshot(facts=(LOCATION,), revision=2), "removed or changed its key"),
        (
            snapshot(),
            snapshot(facts=_location(key="other_key"), revision=2),
            "removed or changed its key",
        ),
        (
            snapshot(),
            snapshot(
                facts=_location(observations=(observation("obs-9"),)),
                revision=2,
            ),
            "observation 'obs-1'",
        ),
        (snapshot(revision=2), snapshot(revision=1), "move backward"),
        (
            snapshot(),
            snapshot(artifacts=(STATEMENT, text_artifact("artifact-2"))),
            "greater revision",
        ),
        (
            snapshot(),
            snapshot(facts=(LOCATION, replace(TIME, status=InformationStatus.NOT_APPLICABLE))),
            "greater revision",
        ),
        (
            snapshot(),
            snapshot(policy=LanguagePolicy(("es", "en"), "es", "es")),
            "language policy",
        ),
        (snapshot(), snapshot(max_questions=4), "clarification limits"),
        (
            snapshot(requests=(clarification(),)),
            snapshot(),
            "disappeared",
        ),
        (
            snapshot(requests=(clarification(),)),
            snapshot(requests=(clarification(question="¿Otra?"),)),
            "question or targets",
        ),
        (
            snapshot(requests=(clarification(),)),
            snapshot(requests=(clarification(target_fact_ids=("fact-1",)),)),
            "question or targets",
        ),
        (
            answered_snapshot(),
            answered_snapshot(
                requests=(
                    clarification(status=_STATUS.RESOLVED, response_artifact_ids=("audio-1",)),
                )
            ),
            "lost a recorded response",
        ),
    ],
)
def test_rewriting_the_past_is_rejected(previous, current, message):
    with pytest.raises(ValueError, match=message):
        validate_conversation_progression(previous, current)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"flag": True}, {"flag": 1}),
        ({"nested": [0]}, {"nested": [False]}),
        ({"nested": {"n": 1}}, {"nested": {"n": 1.0}}),
    ],
)
def test_comparisons_are_type_sensitive_at_any_depth(before, after):
    def with_value(value, revision):
        fact = replace(LOCATION, observations=(observation(value=value),))
        return snapshot(facts=(fact, TIME), revision=revision)

    with pytest.raises(ValueError, match="removed or modified"):
        validate_conversation_progression(with_value(before, 1), with_value(after, 2))


def test_form_artifact_type_change_is_a_modification():
    def with_form(value, revision):
        form = InputArtifact("form-1", InputKind.FORM, "synthetic", content={"flag": value})
        return snapshot(artifacts=(STATEMENT, form), revision=revision)

    with pytest.raises(ValueError, match="removed or modified"):
        validate_conversation_progression(with_form(True, 1), with_form(1, 2))


@pytest.mark.parametrize(
    "changes",
    [{"conversation_id": "conversation-2"}, {"case_id": "case-2"}, {"report_type": "other"}],
)
def test_identity_and_report_type_are_stable(changes):
    previous = snapshot()
    conversation = changes.get("conversation_id", "conversation-1")
    case = changes.get("case_id", "case-1")
    current = replace(
        previous,
        history=replace(previous.history, conversation_id=conversation, case_id=case),
        state=replace(previous.state, conversation_id=conversation, case_id=case),
        case_context=replace(
            previous.case_context,
            case_id=case,
            report_type=changes.get("report_type", "synthetic_report"),
        ),
    )
    with pytest.raises(ValueError, match="must not change"):
        validate_conversation_progression(previous, current)


def test_contradictory_information_survives_progression():
    fact = CaseFact(
        "fact-2",
        "synthetic_time",
        InformationStatus.CONTRADICTORY,
        (observation("obs-2", "early"), observation("obs-3", "late")),
    )
    facts = (LOCATION, fact)
    previous = snapshot(facts=facts)
    current = snapshot(facts=facts, messages=(user(),))
    validate_conversation_progression(previous, current)
    assert current.case_context.facts[1].status is InformationStatus.CONTRADICTORY
