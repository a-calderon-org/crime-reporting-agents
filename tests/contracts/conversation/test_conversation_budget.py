"""Clarification budget, accounting and termination."""

import pytest
from synthetic_conversation import (
    LOCATION,
    TIME,
    answered_snapshot,
    asked_snapshot,
    assistant,
    clarification,
    snapshot,
    user,
)

from src.contracts.conversation import (
    ClarificationLimits,
    ClarificationProgress,
    ClarificationTerminationReason,
    validate_conversation_progression,
)
from src.domain import ClarificationStatus, InformationStatus

_REASON = ClarificationTerminationReason
_STATUS = ClarificationStatus


def progress(maximum, asked, reason=None):
    return ClarificationProgress(ClarificationLimits(maximum), asked, reason)


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), (1.0, TypeError), (None, TypeError), (-1, ValueError)],
)
def test_limits_are_explicit_non_negative_integers(value, error):
    with pytest.raises(error):
        ClarificationLimits(value)
    with pytest.raises(error):
        ClarificationProgress(ClarificationLimits(3), value, None)


def test_zero_questions_disables_clarification():
    assert progress(0, 0).remaining_questions == 0
    snapshot(max_questions=0, requests=(clarification(),))
    with pytest.raises(ValueError, match="exceeds max_questions"):
        asked_snapshot(max_questions=0)


def test_every_communicated_reference_consumes_one_unit():
    requests = (clarification(), clarification("clar-2"), clarification("clar-3"))
    messages = (assistant("m-1", ("clar-1", "clar-2")), assistant("m-2", ("clar-1",)))
    result = snapshot(messages=messages, requests=requests, max_questions=5)
    # "clar-3" was created but never communicated.
    assert result.clarification_progress.questions_asked == 3
    assert result.clarification_progress.remaining_questions == 2


def test_questions_are_not_inferred_from_text():
    result = snapshot(messages=(assistant(asks=(), content="Is this a question?"),))
    assert result.clarification_progress.questions_asked == 0


@pytest.mark.parametrize("asked", [0, 2])
def test_declared_count_must_match_the_history(asked):
    with pytest.raises(ValueError, match="history records 1"):
        asked_snapshot(asked=asked)


def test_answer_is_received_after_the_budget_is_exhausted():
    previous = asked_snapshot(max_questions=1)
    current = answered_snapshot(max_questions=1)
    validate_conversation_progression(previous, current)
    assert current.clarification_progress.remaining_questions == 0
    assert current.clarification_progress.termination_reason is None


@pytest.mark.parametrize(
    ("reason", "maximum", "asked"),
    [
        (_REASON.NO_CLARIFICATION_NEEDED, 3, 0),
        (_REASON.INFORMATION_RESOLVED, 3, 1),
        (_REASON.USER_UNABLE_TO_PROVIDE, 3, 1),
        (_REASON.LIMIT_REACHED, 1, 1),
        (_REASON.CLARIFICATION_DISABLED, 0, 0),
        (_REASON.CANCELLED, 3, 1),
    ],
)
def test_every_termination_reason(reason, maximum, asked):
    assert progress(maximum, asked, reason).termination_reason is reason


def test_all_termination_reasons_are_covered():
    assert len(ClarificationTerminationReason) == 6


@pytest.mark.parametrize(
    ("reason", "maximum", "asked"),
    [
        (_REASON.LIMIT_REACHED, 2, 1),
        (_REASON.LIMIT_REACHED, 0, 0),
        (_REASON.CLARIFICATION_DISABLED, 1, 0),
    ],
)
def test_invalid_termination_and_budget(reason, maximum, asked):
    with pytest.raises(ValueError):
        progress(maximum, asked, reason)


def test_termination_is_never_inferred():
    assert progress(1, 1).termination_reason is None


def test_terminated_process_has_no_open_request():
    with pytest.raises(ValueError, match="no open request"):
        asked_snapshot(reason=_REASON.CANCELLED)


@pytest.mark.parametrize("status", [_STATUS.UNRESOLVED, _STATUS.CANCELLED])
def test_unresolved_information_survives_termination(status):
    previous = asked_snapshot()
    current = asked_snapshot(
        requests=(clarification(status=status),), reason=_REASON.USER_UNABLE_TO_PROVIDE
    )
    validate_conversation_progression(previous, current)
    assert current.case_context.facts == (LOCATION, TIME)
    assert current.case_context.facts[1].status is InformationStatus.UNKNOWN
    assert current.history.messages == previous.history.messages


def test_unresolved_request_keeps_its_supplied_response():
    request = clarification(status=_STATUS.UNRESOLVED, response_artifact_ids=("audio-1",))
    result = answered_snapshot(
        requests=(request,), facts=(LOCATION, TIME), reason=_REASON.USER_UNABLE_TO_PROVIDE
    )
    assert result.state.clarification_requests == (request,)


def _terminated(reason, messages, requests):
    return snapshot(messages=messages, requests=requests, reason=reason)


def test_terminated_process_accumulates_no_further_question():
    closed = (clarification(status=_STATUS.UNRESOLVED),)
    messages = (user(), assistant())
    previous = _terminated(_REASON.USER_UNABLE_TO_PROVIDE, messages, closed)
    more = _terminated(
        _REASON.USER_UNABLE_TO_PROVIDE, (*messages, assistant("m-3")), closed
    )
    with pytest.raises(ValueError, match="further questions"):
        validate_conversation_progression(previous, more)
    for reason in (None, _REASON.CANCELLED):
        with pytest.raises(ValueError, match="must not change"):
            validate_conversation_progression(previous, _terminated(reason, messages, closed))
