"""Conversation requests, results, their validation and the handoff boundary."""

import pytest
from synthetic_conversation import (
    ANSWER,
    STATEMENT,
    TRANSCRIPT,
    answered_snapshot,
    asked_snapshot,
    assistant,
    audio_artifact,
    clarification,
    notice,
    snapshot,
    text_artifact,
    user,
)

from src.contracts.agents import AgentDescriptor
from src.contracts.conversation import (
    ClarificationTerminationReason,
    ConversationFailure,
    ConversationFailureCategory,
    ConversationHandler,
    ConversationOutcome,
    ConversationRequest,
    ConversationResult,
    validate_conversation_result,
)
from src.contracts.inputs import InputProcessingFailure, InputProcessingFailureCategory
from src.contracts.models import InferenceParameters, ModelAssignment, ModelReference
from src.contracts.orchestration import (
    AgentAssignment,
    AgentContextConstraint,
    ClarificationPolicy,
    ContextDistributionPolicy,
    FactProjection,
    FailurePropagationPolicy,
    OrchestrationDescriptor,
    OrchestrationOutcome,
    OrchestrationPolicy,
    OrchestrationRequest,
    OrchestrationResult,
    OrchestrationStrategy,
    validate_orchestration_result,
)
from src.domain import ClarificationStatus, ConversationStage

_OUTCOME = ConversationOutcome
_STAGE = ConversationStage
_STATUS = ClarificationStatus

FAILURE = ConversationFailure(
    ConversationFailureCategory.INPUT_PROCESSING_FAILURE,
    "Synthetic: input was not accepted.",
    InputProcessingFailure(InputProcessingFailureCategory.UNSUPPORTED_INPUT, "Synthetic."),
)
REPLY = user("m-3", ("audio-1",), ("clar-1",))


def exchange(**changes):
    """The user answering the open question."""
    values = {
        "request_id": "turn-1",
        "current_snapshot": asked_snapshot(),
        "new_messages": (REPLY,),
        "new_artifacts": (ANSWER,),
    }
    return ConversationRequest(**(values | changes))


def result(outcome=_OUTCOME.READY_FOR_GENERATION, state=None, failure=None, request_id="turn-1"):
    return ConversationResult(request_id, outcome, state or answered_snapshot(), failure)


def test_initial_interaction_and_existing_information_step():
    first = ConversationRequest("turn-0", snapshot(artifacts=(), facts=()), (), ())
    assert first.current_snapshot.history.messages == ()
    exchange(new_messages=(), new_artifacts=())


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"new_messages": (REPLY, REPLY)}, "duplicate"),
        ({"new_artifacts": (ANSWER, ANSWER)}, "duplicate"),
        ({"new_messages": (user("m-1", ("audio-1",)),)}, "reuses the identifier"),
        ({"new_artifacts": (ANSWER, STATEMENT)}, "reuses the identifier"),
        ({"new_messages": (user("m-3", ("artifact-1",)),)}, "not among new_artifacts"),
        ({"new_messages": (assistant("m-3", ()),)}, "user messages only"),
        ({"new_artifacts": (ANSWER, TRANSCRIPT)}, "must be original"),
        ({"new_artifacts": (audio_artifact(language="fr"),)}, "accepted input"),
        ({"new_messages": (user("m-3", ("audio-1",), ("clar-9",)),)}, "not communicated"),
    ],
)
def test_invalid_requests(changes, message):
    with pytest.raises(ValueError, match=message):
        exchange(**changes)


def test_answer_to_an_uncommunicated_request_is_rejected():
    current = snapshot(messages=(user(),), requests=(clarification(),))
    with pytest.raises(ValueError, match="not communicated"):
        exchange(current_snapshot=current)


def test_ready_result_preserves_the_submission():
    validate_conversation_result(exchange(), result())


def test_request_identity_must_match():
    with pytest.raises(ValueError, match="request_id"):
        validate_conversation_result(exchange(), result(request_id="turn-2"))


def test_failed_acceptance_keeps_the_previous_snapshot():
    failed = result(_OUTCOME.FAILED, asked_snapshot(), FAILURE)
    request = exchange()
    validate_conversation_result(request, failed)
    assert request.new_artifacts == (ANSWER,)
    assert ANSWER not in failed.snapshot.case_context.artifacts


def test_unsuccessful_acceptance_cannot_be_reported_as_handled():
    with pytest.raises(ValueError, match="appended in order"):
        validate_conversation_result(
            exchange(), result(_OUTCOME.AWAITING_INPUT, asked_snapshot())
        )


def test_accepted_artifacts_must_be_collected():
    request = exchange(new_artifacts=(ANSWER, text_artifact("artifact-2")))
    with pytest.raises(ValueError, match="was not collected"):
        validate_conversation_result(request, result())


def _with_messages(*messages, **changes):
    return answered_snapshot(messages=(user(), assistant(), *messages), **changes)


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (_with_messages(user("m-3", ("audio-1", "artifact-1"), ("clar-1",))), "was replaced"),
        (_with_messages(REPLY, user("m-4", ("audio-1",))), "did not supply"),
        (
            answered_snapshot(
                artifacts=(STATEMENT, ANSWER, TRANSCRIPT, text_artifact("artifact-9"))
            ),
            "did not supply",
        ),
        (
            answered_snapshot(
                artifacts=(STATEMENT, audio_artifact(language="es"), TRANSCRIPT)
            ),
            "was replaced",
        ),
    ],
)
@pytest.mark.parametrize("outcome", [_OUTCOME.READY_FOR_GENERATION, _OUTCOME.FAILED])
def test_inputs_are_never_replaced_or_fabricated(state, message, outcome):
    failure = FAILURE if outcome is _OUTCOME.FAILED else None
    with pytest.raises(ValueError, match=message):
        validate_conversation_result(exchange(), result(outcome, state, failure))


def test_only_a_failed_result_may_place_a_response_before_the_submission():
    state = _with_messages(notice(), REPLY)
    validate_conversation_result(exchange(), result(_OUTCOME.FAILED, state, FAILURE))
    with pytest.raises(ValueError, match="before any response"):
        validate_conversation_result(exchange(), result(state=state))


def test_submitted_messages_keep_their_order():
    second = user("m-4", ("artifact-2",))
    extra = text_artifact("artifact-2")
    request = exchange(new_messages=(REPLY, second), new_artifacts=(ANSWER, extra))
    state = _with_messages(second, REPLY, artifacts=(STATEMENT, ANSWER, TRANSCRIPT, extra))
    with pytest.raises(ValueError, match="supplied order"):
        validate_conversation_result(request, result(state=state))


def test_result_must_progress_from_the_current_snapshot():
    with pytest.raises(ValueError, match="clarification limits"):
        validate_conversation_result(
            exchange(), result(state=answered_snapshot(max_questions=9))
        )


@pytest.mark.parametrize(
    ("outcome", "state", "failure"),
    [
        (_OUTCOME.AWAITING_INPUT, snapshot(), None),
        (_OUTCOME.CLARIFICATION_REQUIRED, asked_snapshot(), None),
        # Waiting for an answer after the budget is exhausted.
        (_OUTCOME.CLARIFICATION_REQUIRED, asked_snapshot(max_questions=1), None),
        # Not yet communicated, but the budget still allows it.
        (_OUTCOME.CLARIFICATION_REQUIRED, snapshot(requests=(clarification(),)), None),
        (_OUTCOME.READY_FOR_GENERATION, asked_snapshot(), None),
        (_OUTCOME.FAILED, snapshot(stage=_STAGE.FAILED), FAILURE),
        (_OUTCOME.FAILED, snapshot(), FAILURE),
        (_OUTCOME.CANCELLED, snapshot(stage=_STAGE.CANCELLED), None),
    ],
)
def test_valid_outcomes(outcome, state, failure):
    assert result(outcome, state, failure).outcome is outcome


@pytest.mark.parametrize(
    ("outcome", "state", "failure"),
    [
        (_OUTCOME.AWAITING_INPUT, snapshot(), FAILURE),
        (_OUTCOME.FAILED, snapshot(), None),
        (_OUTCOME.CANCELLED, snapshot(), None),
        (_OUTCOME.CANCELLED, snapshot(stage=_STAGE.CANCELLED), FAILURE),
        (_OUTCOME.FAILED, snapshot(stage=_STAGE.CANCELLED), FAILURE),
        (_OUTCOME.AWAITING_INPUT, snapshot(stage=_STAGE.FAILED), None),
        (_OUTCOME.READY_FOR_GENERATION, snapshot(stage=_STAGE.COMPLETED), None),
        (_OUTCOME.CLARIFICATION_REQUIRED, snapshot(), None),
        (
            _OUTCOME.CLARIFICATION_REQUIRED,
            snapshot(max_questions=0, requests=(clarification(),)),
            None,
        ),
        (
            _OUTCOME.CLARIFICATION_REQUIRED,
            asked_snapshot(
                requests=(clarification(status=_STATUS.UNRESOLVED),),
                reason=ClarificationTerminationReason.USER_UNABLE_TO_PROVIDE,
            ),
            None,
        ),
    ],
)
def test_invalid_outcomes(outcome, state, failure):
    with pytest.raises(ValueError):
        result(outcome, state, failure)


def test_input_failure_belongs_to_its_category():
    with pytest.raises(ValueError, match="not allowed"):
        ConversationFailure(
            ConversationFailureCategory.HANDLING_FAILURE, "Synthetic.", FAILURE.input_failure
        )


def test_handler_protocol_is_structural():
    class StandIn:
        """Test-only stand-in returning a prebuilt result; it handles nothing."""

        def handle(self, request):
            return result()

    handler: ConversationHandler = StandIn()
    request = exchange()
    validate_conversation_result(request, handler.handle(request))


def _orchestration_request(state, clarification_policy):
    agent = AgentDescriptor("agent_a", "Agent A", "1.0.0", ("Synthetic.",), "section_a")
    return OrchestrationRequest(
        run_id="run-1",
        orchestrator=OrchestrationDescriptor(
            "orchestrator", "1.0.0", OrchestrationStrategy.DETERMINISTIC, None
        ),
        case_context=state.case_context,
        conversation_state=state.state,
        agent_assignments=(
            AgentAssignment(
                agent,
                ModelAssignment(
                    "agent_a", ModelReference("synthetic", "model-a"), InferenceParameters()
                ),
                (),
                "Synthetic instructions.",
            ),
        ),
        context_policy=ContextDistributionPolicy(
            (AgentContextConstraint("agent_a", ("fact-1",), FactProjection.FIXED, ()),)
        ),
        execution_policy=OrchestrationPolicy(
            1, 0, clarification_policy, FailurePropagationPolicy.FAIL_FAST, (), ()
        ),
        initial_plan=None,
        required_section_types=("section_a",),
        language=state.language_policy.report_language,
    )


def test_snapshot_supplies_the_unchanged_orchestration_request():
    ready = result(state=asked_snapshot()).snapshot
    request = _orchestration_request(ready, ClarificationPolicy.PROCEED_WITH_UNRESOLVED_FACTS)
    assert request.case_context is ready.case_context
    assert request.conversation_state is ready.state
    assert request.language == "en" != ready.language_policy.conversation_language


def test_ready_does_not_bypass_wait_for_clarification():
    ready = result(state=asked_snapshot()).snapshot
    request = _orchestration_request(ready, ClarificationPolicy.WAIT_FOR_CLARIFICATION)

    def outcome(kind):
        return OrchestrationResult(
            "run-1", "orchestrator", "1.0.0", kind, (), (), (), ready.state.open_requests, ()
        )

    validate_orchestration_result(
        request, outcome(OrchestrationOutcome.CLARIFICATION_REQUIRED)
    )
    with pytest.raises(ValueError):
        validate_orchestration_result(request, outcome(OrchestrationOutcome.SUCCESS))
