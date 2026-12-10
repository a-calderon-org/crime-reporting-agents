"""Structural consistency across snapshots and between request and result.

Both operations only compare supplied objects. They produce no snapshot,
consolidate no fact, detect no contradiction and correct nothing.
"""

from ._validation import require_instance, same
from .enums import ConversationOutcome, ConversationRole
from .requests import ConversationRequest
from .results import ConversationResult
from .snapshot import ConversationSnapshot


def validate_conversation_progression(
    previous: ConversationSnapshot,
    current: ConversationSnapshot,
) -> None:
    """Check that ``current`` extends ``previous`` without rewriting the past.

    "Unchanged" means equal content and equal types at any depth. A terminal
    stage is kept. Changes from non-terminal stages, and request status and fact
    status changes, are not constrained beyond the rules of each snapshot: this
    is not a state machine.

    Raises:
        TypeError: when an argument has the wrong type.
        ValueError: for the first inconsistency found.
    """
    require_instance(previous, ConversationSnapshot, "previous")
    require_instance(current, ConversationSnapshot, "current")

    if current.history.conversation_id != previous.history.conversation_id:
        raise ValueError("the conversation identity must not change")
    if current.case_context.case_id != previous.case_context.case_id:
        raise ValueError("the case identity must not change")
    if current.case_context.report_type != previous.case_context.report_type:
        raise ValueError("the report type must not change")
    if previous.state.is_terminal and current.state.stage is not previous.state.stage:
        raise ValueError("a terminal conversation stage must not change")
    if not same(current.language_policy, previous.language_policy):
        raise ValueError("the language policy must not change")
    if not same(current.clarification_progress.limits, previous.clarification_progress.limits):
        raise ValueError("the clarification limits must not change")

    # An unchanged prefix also keeps the clarification usage from decreasing,
    # because each snapshot's count equals the references of its own history.
    messages = previous.history.messages
    if not same(current.history.messages[: len(messages)], messages):
        raise ValueError("previous messages must remain an unchanged prefix of the history")

    _check_case_context(previous, current)
    _check_clarification_requests(previous, current)
    _check_termination(previous, current)


def validate_conversation_result(
    request: ConversationRequest,
    result: ConversationResult,
) -> None:
    """Check that ``result`` is structurally consistent with ``request``.

    The result snapshot must be a progression of the current one. Unless the
    outcome is ``FAILED``, the submitted messages are appended in order before
    any response and the submitted artifacts are collected. A failed result may
    leave input unaccepted; the request then remains the record of what was
    submitted. No result may replace submitted input or add user messages or
    original artifacts the request did not supply.

    Raises:
        TypeError: when an argument has the wrong type.
        ValueError: for the first inconsistency found.
    """
    require_instance(request, ConversationRequest, "request")
    require_instance(result, ConversationResult, "result")
    if result.request_id != request.request_id:
        raise ValueError("result.request_id does not match the request")

    previous, current = request.current_snapshot, result.snapshot
    validate_conversation_progression(previous, current)
    appended = current.history.messages[len(previous.history.messages) :]
    _check_messages(request, appended)
    _check_artifacts(request, current)
    if result.outcome is not ConversationOutcome.FAILED:
        _check_inputs_accepted(request, current, appended)


def _check_case_context(previous: ConversationSnapshot, current: ConversationSnapshot) -> None:
    before, after = previous.case_context, current.case_context
    if after.revision < before.revision:
        raise ValueError("the context revision must not move backward")

    artifacts = {a.artifact_id: a for a in after.artifacts}
    for artifact in before.artifacts:
        if not same(artifacts.get(artifact.artifact_id), artifact):
            raise ValueError(f"artifact {artifact.artifact_id!r} was removed or modified")
    lost = set(previous.state.collected_artifact_ids) - set(current.state.collected_artifact_ids)
    if lost:
        raise ValueError(f"collected artifact references disappeared: {sorted(lost)}")

    facts = {f.fact_id: f for f in after.facts}
    for fact in before.facts:
        successor = facts.get(fact.fact_id)
        if successor is None or successor.key != fact.key:
            raise ValueError(f"fact {fact.fact_id!r} was removed or changed its key")
        observations = {o.observation_id: o for o in successor.observations}
        for observation in fact.observations:
            if not same(observations.get(observation.observation_id), observation):
                raise ValueError(
                    f"observation {observation.observation_id!r} of fact {fact.fact_id!r} was "
                    "removed or modified"
                )

    changed = not same(after.artifacts, before.artifacts) or not same(after.facts, before.facts)
    if changed and after.revision == before.revision:
        raise ValueError("changed case context content requires a greater revision")


def _check_clarification_requests(
    previous: ConversationSnapshot, current: ConversationSnapshot
) -> None:
    requests = {r.request_id: r for r in current.state.clarification_requests}
    for request in previous.state.clarification_requests:
        successor = requests.get(request.request_id)
        name = f"clarification request {request.request_id!r}"
        if successor is None:
            raise ValueError(f"{name} disappeared")
        if (successor.question, successor.target_fact_ids) != (
            request.question,
            request.target_fact_ids,
        ):
            raise ValueError(f"{name} changed its question or targets")
        if not set(request.response_artifact_ids) <= set(successor.response_artifact_ids):
            raise ValueError(f"{name} lost a recorded response artifact")


def _check_termination(previous: ConversationSnapshot, current: ConversationSnapshot) -> None:
    before, after = previous.clarification_progress, current.clarification_progress
    if before.termination_reason is None:
        return
    if after.termination_reason is not before.termination_reason:
        raise ValueError("a declared clarification termination must not change")
    if after.questions_asked != before.questions_asked:
        raise ValueError("a terminated clarification process must not ask further questions")


def _check_messages(request: ConversationRequest, appended: tuple) -> None:
    submitted = {m.message_id: m for m in request.new_messages}
    for message in appended:
        original = submitted.get(message.message_id)
        if original is not None and not same(message, original):
            raise ValueError(f"submitted message {message.message_id!r} was replaced")
    added = [m.message_id for m in appended if m.role is ConversationRole.USER]
    if any(message_id not in submitted for message_id in added):
        raise ValueError("the result adds a user message that the request did not supply")
    if added != [message_id for message_id in submitted if message_id in added]:
        raise ValueError("submitted messages must keep their supplied order")


def _check_artifacts(request: ConversationRequest, current: ConversationSnapshot) -> None:
    submitted = {a.artifact_id: a for a in request.new_artifacts}
    existing = {a.artifact_id for a in request.current_snapshot.case_context.artifacts}
    for artifact in current.case_context.artifacts:
        if artifact.artifact_id in existing:
            continue
        original = submitted.get(artifact.artifact_id)
        if original is not None:
            if not same(artifact, original):
                raise ValueError(f"submitted artifact {artifact.artifact_id!r} was replaced")
        elif not artifact.derived_from:
            raise ValueError(
                f"the result adds the original artifact {artifact.artifact_id!r}, which the "
                "request did not supply"
            )


def _check_inputs_accepted(
    request: ConversationRequest, current: ConversationSnapshot, appended: tuple
) -> None:
    if not same(appended[: len(request.new_messages)], request.new_messages):
        raise ValueError("submitted messages must be appended in order before any response")
    present = {a.artifact_id for a in current.case_context.artifacts}
    collected = set(current.state.collected_artifact_ids)
    for artifact in request.new_artifacts:
        if artifact.artifact_id not in present or artifact.artifact_id not in collected:
            raise ValueError(f"submitted artifact {artifact.artifact_id!r} was not collected")
