"""Conversation results."""

from dataclasses import dataclass

from ...domain import ConversationStage
from ._validation import require_identifier, require_instance
from .enums import ConversationOutcome, ConversationRole
from .failures import ConversationFailure
from .snapshot import ConversationSnapshot


@dataclass(frozen=True)
class ConversationResult:
    """What handling one conversation request produced.

    Outcome rules:

    - A failure is required for ``FAILED`` and not allowed otherwise.
    - ``CANCELLED`` if and only if the stage is ``CANCELLED``.
    - A ``FAILED`` stage requires the ``FAILED`` outcome. A ``FAILED`` outcome
      may keep a non-failed stage, for example when new input was not accepted.
    - ``AWAITING_INPUT``, ``CLARIFICATION_REQUIRED`` and
      ``READY_FOR_GENERATION`` require a non-terminal stage.
    - ``CLARIFICATION_REQUIRED``: clarification is not terminated and an open
      request either was already communicated or can still be, within the
      budget.

    ``READY_FOR_GENERATION`` states that a handoff is structurally available.
    It does not claim completeness or correctness, may keep open requests and
    never overrides the clarification policy of the orchestration request.

    Attributes:
        request_id: Identifier of the conversation request.
        outcome: Structural outcome.
        snapshot: The resulting interaction.
        failure: Failure, or ``None``.
    """

    request_id: str
    outcome: ConversationOutcome
    snapshot: ConversationSnapshot
    failure: ConversationFailure | None

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_instance(self.outcome, ConversationOutcome, "outcome")
        require_instance(self.snapshot, ConversationSnapshot, "snapshot")
        if self.failure is not None:
            require_instance(self.failure, ConversationFailure, "failure")
        if (self.failure is not None) != (self.outcome is ConversationOutcome.FAILED):
            raise ValueError("a failure is required for failed results and not allowed otherwise")
        self._check_stage()
        if self.outcome is ConversationOutcome.CLARIFICATION_REQUIRED:
            self._check_clarification_required()

    def _check_stage(self) -> None:
        state = self.snapshot.state
        cancelled = self.outcome is ConversationOutcome.CANCELLED
        if cancelled != (state.stage is ConversationStage.CANCELLED):
            raise ValueError("the cancelled outcome and the cancelled stage must agree")
        if cancelled or self.outcome is ConversationOutcome.FAILED:
            return
        if state.is_terminal:
            raise ValueError(
                f"{self.outcome.value} results require a non-terminal stage, not "
                f"{state.stage.value}"
            )

    def _check_clarification_required(self) -> None:
        progress = self.snapshot.clarification_progress
        if progress.termination_reason is not None:
            raise ValueError("clarification_required is not valid after clarification ended")
        open_ids = {r.request_id for r in self.snapshot.state.open_requests}
        communicated = {
            request_id
            for message in self.snapshot.history.messages
            if message.role is ConversationRole.ASSISTANT
            for request_id in message.clarification_request_ids
        }
        exhausted = progress.remaining_questions == 0
        if not open_ids or (exhausted and open_ids.isdisjoint(communicated)):
            raise ValueError("clarification_required needs an applicable open request")
