"""Conversation state: where an interaction stands, without its history."""

from dataclasses import dataclass

from ._validation import (
    freeze_identifiers,
    freeze_instances,
    require_identifier,
    require_instance,
    require_revision,
    require_unique,
)
from .clarification import ClarificationRequest
from .enums import ConversationStage

TERMINAL_STAGES = frozenset(
    {ConversationStage.COMPLETED, ConversationStage.FAILED, ConversationStage.CANCELLED}
)


@dataclass(frozen=True)
class ConversationState:
    """Immutable representation of the current interaction state.

    It holds references, not content: no conversation history and no copy of
    the :class:`~src.domain.case.CaseContext`. Stage transitions, scheduling,
    clarification limits and cancellation behavior are not modeled here, and a
    request's status is never inferred from the stage.

    Attributes:
        conversation_id: Stable, externally assigned identifier.
        case_id: Case the interaction belongs to.
        context_revision: Revision of the associated case snapshot.
        stage: Current stage.
        collected_artifact_ids: References to the input collected so far.
        clarification_requests: Requests of this case with unique identifiers.
            Terminal stages (``COMPLETED``, ``FAILED``, ``CANCELLED``) must not
            contain open requests.
    """

    conversation_id: str
    case_id: str
    context_revision: int
    stage: ConversationStage
    collected_artifact_ids: tuple[str, ...] = ()
    clarification_requests: tuple[ClarificationRequest, ...] = ()

    def __post_init__(self) -> None:
        require_identifier(self.conversation_id, "conversation_id")
        require_identifier(self.case_id, "case_id")
        require_revision(self.context_revision, "context_revision")
        require_instance(self.stage, ConversationStage, "stage")
        artifacts = freeze_identifiers(self.collected_artifact_ids, "collected_artifact_ids")
        requests = freeze_instances(
            self.clarification_requests, ClarificationRequest, "clarification_requests"
        )

        require_unique([r.request_id for r in requests], "clarification request identifiers")
        for request in requests:
            if request.case_id != self.case_id:
                raise ValueError(
                    f"clarification request {request.request_id!r} belongs to case "
                    f"{request.case_id!r}, not {self.case_id!r}"
                )
        if self.stage in TERMINAL_STAGES and any(r.is_open for r in requests):
            raise ValueError(f"{self.stage.name} states must not contain open clarification requests")

        object.__setattr__(self, "collected_artifact_ids", artifacts)
        object.__setattr__(self, "clarification_requests", requests)

    @property
    def open_requests(self) -> tuple[ClarificationRequest, ...]:
        """Clarification requests that are still open."""
        return tuple(r for r in self.clarification_requests if r.is_open)

    @property
    def is_terminal(self) -> bool:
        """Whether the stage is ``COMPLETED``, ``FAILED`` or ``CANCELLED``."""
        return self.stage in TERMINAL_STAGES
