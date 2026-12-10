"""Evidence of the context actually supplied to a consumer."""

from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ._validation import (
    freeze_identifiers,
    optional_identifier,
    require_count,
    require_identifier,
)


@dataclass(frozen=True)
class ContextEvidence:
    """The references one consumer was actually given, in presentation order.

    This is what was supplied, not what was authorized; the authorization is the
    context rule of the authorized configuration. Order is kept because it can
    matter experimentally. No fact value, section text or transcript is held,
    and referencing a fact says nothing about whether it is correct or resolved.

    Attributes:
        run_id: Run identifier.
        context_id: Identifier of this supply, unique within the run.
        consumer_id: Consumer that received it.
        case_id: Case identifier.
        context_revision: Revision of the case snapshot.
        fact_ids: Supplied facts in order, without duplicates.
        previous_section_ids: Supplied earlier sections in order.
        agent_request_id: Agent execution that received it, if any.
        conversation_id: Conversation state referred to, if any.
        clarification_request_ids: Clarification requests referred to; they
            require ``conversation_id``.
    """

    run_id: str
    context_id: str
    consumer_id: str
    case_id: str
    context_revision: int
    fact_ids: tuple[str, ...]
    previous_section_ids: tuple[str, ...]
    agent_request_id: str | None = None
    conversation_id: str | None = None
    clarification_request_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("run_id", "context_id", "consumer_id", "case_id"):
            require_identifier(getattr(self, name), name)
        require_count(self.context_revision, "context_revision")
        for name in ("fact_ids", "previous_section_ids", "clarification_request_ids"):
            object.__setattr__(self, name, freeze_identifiers(getattr(self, name), name))
        optional_identifier(self.agent_request_id, "agent_request_id")
        optional_identifier(self.conversation_id, "conversation_id")
        if self.clarification_request_ids and self.conversation_id is None:
            raise ValueError("clarification_request_ids require a conversation_id")
        reject_sensitive_content(self, "ContextEvidence")
