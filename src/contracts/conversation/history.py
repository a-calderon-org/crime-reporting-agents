"""Conversation history: the ordered record of what was exchanged."""

from dataclasses import dataclass

from ._validation import freeze_instances, require_identifier, require_unique
from .messages import ConversationMessage


@dataclass(frozen=True)
class ConversationHistory:
    """What was exchanged, in the supplied chronological order.

    It is neither the conversation state nor the consolidated case information.
    Nothing sorts, summarizes, truncates or rewrites messages.

    Attributes:
        conversation_id: Externally assigned identifier.
        case_id: Case the conversation belongs to.
        messages: Messages with unique identifiers; may be empty.
    """

    conversation_id: str
    case_id: str
    messages: tuple[ConversationMessage, ...]

    def __post_init__(self) -> None:
        require_identifier(self.conversation_id, "conversation_id")
        require_identifier(self.case_id, "case_id")
        messages = freeze_instances(self.messages, ConversationMessage, "messages")
        require_unique([m.message_id for m in messages], "message identifiers")
        object.__setattr__(self, "messages", messages)
