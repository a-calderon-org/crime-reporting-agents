"""Messages of the user-facing conversation."""

from dataclasses import dataclass

from ._validation import freeze_identifiers, require_identifier, require_instance, require_text
from .enums import ConversationRole


@dataclass(frozen=True)
class ConversationMessage:
    """One message exchanged with the user.

    It is not a model inference message and records no prompt, timestamp or
    internal reasoning. What the user supplied lives in the referenced original
    input artifacts, so a user message carries no second copy of it.

    Role rules:

    - ``USER``: at least one artifact reference and no ``content``; may name
      the clarification requests it answers.
    - ``ASSISTANT``: non-blank ``content`` and no artifact reference; may name
      the clarification requests it communicates.
    - ``SYSTEM``: a non-blank notification with no artifact or clarification
      reference.

    Attributes:
        message_id: Externally assigned identifier.
        role: Participant.
        content: Verbatim user-facing text, or ``None`` for user messages.
        artifact_ids: Unique original input artifact identifiers.
        clarification_request_ids: Unique clarification request identifiers.
    """

    message_id: str
    role: ConversationRole
    content: str | None
    artifact_ids: tuple[str, ...]
    clarification_request_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        require_identifier(self.message_id, "message_id")
        require_instance(self.role, ConversationRole, "role")
        artifacts = freeze_identifiers(self.artifact_ids, "artifact_ids")
        requests = freeze_identifiers(
            self.clarification_request_ids, "clarification_request_ids"
        )

        if self.role is ConversationRole.USER:
            if self.content is not None:
                raise ValueError("user messages carry no content; it lives in their artifacts")
            if not artifacts:
                raise ValueError("user messages require at least one artifact reference")
        else:
            require_text(self.content, "content")
            if artifacts:
                raise ValueError(f"{self.role.value} messages carry no artifact references")
            if requests and self.role is ConversationRole.SYSTEM:
                raise ValueError("system messages carry no clarification references")

        object.__setattr__(self, "artifact_ids", artifacts)
        object.__setattr__(self, "clarification_request_ids", requests)
