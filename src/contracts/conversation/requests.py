"""Conversation requests: the newly supplied input of one interaction step."""

from dataclasses import dataclass

from ...domain import InputArtifact
from ._validation import freeze_instances, require_identifier, require_instance, require_unique
from .enums import ConversationRole
from .messages import ConversationMessage
from .snapshot import ConversationSnapshot


@dataclass(frozen=True)
class ConversationRequest:
    """The current snapshot plus what the user has newly supplied.

    Both new collections may be empty, for a step that concerns existing
    information. No session is managed.

    Rules:

    - New messages are user messages and reference only ``new_artifacts``.
    - New artifacts are original, with an accepted or unknown language.
    - New identifiers are unique and not already present in the snapshot.
    - Answered clarification requests were already communicated in the history.

    Attributes:
        request_id: Externally assigned identifier.
        current_snapshot: The interaction before this step.
        new_messages: Newly supplied user messages, in order.
        new_artifacts: Newly supplied original artifacts.
    """

    request_id: str
    current_snapshot: ConversationSnapshot
    new_messages: tuple[ConversationMessage, ...]
    new_artifacts: tuple[InputArtifact, ...]

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_instance(self.current_snapshot, ConversationSnapshot, "current_snapshot")
        messages = freeze_instances(self.new_messages, ConversationMessage, "new_messages")
        artifacts = freeze_instances(self.new_artifacts, InputArtifact, "new_artifacts")
        object.__setattr__(self, "new_messages", messages)
        object.__setattr__(self, "new_artifacts", artifacts)
        self._check_artifacts()
        self._check_messages()

    def _check_artifacts(self) -> None:
        snapshot = self.current_snapshot
        identifiers = [a.artifact_id for a in self.new_artifacts]
        require_unique(identifiers, "new artifact identifiers")
        existing = {a.artifact_id for a in snapshot.case_context.artifacts}
        for artifact in self.new_artifacts:
            if artifact.artifact_id in existing:
                raise ValueError(f"new artifact reuses the identifier {artifact.artifact_id!r}")
            if artifact.derived_from:
                raise ValueError(f"new artifact {artifact.artifact_id!r} must be original")
            if not snapshot.language_policy.accepts_input_language(artifact.language):
                raise ValueError(
                    f"new artifact language {artifact.language!r} is not an accepted input "
                    "language"
                )

    def _check_messages(self) -> None:
        history = self.current_snapshot.history.messages
        require_unique([m.message_id for m in self.new_messages], "new message identifiers")
        existing = {m.message_id for m in history}
        supplied = {a.artifact_id for a in self.new_artifacts}
        communicated = {
            request_id
            for message in history
            if message.role is ConversationRole.ASSISTANT
            for request_id in message.clarification_request_ids
        }
        for message in self.new_messages:
            if message.message_id in existing:
                raise ValueError(f"new message reuses the identifier {message.message_id!r}")
            if message.role is not ConversationRole.USER:
                raise ValueError("new_messages must contain user messages only")
            for artifact_id in message.artifact_ids:
                if artifact_id not in supplied:
                    raise ValueError(
                        f"message {message.message_id!r} references {artifact_id!r}, which is "
                        "not among new_artifacts"
                    )
            for request_id in message.clarification_request_ids:
                if request_id not in communicated:
                    raise ValueError(
                        f"message {message.message_id!r} answers {request_id!r}, which was not "
                        "communicated"
                    )
