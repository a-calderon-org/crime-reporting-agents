"""Inference requests."""

from dataclasses import dataclass

from ._validation import freeze_instances, require_identifier, require_instance
from .identity import ModelReference
from .messages import ModelMessage
from .parameters import InferenceParameters


@dataclass(frozen=True)
class ModelRequest:
    """One provider-independent inference request.

    Message order and content are preserved. No prompt is built, nothing is
    truncated and nothing is executed.

    Attributes:
        request_id: Externally assigned identifier.
        model: Requested model identity.
        messages: Ordered, non-empty messages.
        parameters: Requested inference conditions.
    """

    request_id: str
    model: ModelReference
    messages: tuple[ModelMessage, ...]
    parameters: InferenceParameters

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_instance(self.model, ModelReference, "model")
        messages = freeze_instances(self.messages, ModelMessage, "messages")
        if not messages:
            raise ValueError("messages must contain at least one message")
        object.__setattr__(self, "messages", messages)
        require_instance(self.parameters, InferenceParameters, "parameters")
