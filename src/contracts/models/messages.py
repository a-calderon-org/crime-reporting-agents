"""Textual inference messages."""

from dataclasses import dataclass

from ._validation import require_instance
from .enums import MessageRole


@dataclass(frozen=True)
class ModelMessage:
    """One textual message of an inference request.

    The content is kept exactly as supplied, including whitespace and an empty
    string. No chat template, tokenization or role conversion is applied.
    """

    role: MessageRole
    content: str

    def __post_init__(self) -> None:
        require_instance(self.role, MessageRole, "role")
        if type(self.content) is not str:
            raise TypeError(f"content must be a str, got {type(self.content).__name__}")
