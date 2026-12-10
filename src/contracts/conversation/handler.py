"""The common conversation handler protocol."""

from typing import Protocol

from .requests import ConversationRequest
from .results import ConversationResult


class ConversationHandler(Protocol):
    """Structural interface of conversation handling; no inheritance is required."""

    def handle(self, request: ConversationRequest) -> ConversationResult:
        """Handle one interaction step synchronously and return a structured result."""
        ...
