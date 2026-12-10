"""Conversation contracts: the boundary between input collection and generation.

Depends on the Python standard library, ``src.domain`` and the public input
contracts; it depends on no agent or orchestration package and none of the
existing contracts depends on it. It implements no handler, session, question
generation, consolidation or state machine.

Handoff to generation: an ``OrchestrationRequest`` takes ``case_context`` and
``conversation_state`` from ``ConversationSnapshot.case_context`` and
``ConversationSnapshot.state``, and ``language`` from
``ConversationSnapshot.language_policy.report_language``.
"""

from .clarification import ClarificationLimits, ClarificationProgress
from .consistency import validate_conversation_progression, validate_conversation_result
from .enums import (
    ClarificationTerminationReason,
    ConversationFailureCategory,
    ConversationOutcome,
    ConversationRole,
)
from .failures import ConversationFailure
from .handler import ConversationHandler
from .history import ConversationHistory
from .messages import ConversationMessage
from .requests import ConversationRequest
from .results import ConversationResult
from .snapshot import ConversationSnapshot

__all__ = [
    "ClarificationLimits",
    "ClarificationProgress",
    "ClarificationTerminationReason",
    "ConversationFailure",
    "ConversationFailureCategory",
    "ConversationHandler",
    "ConversationHistory",
    "ConversationMessage",
    "ConversationOutcome",
    "ConversationRequest",
    "ConversationResult",
    "ConversationRole",
    "ConversationSnapshot",
    "validate_conversation_progression",
    "validate_conversation_result",
]
