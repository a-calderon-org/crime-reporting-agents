"""Conversation conditions of an experimental interaction."""

from dataclasses import dataclass

from ..conversation import ClarificationLimits
from ..inputs import LanguagePolicy
from ..orchestration import ClarificationPolicy
from ._validation import require_instance


@dataclass(frozen=True)
class ConversationConditions:
    """Languages, interactivity and clarification, fixed for a condition.

    Nothing here asks a question, processes language or runs a loop.

    Attributes:
        language_policy: Input, conversation and report languages.
        interactive: Whether a user can be asked questions.
        clarification_limits: Question budget; zero when not interactive.
        clarification_policy: Whether generation waits for clarification or
            proceeds with unresolved information.
    """

    language_policy: LanguagePolicy
    interactive: bool
    clarification_limits: ClarificationLimits
    clarification_policy: ClarificationPolicy

    def __post_init__(self) -> None:
        require_instance(self.language_policy, LanguagePolicy, "language_policy")
        require_instance(self.interactive, bool, "interactive")
        require_instance(self.clarification_limits, ClarificationLimits, "clarification_limits")
        require_instance(self.clarification_policy, ClarificationPolicy, "clarification_policy")
        if not self.interactive and self.clarification_limits.max_questions != 0:
            raise ValueError("a non-interactive condition allows no clarification question")
