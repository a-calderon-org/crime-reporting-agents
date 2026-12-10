"""Bounded clarification: the explicit budget, its usage and its termination.

Clarification requests themselves are the domain ``ClarificationRequest``.
Nothing here asks a question, runs a loop, keeps time or enforces a budget at
run time.
"""

from dataclasses import dataclass

from ._validation import require_count, require_instance
from .enums import ClarificationTerminationReason


@dataclass(frozen=True)
class ClarificationLimits:
    """The question budget of one interaction.

    Attributes:
        max_questions: Non-negative; ``0`` disables clarification. There is no
            default and no unlimited value.
    """

    max_questions: int

    def __post_init__(self) -> None:
        require_count(self.max_questions, "max_questions")


@dataclass(frozen=True)
class ClarificationProgress:
    """How much of the budget was used and whether clarification has ended.

    One unit is one clarification request referenced by one assistant message;
    ``ConversationSnapshot`` checks the count against the history. Termination
    is declared by the caller and never inferred. It is distinct from an
    exhausted budget, from the status of a single request and from the end of
    the conversation.

    Attributes:
        limits: The question budget.
        questions_asked: Units used, at most ``limits.max_questions``.
        termination_reason: Declared reason, or ``None`` while not terminated.
            ``LIMIT_REACHED`` requires an exhausted positive budget and
            ``CLARIFICATION_DISABLED`` a budget of zero.
    """

    limits: ClarificationLimits
    questions_asked: int
    termination_reason: ClarificationTerminationReason | None

    def __post_init__(self) -> None:
        require_instance(self.limits, ClarificationLimits, "limits")
        require_count(self.questions_asked, "questions_asked")
        maximum = self.limits.max_questions
        if self.questions_asked > maximum:
            raise ValueError("questions_asked exceeds max_questions")

        reason = self.termination_reason
        if reason is None:
            return
        require_instance(reason, ClarificationTerminationReason, "termination_reason")
        if reason is ClarificationTerminationReason.LIMIT_REACHED:
            if maximum == 0 or self.questions_asked != maximum:
                raise ValueError("limit_reached requires an exhausted positive question budget")
        elif reason is ClarificationTerminationReason.CLARIFICATION_DISABLED and maximum != 0:
            raise ValueError("clarification_disabled requires max_questions equal to zero")

    @property
    def remaining_questions(self) -> int:
        """Units still available. It says nothing about termination."""
        return self.limits.max_questions - self.questions_asked
