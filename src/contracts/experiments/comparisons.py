"""Comparison declarations."""

from dataclasses import dataclass

from ..configuration import BudgetComparisonMode
from ._validation import (
    freeze_instances,
    freeze_sequence,
    optional_instance,
    require_identifier,
    require_unique,
)
from .enums import ExperimentalFactor


@dataclass(frozen=True)
class ComparisonDeclaration:
    """Conditions meant to be compared and the factors that vary between them.

    One factor or several may vary. The declaration expands no matrix and plans
    no execution.

    Attributes:
        comparison_id: Identifier, unique within an experiment.
        condition_ids: At least two conditions.
        varied_factors: At least one factor that differs between them.
        budget_mode: ``EQUIVALENT`` or ``NATURAL`` when every condition runs
            under that kind of budget; ``None`` when the kind of budget is not
            held fixed. With ``EQUIVALENT`` the matched limits must agree, and
            a difference in any other configured limit is still declared as the
            ``COMPUTATIONAL_BUDGET`` factor.
    """

    comparison_id: str
    condition_ids: tuple[str, ...]
    varied_factors: tuple[ExperimentalFactor, ...]
    budget_mode: BudgetComparisonMode | None

    def __post_init__(self) -> None:
        require_identifier(self.comparison_id, "comparison_id")
        ids = freeze_sequence(self.condition_ids, "condition_ids")
        for item in ids:
            require_identifier(item, "condition_ids item")
        require_unique(ids, "condition_ids")
        if len(ids) < 2:
            raise ValueError("a comparison names at least two conditions")
        factors = freeze_instances(self.varied_factors, ExperimentalFactor, "varied_factors")
        require_unique(factors, "varied_factors")
        if not factors:
            raise ValueError("a comparison names at least one varied factor")
        optional_instance(self.budget_mode, BudgetComparisonMode, "budget_mode")
        object.__setattr__(self, "condition_ids", ids)
        object.__setattr__(self, "varied_factors", factors)
