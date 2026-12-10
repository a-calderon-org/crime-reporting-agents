"""Computational budget configuration.

Budgets are configured limits, not measurements. Nothing here counts tokens,
monitors resources, estimates cost or enforces a limit. Per-inference limits
stay in ``InferenceParameters``, agent execution and coordination limits in
``OrchestrationPolicy`` and clarification limits in ``ClarificationLimits``.
"""

from dataclasses import dataclass

from ._validation import (
    freeze_instances,
    optional_positive_int,
    require_identifier,
    require_instance,
    require_unique,
)
from .enums import BudgetComparisonMode, ResourceDimension


@dataclass(frozen=True)
class ResourceLimits:
    """Aggregate ceilings of one report-generation run.

    ``None`` means that no aggregate limit is stated. It is not zero and not a
    declaration of unlimited execution.
    """

    total_inference_calls: int | None
    total_input_tokens: int | None
    total_output_tokens: int | None

    def __post_init__(self) -> None:
        for dimension in ResourceDimension:
            optional_positive_int(getattr(self, dimension.value), dimension.value)

    def limit(self, dimension: ResourceDimension) -> int | None:
        """The stated ceiling of ``dimension``, or ``None``."""
        require_instance(dimension, ResourceDimension, "dimension")
        return getattr(self, dimension.value)


@dataclass(frozen=True)
class BudgetConfiguration:
    """One versioned budget.

    Attributes:
        configuration_id: Externally assigned identifier.
        version: Externally supplied version.
        mode: ``EQUIVALENT`` or ``NATURAL``.
        matched_dimensions: Dimensions whose limits must agree across the
            conditions of an equivalent-budget comparison. Always empty for
            ``NATURAL``. An ``EQUIVALENT`` budget with none is incomplete.
        limits: Aggregate ceilings.
        includes_coordination_inferences: Whether the aggregate limits count
            coordination inference. Must be ``True`` for ``EQUIVALENT``.
        includes_failed_inferences: Whether the aggregate limits count
            unsuccessful inference. Must be ``True`` for ``EQUIVALENT``.
    """

    configuration_id: str
    version: str
    mode: BudgetComparisonMode
    matched_dimensions: tuple[ResourceDimension, ...]
    limits: ResourceLimits
    includes_coordination_inferences: bool
    includes_failed_inferences: bool

    def __post_init__(self) -> None:
        require_identifier(self.configuration_id, "configuration_id")
        require_identifier(self.version, "version")
        require_instance(self.mode, BudgetComparisonMode, "mode")
        matched = freeze_instances(self.matched_dimensions, ResourceDimension, "matched_dimensions")
        require_unique(matched, "matched_dimensions")
        object.__setattr__(self, "matched_dimensions", matched)
        require_instance(self.limits, ResourceLimits, "limits")
        require_instance(
            self.includes_coordination_inferences, bool, "includes_coordination_inferences"
        )
        require_instance(self.includes_failed_inferences, bool, "includes_failed_inferences")
        if self.mode is BudgetComparisonMode.NATURAL:
            if matched:
                raise ValueError("a natural budget has no matched dimensions")
        elif not (self.includes_coordination_inferences and self.includes_failed_inferences):
            raise ValueError(
                "an equivalent budget must count coordination and unsuccessful inference"
            )

    def unresolved(self) -> tuple[str, ...]:
        """Field paths still required for a structurally complete budget."""
        if self.mode is BudgetComparisonMode.NATURAL:
            return ()
        if not self.matched_dimensions:
            return ("matched_dimensions",)
        return tuple(
            f"limits.{dimension.value}"
            for dimension in self.matched_dimensions
            if self.limits.limit(dimension) is None
        )
