"""Experiment definitions."""

from dataclasses import dataclass
from typing import Any

from ..configuration import (
    ConfigurationStatus,
    ModelCatalog,
    validate_model_assignments,
    validate_skill_definitions,
)
from ._validation import (
    freeze_instances,
    optional_instance,
    require_identifier,
    require_instance,
    require_unique,
    same,
)
from .comparisons import ComparisonDeclaration
from .conditions import ExperimentCondition
from .consistency import validate_comparison


@dataclass(frozen=True)
class ExperimentDefinition:
    """One versioned experiment: its conditions and how they are compared.

    A condition is identified by the experiment identifier, the experiment
    version and its condition identifier. One configuration identifier and
    version always stands for the same content within an experiment. The
    definition is data: it is not expanded, scheduled or run.

    Attributes:
        experiment_id: Externally assigned identifier.
        version: Externally supplied configuration version.
        name: Human-readable name.
        configuration_status: ``DRAFT`` or ``READY``.
        model_catalog: Models the conditions may assign, or ``None`` while open.
        conditions: Declared conditions with unique identifiers.
        comparisons: Declared comparisons with unique identifiers.
    """

    experiment_id: str
    version: str
    name: str
    configuration_status: ConfigurationStatus
    model_catalog: ModelCatalog | None
    conditions: tuple[ExperimentCondition, ...]
    comparisons: tuple[ComparisonDeclaration, ...]

    def __post_init__(self) -> None:
        require_identifier(self.experiment_id, "experiment_id")
        require_identifier(self.version, "version")
        require_identifier(self.name, "name")
        require_instance(self.configuration_status, ConfigurationStatus, "configuration_status")
        optional_instance(self.model_catalog, ModelCatalog, "model_catalog")
        conditions = freeze_instances(self.conditions, ExperimentCondition, "conditions")
        require_unique([item.condition_id for item in conditions], "condition identifiers")
        comparisons = freeze_instances(self.comparisons, ComparisonDeclaration, "comparisons")
        require_unique([item.comparison_id for item in comparisons], "comparison identifiers")
        object.__setattr__(self, "conditions", conditions)
        object.__setattr__(self, "comparisons", comparisons)

        if self.model_catalog is not None:
            for condition in conditions:
                validate_model_assignments(
                    self.model_catalog, condition.architecture.model_assignments
                )
        validate_skill_definitions(
            [item for c in conditions for item in c.architecture.agent_assignments]
        )
        _check_references([c.architecture for c in conditions], "architecture")
        _check_references([c.budget for c in conditions if c.budget is not None], "budget")
        for comparison in comparisons:
            validate_comparison(comparison, conditions)

        if self.configuration_status is ConfigurationStatus.READY:
            missing = self.unresolved()
            if missing:
                raise ValueError(f"a ready experiment has unresolved requirements {list(missing)}")

    def condition(self, condition_id: str) -> ExperimentCondition | None:
        """The condition named ``condition_id``, or ``None``."""
        return next((c for c in self.conditions if c.condition_id == condition_id), None)

    def unresolved(self) -> tuple[str, ...]:
        """What is still required for a structurally complete experiment."""
        missing = []
        if self.model_catalog is None:
            missing.append("model_catalog")
        if not self.conditions:
            missing.append("conditions")
        missing += [
            f"conditions.{item.condition_id}"
            for item in self.conditions
            if item.configuration_status is not ConfigurationStatus.READY
        ]
        return tuple(missing)


def _check_references(configurations: list[Any], kind: str) -> None:
    seen: dict[tuple[str, str], Any] = {}
    for item in configurations:
        first = seen.setdefault((item.configuration_id, item.version), item)
        if not same(first, item):
            raise ValueError(
                f"{kind} configuration {item.configuration_id!r} version {item.version!r} "
                "stands for two different contents"
            )
