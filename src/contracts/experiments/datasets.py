"""Synthetic dataset references and researcher-authorized parameter selection."""

from dataclasses import dataclass

from ._validation import (
    optional_instance,
    require_identifier,
    require_instance,
    require_positive_int,
)
from .enums import DatasetSplit


@dataclass(frozen=True)
class SyntheticDatasetReference:
    """Identifies a synthetic dataset. It is a reference only.

    No dataset is created, read or checked to exist, and the declaration does
    not verify that the data is synthetic.

    Attributes:
        dataset_id: Externally assigned identifier.
        version: Externally supplied version.
        split: Declared split, or ``None`` when none is designated.
        synthetic: Must be ``True``: only synthetic data is permitted.
    """

    dataset_id: str
    version: str
    split: DatasetSplit | None
    synthetic: bool

    def __post_init__(self) -> None:
        require_identifier(self.dataset_id, "dataset_id")
        require_identifier(self.version, "version")
        optional_instance(self.split, DatasetSplit, "split")
        require_instance(self.synthetic, bool, "synthetic")
        if not self.synthetic:
            raise ValueError("only synthetic datasets are permitted")


@dataclass(frozen=True)
class ParameterSelection:
    """How researcher-authorized model-specific parameters were selected.

    It records the declared procedure. The selected values themselves are the
    requested parameters of the model assignments. Nothing searches, tunes,
    optimizes or merges parameters.

    Attributes:
        authorization_reference: The researcher's decision record, or ``None``
            while open.
        selection_dataset: Validation split used for selection, or ``None``
            while open.
        max_trials_per_model: Search budget per model, or ``None`` while open.
        equal_search_budget: Must be ``True``.
        freeze_selected_parameters: Must be ``True``: parameters are frozen
            before evaluation on held-out test data.
        search_method: Identifier of the search method, or ``None`` while open.
        objective_metric: Identifier of the objective, or ``None`` while open.
            No metric is defined or computed.
    """

    authorization_reference: str | None
    selection_dataset: SyntheticDatasetReference | None
    max_trials_per_model: int | None
    equal_search_budget: bool
    freeze_selected_parameters: bool
    search_method: str | None
    objective_metric: str | None

    def __post_init__(self) -> None:
        for name in ("authorization_reference", "search_method", "objective_metric"):
            value = getattr(self, name)
            if value is not None:
                require_identifier(value, name)
        optional_instance(self.selection_dataset, SyntheticDatasetReference, "selection_dataset")
        if (
            self.selection_dataset is not None
            and self.selection_dataset.split is not DatasetSplit.VALIDATION
        ):
            raise ValueError("parameters must be selected on a validation split")
        if self.max_trials_per_model is not None:
            require_positive_int(self.max_trials_per_model, "max_trials_per_model")
        require_instance(self.equal_search_budget, bool, "equal_search_budget")
        require_instance(self.freeze_selected_parameters, bool, "freeze_selected_parameters")
        if not self.equal_search_budget:
            raise ValueError("every model must receive an equal search budget")
        if not self.freeze_selected_parameters:
            raise ValueError("selected parameters must be frozen before evaluation")

    def unresolved(self) -> tuple[str, ...]:
        """Field names still required for a structurally complete selection."""
        names = (
            "authorization_reference",
            "selection_dataset",
            "max_trials_per_model",
            "search_method",
            "objective_metric",
        )
        return tuple(name for name in names if getattr(self, name) is None)
