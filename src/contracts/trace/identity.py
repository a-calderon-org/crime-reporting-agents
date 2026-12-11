"""Identity of one execution."""

from dataclasses import dataclass

from ..errors import reject_sensitive_content
from ..experiments import SyntheticDatasetReference
from ._validation import (
    optional_instance,
    require_count,
    require_identifier,
)

_EXPERIMENT_FIELDS = (
    "experiment_id",
    "experiment_version",
    "condition_id",
    "experiment_seed",
    "repetition_index",
)


@dataclass(frozen=True)
class ExecutionIdentity:
    """Which run this is, of what, on which synthetic case.

    Every identifier and seed is supplied by the caller; none is generated. An
    execution belongs to an experiment with all of the experiment fields, or
    stands alone with none of them.

    The experiment seed identifies a repetition of a condition. It is distinct
    from ``InferenceParameters.seed``; the condition's ``SeedApplication`` states
    how the two relate. ``repetition_index`` is zero-based within one seed:
    ``0 <= repetition_index < repetitions_per_seed``.

    Attributes:
        run_id: Unique run identifier.
        case_id: Synthetic case identifier.
        experiment_id: Experiment identifier.
        experiment_version: Experiment version.
        condition_id: Experimental condition identifier.
        dataset: Synthetic dataset, version and split, where applicable.
        experiment_seed: Experiment-level seed.
        repetition_index: Zero-based repetition within that seed.
    """

    run_id: str
    case_id: str
    experiment_id: str | None = None
    experiment_version: str | None = None
    condition_id: str | None = None
    dataset: SyntheticDatasetReference | None = None
    experiment_seed: int | None = None
    repetition_index: int | None = None

    def __post_init__(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_identifier(self.case_id, "case_id")
        optional_instance(self.dataset, SyntheticDatasetReference, "dataset")
        present = [getattr(self, name) is not None for name in _EXPERIMENT_FIELDS]
        if any(present) and not all(present):
            raise ValueError(f"{', '.join(_EXPERIMENT_FIELDS)} are given together or not at all")
        if self.is_experimental:
            for name in _EXPERIMENT_FIELDS[:3]:
                require_identifier(getattr(self, name), name)
            if type(self.experiment_seed) is not int:
                raise TypeError("experiment_seed must be an int")
            require_count(self.repetition_index, "repetition_index")
        reject_sensitive_content(self, "ExecutionIdentity")

    @property
    def is_experimental(self) -> bool:
        """Whether the execution belongs to a declared experiment."""
        return self.experiment_id is not None
