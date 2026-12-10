"""Seed and repetition policy."""

from dataclasses import dataclass

from ._validation import (
    freeze_sequence,
    require_instance,
    require_int,
    require_positive_int,
    require_unique,
)
from .enums import SeedApplication


@dataclass(frozen=True)
class RepetitionPolicy:
    """Explicit experiment-level seeds and repetitions.

    An experiment seed is distinct from ``InferenceParameters.seed``;
    ``seed_application`` states how the two relate. No schedule is generated,
    and equal seeds do not guarantee equal outputs.

    Attributes:
        seeds: At least one unique integer.
        repetitions_per_seed: Positive repetition count.
        seed_application: What each experiment seed is applied to.
    """

    seeds: tuple[int, ...]
    repetitions_per_seed: int
    seed_application: SeedApplication

    def __post_init__(self) -> None:
        seeds = freeze_sequence(self.seeds, "seeds")
        if not seeds:
            raise ValueError("seeds must contain at least one seed")
        for seed in seeds:
            require_int(seed, "seeds item")
        require_unique(seeds, "seeds")
        object.__setattr__(self, "seeds", seeds)
        require_positive_int(self.repetitions_per_seed, "repetitions_per_seed")
        require_instance(self.seed_application, SeedApplication, "seed_application")
