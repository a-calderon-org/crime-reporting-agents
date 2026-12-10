"""Experiment contracts: immutable experiment and condition definitions.

Depends on the Python standard library, ``src.domain`` and the public
configuration contracts; no other contract package depends on this one. It does
not depend on research profiles. It creates no dataset, expands no condition,
runs no experiment, defines no metric and stores no result.
"""

from .comparisons import ComparisonDeclaration
from .conditions import ExperimentCondition
from .consistency import differing_factors, validate_comparison
from .datasets import ParameterSelection, SyntheticDatasetReference
from .definitions import ExperimentDefinition
from .enums import DatasetSplit, ExperimentalFactor, SeedApplication
from .repetition import RepetitionPolicy

__all__ = [
    "ComparisonDeclaration",
    "DatasetSplit",
    "ExperimentCondition",
    "ExperimentDefinition",
    "ExperimentalFactor",
    "ParameterSelection",
    "RepetitionPolicy",
    "SeedApplication",
    "SyntheticDatasetReference",
    "differing_factors",
    "validate_comparison",
]
