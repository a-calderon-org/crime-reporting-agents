"""Synthetic builders for the experiment contract tests. No real data."""

import sys
from pathlib import Path

# The architecture and budget builders are shared with the configuration tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "configuration"))

from synthetic_configuration import (  # noqa: E402
    catalog,
    conversation,
    equivalent_budget,
    multi_agent,
)

from src.contracts.configuration import (  # noqa: E402
    CompatibilityPolicy,
    ConfigurationStatus,
    ModelCatalogEntry,
    UnsupportedParameterAction,
)
from src.contracts.experiments import (  # noqa: E402
    DatasetSplit,
    ExperimentCondition,
    ExperimentDefinition,
    ParameterSelection,
    RepetitionPolicy,
    SeedApplication,
    SyntheticDatasetReference,
)
from src.contracts.models import ModelReference  # noqa: E402

# A second model with a known revision, so that it can serve a single-model condition.
MODEL_C = ModelReference("synthetic", "model-c", "rev-1")
TEST_SPLIT = SyntheticDatasetReference("synthetic-cases", "1", DatasetSplit.TEST, True)
VALIDATION_SPLIT = SyntheticDatasetReference("synthetic-cases", "1", DatasetSplit.VALIDATION, True)


def compatibility(model_overrides=False):
    return CompatibilityPolicy(UnsupportedParameterAction.FAIL, False, model_overrides)


def selection(**changes):
    values = {
        "authorization_reference": "decision-1",
        "selection_dataset": VALIDATION_SPLIT,
        "max_trials_per_model": 4,
        "equal_search_budget": True,
        "freeze_selected_parameters": True,
        "search_method": "synthetic_search",
        "objective_metric": "synthetic_metric",
    }
    return ParameterSelection(**{**values, **changes})


def repetition(**changes):
    values = {
        "seeds": (1, 2),
        "repetitions_per_seed": 1,
        "seed_application": SeedApplication.NOT_APPLIED,
    }
    return RepetitionPolicy(**{**values, **changes})


def condition(condition_id="base", **changes):
    values = {
        "condition_id": condition_id,
        "configuration_status": ConfigurationStatus.READY,
        "architecture": multi_agent(),
        "budget": equivalent_budget(),
        "conversation": conversation(),
        "dataset": TEST_SPLIT,
        "repetition": repetition(),
        "compatibility": compatibility(),
        "parameter_selection": None,
    }
    return ExperimentCondition(**{**values, **changes})


def experiment(*conditions, **changes):
    values = {
        "experiment_id": "experiment",
        "version": "1",
        "name": "Synthetic experiment",
        "configuration_status": ConfigurationStatus.READY,
        "model_catalog": catalog(
            entries=catalog().entries + (ModelCatalogEntry("c", MODEL_C, True),)
        ),
        "conditions": conditions or (condition(),),
        "comparisons": (),
    }
    return ExperimentDefinition(**{**values, **changes})
