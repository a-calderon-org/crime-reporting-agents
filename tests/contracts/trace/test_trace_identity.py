"""Execution identity, configuration attribution and software provenance."""

from dataclasses import FrozenInstanceError, replace

import pytest
from synthetic_trace import (
    CASE_ID,
    RUN,
    TEST_SPLIT,
    authorized,
    experiment,
    failed,
    record,
    repetition,
)
from synthetic_experiments import condition

from src.contracts.experiments import DatasetSplit, SyntheticDatasetReference
from src.contracts.trace import (
    AuthorizedConfiguration,
    ExecutionIdentity,
    ExecutionOutcome,
    SoftwareProvenance,
    validate_execution_identity,
    validate_execution_record,
)

DEFINITION = experiment(condition(repetition=repetition(seeds=(1, 2), repetitions_per_seed=2)))


def identity(**changes):
    values = {
        "run_id": RUN,
        "case_id": CASE_ID,
        "experiment_id": "experiment",
        "experiment_version": "1",
        "condition_id": "base",
        "dataset": TEST_SPLIT,
        "experiment_seed": 2,
        "repetition_index": 1,
    }
    return ExecutionIdentity(**{**values, **changes})


def test_experimental_identity_matches_its_definition():
    validate_execution_identity(identity(), DEFINITION)
    validate_execution_identity(identity(repetition_index=0), DEFINITION)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"experiment_id": "other"}, "another experiment"),
        ({"experiment_version": "2"}, "another experiment"),
        ({"condition_id": "missing"}, "unknown condition"),
        ({"experiment_seed": 3}, "not a seed"),
        ({"repetition_index": 2}, "exceeds repetitions_per_seed"),
        ({"dataset": None}, "another dataset"),
        (
            {"dataset": SyntheticDatasetReference("synthetic-cases", "2", DatasetSplit.TEST, True)},
            "another dataset",
        ),
    ],
)
def test_contradictory_references_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        validate_execution_identity(identity(**changes), DEFINITION)


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"run_id": " "}, ValueError),
        ({"case_id": ""}, ValueError),
        ({"run_id": "x" * 257}, ValueError),
        ({"repetition_index": -1}, ValueError),
        ({"repetition_index": True}, TypeError),
        ({"experiment_seed": True}, TypeError),
        ({"experiment_seed": None}, ValueError),
        ({"condition_id": None}, ValueError),
    ],
)
def test_malformed_identity_is_rejected(changes, error):
    with pytest.raises(error):
        identity(**changes)


def test_standalone_execution_fabricates_no_experiment_or_dataset():
    standalone = ExecutionIdentity(RUN, CASE_ID)
    assert not standalone.is_experimental
    assert (standalone.experiment_id, standalone.dataset, standalone.experiment_seed) == (
        None,
        None,
        None,
    )
    validate_execution_record(record())
    with pytest.raises(ValueError, match="standalone"):
        validate_execution_record(record(), DEFINITION)


def test_configuration_is_held_by_value_with_identities_and_versions():
    declared = DEFINITION.condition("base")
    held = AuthorizedConfiguration.from_condition(declared, DEFINITION.model_catalog)
    assert held.architecture is declared.architecture
    assert (held.architecture.configuration_id, held.architecture.version) == ("multi", "1")
    assert held.budget.configuration_id == "equivalent"
    validate_execution_record(failed(identity=identity(), configuration=held), DEFINITION)

    altered = AuthorizedConfiguration.from_condition(declared, None)
    with pytest.raises(ValueError, match="differs from the declared condition"):
        validate_execution_record(failed(identity=identity(), configuration=altered), DEFINITION)
    other_version = replace(held, architecture=replace(held.architecture, version="2"))
    with pytest.raises(ValueError, match="differs from the declared condition"):
        validate_execution_record(
            failed(identity=identity(), configuration=other_version), DEFINITION
        )


def test_record_checks_the_seed_against_the_held_repetition_policy():
    held = authorized(repetition=repetition())
    with pytest.raises(ValueError, match="not a seed"):
        record(identity=identity(experiment_seed=9), configuration=held)
    with pytest.raises(ValueError, match="exceeds repetitions_per_seed"):
        record(identity=identity(repetition_index=1), configuration=held)


def test_configuration_may_be_absent_only_when_nothing_ran():
    assert failed(configuration=None).unavailable_evidence()[0] == "configuration"
    with pytest.raises(ValueError, match="requires the authorized configuration"):
        record(configuration=None)
    with pytest.raises(ValueError, match="execution evidence requires"):
        record(configuration=None, outcome=ExecutionOutcome.CANCELLED)


def test_software_identity_is_explicit_and_unknown_details_stay_unknown():
    provenance = SoftwareProvenance(
        None, "9f98c532d645", environment_references=["lockfile:requirements-1"]
    )
    assert provenance.runtime_version is None
    assert provenance.environment_references == ("lockfile:requirements-1",)
    assert "software.software_version" in failed(software=provenance).unavailable_evidence()
    with pytest.raises(FrozenInstanceError):
        provenance.git_commit = "abcdef0"


@pytest.mark.parametrize(
    "arguments, keywords",
    [
        ((None, None), {}),
        (("1", "not-a-commit"), {}),
        (("1", None), {"runtime_version": "3.11"}),
        (("1", None), {"environment_references": ("HOME=/Users/someone",)}),
        (("1", None), {"environment_references": ("/home/someone/venv",)}),
        (("1", None), {"environment_references": ("host-192.168.0.4",)}),
        (("1", None), {"environment_references": ("00:1a:2b:3c:4d:5e",)}),
        (("1", None), {"environment_references": ("token:abc",)}),
    ],
)
def test_invalid_or_private_provenance_is_rejected(arguments, keywords):
    with pytest.raises(ValueError):
        SoftwareProvenance(*arguments, **keywords)
