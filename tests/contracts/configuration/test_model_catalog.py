"""Contract tests for the model catalog and model assignments (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest
from synthetic_configuration import (
    DISABLED_MODEL,
    MODEL_A,
    MODEL_B,
    PARAMETERS,
    catalog,
)

from src.contracts.configuration import (
    ModelCatalog,
    ModelCatalogEntry,
    validate_model_assignments,
)
from src.contracts.models import InferenceParameters, ModelAssignment, ModelReference


def test_catalog_holds_the_records_of_the_model_declaration_with_unknown_revisions():
    records = (
        ("gemma_2b", "huggingface", "google/gemma-2-2b-it", True),
        ("mistral", "huggingface", "mistralai/Mistral-7B-Instruct-v0.3", True),
        ("llama_3_2", "huggingface", "meta-llama/Llama-3.2-3B-Instruct", True),
    )
    entries = [ModelCatalogEntry(a, ModelReference(p, m), on) for a, p, m, on in records]
    declared = ModelCatalog("models", "1", entries)
    assert declared.entry("mistral").model.model_id == "mistralai/Mistral-7B-Instruct-v0.3"
    assert all(entry.model.revision is None for entry in declared.entries)


def test_duplicate_aliases_and_ambiguous_references_are_rejected():
    first = ModelCatalogEntry("a", MODEL_A, True)
    with pytest.raises(ValueError, match="aliases"):
        catalog(entries=(first, ModelCatalogEntry("a", MODEL_B, True)))
    with pytest.raises(ValueError, match="model references"):
        catalog(entries=(first, ModelCatalogEntry("z", MODEL_A, True)))
    with pytest.raises(ValueError, match="at least one"):
        catalog(entries=())
    with pytest.raises(TypeError):
        ModelCatalogEntry("a", MODEL_A, 1)


def test_an_unknown_revision_is_a_different_reference_from_a_specified_one():
    unrevised = ModelReference("synthetic", "model-a")
    assert catalog().entry_for(unrevised) is None
    with pytest.raises(ValueError, match="not in the catalog"):
        validate_model_assignments(catalog(), [ModelAssignment("x", unrevised, PARAMETERS)])


def test_assignments_must_name_known_enabled_models_and_unique_consumers():
    validate_model_assignments(
        catalog(),
        [ModelAssignment("x", MODEL_A, PARAMETERS), ModelAssignment("y", MODEL_B, PARAMETERS)],
    )
    with pytest.raises(ValueError, match="disabled model 'off'"):
        validate_model_assignments(catalog(), [ModelAssignment("x", DISABLED_MODEL, PARAMETERS)])
    with pytest.raises(ValueError, match="duplicate"):
        validate_model_assignments(
            catalog(),
            [ModelAssignment("x", MODEL_A, PARAMETERS), ModelAssignment("x", MODEL_B, PARAMETERS)],
        )


def test_requested_parameters_are_preserved_and_unspecified_ones_stay_unspecified():
    requested = InferenceParameters(
        temperature=0.0,
        do_sample=False,
        top_p=0.9,
        top_k=0,
        repetition_penalty=1.1,
        max_output_tokens=32,
        seed=7,
        provider_options={"beam": 2},
    )
    assignment = ModelAssignment("x", MODEL_A, requested)
    validate_model_assignments(catalog(), [assignment])
    assert assignment.parameters is requested
    assert (requested.temperature, requested.top_k, requested.seed) == (0.0, 0, 7)
    assert requested.frequency_penalty is None and requested.stop_sequences is None


def test_the_catalog_is_immutable():
    source = [ModelCatalogEntry("a", MODEL_A, True)]
    declared = ModelCatalog("c", "1", source)
    source.append(ModelCatalogEntry("b", MODEL_B, True))
    assert len(declared.entries) == 1
    with pytest.raises(FrozenInstanceError):
        declared.version = "2"
    with pytest.raises(ValueError):
        catalog(version="")
