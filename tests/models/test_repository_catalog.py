"""The versioned ``config/models.yaml`` and its compatibility with draft experiments."""

from pathlib import Path

import yaml

from src.contracts.models import ModelReference
from src.models import load_model_catalog

ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = ROOT / "config" / "models.yaml"

EXPECTED = {
    "gemma_2b": ("google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "llama_3_2": ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"),
}


def test_repository_catalog_loads():
    catalog = load_model_catalog(CATALOG_PATH)
    assert (catalog.catalog_id, catalog.version) == ("local_model_catalog", "1.0.0")
    assert [entry.alias for entry in catalog.entries] == list(EXPECTED)
    assert all(entry.enabled for entry in catalog.entries)


def test_repository_catalog_preserves_identities_and_revisions():
    catalog = load_model_catalog(CATALOG_PATH)
    for alias, (model_id, revision) in EXPECTED.items():
        entry = catalog.entry(alias)
        assert entry is not None
        assert entry.model == ModelReference("huggingface", model_id, revision)
        assert catalog.entry_for(entry.model) is entry


def test_schema_version_is_declared_in_the_file():
    document = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1
    assert set(document) == {"schema_version", "catalog_id", "version", "models"}


def test_draft_experiment_aliases_exist_in_the_catalog():
    catalog = load_model_catalog(CATALOG_PATH)
    referenced = set()
    for path in sorted((ROOT / "config" / "experiments").glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        referenced.update(document["models"])
    assert referenced == set(EXPECTED)
    assert all(catalog.entry(alias) is not None for alias in referenced)


def test_legacy_loader_fields_are_still_present():
    models = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))["models"]
    assert all({"name", "provider", "model_id", "enabled"} <= set(model) for model in models)
