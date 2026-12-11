"""Tests of the strict local model catalog loader (synthetic catalogs only)."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from synthetic_models import REV_A, REV_B, REV_C, catalog_text, model_record, write_catalog

from src.contracts.configuration import ModelCatalog, ModelCatalogEntry
from src.contracts.models import ModelReference
from src.models import (
    CatalogConfigurationError,
    InvalidModelIdentityError,
    ModelCatalogError,
    UnsupportedProviderError,
    load_model_catalog,
)


def load(tmp_path, text):
    return load_model_catalog(write_catalog(tmp_path, text))


# --- Valid catalogs -----------------------------------------------------------------


def test_valid_catalog_builds_existing_contracts(tmp_path):
    catalog = load(
        tmp_path,
        catalog_text(
            model_record("alpha", model_id="org/model-a", revision=f'"{REV_A}"'),
            model_record("beta", model_id="Org.X/Model_B.1", revision=f'"{REV_C}"', enabled="false"),
        ),
    )
    assert isinstance(catalog, ModelCatalog)
    assert (catalog.catalog_id, catalog.version) == ("test_catalog", "1.0.0")
    assert all(isinstance(entry, ModelCatalogEntry) for entry in catalog.entries)
    assert [entry.alias for entry in catalog.entries] == ["alpha", "beta"]
    assert catalog.entries[0].model == ModelReference("huggingface", "org/model-a", REV_A)
    assert catalog.entries[1].model.revision == REV_C
    assert [entry.enabled for entry in catalog.entries] == [True, False]
    with pytest.raises(FrozenInstanceError):
        catalog.version = "2"  # type: ignore[misc]


def test_declaration_order_is_preserved(tmp_path):
    records = [
        model_record(name, model_id=f"org/m-{name}", revision=f'"{rev * 40}"')
        for name, rev in (("z", "1"), ("a", "2"), ("m", "3"))
    ]
    assert [e.alias for e in load(tmp_path, catalog_text(*records)).entries] == ["z", "a", "m"]


def test_catalog_with_only_disabled_models_is_valid(tmp_path):
    catalog = load(tmp_path, catalog_text(model_record(enabled="false")))
    assert [entry.enabled for entry in catalog.entries] == [False]


def test_loading_needs_no_cache_and_distinct_revisions_are_distinct_references(tmp_path):
    catalog = load(
        tmp_path,
        catalog_text(
            model_record("one", revision=f'"{REV_A}"'),
            model_record("two", revision=f'"{REV_B}"'),
        ),
    )
    first, second = (entry.model for entry in catalog.entries)
    assert first != second
    assert catalog.entry_for(first).alias == "one"
    assert catalog.entry_for(second).alias == "two"
    assert catalog.entry_for(ModelReference("huggingface", "org/model-a")) is None
    assert catalog.entry("one") is catalog.entries[0]


# --- Files, YAML syntax and structure -------------------------------------------------


def test_missing_file_is_reported_without_the_directory(tmp_path):
    with pytest.raises(CatalogConfigurationError) as error:
        load_model_catalog(tmp_path / "private-dir" / "models.yaml")
    assert "private-dir" not in str(error.value)


def test_path_must_be_a_path():
    with pytest.raises(TypeError):
        load_model_catalog("config/models.yaml")  # type: ignore[arg-type]


def test_non_utf8_file_is_rejected(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(CatalogConfigurationError, match="UTF-8"):
        load_model_catalog(path)


@pytest.mark.parametrize(
    "text, message",
    [
        ("schema_version: [1\n", "malformed YAML"),
        ("", "empty"),
        ("# only a comment\n", "empty"),
        ("---\n---\n", "empty|exactly one"),
        ("---\nschema_version: 1\n---\nschema_version: 1\n", "exactly one"),
        ("- a\n- b\n", "must be a mapping"),
        ("just text\n", "must be a mapping"),
    ],
)
def test_malformed_empty_multiple_or_non_mapping_documents(tmp_path, text, message):
    with pytest.raises(CatalogConfigurationError, match=message):
        load(tmp_path, text)


def test_error_hierarchy_is_catchable_at_one_base(tmp_path):
    with pytest.raises(ModelCatalogError):
        load(tmp_path, "")


def test_missing_and_unknown_top_level_fields(tmp_path):
    good = catalog_text(model_record())
    for field in ("schema_version", "catalog_id", "version"):
        text = "\n".join(line for line in good.splitlines() if not line.startswith(field))
        with pytest.raises(CatalogConfigurationError, match=f"missing required fields: {field}"):
            load(tmp_path, text)
    with pytest.raises(CatalogConfigurationError, match="unknown fields"):
        load(tmp_path, "extra: 1\n" + good)


@pytest.mark.parametrize(
    "header, message",
    [
        ('schema_version: 2\ncatalog_id: c\nversion: "1"', "unsupported schema_version"),
        ('schema_version: 0\ncatalog_id: c\nversion: "1"', "unsupported schema_version"),
        ('schema_version: true\ncatalog_id: c\nversion: "1"', "must be an integer"),
        ('schema_version: "1"\ncatalog_id: c\nversion: "1"', "must be an integer"),
        ("schema_version: 1.0\ncatalog_id: c\nversion: \"1\"", "must be an integer"),
        ("schema_version: 1\ncatalog_id: 7\nversion: \"1\"", "catalog_id must be a string"),
        ("schema_version: 1\ncatalog_id: c\nversion: 1.0", "version must be a string"),
        ("schema_version: 1\ncatalog_id: ''\nversion: \"1\"", "catalog_id must not be empty"),
        ('schema_version: 1\ncatalog_id: c\nversion: ""', "version must not be empty"),
        ('schema_version: 1\ncatalog_id: " c"\nversion: "1"', "invalid catalog"),
    ],
)
def test_catalog_header_validation(tmp_path, header, message):
    with pytest.raises(CatalogConfigurationError, match=message):
        load(tmp_path, catalog_text(model_record(), header=header))


@pytest.mark.parametrize("models", ["[]", "null", "{}", "text", "7"])
def test_models_must_be_a_non_empty_list(tmp_path, models):
    text = f'schema_version: 1\ncatalog_id: c\nversion: "1"\nmodels: {models}\n'
    with pytest.raises(CatalogConfigurationError, match="models must"):
        load(tmp_path, text)


def test_model_records_must_be_mappings(tmp_path):
    text = 'schema_version: 1\ncatalog_id: c\nversion: "1"\nmodels:\n  - alpha\n'
    with pytest.raises(CatalogConfigurationError, match="model #1 must be a mapping"):
        load(tmp_path, text)


@pytest.mark.parametrize("field", ["name", "provider", "model_id", "revision", "enabled"])
def test_missing_model_field(tmp_path, field):
    fields = {
        "name": "    name: alpha",
        "provider": "    provider: huggingface",
        "model_id": "    model_id: org/model-a",
        "revision": f'    revision: "{REV_A}"',
        "enabled": "    enabled: true",
    }
    del fields[field]
    record = "  -\n" + "\n".join(fields.values())
    with pytest.raises(CatalogConfigurationError, match=f"missing required fields: {field}"):
        load(tmp_path, catalog_text(record))


def test_unknown_model_field(tmp_path):
    record = model_record() + "\n    tokenizer_revision: x"
    with pytest.raises(CatalogConfigurationError, match="unknown fields"):
        load(tmp_path, catalog_text(record))


def test_duplicate_mapping_keys_are_rejected(tmp_path):
    with pytest.raises(CatalogConfigurationError, match="duplicate mapping key 'version'"):
        load(tmp_path, catalog_text(model_record(), header=(
            'schema_version: 1\ncatalog_id: c\nversion: "1"\nversion: "2"')))
    with pytest.raises(CatalogConfigurationError, match="duplicate mapping key 'enabled'"):
        load(tmp_path, catalog_text(model_record() + "\n    enabled: false"))


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("name", "7", "name must be a string"),
        ("name", "''", "name must not be empty"),
        ("name", "true", "name must be a string"),
        ("provider", "7", "provider must be a string"),
        ("model_id", "[a]", "model_id must be a string"),
        ("enabled", '"true"', "enabled must be a Boolean"),
        ("enabled", "1", "enabled must be a Boolean"),
        ("enabled", "null", "enabled must be a Boolean"),
        ("enabled", "yes", "ambiguous Boolean"),
        ("enabled", "off", "ambiguous Boolean"),
    ],
)
def test_incorrect_scalar_types(tmp_path, field, value, message):
    with pytest.raises(CatalogConfigurationError, match=message):
        load(tmp_path, catalog_text(model_record(**{field: value})))


# --- Unsafe YAML ------------------------------------------------------------------------


def test_explicit_and_custom_tags_are_rejected(tmp_path):
    for tag in ("!!python/object/apply:os.system [echo]", "!custom x", "!!str alpha"):
        with pytest.raises(CatalogConfigurationError, match="tags"):
            load(tmp_path, catalog_text(model_record(name=tag)))


def test_anchors_and_aliases_are_rejected(tmp_path):
    with pytest.raises(CatalogConfigurationError, match="anchors"):
        load(tmp_path, catalog_text(model_record(name="&n alpha")))
    text = catalog_text(model_record(name="&n alpha"), model_record(name="*n", revision=f'"{REV_B}"'))
    with pytest.raises(CatalogConfigurationError, match="anchors|aliases"):
        load(tmp_path, text)
    with pytest.raises(CatalogConfigurationError, match="aliases"):
        load(tmp_path, catalog_text(model_record(name="*missing")))


def test_merge_keys_are_rejected(tmp_path):
    text = (
        'schema_version: 1\ncatalog_id: c\nversion: "1"\nmodels:\n'
        f'  - <<: {{name: x, provider: huggingface, model_id: o/m, revision: "{REV_A}", enabled: true}}\n'
    )
    with pytest.raises(CatalogConfigurationError, match="merge keys"):
        load(tmp_path, text)


# --- Identity, provider, authorization-relevant uniqueness ---------------------------


def test_duplicate_aliases_and_references_are_rejected(tmp_path):
    with pytest.raises(CatalogConfigurationError, match="alias"):
        load(tmp_path, catalog_text(
            model_record("same", model_id="o/a"), model_record("same", model_id="o/b")))
    with pytest.raises(CatalogConfigurationError, match="reference"):
        load(tmp_path, catalog_text(model_record("one"), model_record("two")))


@pytest.mark.parametrize("provider", ["openai", "vllm", "HuggingFace", "huggingface ", "remote", "hf"])
def test_unsupported_providers(tmp_path, provider):
    with pytest.raises(UnsupportedProviderError):
        load(tmp_path, catalog_text(model_record(provider=f'"{provider}"')))


def test_empty_provider_is_rejected(tmp_path):
    with pytest.raises(CatalogConfigurationError, match="provider must not be empty"):
        load(tmp_path, catalog_text(model_record(provider="''")))


@pytest.mark.parametrize(
    "model_id",
    [
        "model", "/model", "org/", "org//model", "org/sub/model", "a/b/c", "org\\model",
        "https://huggingface.co/org/model", "/abs/path", "../model", "org/..", "./model",
        "org/.", "org/model/..", "org/mo--del", "or--g/model", "org/mo..del", "org/-model",
        "org/model-", "org/.model", "org/model.", "org/mödel", "org/mod el", "org/model\\x",
        "org/" + "a" * 97, "'org/model\n'", "~/model", "org:model",
    ],
)
def test_invalid_model_identifiers(tmp_path, model_id):
    quoted = model_id if model_id.startswith("'") else f"'{model_id}'"
    with pytest.raises(InvalidModelIdentityError):
        load(tmp_path, catalog_text(model_record(model_id=quoted)))


@pytest.mark.parametrize(
    "revision",
    [
        None, "null", "main", '"main"', '"latest"', '"v1.0"', '"refs/heads/main"',
        f'"{REV_A[:7]}"', f'"{REV_A[:39]}"', f'"{REV_A}0"', f'"{REV_A.upper()}"',
        f'"{"g" * 40}"', f'" {REV_A}"', f'"{REV_A} "', '""', "123", "[]",
        "1234567890123456789012345678901234567890",  # unquoted: parses as an integer
    ],
)
def test_invalid_revisions(tmp_path, revision):
    expected = (InvalidModelIdentityError, CatalogConfigurationError)
    with pytest.raises(expected):
        load(tmp_path, catalog_text(model_record(revision=revision)))


def test_missing_revision_is_a_missing_field(tmp_path):
    with pytest.raises(CatalogConfigurationError, match="revision"):
        load(tmp_path, catalog_text(model_record(revision=None)))


def test_error_messages_do_not_leak_the_catalog_path(tmp_path):
    secret = tmp_path / "secret-workstation"
    secret.mkdir()
    with pytest.raises(CatalogConfigurationError) as error:
        load(secret, catalog_text(model_record(revision='"main"')))
    assert "secret-workstation" not in str(error.value)
    assert str(tmp_path) not in str(error.value)


def test_loader_resolves_nothing_and_leaves_the_directory_unchanged(tmp_path):
    path = write_catalog(tmp_path, catalog_text(model_record()))
    before = sorted(p.name for p in tmp_path.iterdir())
    load_model_catalog(path)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert isinstance(path, Path)


# --- Review corrections: identifier consistency and YAML scalar construction ---------

CI_WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


def run_static_validation(tmp_path, text):
    """Run the actual inline YAML validation step of the workflow on ``text``."""
    import subprocess
    import sys

    import yaml

    workflow = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))
    step = next(
        step for step in workflow["jobs"]["static-validation"]["steps"]
        if step["name"] == "Validate YAML configuration"
    )
    script = step["run"].split("<<'PYTHON'\n", 1)[1].rsplit("PYTHON", 1)[0]
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "models.yaml").write_text(text, encoding="utf-8")
    (tmp_path / "validate.py").write_text(script, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", "-B", "validate.py"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )


def identifier_catalog(field, value):
    header = {"catalog_id": "test_catalog", "version": "1.0.0"}
    name = "alpha"
    if field == "name":
        name = value
    else:
        header[field] = value
    head = f"schema_version: 1\ncatalog_id: {header['catalog_id']}\nversion: {header['version']}"
    return catalog_text(model_record(name=name), header=head)


INVALID_IDENTIFIERS = [
    ('" padded"', "surrounding whitespace"),
    ('"padded "', "surrounding whitespace"),
    ('"\\talpha"', "surrounding whitespace"),
    ('"al\\x07pha"', "printable"),
    ('"al\\u200bpha"', "printable"),
]


@pytest.mark.parametrize("field", ["catalog_id", "version", "name"])
@pytest.mark.parametrize("value, message", INVALID_IDENTIFIERS)
def test_loader_and_static_validation_reject_the_same_identifiers(tmp_path, field, value, message):
    text = identifier_catalog(field, value)
    with pytest.raises(CatalogConfigurationError):
        load(tmp_path, text)
    result = run_static_validation(tmp_path, text)
    assert result.returncode != 0, result.stdout
    assert message in result.stdout


@pytest.mark.parametrize("field", ["catalog_id", "version", "name"])
def test_loader_and_static_validation_accept_printable_identifiers(tmp_path, field):
    text = identifier_catalog(field, '"Valid-id_1.0"')
    load(tmp_path, text)
    result = run_static_validation(tmp_path, text)
    assert result.returncode == 0, result.stdout


def test_invalid_implicit_timestamp_raises_the_documented_exception(tmp_path):
    header = 'schema_version: 1\ncatalog_id: c\nversion: 2026-02-30'
    with pytest.raises(CatalogConfigurationError, match="invalid YAML scalar value"):
        load(tmp_path, catalog_text(model_record(), header=header))


def test_valid_implicit_timestamp_is_still_a_type_error_not_a_crash(tmp_path):
    header = 'schema_version: 1\ncatalog_id: c\nversion: 2026-02-28'
    with pytest.raises(CatalogConfigurationError, match="version must be a string"):
        load(tmp_path, catalog_text(model_record(), header=header))
