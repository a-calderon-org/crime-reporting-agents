"""Strict loading of the local model catalog.

Reads one versioned YAML declaration, validates it against the operational
policy of the local catalog and builds the existing ``ModelCatalog`` contracts.
Nothing is downloaded, resolved on disk or loaded: a valid catalog needs no
model cache, weights, inference runtime, GPU or network.

The operational policy is stricter than the generic contracts: only the
``huggingface`` provider identifier is accepted, every model needs an exact
40-character lowercase hexadecimal commit revision, and the YAML must not use
anchors, aliases, merge keys or explicit tags. Invalid input is rejected and
never normalized.

Depends on ``src.contracts``, the standard library and PyYAML.
"""

import re
from pathlib import Path
from typing import Any

import yaml

from ..contracts.configuration import ModelCatalog, ModelCatalogEntry
from ..contracts.models import ModelReference

SUPPORTED_SCHEMA_VERSION = 1
OPERATIONAL_PROVIDER_ID = "huggingface"

_CATALOG_FIELDS = frozenset({"schema_version", "catalog_id", "version", "models"})
_MODEL_FIELDS = frozenset({"name", "provider", "model_id", "revision", "enabled"})
_REVISION = re.compile(r"[0-9a-f]{40}")
# One repository-name component: ASCII letters, digits, '.', '_' and '-', starting
# and ending with a letter or digit. Consecutive '--' and '..' are rejected below.
_COMPONENT = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?")
_YAML_1_1_BOOLEANS = frozenset({"yes", "no", "on", "off"})


class ModelCatalogError(Exception):
    """Base class of every operational model catalog failure."""


class CatalogConfigurationError(ModelCatalogError):
    """The catalog declaration is unreadable, malformed or violates the schema."""


class UnsupportedProviderError(CatalogConfigurationError):
    """The provider identifier is not accepted by the local operational catalog."""


class InvalidModelIdentityError(CatalogConfigurationError):
    """The model identifier or revision violates the operational identity policy."""


def validate_model_id(model_id: Any) -> tuple[str, str]:
    """Return ``(namespace, repository)`` of a ``namespace/repository`` identifier.

    Only the form ``namespace/repository`` is supported. Each component consists
    of ASCII letters, digits, ``.``, ``_`` and ``-``, starts and ends with a
    letter or digit, has at most 96 characters and contains neither ``--`` (the
    cache directory separator) nor ``..``. URLs, absolute paths, backslashes,
    traversal components and extra separators therefore cannot be expressed.
    """
    if type(model_id) is not str:
        raise InvalidModelIdentityError("model_id must be a string")
    parts = model_id.split("/")
    if len(parts) != 2:
        raise InvalidModelIdentityError("model_id must have the form 'namespace/repository'")
    for part in parts:
        if (
            not _COMPONENT.fullmatch(part)
            or "--" in part
            or ".." in part
            or not part.isascii()
        ):
            raise InvalidModelIdentityError(
                "model_id components may contain only ASCII letters, digits, '.', '_' and "
                "'-', must start and end with a letter or digit, and must not contain "
                "'--' or '..'"
            )
    return parts[0], parts[1]


def validate_revision(revision: Any) -> str:
    """Return ``revision`` if it is a full lowercase hexadecimal commit identifier."""
    if revision is None:
        raise InvalidModelIdentityError("revision is required and must not be null")
    if type(revision) is not str:
        raise InvalidModelIdentityError("revision must be a string")
    if not _REVISION.fullmatch(revision):
        raise InvalidModelIdentityError(
            "revision must be a full 40-character lowercase hexadecimal commit identifier"
        )
    return revision


def validate_operational_reference(model: ModelReference) -> None:
    """Apply the local operational identity policy to an existing reference."""
    if model.provider_id != OPERATIONAL_PROVIDER_ID:
        raise UnsupportedProviderError(
            f"provider must be {OPERATIONAL_PROVIDER_ID!r} in the local operational catalog"
        )
    validate_model_id(model.model_id)
    validate_revision(model.revision)


def load_model_catalog(path: Path) -> ModelCatalog:
    """Load and validate the operational local model catalog at ``path``.

    Raises:
        CatalogConfigurationError: The file is unreadable or invalid.
        UnsupportedProviderError: A provider other than ``huggingface`` is declared.
        InvalidModelIdentityError: A model identifier or revision is invalid.
    """
    if not isinstance(path, Path):
        raise TypeError(f"path must be a Path, got {type(path).__name__}")
    try:
        text = path.read_bytes().decode("utf-8")
    except OSError as error:
        raise CatalogConfigurationError(
            f"the catalog file {path.name!r} cannot be read ({type(error).__name__})"
        ) from None
    except UnicodeDecodeError:
        raise CatalogConfigurationError("the catalog must be UTF-8 text") from None

    document = _parse_single_document(text)
    return _build_catalog(document)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe loader that rejects duplicate mapping keys instead of keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen = set()
        for key_node, _ in node.value:
            try:
                key = self.construct_object(key_node, deep=True)
                hash(key)
            except TypeError:
                raise CatalogConfigurationError(
                    f"unhashable mapping key at line {key_node.start_mark.line + 1}"
                ) from None
            if key in seen:
                raise CatalogConfigurationError(
                    f"duplicate mapping key {key!r} at line {key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _parse_single_document(text: str) -> Any:
    try:
        _reject_unsafe_syntax(text)
        try:
            document = yaml.load(text, Loader=_UniqueKeyLoader)
        except ValueError:
            # Implicit scalar construction can fail, e.g. a timestamp with an impossible date.
            raise CatalogConfigurationError("invalid YAML scalar value") from None
    except CatalogConfigurationError:
        raise
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        if isinstance(error, yaml.composer.ComposerError) and "single document" in str(error):
            raise CatalogConfigurationError(
                "the catalog must contain exactly one YAML document"
            ) from None
        raise CatalogConfigurationError(f"malformed YAML{where}") from None
    if document is None:
        raise CatalogConfigurationError("the catalog document is empty")
    return document


def _reject_unsafe_syntax(text: str) -> None:
    """Reject anchors, aliases, merge keys, explicit tags and YAML 1.1 Booleans."""
    for event in yaml.parse(text, Loader=yaml.SafeLoader):
        line = event.start_mark.line + 1
        if isinstance(event, yaml.AliasEvent):
            raise CatalogConfigurationError(f"YAML aliases are not allowed (line {line})")
        if getattr(event, "anchor", None) is not None:
            raise CatalogConfigurationError(f"YAML anchors are not allowed (line {line})")
        if getattr(event, "tag", None) is not None:
            raise CatalogConfigurationError(f"explicit YAML tags are not allowed (line {line})")
        if isinstance(event, yaml.ScalarEvent) and event.implicit[0]:
            if event.value == "<<":
                raise CatalogConfigurationError(f"YAML merge keys are not allowed (line {line})")
            if event.value.lower() in _YAML_1_1_BOOLEANS:
                raise CatalogConfigurationError(
                    f"ambiguous Boolean value {event.value!r}; use true or false (line {line})"
                )


def _require_fields(mapping: Any, expected: frozenset, label: str) -> dict:
    if type(mapping) is not dict:
        raise CatalogConfigurationError(f"{label} must be a mapping")
    missing = sorted(expected - mapping.keys())
    if missing:
        raise CatalogConfigurationError(f"{label} is missing required fields: {', '.join(missing)}")
    unknown = [key for key in mapping if type(key) is not str or key not in expected]
    if unknown:
        names = ", ".join(sorted(repr(key) for key in unknown))
        raise CatalogConfigurationError(f"{label} has unknown fields: {names}")
    return mapping


def _require_string(value: Any, field: str, label: str) -> str:
    if type(value) is not str:
        raise CatalogConfigurationError(f"{label}: {field} must be a string")
    if not value.strip():
        raise CatalogConfigurationError(f"{label}: {field} must not be empty")
    return value


def _build_catalog(document: Any) -> ModelCatalog:
    document = _require_fields(document, _CATALOG_FIELDS, "the catalog")

    schema_version = document["schema_version"]
    if type(schema_version) is not int:
        raise CatalogConfigurationError("schema_version must be an integer")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise CatalogConfigurationError(
            f"unsupported schema_version {schema_version}; only "
            f"{SUPPORTED_SCHEMA_VERSION} is supported"
        )
    catalog_id = _require_string(document["catalog_id"], "catalog_id", "the catalog")
    version = _require_string(document["version"], "version", "the catalog")

    records = document["models"]
    if type(records) is not list:
        raise CatalogConfigurationError("models must be a list")
    if not records:
        raise CatalogConfigurationError("models must contain at least one model")

    entries = []
    for number, record in enumerate(records, start=1):
        entries.append(_build_entry(record, f"model #{number}"))

    try:
        return ModelCatalog(catalog_id=catalog_id, version=version, entries=tuple(entries))
    except (TypeError, ValueError) as error:
        raise CatalogConfigurationError(f"invalid catalog: {error}") from None


def _build_entry(record: Any, label: str) -> ModelCatalogEntry:
    record = _require_fields(record, _MODEL_FIELDS, label)
    alias = _require_string(record["name"], "name", label)
    provider = _require_string(record["provider"], "provider", label)
    model_id = _require_string(record["model_id"], "model_id", label)
    if type(record["enabled"]) is not bool:
        raise CatalogConfigurationError(f"{label}: enabled must be a Boolean")

    if provider != OPERATIONAL_PROVIDER_ID:
        raise UnsupportedProviderError(
            f"{label}: provider must be {OPERATIONAL_PROVIDER_ID!r} in the local "
            "operational catalog"
        )
    try:
        validate_model_id(model_id)
        revision = validate_revision(record["revision"])
    except InvalidModelIdentityError as error:
        raise InvalidModelIdentityError(f"{label}: {error}") from None

    try:
        return ModelCatalogEntry(
            alias=alias,
            model=ModelReference(provider, model_id, revision),
            enabled=record["enabled"],
        )
    except (TypeError, ValueError) as error:
        raise CatalogConfigurationError(f"{label}: {error}") from None
