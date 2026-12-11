"""Operational local model catalog.

Loads and validates the versioned local model catalog and resolves explicitly
requested, authorized models to snapshots in an existing local Hugging Face
cache. It downloads nothing, loads no model and runs no inference; the future
``LocalModelProvider`` is not part of this package yet.

Depends on ``src.contracts``, the standard library and, for loading, PyYAML.
"""

from .configuration import (
    OPERATIONAL_PROVIDER_ID,
    SUPPORTED_SCHEMA_VERSION,
    CatalogConfigurationError,
    InvalidModelIdentityError,
    ModelCatalogError,
    UnsupportedProviderError,
    load_model_catalog,
)
from .resolution import (
    CacheAccessError,
    DisabledModelError,
    InvalidCacheLayoutError,
    ModelResolutionError,
    SnapshotNotFoundError,
    UndeclaredModelError,
    resolve_local_snapshot,
)

__all__ = [
    "CacheAccessError",
    "CatalogConfigurationError",
    "DisabledModelError",
    "InvalidCacheLayoutError",
    "InvalidModelIdentityError",
    "ModelCatalogError",
    "ModelResolutionError",
    "OPERATIONAL_PROVIDER_ID",
    "SUPPORTED_SCHEMA_VERSION",
    "SnapshotNotFoundError",
    "UndeclaredModelError",
    "UnsupportedProviderError",
    "load_model_catalog",
    "resolve_local_snapshot",
]
