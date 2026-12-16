"""Operational local model catalog.

Loads and validates the versioned local model catalog and resolves explicitly
requested, authorized models to snapshots in an existing local Hugging Face
cache, and provides ``LocalModelProvider``, the single concrete
``ModelProvider``. Importing this package downloads nothing, loads no model and
imports no inference runtime: Transformers and PyTorch are imported lazily and
only inside ``provider.py``, when a generation is executed.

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
from .provider import AttentionImplementation, LocalExecutionConfig, LocalModelProvider, Precision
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
    "AttentionImplementation",
    "CacheAccessError",
    "CatalogConfigurationError",
    "DisabledModelError",
    "InvalidCacheLayoutError",
    "InvalidModelIdentityError",
    "LocalExecutionConfig",
    "LocalModelProvider",
    "ModelCatalogError",
    "ModelResolutionError",
    "OPERATIONAL_PROVIDER_ID",
    "Precision",
    "SUPPORTED_SCHEMA_VERSION",
    "SnapshotNotFoundError",
    "UndeclaredModelError",
    "UnsupportedProviderError",
    "load_model_catalog",
    "resolve_local_snapshot",
]
