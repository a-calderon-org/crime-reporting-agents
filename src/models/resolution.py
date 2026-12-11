"""Exclusively local, read-only resolution of cached model snapshots.

Resolves the exact declared revision of an authorized model inside an
explicitly supplied Hugging Face cache root:

    <cache_root>/models--<namespace>--<repository>/{blobs,refs,snapshots/<revision>}

Resolution never downloads, creates, repairs or modifies anything, consults no
mutable ref, searches no other revision, repository or cache root, and uses no
Hugging Face client, Transformers, PyTorch or network.

A successful result means only that the exact snapshot directory exists inside
the authorized cache and contains a readable regular ``config.json``. It does
not show that weights or tokenizer files are complete, that content is intact or
that the model can be loaded.
"""

import os
import stat
from pathlib import Path

from ..contracts.configuration import ModelCatalog
from ..contracts.models import ModelReference
from .configuration import (
    ModelCatalogError,
    validate_model_id,
    validate_operational_reference,
)

REQUIRED_ARTIFACT = "config.json"


class ModelResolutionError(ModelCatalogError):
    """Base class of failures to authorize or locate a requested model."""


class UndeclaredModelError(ModelResolutionError):
    """The requested model identity is not declared in the catalog."""


class DisabledModelError(ModelResolutionError):
    """The requested model is declared but not enabled for assignment."""


class SnapshotNotFoundError(ModelResolutionError):
    """The cache root, repository, snapshot or required artifact does not exist."""


class InvalidCacheLayoutError(ModelResolutionError):
    """The cache does not have the supported layout, or escapes its authorized location."""


class CacheAccessError(ModelResolutionError):
    """The filesystem refused or failed an access that was needed for resolution."""


def resolve_local_snapshot(catalog: ModelCatalog, model: ModelReference, cache_root: Path) -> Path:
    """Resolve the local snapshot directory of an explicitly requested model.

    ``model`` must be declared in ``catalog`` with exactly the same provider,
    model identifier and revision, and its entry must be enabled. No alternative
    model or revision is ever selected.

    Args:
        catalog: The validated catalog that authorizes the request.
        model: Exact identity requested for execution.
        cache_root: Existing Hugging Face cache root, supplied by the caller.

    Returns:
        The resolved snapshot directory.

    Raises:
        UnsupportedProviderError: The provider is not ``huggingface``.
        InvalidModelIdentityError: The identifier or revision violates the policy.
        UndeclaredModelError: No catalog entry declares exactly ``model``.
        DisabledModelError: The matching entry is not enabled.
        SnapshotNotFoundError: The cache root, repository, snapshot or
            ``config.json`` does not exist.
        InvalidCacheLayoutError: The cache layout is unsupported or unsafe.
        CacheAccessError: The filesystem denied or failed a required access.
    """
    if not isinstance(catalog, ModelCatalog):
        raise TypeError(f"catalog must be a ModelCatalog, got {type(catalog).__name__}")
    if not isinstance(model, ModelReference):
        raise TypeError(f"model must be a ModelReference, got {type(model).__name__}")
    if not isinstance(cache_root, Path):
        raise TypeError(f"cache_root must be a Path, got {type(cache_root).__name__}")

    validate_operational_reference(model)
    entry = catalog.entry_for(model)
    if entry is None:
        raise UndeclaredModelError(
            f"model {model.model_id!r} at revision {model.revision!r} is not declared "
            "in the catalog"
        )
    if not entry.enabled:
        raise DisabledModelError(f"model {entry.alias!r} is disabled and cannot be resolved")

    assert model.revision is not None  # Guaranteed by validate_operational_reference.
    return _locate_snapshot(model.model_id, model.revision, cache_root)


def _locate_snapshot(model_id: str, revision: str, cache_root: Path) -> Path:
    """Filesystem lookup only. Callers must have authorized the request first."""
    namespace, repository = validate_model_id(model_id)

    root = _resolve(cache_root, "cache root", require_dir=True)
    repo_dir = _contained(root, f"models--{namespace}--{repository}", "repository directory")
    snapshots = _contained(repo_dir, "snapshots", "snapshots directory")
    snapshot = _contained(snapshots, revision, "snapshot directory")
    blobs = repo_dir / "blobs"
    _check_required_artifact(snapshot / REQUIRED_ARTIFACT, blobs)
    return snapshot


def _resolve(path: Path, what: str, *, require_dir: bool) -> Path:
    """Strictly resolve ``path`` and map filesystem failures to explicit errors."""
    try:
        resolved = path.resolve(strict=True)
        is_dir = resolved.is_dir()
    except FileNotFoundError:
        raise SnapshotNotFoundError(f"the {what} does not exist") from None
    except NotADirectoryError:
        raise InvalidCacheLayoutError(f"the {what} has an unsupported layout") from None
    except RuntimeError:
        raise InvalidCacheLayoutError(f"the {what} contains a symbolic link loop") from None
    except OSError as error:
        raise CacheAccessError(f"the {what} cannot be accessed ({type(error).__name__})") from None
    if require_dir and not is_dir:
        raise InvalidCacheLayoutError(f"the {what} is not a directory")
    return resolved


def _contained(parent: Path, name: str, what: str) -> Path:
    """Resolve ``parent/name`` as a directory that is exactly that child of ``parent``."""
    resolved = _resolve(parent / name, what, require_dir=True)
    if resolved != parent / name:
        raise InvalidCacheLayoutError(f"the {what} escapes its authorized cache location")
    return resolved


def _check_required_artifact(artifact: Path, blobs: Path) -> None:
    try:
        mode = artifact.lstat().st_mode
    except FileNotFoundError:
        raise SnapshotNotFoundError(
            f"the required artifact {REQUIRED_ARTIFACT!r} is missing from the snapshot"
        ) from None
    except OSError as error:
        raise CacheAccessError(
            f"the required artifact {REQUIRED_ARTIFACT!r} cannot be accessed "
            f"({type(error).__name__})"
        ) from None

    if stat.S_ISLNK(mode):
        try:
            target = artifact.resolve(strict=True)
        except FileNotFoundError:
            raise InvalidCacheLayoutError(
                f"the required artifact {REQUIRED_ARTIFACT!r} is a broken symbolic link"
            ) from None
        except RuntimeError:
            raise InvalidCacheLayoutError(
                f"the required artifact {REQUIRED_ARTIFACT!r} is a symbolic link loop"
            ) from None
        except OSError as error:
            raise CacheAccessError(
                f"the required artifact {REQUIRED_ARTIFACT!r} cannot be accessed "
                f"({type(error).__name__})"
            ) from None
        blobs_dir = _contained(blobs.parent, blobs.name, "blobs directory")
        if not target.is_relative_to(blobs_dir):
            raise InvalidCacheLayoutError(
                f"the required artifact {REQUIRED_ARTIFACT!r} links outside the repository blobs"
            )
        path = target
    else:
        path = artifact

    try:
        regular = stat.S_ISREG(path.stat().st_mode)
        if regular:
            with open(path, "rb") as stream:
                stream.read(0)
    except FileNotFoundError:
        raise InvalidCacheLayoutError(
            f"the required artifact {REQUIRED_ARTIFACT!r} is a broken symbolic link"
        ) from None
    except OSError as error:
        raise CacheAccessError(
            f"the required artifact {REQUIRED_ARTIFACT!r} cannot be read ({type(error).__name__})"
        ) from None
    if not regular:
        raise InvalidCacheLayoutError(
            f"the required artifact {REQUIRED_ARTIFACT!r} is not a regular file"
        )


__all__ = [
    "CacheAccessError",
    "DisabledModelError",
    "InvalidCacheLayoutError",
    "ModelResolutionError",
    "REQUIRED_ARTIFACT",
    "SnapshotNotFoundError",
    "UndeclaredModelError",
    "resolve_local_snapshot",
]
