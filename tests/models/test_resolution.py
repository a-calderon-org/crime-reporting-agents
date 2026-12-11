"""Tests of exact local snapshot resolution against synthetic Hugging Face caches."""

import os
import stat
from pathlib import Path

import pytest
from synthetic_models import REV_A, REV_B, make_snapshot, repository_dir, tree_state

from src.contracts.configuration import ModelCatalog, ModelCatalogEntry
from src.contracts.models import ModelReference
from src.models import (
    CacheAccessError,
    DisabledModelError,
    InvalidCacheLayoutError,
    InvalidModelIdentityError,
    ModelResolutionError,
    SnapshotNotFoundError,
    UndeclaredModelError,
    UnsupportedProviderError,
    resolve_local_snapshot,
)

MODEL_ID = "org/model-a"
MODEL = ModelReference("huggingface", MODEL_ID, REV_A)
OTHER = ModelReference("huggingface", "org/model-b", REV_B)


def make_catalog(*entries):
    return ModelCatalog("test_catalog", "1.0.0", tuple(entries))


CATALOG = make_catalog(
    ModelCatalogEntry("alpha", MODEL, True),
    ModelCatalogEntry("disabled", OTHER, False),
)


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    return root


def symlink(link: Path, target: Path | str):
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are not available")


# --- Success -----------------------------------------------------------------------------


def test_resolves_the_exact_snapshot(cache):
    snapshot = make_snapshot(cache, MODEL_ID, REV_A)
    assert resolve_local_snapshot(CATALOG, MODEL, cache) == snapshot.resolve()


def test_resolves_blob_backed_symlinked_config(cache):
    snapshot = make_snapshot(cache, MODEL_ID, REV_A, blob_backed=True)
    assert (snapshot / "config.json").is_symlink()
    assert resolve_local_snapshot(CATALOG, MODEL, cache) == snapshot.resolve()


def test_resolution_creates_and_modifies_nothing(cache):
    make_snapshot(cache, MODEL_ID, REV_A, blob_backed=True)
    before = tree_state(cache)
    resolve_local_snapshot(CATALOG, MODEL, cache)
    assert tree_state(cache) == before
    with pytest.raises(SnapshotNotFoundError):
        resolve_local_snapshot(make_catalog(ModelCatalogEntry("o", OTHER, True)), OTHER, cache)
    assert tree_state(cache) == before


def test_mutable_refs_are_not_consulted(cache):
    make_snapshot(cache, MODEL_ID, REV_B)
    (repository_dir(cache, MODEL_ID) / "refs" / "main").write_text(REV_B, encoding="utf-8")
    with pytest.raises(SnapshotNotFoundError, match="snapshot directory"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


# --- Authorization -----------------------------------------------------------------------


def test_undeclared_model_is_rejected_before_touching_the_filesystem(tmp_path):
    undeclared = ModelReference("huggingface", "org/unknown", REV_A)
    with pytest.raises(UndeclaredModelError):
        resolve_local_snapshot(CATALOG, undeclared, tmp_path / "does-not-exist")


def test_mismatched_revision_is_undeclared_even_if_cached(cache):
    make_snapshot(cache, MODEL_ID, REV_B)
    with pytest.raises(UndeclaredModelError):
        resolve_local_snapshot(CATALOG, ModelReference("huggingface", MODEL_ID, REV_B), cache)


def test_unknown_revision_never_stands_for_a_declared_one(cache):
    make_snapshot(cache, MODEL_ID, REV_A)
    with pytest.raises(InvalidModelIdentityError):
        resolve_local_snapshot(CATALOG, ModelReference("huggingface", MODEL_ID), cache)


def test_disabled_model_is_rejected_even_if_cached(cache):
    make_snapshot(cache, "org/model-b", REV_B)
    with pytest.raises(DisabledModelError, match="disabled"):
        resolve_local_snapshot(CATALOG, OTHER, cache)


@pytest.mark.parametrize(
    "reference, error",
    [
        (ModelReference("openai", MODEL_ID, REV_A), UnsupportedProviderError),
        (ModelReference("huggingface", "../model", REV_A), InvalidModelIdentityError),
        (ModelReference("huggingface", "org/model/../x", REV_A), InvalidModelIdentityError),
        (ModelReference("huggingface", "https://x.test/a", REV_A), InvalidModelIdentityError),
        (ModelReference("huggingface", "/etc/passwd", REV_A), InvalidModelIdentityError),
        (ModelReference("huggingface", MODEL_ID, "main"), InvalidModelIdentityError),
        (ModelReference("huggingface", MODEL_ID, REV_A[:7]), InvalidModelIdentityError),
    ],
)
def test_invalid_requests_never_reach_the_filesystem(tmp_path, reference, error):
    # A catalog assembled directly from contracts cannot widen the operational policy.
    permissive = make_catalog(ModelCatalogEntry("x", reference, True))
    with pytest.raises(error):
        resolve_local_snapshot(permissive, reference, tmp_path / "does-not-exist")


def test_arguments_are_type_checked(cache):
    with pytest.raises(TypeError):
        resolve_local_snapshot(None, MODEL, cache)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_local_snapshot(CATALOG, "org/model-a", cache)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        resolve_local_snapshot(CATALOG, MODEL, str(cache))  # type: ignore[arg-type]


def test_resolution_errors_share_a_base(cache):
    with pytest.raises(ModelResolutionError):
        resolve_local_snapshot(CATALOG, MODEL, cache)


# --- Missing artifacts ------------------------------------------------------------------


def test_missing_cache_root(tmp_path):
    with pytest.raises(SnapshotNotFoundError, match="cache root") as error:
        resolve_local_snapshot(CATALOG, MODEL, tmp_path / "private-cache")
    assert "private-cache" not in str(error.value)


def test_cache_root_that_is_a_file(tmp_path):
    file = tmp_path / "file"
    file.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidCacheLayoutError, match="not a directory"):
        resolve_local_snapshot(CATALOG, MODEL, file)


def test_missing_repository_directory(cache):
    make_snapshot(cache, "org/other-repository", REV_A)
    with pytest.raises(SnapshotNotFoundError, match="repository directory"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_missing_snapshots_directory(cache):
    (repository_dir(cache, MODEL_ID) / "blobs").mkdir(parents=True)
    with pytest.raises(SnapshotNotFoundError, match="snapshots directory"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_different_cached_revision_is_not_substituted(cache):
    make_snapshot(cache, MODEL_ID, REV_B)
    with pytest.raises(SnapshotNotFoundError, match="snapshot directory"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_missing_config_artifact(cache):
    (make_snapshot(cache, MODEL_ID, REV_A) / "config.json").unlink()
    with pytest.raises(SnapshotNotFoundError, match="config.json"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_config_artifact_that_is_a_directory(cache):
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    config.mkdir()
    with pytest.raises(InvalidCacheLayoutError, match="not a regular file"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_config_artifact_that_is_a_fifo(cache):
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    try:
        os.mkfifo(config)
    except (AttributeError, OSError):
        pytest.skip("named pipes are not available")
    with pytest.raises(InvalidCacheLayoutError, match="not a regular file"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


# --- Symbolic links and containment -----------------------------------------------------


def test_broken_symlink_artifact(cache):
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    symlink(config, Path("..") / ".." / "blobs" / "missing")
    with pytest.raises(InvalidCacheLayoutError, match="broken symbolic link"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_symlink_loop_artifact(cache):
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    symlink(config, "config.json")
    with pytest.raises(InvalidCacheLayoutError, match="loop|broken"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_symlink_escaping_the_repository_blobs(cache, tmp_path):
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    symlink(config, outside)
    with pytest.raises(InvalidCacheLayoutError, match="outside the repository blobs"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_symlink_to_another_repositorys_blobs_is_rejected(cache):
    make_snapshot(cache, "org/model-b", REV_B, blob_backed=True)
    other_blob = next((repository_dir(cache, "org/model-b") / "blobs").iterdir())
    config = make_snapshot(cache, MODEL_ID, REV_A) / "config.json"
    config.unlink()
    symlink(config, other_blob)
    with pytest.raises(InvalidCacheLayoutError, match="outside the repository blobs"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_symlink_to_a_directory_blob_is_not_a_regular_file(cache):
    snapshot = make_snapshot(cache, MODEL_ID, REV_A)
    (snapshot / "config.json").unlink()
    blob_dir = repository_dir(cache, MODEL_ID) / "blobs" / "dir"
    blob_dir.mkdir()
    symlink(snapshot / "config.json", blob_dir)
    with pytest.raises(InvalidCacheLayoutError, match="not a regular file"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_repository_directory_escaping_the_cache(cache, tmp_path):
    outside = tmp_path / "outside-repo"
    make_snapshot(outside, MODEL_ID, REV_A)
    symlink(repository_dir(cache, MODEL_ID), repository_dir(outside, MODEL_ID))
    with pytest.raises(InvalidCacheLayoutError, match="escapes"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_snapshot_directory_escaping_the_repository(cache, tmp_path):
    repo = repository_dir(cache, MODEL_ID)
    (repo / "snapshots").mkdir(parents=True)
    (repo / "blobs").mkdir()
    real = tmp_path / "elsewhere"
    real.mkdir()
    (real / "config.json").write_text("{}", encoding="utf-8")
    symlink(repo / "snapshots" / REV_A, real)
    with pytest.raises(InvalidCacheLayoutError, match="escapes"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_snapshots_directory_escaping_the_repository(cache, tmp_path):
    repo = repository_dir(cache, MODEL_ID)
    repo.mkdir(parents=True)
    real = tmp_path / "real-snapshots"
    (real / REV_A).mkdir(parents=True)
    symlink(repo / "snapshots", real)
    with pytest.raises(InvalidCacheLayoutError, match="escapes"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_blob_backed_config_requires_a_blobs_directory(cache):
    snapshot = make_snapshot(cache, MODEL_ID, REV_A, blob_backed=True)
    blobs = repository_dir(cache, MODEL_ID) / "blobs"
    for item in blobs.iterdir():
        item.unlink()
    blobs.rmdir()
    with pytest.raises(InvalidCacheLayoutError, match="broken symbolic link"):
        resolve_local_snapshot(CATALOG, MODEL, cache)
    assert snapshot.exists()


def test_symlinked_cache_root_is_the_authorized_location(cache, tmp_path):
    snapshot = make_snapshot(cache, MODEL_ID, REV_A)
    alias = tmp_path / "cache-link"
    symlink(alias, cache)
    assert resolve_local_snapshot(CATALOG, MODEL, alias) == snapshot.resolve()


# --- Filesystem access failures ---------------------------------------------------------


def test_access_failure_resolving_the_cache_root(cache, monkeypatch):
    original = Path.resolve

    def denied(self, strict=False):
        if self == cache:
            raise PermissionError(13, "denied")
        return original(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", denied)
    with pytest.raises(CacheAccessError, match="cache root") as error:
        resolve_local_snapshot(CATALOG, MODEL, cache)
    assert str(cache) not in str(error.value)


def test_access_failure_inspecting_the_artifact(cache, monkeypatch):
    make_snapshot(cache, MODEL_ID, REV_A)
    original = Path.lstat

    def denied(self, **kwargs):
        if self.name == "config.json":
            raise PermissionError(13, "denied")
        return original(self, **kwargs)

    monkeypatch.setattr(Path, "lstat", denied)
    with pytest.raises(CacheAccessError, match="config.json"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


def test_unreadable_config_artifact(cache, monkeypatch):
    make_snapshot(cache, MODEL_ID, REV_A)
    import builtins

    original = builtins.open

    def denied(file, *args, **kwargs):
        if Path(file).name == "config.json":
            raise PermissionError(13, "denied")
        return original(file, *args, **kwargs)

    monkeypatch.setattr("src.models.resolution.open", denied, raising=False)
    with pytest.raises(CacheAccessError, match="cannot be read"):
        resolve_local_snapshot(CATALOG, MODEL, cache)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs POSIX permissions")
def test_real_permission_denied_on_the_snapshots_directory(cache):
    make_snapshot(cache, MODEL_ID, REV_A)
    snapshots = repository_dir(cache, MODEL_ID) / "snapshots"
    snapshots.chmod(0)
    try:
        with pytest.raises(CacheAccessError):
            resolve_local_snapshot(CATALOG, MODEL, cache)
    finally:
        snapshots.chmod(stat.S_IRWXU)


def test_redirected_blobs_directory_is_rejected(cache, tmp_path):
    # Valid repository, snapshot and exact revision; config.json is a readable regular
    # file reached through a blobs directory that was independently redirected outside.
    snapshot = make_snapshot(cache, MODEL_ID, REV_A)
    repo = repository_dir(cache, MODEL_ID)
    (repo / "blobs").rmdir()
    external = tmp_path / "external-blobs"
    external.mkdir()
    (external / "config-blob").write_text("{}", encoding="utf-8")
    symlink(repo / "blobs", external)
    (snapshot / "config.json").unlink()
    symlink(snapshot / "config.json", Path("..") / ".." / "blobs" / "config-blob")
    assert (snapshot / "config.json").read_text(encoding="utf-8") == "{}"
    with pytest.raises(InvalidCacheLayoutError, match="escapes"):
        resolve_local_snapshot(CATALOG, MODEL, cache)
