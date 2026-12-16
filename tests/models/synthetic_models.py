"""Synthetic catalogs and Hugging Face cache layouts for the model tests."""

import textwrap
from pathlib import Path

REV_A = "a" * 40
REV_B = "b" * 40
REV_C = "0123456789abcdef0123456789abcdef01234567"


def model_record(
    name="alpha",
    provider="huggingface",
    model_id="org/model-a",
    revision=f'"{REV_A}"',
    enabled="true",
):
    """One YAML model record. Values are inserted verbatim so tests can break them."""
    lines = [f"  - name: {name}", f"    provider: {provider}", f"    model_id: {model_id}"]
    if revision is not None:
        lines.append(f"    revision: {revision}")
    if enabled is not None:
        lines.append(f"    enabled: {enabled}")
    return "\n".join(lines)


def catalog_text(*records, header=None):
    header = (
        header
        if header is not None
        else 'schema_version: 1\ncatalog_id: test_catalog\nversion: "1.0.0"'
    )
    body = "\n\n".join(records) if records else "  []"
    return f"{header}\n\nmodels:\n{body}\n"


def write_catalog(directory: Path, text: str) -> Path:
    path = directory / "models.yaml"
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def repository_dir(cache_root: Path, model_id: str) -> Path:
    namespace, repository = model_id.split("/")
    return cache_root / f"models--{namespace}--{repository}"


def make_snapshot(
    cache_root: Path,
    model_id: str,
    revision: str,
    *,
    blob_backed=False,
    config_text="{}",
    tokenizer_config_text=None,
) -> Path:
    """Create a minimal synthetic snapshot with a ``config.json`` artifact.

    ``config_text`` is the content of ``config.json``; ``tokenizer_config_text``, when
    given, creates a ``tokenizer_config.json`` as well.
    """
    repo = repository_dir(cache_root, model_id)
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir(exist_ok=True)
    (repo / "refs").mkdir(exist_ok=True)
    if blob_backed:
        blob = repo / "blobs" / ("c" * 40)
        blob.write_text(config_text, encoding="utf-8")
        (snapshot / "config.json").symlink_to(Path("..") / ".." / "blobs" / blob.name)
    else:
        (snapshot / "config.json").write_text(config_text, encoding="utf-8")
    if tokenizer_config_text is not None:
        (snapshot / "tokenizer_config.json").write_text(tokenizer_config_text, encoding="utf-8")
    return snapshot


def tree_state(root: Path):
    """Names, kinds, sizes and modification times of everything under ``root``."""
    return sorted(
        (str(path.relative_to(root)), path.is_symlink(), path.lstat().st_size, path.lstat().st_mtime_ns)
        for path in [root, *root.rglob("*")]
    )
