"""The model catalog: which models a configuration may assign."""

from dataclasses import dataclass

from ..models import ModelReference
from ._validation import freeze_instances, require_identifier, require_instance, require_unique


@dataclass(frozen=True)
class ModelCatalogEntry:
    """One declared model.

    The fields correspond to a record of ``config/models.yaml``: ``alias`` to
    ``name``, ``model.provider_id`` to ``provider``, ``model.model_id`` to
    ``model_id`` and ``enabled`` to ``enabled``. A record without a revision
    corresponds to ``revision=None``, which means unknown.

    Attributes:
        alias: Catalog-wide unique name.
        model: Provider, model and revision identity.
        enabled: Whether the model may be assigned.
    """

    alias: str
    model: ModelReference
    enabled: bool

    def __post_init__(self) -> None:
        require_identifier(self.alias, "alias")
        require_instance(self.model, ModelReference, "model")
        require_instance(self.enabled, bool, "enabled")


@dataclass(frozen=True)
class ModelCatalog:
    """A versioned set of declared models.

    Nothing is loaded, discovered or resolved, and a declared model does not
    have to be used. Assignments are matched to entries by exact
    ``ModelReference`` equality, so an unknown revision never stands for a
    specified one. Two entries with the same reference are rejected because an
    assignment could not be attributed to one of them.

    Attributes:
        catalog_id: Externally assigned identifier.
        version: Externally supplied version.
        entries: At least one entry, with unique aliases and model references.
    """

    catalog_id: str
    version: str
    entries: tuple[ModelCatalogEntry, ...]

    def __post_init__(self) -> None:
        require_identifier(self.catalog_id, "catalog_id")
        require_identifier(self.version, "version")
        entries = freeze_instances(self.entries, ModelCatalogEntry, "entries")
        if not entries:
            raise ValueError("entries must contain at least one model")
        require_unique([entry.alias for entry in entries], "model aliases")
        require_unique([entry.model for entry in entries], "model references")
        object.__setattr__(self, "entries", entries)

    def entry(self, alias: str) -> ModelCatalogEntry | None:
        """The entry named ``alias``, or ``None``."""
        return next((item for item in self.entries if item.alias == alias), None)

    def entry_for(self, model: ModelReference) -> ModelCatalogEntry | None:
        """The entry declaring exactly ``model``, or ``None``."""
        return next((item for item in self.entries if item.model == model), None)
