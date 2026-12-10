"""Reusable context distribution declarations.

A declaration names semantic fact keys, not the fact identifiers of a case, so
it can be stated before any case exists. The case-specific form remains the
orchestration ``ContextDistributionPolicy``. Nothing here resolves a
declaration against a case or builds a prompt.
"""

from dataclasses import dataclass

from ..orchestration import FactProjection
from ._validation import (
    freeze_identifiers,
    freeze_instances,
    require_identifier,
    require_instance,
    require_unique,
)
from .enums import FactAccess


@dataclass(frozen=True)
class ContextRule:
    """The context one report-generation consumer may receive.

    Fact access and access to earlier generated sections are independent.
    Earlier generated narrative can reveal information beyond the facts a
    consumer was authorized to receive.

    Attributes:
        consumer_id: An agent identifier, or the monolithic generator.
        fact_access: ``ALL_FACTS`` or ``SELECTED_KEYS``.
        fact_keys: Authorized ``CaseFact.key`` values. Must be empty for
            ``ALL_FACTS``; may be empty for ``SELECTED_KEYS``, which then
            authorizes no fact.
        fact_projection: ``FIXED`` or ``SUBSET`` of the authorized facts.
        previous_section_sources: Agents whose earlier sections may be
            supplied. Empty means none. The consumer itself is never a source.
    """

    consumer_id: str
    fact_access: FactAccess
    fact_keys: tuple[str, ...]
    fact_projection: FactProjection
    previous_section_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        require_identifier(self.consumer_id, "consumer_id")
        require_instance(self.fact_access, FactAccess, "fact_access")
        keys = freeze_identifiers(self.fact_keys, "fact_keys")
        if self.fact_access is FactAccess.ALL_FACTS and keys:
            raise ValueError("all_facts access must not list fact_keys")
        require_instance(self.fact_projection, FactProjection, "fact_projection")
        sources = freeze_identifiers(self.previous_section_sources, "previous_section_sources")
        if self.consumer_id in sources:
            raise ValueError("a consumer must not be a source of its own previous sections")
        object.__setattr__(self, "fact_keys", keys)
        object.__setattr__(self, "previous_section_sources", sources)


@dataclass(frozen=True)
class ContextConfiguration:
    """Explicit context rules, at most one per consumer."""

    rules: tuple[ContextRule, ...]

    def __post_init__(self) -> None:
        rules = freeze_instances(self.rules, ContextRule, "rules")
        if not rules:
            raise ValueError("rules must contain at least one context rule")
        require_unique([rule.consumer_id for rule in rules], "context rule consumers")
        object.__setattr__(self, "rules", rules)

    def rule_for(self, consumer_id: str) -> ContextRule | None:
        """The rule of ``consumer_id``, or ``None`` when there is none."""
        return next((rule for rule in self.rules if rule.consumer_id == consumer_id), None)
