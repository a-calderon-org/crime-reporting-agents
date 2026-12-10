"""Configuration contracts: explicit, immutable operational configuration.

Depends on the Python standard library, ``src.domain`` and the public model,
skill, orchestration, input and conversation contracts. It does not depend on
the experiment contracts or on research profiles. It loads and parses no file,
resolves no reference, selects nothing and runs no inference.
"""

from .architecture import ArchitectureConfiguration, MonolithicGeneration
from .budgets import BudgetConfiguration, ResourceLimits
from .catalog import ModelCatalog, ModelCatalogEntry
from .compatibility import CompatibilityPolicy
from .consistency import (
    validate_context_policy,
    validate_equivalent_budgets,
    validate_model_assignments,
    validate_skill_definitions,
)
from .context import ContextConfiguration, ContextRule
from .conversation import ConversationConditions
from .enums import (
    ArchitectureVariant,
    BudgetComparisonMode,
    ConfigurationStatus,
    FactAccess,
    ResourceDimension,
    SkillMode,
    UnsupportedParameterAction,
)

__all__ = [
    "ArchitectureConfiguration",
    "ArchitectureVariant",
    "BudgetComparisonMode",
    "BudgetConfiguration",
    "CompatibilityPolicy",
    "ConfigurationStatus",
    "ContextConfiguration",
    "ContextRule",
    "ConversationConditions",
    "FactAccess",
    "ModelCatalog",
    "ModelCatalogEntry",
    "MonolithicGeneration",
    "ResourceDimension",
    "ResourceLimits",
    "SkillMode",
    "UnsupportedParameterAction",
    "validate_context_policy",
    "validate_equivalent_budgets",
    "validate_model_assignments",
    "validate_skill_definitions",
]
