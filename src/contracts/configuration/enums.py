"""Controlled categories of the configuration contracts.

All members carry stable lowercase string values suitable for declarative
configuration. Configuration, model, agent and fact identifiers are
deliberately not enumerated: they remain extensible strings.
"""

from enum import StrEnum


class ConfigurationStatus(StrEnum):
    """Completeness declared for a configuration.

    ``READY`` means structurally complete. It does not mean executable.
    """

    DRAFT = "draft"
    READY = "ready"


class ArchitectureVariant(StrEnum):
    """Arrangement of the report-generation models."""

    MONOLITHIC = "monolithic"
    SINGLE_MODEL_MULTI_AGENT = "single_model_multi_agent"
    MULTI_MODEL_MULTI_AGENT = "multi_model_multi_agent"


class SkillMode(StrEnum):
    """Whether report-generation agents run with their assigned skills."""

    ENABLED = "enabled"
    DISABLED = "disabled"


class FactAccess(StrEnum):
    """Which case facts a consumer may receive.

    Access to previously generated sections is configured separately.
    """

    ALL_FACTS = "all_facts"
    SELECTED_KEYS = "selected_keys"


class BudgetComparisonMode(StrEnum):
    """How computational resources are controlled in a comparison."""

    EQUIVALENT = "equivalent"
    NATURAL = "natural"


class ResourceDimension(StrEnum):
    """An aggregate resource of one report-generation run that can be limited.

    Each value is the name of the matching ``ResourceLimits`` field and fixes
    its unit: inference calls or tokens.
    """

    TOTAL_INFERENCE_CALLS = "total_inference_calls"
    TOTAL_INPUT_TOKENS = "total_input_tokens"
    TOTAL_OUTPUT_TOKENS = "total_output_tokens"


class UnsupportedParameterAction(StrEnum):
    """What an unsupported requested parameter must lead to."""

    FAIL = "fail"
