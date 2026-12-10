"""The authorized configuration of one execution."""

from dataclasses import dataclass

from ..configuration import (
    ArchitectureConfiguration,
    BudgetConfiguration,
    CompatibilityPolicy,
    ConversationConditions,
    ModelCatalog,
)
from ..errors import reject_sensitive_content
from ..experiments import ExperimentCondition, ParameterSelection, RepetitionPolicy
from ..models import ModelAssignment
from ._validation import (
    optional_instance,
    require_instance,
)
from .enums import ConsumerRole


@dataclass(frozen=True)
class AuthorizedConfiguration:
    """The conditions a run was authorized to execute under, kept by value.

    The configuration contracts themselves are held, so variant, model and skill
    assignments, orchestration, context rules, budget, conversation conditions,
    override policy and parameter selection are those declared, with their
    identifiers and versions. They include authored instructions. An identifier
    alone does not reconstruct a configuration that is not held here.

    These are declared conditions. What was requested and what took effect are
    execution evidence, and nothing here is changed to match it.

    Attributes:
        architecture: Architecture variant and consumer conditions.
        budget: Computational budget, or ``None`` when none was declared.
        conversation: Conversation conditions.
        compatibility: Parameter compatibility and override policy.
        parameter_selection: Declared selection of model-specific parameters.
        repetition: Seeds, repetitions and seed application.
        model_catalog: Catalog that names the configured model aliases.
    """

    architecture: ArchitectureConfiguration
    budget: BudgetConfiguration | None = None
    conversation: ConversationConditions | None = None
    compatibility: CompatibilityPolicy | None = None
    parameter_selection: ParameterSelection | None = None
    repetition: RepetitionPolicy | None = None
    model_catalog: ModelCatalog | None = None

    def __post_init__(self) -> None:
        require_instance(self.architecture, ArchitectureConfiguration, "architecture")
        optional_instance(self.budget, BudgetConfiguration, "budget")
        optional_instance(self.conversation, ConversationConditions, "conversation")
        optional_instance(self.compatibility, CompatibilityPolicy, "compatibility")
        optional_instance(self.parameter_selection, ParameterSelection, "parameter_selection")
        optional_instance(self.repetition, RepetitionPolicy, "repetition")
        optional_instance(self.model_catalog, ModelCatalog, "model_catalog")
        reject_sensitive_content(self, "AuthorizedConfiguration")

    @classmethod
    def from_condition(
        cls, condition: ExperimentCondition, model_catalog: ModelCatalog | None
    ) -> "AuthorizedConfiguration":
        """The configuration a declared experimental condition authorizes."""
        require_instance(condition, ExperimentCondition, "condition")
        return cls(
            condition.architecture,
            condition.budget,
            condition.conversation,
            condition.compatibility,
            condition.parameter_selection,
            condition.repetition,
            model_catalog,
        )

    def assignment_for(self, consumer_id: str) -> ModelAssignment | None:
        """The model assignment of ``consumer_id``, or ``None``."""
        return next(
            (a for a in self.architecture.model_assignments if a.consumer_id == consumer_id), None
        )

    def role_of(self, consumer_id: str) -> ConsumerRole | None:
        """The declared role of ``consumer_id``, or ``None`` when it is not declared."""
        architecture = self.architecture
        generator = architecture.generation and architecture.generation.generator_id
        if consumer_id == generator or consumer_id in architecture.agent_ids:
            return ConsumerRole.REPORT_GENERATION
        orchestrator = architecture.orchestrator
        if orchestrator is not None and consumer_id == orchestrator.orchestrator_id:
            return ConsumerRole.COORDINATION
        return None
