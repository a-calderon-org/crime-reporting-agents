"""Experimental conditions."""

from dataclasses import dataclass

from ..configuration import (
    ArchitectureConfiguration,
    BudgetConfiguration,
    CompatibilityPolicy,
    ConfigurationStatus,
    ConversationConditions,
)
from ._validation import (
    optional_instance,
    require_identifier,
    require_instance,
)
from .datasets import ParameterSelection, SyntheticDatasetReference
from .enums import DatasetSplit, SeedApplication
from .repetition import RepetitionPolicy


@dataclass(frozen=True)
class ExperimentCondition:
    """One explicitly declared experimental condition.

    Model assignments, inference parameters, skills, orchestration and context
    are those of ``architecture``; nothing is repeated or defaulted here. All
    values are requested conditions, not effective execution conditions.

    Report-generation roles may request different parameters, whichever models
    they use. Whether parameters depend on the model can only be seen between
    conditions, so ``validate_comparison`` checks it.

    A ``DRAFT`` may leave decisions open but may not contradict itself. A
    ``READY`` condition has nothing in ``unresolved``. Readiness is structural:
    it does not show that models, datasets or providers are available, that
    parameters are supported or that the condition can be executed. Catalog
    membership is checked by ``ExperimentDefinition``.

    Attributes:
        condition_id: Identifier, unique within an experiment.
        configuration_status: ``DRAFT`` or ``READY``.
        architecture: Architecture variant and consumer conditions.
        budget: Computational budget.
        conversation: Languages, interactivity and clarification.
        dataset: Synthetic dataset the condition applies to.
        repetition: Seeds and repetitions.
        compatibility: Parameter compatibility and override policy.
        parameter_selection: Selection procedure of model-specific parameters;
            only with ``compatibility.model_overrides``.
    """

    condition_id: str
    configuration_status: ConfigurationStatus
    architecture: ArchitectureConfiguration
    budget: BudgetConfiguration | None
    conversation: ConversationConditions | None
    dataset: SyntheticDatasetReference | None
    repetition: RepetitionPolicy | None
    compatibility: CompatibilityPolicy | None
    parameter_selection: ParameterSelection | None

    def __post_init__(self) -> None:
        require_identifier(self.condition_id, "condition_id")
        require_instance(self.configuration_status, ConfigurationStatus, "configuration_status")
        require_instance(self.architecture, ArchitectureConfiguration, "architecture")
        optional_instance(self.budget, BudgetConfiguration, "budget")
        optional_instance(self.conversation, ConversationConditions, "conversation")
        optional_instance(self.dataset, SyntheticDatasetReference, "dataset")
        optional_instance(self.repetition, RepetitionPolicy, "repetition")
        optional_instance(self.compatibility, CompatibilityPolicy, "compatibility")
        optional_instance(self.parameter_selection, ParameterSelection, "parameter_selection")

        self._check_clarification()
        self._check_overrides()
        self._check_seeds()
        if self.configuration_status is ConfigurationStatus.READY:
            missing = self.unresolved()
            if missing:
                raise ValueError(f"a ready condition has unresolved requirements {list(missing)}")

    def unresolved(self) -> tuple[str, ...]:
        """Field paths still required for a structurally complete condition.

        Besides missing components, every model consumer must state
        ``max_output_tokens``. Other inference parameters may stay unspecified.
        """
        missing = [f"architecture.{item}" for item in self.architecture.unresolved()]
        for name in ("budget", "conversation", "dataset", "repetition", "compatibility"):
            if getattr(self, name) is None:
                missing.append(name)
        if self.budget is not None:
            missing += [f"budget.{item}" for item in self.budget.unresolved()]
        if self.parameter_selection is not None:
            missing += [f"parameter_selection.{x}" for x in self.parameter_selection.unresolved()]
        elif self.compatibility is not None and self.compatibility.model_overrides:
            missing.append("parameter_selection")
        missing += [
            f"max_output_tokens.{item.consumer_id}"
            for item in self.architecture.model_assignments
            if item.parameters.max_output_tokens is None
        ]
        return tuple(missing)

    def _check_clarification(self) -> None:
        policy = self.architecture.execution_policy
        if policy is None or self.conversation is None:
            return
        if policy.clarification_policy is not self.conversation.clarification_policy:
            raise ValueError("the execution and conversation clarification policies differ")

    def _check_overrides(self) -> None:
        selection = self.parameter_selection
        if selection is not None:
            if self.compatibility is None or not self.compatibility.model_overrides:
                raise ValueError("parameter_selection requires authorized model overrides")
            if self.dataset is not None and self.dataset.split is not DatasetSplit.TEST:
                raise ValueError("selected parameters are evaluated on a held-out test split")

    def _check_seeds(self) -> None:
        if self.repetition is None:
            return
        application = self.repetition.seed_application
        if application is SeedApplication.NOT_APPLIED:
            return
        scope = (
            self.architecture.model_assignments
            if application is SeedApplication.ALL_MODEL_CONSUMERS
            else self.architecture.generation_assignments
        )
        for item in scope:
            if item.parameters.seed is not None:
                raise ValueError(
                    f"consumer {item.consumer_id!r} states an inference seed that the "
                    "experiment seed would replace"
                )
