"""Controlled categories of the experiment contracts."""

from enum import StrEnum


class DatasetSplit(StrEnum):
    """Declared role of a synthetic dataset split."""

    VALIDATION = "validation"
    TEST = "test"


class SeedApplication(StrEnum):
    """What an experiment-level seed is applied to.

    A seed is passed unchanged or not at all; no per-consumer seed is derived.

    ``NOT_APPLIED``: it identifies a run only; inference seeds are those stated
    in the model assignments. ``REPORT_GENERATION``: it is the inference seed of
    every report-generation consumer. ``ALL_MODEL_CONSUMERS``: it is also the
    inference seed of the coordination model.
    """

    NOT_APPLIED = "not_applied"
    REPORT_GENERATION = "report_generation"
    ALL_MODEL_CONSUMERS = "all_model_consumers"


class ExperimentalFactor(StrEnum):
    """A part of a condition that can differ between compared conditions.

    The factors together cover every field of a condition apart from its
    identity, its status, the identity and version of the configurations it
    uses and the authorization reference of a parameter selection.
    """

    AGENT_DECOMPOSITION = "agent_decomposition"
    REPORT_STRUCTURE = "report_structure"
    MODEL_ASSIGNMENT = "model_assignment"
    INFERENCE_PARAMETERS = "inference_parameters"
    INSTRUCTIONS = "instructions"
    SKILLS = "skills"
    ORCHESTRATION = "orchestration"
    CONTEXT_DISTRIBUTION = "context_distribution"
    COMPUTATIONAL_BUDGET = "computational_budget"
    CONVERSATION = "conversation"
    PARAMETER_POLICY = "parameter_policy"
    DATASET = "dataset"
    SEEDS_AND_REPETITIONS = "seeds_and_repetitions"
