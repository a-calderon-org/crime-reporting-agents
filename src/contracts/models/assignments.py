"""Explicit model assignments."""

from dataclasses import dataclass

from ._validation import require_identifier, require_instance
from .identity import ModelReference
from .parameters import InferenceParameters


@dataclass(frozen=True)
class ModelAssignment:
    """The model and conditions explicitly assigned to one consumer.

    A consumer is any user of a model, such as an agent, an orchestrator or a
    monolithic baseline. Nothing is resolved, selected or looked up.

    Attributes:
        consumer_id: Extensible consumer identifier.
        model: Assigned model.
        parameters: Assigned inference conditions.
    """

    consumer_id: str
    model: ModelReference
    parameters: InferenceParameters

    def __post_init__(self) -> None:
        require_identifier(self.consumer_id, "consumer_id")
        require_instance(self.model, ModelReference, "model")
        require_instance(self.parameters, InferenceParameters, "parameters")
