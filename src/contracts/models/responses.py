"""Inference responses."""

from dataclasses import dataclass, field

from ._validation import freeze_instances, require_identifier, require_instance, require_unique, values_match
from .enums import FinishReason, InferenceFailureCategory, InferenceOutcome, ParameterStatus
from .failures import InferenceFailure
from .identity import ModelReference
from .parameters import InferenceParameters, ParameterOutcome
from .usage import InferenceUsage

_UNSUPPORTED_CATEGORIES = (
    InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
    InferenceFailureCategory.UNSUPPORTED_PARAMETER,
)


@dataclass(frozen=True)
class ModelResponse:
    """The result of one inference request.

    The execution outcome and the finish reason are independent: a successful
    execution may end at the token limit or through a content filter. Nothing
    effective is inferred from what was requested.

    Rules:

    - ``SUCCESS`` carries content (possibly empty) and a finish reason, no
      failure, and no unsupported parameter.
    - ``UNSUPPORTED`` carries an unsupported-parameter or unsupported-capability
      failure. A named parameter must have been requested and must have an
      ``UNSUPPORTED`` outcome.
    - ``FAILED`` carries a failure of any other category.
    - Partial content and measurements are kept whatever the outcome.
    - Parameter outcomes agree with both parameter records: requested and
      effective values match, and every known effective value has an outcome.
    - When the response succeeded or has content, every requested parameter has
      an outcome.

    Attributes:
        request_id: Identifier of the originating request.
        requested_model: Requested model identity.
        outcome: Execution outcome.
        requested_parameters: Requested inference conditions.
        effective_model: Observed model identity, or ``None`` when not known.
        content: Generated text exactly as received; ``None`` when there is
            none, which differs from an empty string.
        finish_reason: Why generation stopped, when applicable.
        effective_parameters: Known effective conditions; unknown ones are
            ``None``.
        parameter_outcomes: Per-parameter application outcomes.
        usage: Observed measurements.
        failure: Structured failure for unsuccessful outcomes.
    """

    request_id: str
    requested_model: ModelReference
    outcome: InferenceOutcome
    requested_parameters: InferenceParameters
    effective_model: ModelReference | None = None
    content: str | None = None
    finish_reason: FinishReason | None = None
    effective_parameters: InferenceParameters = field(default_factory=InferenceParameters)
    parameter_outcomes: tuple[ParameterOutcome, ...] = ()
    usage: InferenceUsage = field(default_factory=InferenceUsage)
    failure: InferenceFailure | None = None

    def __post_init__(self) -> None:
        require_identifier(self.request_id, "request_id")
        require_instance(self.requested_model, ModelReference, "requested_model")
        require_instance(self.outcome, InferenceOutcome, "outcome")
        require_instance(self.requested_parameters, InferenceParameters, "requested_parameters")
        if self.effective_model is not None:
            require_instance(self.effective_model, ModelReference, "effective_model")
        if self.content is not None and type(self.content) is not str:
            raise TypeError(f"content must be a str, got {type(self.content).__name__}")
        if self.finish_reason is not None:
            require_instance(self.finish_reason, FinishReason, "finish_reason")
        require_instance(self.effective_parameters, InferenceParameters, "effective_parameters")
        outcomes = freeze_instances(self.parameter_outcomes, ParameterOutcome, "parameter_outcomes")
        require_unique([item.name for item in outcomes], "parameter_outcomes")
        object.__setattr__(self, "parameter_outcomes", outcomes)
        require_instance(self.usage, InferenceUsage, "usage")
        if self.failure is not None:
            require_instance(self.failure, InferenceFailure, "failure")

        self._check_parameter_records()
        self._check_outcome()

    def _check_parameter_records(self) -> None:
        recorded = set()
        for item in self.parameter_outcomes:
            recorded.add((item.name, item.provider_specific))
            for label, record, value in (
                ("requested", self.requested_parameters, item.requested_value),
                ("effective", self.effective_parameters, item.effective_value),
            ):
                stated = record.value_of(item.name, provider_specific=item.provider_specific)
                if not values_match(value, stated):
                    raise ValueError(
                        f"outcome of {item.name!r} disagrees with {label}_parameters"
                    )

        for name, provider_specific in self.effective_parameters.stated():
            if (name, provider_specific) not in recorded:
                raise ValueError(f"effective parameter {name!r} has no outcome")

        if self.outcome is InferenceOutcome.SUCCESS or self.content is not None:
            for name, provider_specific in self.requested_parameters.stated():
                if (name, provider_specific) not in recorded:
                    raise ValueError(f"requested parameter {name!r} has no outcome")

    def _check_outcome(self) -> None:
        unsupported = {
            item.name
            for item in self.parameter_outcomes
            if item.status is ParameterStatus.UNSUPPORTED
        }
        if self.outcome is InferenceOutcome.SUCCESS:
            if self.failure is not None:
                raise ValueError("success must not carry a failure")
            if self.content is None or self.finish_reason is None:
                raise ValueError("success requires content and a finish_reason")
            if unsupported:
                raise ValueError("success must not contain unsupported parameters")
            return

        if self.failure is None:
            raise ValueError(f"{self.outcome.value} requires a failure")
        incompatible = self.failure.category in _UNSUPPORTED_CATEGORIES
        if incompatible != (self.outcome is InferenceOutcome.UNSUPPORTED):
            raise ValueError(
                f"{self.failure.category.value} failure does not fit outcome {self.outcome.value}"
            )
        parameter = self.failure.unsupported_parameter
        if parameter is not None and parameter not in unsupported:
            raise ValueError(f"unsupported parameter {parameter!r} has no unsupported outcome")
