"""Evidence of one inference execution, without prompts or generated text."""

from dataclasses import dataclass, field

from ..errors import reject_sensitive_content, require_summary
from ..models import (
    FinishReason,
    InferenceFailure,
    InferenceOutcome,
    InferenceParameters,
    InferenceUsage,
    ModelReference,
    ModelResponse,
    ParameterOutcome,
)
from ._validation import (
    freeze_instances,
    optional_identifier,
    require_identifier,
    require_instance,
)
from .enums import ConsumerRole


@dataclass(frozen=True)
class InferenceEvidence:
    """Metadata of one inference attempt, successful or not.

    The rules for outcomes, finish reasons, failures and parameter outcomes are
    exactly those of ``ModelResponse``. Requested values are kept when a provider
    adjusts or rejects them, and nothing effective is inferred from what was
    requested. A successful inference with an unknown finish reason has
    ``FinishReason.UNKNOWN``; that is not a failure. ``SUCCESS`` says nothing
    about the quality of what was generated.

    Prompts, messages and generated content have no field. Provider options are
    kept exactly as the model contracts hold them, nested at any depth, and are
    checked recursively for recognizable credentials and raw payload keys.

    Attributes:
        run_id: Run identifier.
        inference_request_id: Identifier of the request, unique within the run.
        consumer_id: Responsible consumer.
        role: Report generation or orchestration coordination.
        requested_model: Requested provider, model and revision.
        outcome: Inference outcome.
        requested_parameters: Requested conditions.
        model_alias: Configured catalog alias, when there is one.
        effective_model: Observed identity, or ``None`` when not known.
        effective_parameters: Known effective conditions.
        parameter_outcomes: Per-parameter application outcomes.
        finish_reason: Why generation stopped, when applicable.
        usage: Observed measurements; unavailable ones are ``None``.
        failure: Structured failure of an unsuccessful inference.
    """

    run_id: str
    inference_request_id: str
    consumer_id: str
    role: ConsumerRole
    requested_model: ModelReference
    outcome: InferenceOutcome
    requested_parameters: InferenceParameters
    model_alias: str | None = None
    effective_model: ModelReference | None = None
    effective_parameters: InferenceParameters = field(default_factory=InferenceParameters)
    parameter_outcomes: tuple[ParameterOutcome, ...] = ()
    finish_reason: FinishReason | None = None
    usage: InferenceUsage = field(default_factory=InferenceUsage)
    failure: InferenceFailure | None = None

    def __post_init__(self) -> None:
        require_identifier(self.run_id, "run_id")
        require_identifier(self.inference_request_id, "inference_request_id")
        require_identifier(self.consumer_id, "consumer_id")
        require_instance(self.role, ConsumerRole, "role")
        optional_identifier(self.model_alias, "model_alias")
        outcomes = freeze_instances(self.parameter_outcomes, ParameterOutcome, "parameter_outcomes")
        object.__setattr__(self, "parameter_outcomes", outcomes)
        # The response contract owns these rules; the empty content stands in for
        # generated text, which the trace does not keep.
        ModelResponse(
            request_id=self.inference_request_id,
            requested_model=self.requested_model,
            outcome=self.outcome,
            requested_parameters=self.requested_parameters,
            effective_model=self.effective_model,
            content="" if self.outcome is InferenceOutcome.SUCCESS else None,
            finish_reason=self.finish_reason,
            effective_parameters=self.effective_parameters,
            parameter_outcomes=outcomes,
            usage=self.usage,
            failure=self.failure,
        )
        for item in outcomes:
            if item.detail is not None:
                require_summary(item.detail, "parameter outcome detail")
        if self.failure is not None:
            require_summary(self.failure.description, "failure description")
        reject_sensitive_content(self, "InferenceEvidence")

    @classmethod
    def from_response(
        cls,
        response: ModelResponse,
        *,
        run_id: str,
        consumer_id: str,
        role: ConsumerRole,
        model_alias: str | None = None,
    ) -> "InferenceEvidence":
        """Keep the metadata of a response and discard its content."""
        require_instance(response, ModelResponse, "response")
        return cls(
            run_id=run_id,
            inference_request_id=response.request_id,
            consumer_id=consumer_id,
            role=role,
            requested_model=response.requested_model,
            outcome=response.outcome,
            requested_parameters=response.requested_parameters,
            model_alias=model_alias,
            effective_model=response.effective_model,
            effective_parameters=response.effective_parameters,
            parameter_outcomes=response.parameter_outcomes,
            finish_reason=response.finish_reason,
            usage=response.usage,
            failure=response.failure,
        )
