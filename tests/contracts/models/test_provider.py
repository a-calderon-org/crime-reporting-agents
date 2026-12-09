"""Protocol tests with test-only stand-ins: no SDK, network or inference."""

import pytest

from src.contracts.models import (
    CapabilityLookupError,
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    ModelAssignment,
    ModelCapabilities,
    ModelMessage,
    ModelProvider,
    ModelReference,
    ModelRequest,
    ModelResponse,
    ParameterOutcome,
    ParameterStatus,
    SupportStatus,
)

UNAVAILABLE = InferenceFailure(
    InferenceFailureCategory.MODEL_UNAVAILABLE, "Synthetic: model is unavailable."
)


class CannedProvider:
    """Returns fixed synthetic text. It does not inherit from the protocol."""

    def __init__(self, text: str) -> None:
        self._text = text

    def get_capabilities(self, model: ModelReference) -> ModelCapabilities:
        return ModelCapabilities()

    def generate(self, request: ModelRequest) -> ModelResponse:
        parameters = request.parameters
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.SUCCESS,
            requested_parameters=parameters,
            content=self._text,
            finish_reason=FinishReason.UNKNOWN,
            parameter_outcomes=[
                ParameterOutcome(
                    name,
                    ParameterStatus.UNCONFIRMED,
                    parameters.value_of(name, provider_specific=specific),
                    provider_specific=specific,
                )
                for name, specific in parameters.stated()
            ],
        )


class UnavailableProvider:
    """Represents a model that cannot be reached."""

    def get_capabilities(self, model: ModelReference) -> ModelCapabilities:
        raise CapabilityLookupError(UNAVAILABLE) from None

    def generate(self, request: ModelRequest) -> ModelResponse:
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.FAILED,
            requested_parameters=request.parameters,
            failure=UNAVAILABLE,
        )


def run(provider: ModelProvider, assignment: ModelAssignment) -> ModelResponse:
    return provider.generate(
        ModelRequest(
            f"req-{assignment.consumer_id}",
            assignment.model,
            [ModelMessage(MessageRole.USER, "Synthetic prompt.")],
            assignment.parameters,
        )
    )


def test_providers_are_interchangeable_behind_one_interface():
    parameters = InferenceParameters(temperature=0.3, provider_options={"beam": 2})
    assignments = [
        ModelAssignment("introduction", ModelReference("local", "model-a"), parameters),
        ModelAssignment("development", ModelReference("remote", "model-b"), parameters),
    ]
    providers: dict[str, ModelProvider] = {
        "local": CannedProvider("local text"),
        "remote": CannedProvider("remote text"),
    }
    results = [run(providers[item.model.provider_id], item) for item in assignments]

    assert [result.content for result in results] == ["local text", "remote text"]
    assert [result.requested_model for result in results] == [a.model for a in assignments]
    assert all(result.effective_model is None for result in results)


def test_unknown_capabilities_are_returned_not_assumed():
    capabilities = CannedProvider("x").get_capabilities(ModelReference("local", "model-a"))
    assert capabilities.parameter_support("temperature") is SupportStatus.UNKNOWN


def test_execution_failures_are_returned_as_responses():
    result = run(
        UnavailableProvider(),
        ModelAssignment("agent", ModelReference("local", "model-a"), InferenceParameters()),
    )
    assert result.outcome is InferenceOutcome.FAILED
    assert result.failure is UNAVAILABLE
    assert result.content is None


def test_capability_lookup_failures_stay_structured():
    with pytest.raises(CapabilityLookupError) as error:
        UnavailableProvider().get_capabilities(ModelReference("local", "model-a"))
    assert error.value.failure is UNAVAILABLE
    assert error.value.__cause__ is None
    with pytest.raises(TypeError):
        CapabilityLookupError("unavailable")
