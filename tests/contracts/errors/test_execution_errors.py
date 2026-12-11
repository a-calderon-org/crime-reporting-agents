"""Contract tests for structured execution errors (synthetic data only)."""

from dataclasses import FrozenInstanceError

import pytest

from src.contracts.agents import AgentFailure, AgentFailureCategory
from src.contracts.conversation import ConversationFailure, ConversationFailureCategory
from src.contracts.errors import (
    MAX_SUMMARY_LENGTH,
    ErrorOrigin,
    ExecutionError,
    OperationKind,
    reject_sensitive_content,
    validate_error_causes,
)
from src.contracts.inputs import InputProcessingFailure, InputProcessingFailureCategory
from src.contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceParameters,
)
from src.contracts.orchestration import OrchestrationFailure, OrchestrationFailureCategory
from src.contracts.skills import SkillReference
from src.domain import FrozenMap

SKILL = SkillReference("skill-1", "1.0.0")
TIMEOUT = InferenceFailure(InferenceFailureCategory.TIMEOUT, "Synthetic timeout.")


def error(error_id="error-1", origin=ErrorOrigin.EXPERIMENT_EXECUTION, **changes):
    values = {
        "error_id": error_id,
        "run_id": "run-1",
        "origin": origin,
        "code": "synthetic_code",
        "description": "Synthetic failure.",
    }
    return ExecutionError(**{**values, **changes})


@pytest.mark.parametrize(
    "origin", [o for o in ErrorOrigin if o is not ErrorOrigin.SKILL_RESOLUTION]
)
def test_every_origin_is_distinguishable_without_further_evidence(origin):
    assert error(origin=origin).origin is origin


@pytest.mark.parametrize(
    "origin, failure",
    [
        (ErrorOrigin.MODEL_INFERENCE, TIMEOUT),
        (
            ErrorOrigin.AGENT_EXECUTION,
            AgentFailure(AgentFailureCategory.INVALID_OUTPUT, "Synthetic."),
        ),
        (
            ErrorOrigin.ORCHESTRATION,
            OrchestrationFailure(OrchestrationFailureCategory.BUDGET_EXCEEDED, "Synthetic."),
        ),
        (
            ErrorOrigin.CONVERSATION,
            ConversationFailure(ConversationFailureCategory.HANDLING_FAILURE, "Synthetic."),
        ),
        (
            ErrorOrigin.INPUT_PROCESSING,
            InputProcessingFailure(InputProcessingFailureCategory.UNSUPPORTED_INPUT, "Synthetic."),
        ),
    ],
)
def test_component_failure_is_preserved_and_fits_only_its_origin(origin, failure):
    recorded = error(origin=origin, code=failure.category.value, component_failure=failure)
    assert recorded.component_failure is failure

    with pytest.raises(ValueError, match="does not fit the origin"):
        error(
            origin=ErrorOrigin.DOCUMENT_EXPORT,
            code=failure.category.value,
            component_failure=failure,
        )
    with pytest.raises(ValueError, match="category of the component failure"):
        error(origin=origin, code="generic_failure", component_failure=failure)


def test_skill_resolution_names_the_skill_and_accepts_skill_failures():
    failure = AgentFailure(AgentFailureCategory.SKILL_UNAVAILABLE, "Synthetic.", skill=SKILL)
    recorded = error(
        origin=ErrorOrigin.SKILL_RESOLUTION,
        code="skill_unavailable",
        component_failure=failure,
        skill=SKILL,
    )
    assert recorded.skill == SKILL

    with pytest.raises(ValueError, match="skill is required"):
        error(origin=ErrorOrigin.SKILL_RESOLUTION)
    with pytest.raises(ValueError, match="skill is required"):
        error(skill=SKILL)
    with pytest.raises(ValueError, match="differs"):
        error(
            origin=ErrorOrigin.SKILL_RESOLUTION,
            code="skill_unavailable",
            component_failure=failure,
            skill=SkillReference("skill-1", "2.0.0"),
        )


def test_operation_attribution_must_fit_the_origin():
    attributed = error(
        origin=ErrorOrigin.DOCUMENT_EXPORT,
        operation_kind=OperationKind.EXPORT,
        operation_id="export-1",
    )
    assert attributed.operation_id == "export-1"

    with pytest.raises(ValueError, match="cannot name"):
        error(
            origin=ErrorOrigin.DOCUMENT_EXPORT,
            operation_kind=OperationKind.INFERENCE,
            operation_id="inference-1",
        )
    with pytest.raises(ValueError, match="together"):
        error(origin=ErrorOrigin.DOCUMENT_EXPORT, operation_id="export-1")


def test_causes_must_resolve_within_one_run_without_cycles():
    root = error("root")
    middle = error("middle", cause_ids=["root"])
    validate_error_causes([error("leaf", cause_ids=["middle", "root"]), middle, root])
    assert middle.cause_ids == ("root",)

    with pytest.raises(ValueError, match="unknown cause"):
        validate_error_causes([middle])
    with pytest.raises(ValueError, match="cyclic"):
        validate_error_causes([error("a", cause_ids=("b",)), error("b", cause_ids=("a",))])
    with pytest.raises(ValueError, match="cause itself"):
        error("a", cause_ids=("a",))
    with pytest.raises(ValueError, match="unique"):
        validate_error_causes([root, root])
    with pytest.raises(ValueError, match="different runs"):
        validate_error_causes([root, error("other", run_id="run-2")])


@pytest.mark.parametrize(
    "text",
    [
        "api_key=abc123",
        "Authorization: Bearer abcdefgh12345678",
        'payload {"password": "x"}',
        "https://user:pass@example.invalid/path",
        "https://example.invalid/file?sig=abc",
        "token: abc",
        "sk-" + "a" * 24,
        "hf_" + "a" * 30,
        "AKIA" + "A" * 16,
        "-----BEGIN RSA PRIVATE KEY-----",
    ],
)
def test_recognizable_secrets_are_rejected_and_not_echoed(text):
    with pytest.raises(ValueError, match="credentials") as caught:
        error(description=text)
    assert text not in str(caught.value)


def test_ordinary_token_wording_is_accepted():
    error(description="max_output_tokens: the eos_token_id was not reported.")


@pytest.mark.parametrize(
    "text", ["Traceback (most recent call last):\n  line", "x" * (MAX_SUMMARY_LENGTH + 1), "  "]
)
def test_descriptions_cannot_carry_dumps(text):
    with pytest.raises(ValueError):
        error(description=text)


def test_component_descriptions_follow_the_same_bound():
    failure = InferenceFailure(InferenceFailureCategory.PROVIDER_ERROR, "line one\nline two")
    with pytest.raises(ValueError, match="single line"):
        error(
            origin=ErrorOrigin.MODEL_INFERENCE,
            code="provider_error",
            component_failure=failure,
        )


def test_exceptions_and_mutable_payloads_are_not_accepted():
    with pytest.raises(TypeError):
        error(description=RuntimeError("boom"))
    with pytest.raises(TypeError):
        error(component_failure=RuntimeError("boom"))
    with pytest.raises(TypeError, match="unsupported type"):
        reject_sensitive_content(["mutable"], "payload")


def test_errors_are_immutable():
    recorded = error(cause_ids=["other"])
    with pytest.raises(FrozenInstanceError):
        recorded.code = "changed"
    assert isinstance(recorded.cause_ids, tuple)


@pytest.mark.parametrize(
    "payload",
    [
        FrozenMap({"outer": {"Authorization": "x"}}),
        FrozenMap({"outer": [{"response_body": "x"}]}),
        (("nested", FrozenMap({"api-key": 1})),),
    ],
)
def test_sensitive_keys_are_rejected_at_any_depth(payload):
    with pytest.raises(ValueError, match="under a key"):
        reject_sensitive_content(payload, "payload")


def test_ordinary_nested_keys_are_accepted():
    reject_sensitive_content(
        FrozenMap({"response_format": {"eos_token_id": 2, "stop": ["a"]}}), "payload"
    )


@pytest.mark.parametrize("key", ["account_key", "AccountKey", "account-key", "ACCOUNT KEY"])
def test_nested_account_keys_are_rejected(key):
    parameters = InferenceParameters(provider_options={"transport": {key: "c3ludGhldGlj"}})
    with pytest.raises(ValueError, match="under a key"):
        reject_sensitive_content(parameters, "parameters")


def test_nested_account_options_without_a_key_secret_are_accepted():
    options = {"transport": {"account_id": "synthetic", "accounting": {"enabled": True}}}
    reject_sensitive_content(InferenceParameters(provider_options=options), "parameters")
