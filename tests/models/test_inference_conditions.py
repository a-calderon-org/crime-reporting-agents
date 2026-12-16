"""Controlled inference conditions of LocalModelProvider (CRA-40).

Runtime test doubles only: no GPU, weights, installed runtime package or network.
Behavior that only a real Transformers/PyTorch/CUDA execution can confirm is listed
in docs/architecture/local-inference.md for CRA-42.
"""

import types
from collections.abc import Mapping
from pathlib import Path

import pytest
from runtime_doubles import (
    BASIC,
    CATALOG,
    CONTEXT,
    GENERATION_CONFIG_4_46_3,
    MODEL,
    MODEL_ID,
    PROMPT,
    SAMPLING,
    SENTINEL,
    UNAVAILABLE,
    FakeGenerationConfig,
    FakeIds,
    Mode,
    assert_unsupported,
    assistant,
    outcomes_by_name,
    request_for,
    system,
    user,
)
from synthetic_models import REV_A, make_snapshot

import src.models._conditions as conditions
import src.models.provider as provider_module
from src.contracts.models import (
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceParameters,
    MessageRole,
    ModelReference,
    ParameterStatus,
    SupportStatus,
)
from src.models import (
    AttentionImplementation,
    LocalExecutionConfig,
    LocalModelProvider,
    Precision,
    load_model_catalog,
)
from src.models._conditions import RoleProfile

ROOT = Path(__file__).resolve().parents[2]
FULL_ROLES = RoleProfile(system=SupportStatus.SUPPORTED, assistant=SupportStatus.SUPPORTED)
Category = InferenceFailureCategory


def greedy(**extra):
    return InferenceParameters(max_output_tokens=16, do_sample=False, **extra)


def sampling(**extra):
    values = {"max_output_tokens": 16, "do_sample": True, "temperature": 0.7, "seed": 1234}
    values.update(extra)
    return InferenceParameters(**values)


def options(response):
    return dict(response.effective_parameters.provider_options)


def specific(response, name):
    return outcomes_by_name(response)[(name, True)]


def common(response, name):
    return outcomes_by_name(response)[(name, False)]


@pytest.fixture
def full_roles(monkeypatch):
    """Declare SYSTEM and ASSISTANT as established for the synthetic model's template."""
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), FULL_ROLES)


# --- D01/D03: parameter resolution -------------------------------------------------------


def test_valid_greedy_request_resolves_explicit_conditions(provider, behavior):
    response = provider.generate(request_for(greedy(repetition_penalty=1.2)))
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert behavior.mode is Mode.GREEDY_SEARCH
    assert (config["do_sample"], config["num_beams"], config["num_return_sequences"]) == (
        False, 1, 1)
    assert config["return_dict_in_generate"] is False
    assert config["max_new_tokens"] == 16
    assert config["repetition_penalty"] == 1.2
    # Sampling-only settings do not participate and are not inherited.
    assert (config["temperature"], config["top_p"], config["top_k"]) == (None, None, None)
    assert behavior.warnings == []  # The resolved configuration is internally consistent.


def test_valid_sampling_request_resolves_explicit_defaults(provider, behavior):
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert behavior.mode is Mode.SAMPLE
    assert config["do_sample"] is True and config["num_beams"] == 1
    assert config["temperature"] == 0.7
    assert config["top_p"] == 1.0  # Explicit neutral default, not inherited.
    assert config["top_k"] == 0  # None must not inherit the backend's top-k filtering.
    assert config["repetition_penalty"] == 1.0
    assert config["max_new_tokens"] == 16
    assert behavior.warnings == []


def test_explicit_sampling_values_replace_defaults(provider, behavior):
    parameters = sampling(top_p=0.9, top_k=40, repetition_penalty=1.1, temperature=0.3)
    assert provider.generate(request_for(parameters)).outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert (config["temperature"], config["top_p"], config["top_k"]) == (0.3, 0.9, 40)
    assert config["repetition_penalty"] == 1.1


def test_inherited_native_sampling_settings_never_leak_into_either_strategy(provider, behavior):
    # A Llama-like native configuration: sampling enabled with its own filters.
    behavior.inherited.update(
        {"do_sample": True, "temperature": 0.6, "top_p": 0.9, "top_k": 50, "min_p": 0.1,
         "typical_p": 0.5, "epsilon_cutoff": 0.01, "eta_cutoff": 0.01}
    )
    provider.generate(request_for(greedy()))
    assert behavior.mode is Mode.GREEDY_SEARCH
    assert behavior.effective_config["temperature"] is None
    assert behavior.warnings == []
    provider.generate(request_for(sampling()))
    config = behavior.effective_config
    assert behavior.mode is Mode.SAMPLE
    assert (config["temperature"], config["top_p"], config["top_k"]) == (0.7, 1.0, 0)
    # Additional filters cannot alter the declared sampling policy.
    assert (config["min_p"], config["typical_p"]) == (None, 1.0)
    assert (config["epsilon_cutoff"], config["eta_cutoff"]) == (0.0, 0.0)


def test_inherited_budget_conditions_cannot_contradict_the_output_budget(provider, behavior):
    behavior.inherited.update(
        {"min_length": 500, "min_new_tokens": 300, "max_time": 0.001, "stop_strings": ["x"],
         "max_length": 5}
    )
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert (config["min_length"], config["min_new_tokens"]) == (0, None)
    assert (config["max_time"], config["stop_strings"]) == (None, None)
    assert config["max_new_tokens"] == 16


def test_numeric_representation_is_normalized_without_changing_the_value(provider, behavior):
    parameters = sampling(temperature=2, repetition_penalty=1)
    response = provider.generate(request_for(parameters))
    config = behavior.effective_config
    assert config["temperature"] == 2 and type(config["temperature"]) is float
    assert type(config["repetition_penalty"]) is float
    assert response.effective_parameters.temperature == 2  # Same value, no adjustment.


def test_temperature_zero_is_rejected_not_converted_to_greedy(provider, behavior):
    response = provider.generate(request_for(sampling(temperature=0.0)))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == "temperature"
    assert common(response, "temperature").status is ParameterStatus.UNSUPPORTED


@pytest.mark.parametrize(
    "parameters,message",
    [
        (InferenceParameters(max_output_tokens=4, temperature=0.5), "do_sample"),
        (InferenceParameters(do_sample=False), "max_output_tokens"),
        (InferenceParameters(do_sample=True, max_output_tokens=4, seed=1), "temperature"),
        (InferenceParameters(do_sample=True, max_output_tokens=4, temperature=0.5), "seed"),
    ],
)
def test_missing_mandatory_conditions_are_never_defaulted(provider, behavior, parameters, message):
    response = provider.generate(request_for(parameters))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "implicit_generation_conditions"
    assert message in response.failure.description
    assert response.parameter_outcomes == () and response.failure.unsupported_parameter is None


@pytest.mark.parametrize("name", ["temperature", "top_p", "top_k"])
def test_sampling_only_parameters_are_rejected_with_greedy_not_ignored(provider, behavior, name):
    value = {"temperature": 0.5, "top_p": 0.9, "top_k": 5}[name]
    response = provider.generate(request_for(greedy(**{name: value})))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    outcome = common(response, name)
    assert outcome.status is ParameterStatus.UNSUPPORTED and outcome.requested_value == value
    assert "do_sample=False" in outcome.detail


@pytest.mark.parametrize(
    "extra",
    [
        {"frequency_penalty": 0.5},
        {"presence_penalty": 0.5},
        {"stop_sequences": ("x",)},
        {"provider_options": {"num_beams": 4}},
        {"provider_options": {"weight_precision": "fp16"}},  # Evidence names are not options.
    ],
)
def test_unsupported_parameters_are_rejected_not_simulated_or_forwarded(
    provider, behavior, extra
):
    response = provider.generate(request_for(greedy(**extra)))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    assert all(o.status is ParameterStatus.UNSUPPORTED for o in response.parameter_outcomes)
    assert behavior.generate_kwargs is None  # Nothing reached the backend.


def test_parameter_support_does_not_imply_every_value(provider, behavior):
    for seed in (-1, 2**64):
        response = provider.generate(request_for(greedy(seed=seed)))
        assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
        assert response.failure.unsupported_parameter == "seed"
    for seed in (0, 2**64 - 1):
        assert provider.generate(request_for(greedy(seed=seed))).outcome is InferenceOutcome.SUCCESS


def test_requested_parameters_are_preserved_unchanged(provider, behavior):
    request = request_for(sampling(top_k=7))
    response = provider.generate(request)
    assert response.requested_parameters is request.parameters
    assert common(response, "top_k").requested_value == 7
    assert common(response, "top_p").requested_value is None  # Default is not a request.


def test_original_model_generation_configuration_is_never_mutated(provider, behavior):
    behavior.inherited.update({"temperature": 0.6, "top_k": 50, "eos_token_id": [1, 2]})
    provider.generate(request_for(sampling()))
    assert behavior.config_after_generate == behavior.config_at_load
    assert behavior.effective_config != behavior.config_at_load


def test_a_request_local_configuration_is_passed_explicitly(provider, behavior):
    provider.generate(request_for(sampling()))
    assert set(behavior.generate_kwargs) == {"input_ids", "attention_mask", "generation_config"}
    assert isinstance(behavior.generate_kwargs["generation_config"], FakeGenerationConfig)


@pytest.mark.parametrize("failure", ["not_honoured", "wrong_mode", "unknown_override"])
def test_unresolvable_generation_configuration_blocks_generation(
    provider, behavior, monkeypatch, failure
):
    if failure == "not_honoured":  # Backend silently ignores an override.
        original = FakeGenerationConfig.update
        monkeypatch.setattr(
            FakeGenerationConfig,
            "update",
            lambda self, **kw: original(self, **{k: v for k, v in kw.items() if k != "top_k"}),
        )
    elif failure == "wrong_mode":
        monkeypatch.setattr(
            FakeGenerationConfig, "get_generation_mode", lambda self, assistant_model=None: Mode.BEAM_SEARCH
        )
    else:  # An override attribute that the backend does not know.
        monkeypatch.setattr(FakeGenerationConfig, "update", lambda self, **kw: dict(kw))
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "generation_config_resolution_failed"
    assert "generate" not in behavior.events  # Never run under an unverified strategy.


def test_overrides_use_only_attributes_of_the_transformers_generation_config():
    plan = conditions.resolve_decoding(sampling())
    unknown = set(conditions.generation_overrides(plan)) - set(GENERATION_CONFIG_4_46_3)
    assert unknown == set()


# --- D04/D05: roles and native chat templates --------------------------------------------


def test_user_message_content_reaches_the_native_template_unchanged(provider, behavior):
    provider.generate(request_for())
    conversation, kwargs = behavior.template_calls[0]
    assert conversation == [{"role": "user", "content": PROMPT}]
    assert kwargs == {"add_generation_prompt": True, "tokenize": False}
    assert all(call[1]["tokenize"] is False for call in behavior.template_calls)


@pytest.mark.parametrize(
    "messages,capability",
    [
        ((system("s"), user("u")), "message_role"),
        ((user("u"), assistant("a"), user("u")), "message_role"),
        ((assistant("a"),), "message_role"),
    ],
)
def test_roles_without_evidence_for_the_template_are_rejected(
    provider, behavior, messages, capability
):
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == capability
    assert "not been established" in response.failure.description


def test_established_system_and_assistant_sequences_are_carried_unchanged(
    provider, behavior, full_roles
):
    messages = (system("  rules  "), user("q1"), assistant("a1  \n"), user("q2"))
    response = provider.generate(request_for(messages=messages))
    assert response.outcome is InferenceOutcome.SUCCESS
    conversation, _ = behavior.template_calls[0]
    assert conversation == [  # Roles, order and exact content; nothing converted or merged.
        {"role": "system", "content": "  rules  "},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1  \n"},
        {"role": "user", "content": "q2"},
    ]


@pytest.mark.parametrize(
    "messages",
    [
        (assistant("a"), user("u")),  # Must begin with USER.
        (user("u"), user("v")),  # No consecutive same-role turns.
        (user("u"), assistant("a")),  # Must end with USER for the generation prompt.
        (user("u"), system("s"), user("v")),  # SYSTEM only first.
        (system("s"), system("t"), user("u")),
        (system("s"),),
        (system("s"), assistant("a"), user("u")),
    ],
)
def test_invalid_role_sequences_are_rejected_before_loading(
    provider, behavior, full_roles, messages
):
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_sequence"


def test_template_that_would_trim_assistant_content_is_rejected_not_altered(
    provider, behavior, monkeypatch
):
    profile = RoleProfile(
        system=SupportStatus.UNSUPPORTED, assistant=SupportStatus.SUPPORTED,
        trims_assistant_content=True,
    )
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), profile)
    response = provider.generate(request_for(messages=(user("u"), assistant("a "), user("v"))))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_content"
    exact = provider.generate(request_for(messages=(user("u"), assistant("a"), user("v"))))
    assert exact.outcome is InferenceOutcome.SUCCESS


def test_unsupported_system_role_is_never_converted_to_user(provider, behavior, monkeypatch):
    profile = RoleProfile(system=SupportStatus.UNSUPPORTED, assistant=SupportStatus.SUPPORTED)
    monkeypatch.setitem(conditions.ROLE_PROFILES, (MODEL_ID, REV_A), profile)
    response = provider.generate(request_for(messages=(system("s"), user("u"))))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "message_role"
    assert "without altering" in response.failure.description


def test_candidate_role_profiles_follow_the_inspected_evidence():
    catalog = load_model_catalog(ROOT / "config" / "models.yaml")
    profiles = {
        entry.model.model_id: conditions.role_profile(entry.model) for entry in catalog.entries
    }
    assert len(profiles) == 3
    for name in ("google/gemma-2-2b-it", "meta-llama/Llama-3.2-3B-Instruct"):
        # Pinned tokenizer configuration was inaccessible: nothing is claimed.
        assert profiles[name].system is SupportStatus.UNKNOWN
        assert profiles[name].assistant is SupportStatus.UNKNOWN
    mistral = profiles["mistralai/Mistral-7B-Instruct-v0.3"]
    assert mistral.system is SupportStatus.UNSUPPORTED  # Template folds it into the last turn.
    assert mistral.assistant is SupportStatus.SUPPORTED and mistral.trims_assistant_content


def test_candidate_capabilities_are_declared_only_where_evidenced(tmp_path):
    catalog = load_model_catalog(ROOT / "config" / "models.yaml")
    cache = tmp_path / "cache"
    cache.mkdir()
    for entry in catalog.entries:
        make_snapshot(cache, entry.model.model_id, entry.model.revision,
                      config_text='{"max_position_embeddings": 8192}')
    provider = LocalModelProvider(catalog, LocalExecutionConfig(cache, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    expected = {
        "google/gemma-2-2b-it": (SupportStatus.UNKNOWN, SupportStatus.UNKNOWN),
        "meta-llama/Llama-3.2-3B-Instruct": (SupportStatus.UNKNOWN, SupportStatus.UNKNOWN),
        "mistralai/Mistral-7B-Instruct-v0.3": (SupportStatus.UNSUPPORTED, SupportStatus.SUPPORTED),
    }
    for entry in catalog.entries:
        caps = provider.get_capabilities(entry.model)
        assert caps.role_support(MessageRole.USER) is SupportStatus.SUPPORTED
        assert (caps.role_support(MessageRole.SYSTEM), caps.role_support(MessageRole.ASSISTANT)) == (
            expected[entry.model.model_id]
        )


def test_profiles_apply_to_the_exact_pinned_revision_only():
    mistral = "mistralai/Mistral-7B-Instruct-v0.3"
    other_revision = ModelReference("huggingface", mistral, "f" * 40)
    assert conditions.role_profile(other_revision).assistant is SupportStatus.UNKNOWN


def test_template_rejection_is_an_unsupported_message_profile(provider, behavior):
    class TemplateError(Exception):  # Name of jinja2's raise_exception error.
        pass

    behavior.fail["template"] = TemplateError("System role not supported /private/path")
    response = provider.generate(request_for())
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_profile"
    assert "private" not in response.failure.description
    assert "model" not in behavior.events  # No weights were loaded.


def test_other_template_failures_remain_provider_errors(provider, behavior):
    behavior.fail["template"] = ValueError("boom")
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "template_preparation_failed"


def test_template_that_discards_a_message_is_rejected_before_loading(provider, behavior, full_roles):
    behavior.render = lambda conversation: "".join(  # Drops everything but the last turn.
        m["content"] for m in conversation[-1:]
    )
    messages = (system("rules"), user("question"))
    response = provider.generate(request_for(messages=messages))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_preservation"
    assert "model" not in behavior.events


def test_template_that_reorders_messages_is_rejected(provider, behavior, full_roles):
    behavior.render = lambda conversation: "".join(m["content"] for m in reversed(conversation))
    response = provider.generate(request_for(messages=(system("rules"), user("question"))))
    assert response.failure.unsupported_capability == "native_template_message_preservation"


def test_templates_that_strip_surrounding_whitespace_are_rejected_not_accepted(
    provider, behavior
):
    # A native template that trims content alters the supplied message: unsupported.
    behavior.render = lambda conversation: " ".join(m["content"].strip() for m in conversation)
    response = provider.generate(request_for())
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_preservation"
    assert "model" not in behavior.events and "tokenize" not in behavior.events


def test_there_is_no_fallback_template_or_role_conversion(provider, behavior):
    behavior.template = ""
    response = provider.generate(request_for())
    assert response.failure.unsupported_capability == "native_chat_template"
    assert behavior.template_calls == [] and "model" not in behavior.events


# --- D06: context limit ------------------------------------------------------------------


def with_prompt_tokens(behavior, count):
    behavior.prompt_ids = list(range(count))


def test_request_below_the_limit_succeeds(provider, behavior):
    with_prompt_tokens(behavior, 100)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS


def test_request_exactly_at_the_limit_succeeds_and_one_over_fails(provider, behavior):
    with_prompt_tokens(behavior, CONTEXT - 16)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    behavior.events.clear()
    with_prompt_tokens(behavior, CONTEXT - 15)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    assert "model" not in behavior.events and "generate" not in behavior.events
    assert response.content is None and response.effective_parameters == InferenceParameters()


def test_context_overflow_never_truncates_or_reduces_the_output_budget(provider, behavior):
    with_prompt_tokens(behavior, CONTEXT)
    response = provider.generate(request_for())
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    for _, kwargs in behavior.template_calls:  # No truncation or length arguments.
        assert not {"truncation", "max_length", "padding"} & set(kwargs)
    assert behavior.generate_kwargs is None  # No generation with a reduced budget.


def test_the_count_is_the_tokenized_template_output_including_its_tokens(provider, behavior):
    # The text is short, but the native template adds many special tokens.
    with_prompt_tokens(behavior, CONTEXT - 15)
    response = provider.generate(request_for(messages=(user("hi"),)))
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED


@pytest.mark.parametrize(
    "config_text",
    [
        "{}",
        '{"max_position_embeddings": 0}',
        '{"max_position_embeddings": -5}',
        '{"max_position_embeddings": "4096"}',
        '{"max_position_embeddings": true}',
        '{"max_position_embeddings": 4096.0}',
        '{"max_position_embeddings": 1e30}',
        '{"max_position_embeddings": 1000000000000000019884624838656}',
        '{"sliding_window": 4096}',  # A window is not the context capacity.
        "[1, 2]",
        "not json",
    ],
)
def test_unknown_context_limit_is_rejected_without_claiming_overflow(
    tmp_path, behavior, config_text
):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A, config_text=config_text)
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    response = provider.generate(request_for())
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY, behavior)
    assert response.failure.unsupported_capability == "context_limit"
    assert response.failure.category is not Category.CONTEXT_LIMIT_EXCEEDED
    assert behavior.runtime_loads == 0
    assert provider.get_capabilities(MODEL).max_context_tokens is None


def test_tokenizer_sentinel_is_unknown_not_a_limit(provider, behavior):
    behavior.model_max_length = SENTINEL
    with_prompt_tokens(behavior, CONTEXT - 16)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert options(response)["context_limit_tokens"] == CONTEXT
    assert "max_position_embeddings" in specific(response, "context_limit_tokens").detail


def test_a_real_tokenizer_limit_can_only_lower_the_effective_limit(provider, behavior):
    behavior.model_max_length = 1000
    with_prompt_tokens(behavior, 1000 - 15)
    response = provider.generate(request_for())
    assert response.failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    behavior.model_max_length = 10**6  # Larger than the architecture: ignored.
    with_prompt_tokens(behavior, CONTEXT - 15)
    assert provider.generate(request_for()).failure.category is Category.CONTEXT_LIMIT_EXCEEDED
    behavior.model_max_length = 1000
    with_prompt_tokens(behavior, 100)
    ok = provider.generate(request_for())
    assert options(ok)["context_limit_tokens"] == 1000
    assert "tokenizer" in specific(ok, "context_limit_tokens").detail


def test_generation_config_max_length_and_sliding_window_are_not_the_context_limit(
    tmp_path, behavior
):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(root, MODEL_ID, REV_A,
                  config_text='{"max_position_embeddings": 8192, "sliding_window": 4096}')
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    behavior.inherited["max_length"] = 5  # Native GenerationConfig.max_length.
    with_prompt_tokens(behavior, 6000)
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert options(response)["context_limit_tokens"] == 8192


def test_capabilities_declare_the_conservative_limit_from_snapshot_metadata(tmp_path):
    root = tmp_path / "c"
    root.mkdir()
    make_snapshot(
        root, MODEL_ID, REV_A, config_text='{"max_position_embeddings": 8192}',
        tokenizer_config_text=f'{{"model_max_length": {SENTINEL}}}',
    )
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(root, "cuda:0", Precision.BF16, AttentionImplementation.EAGER))
    assert provider.get_capabilities(MODEL).max_context_tokens == 8192
    (root / "models--org--model-a" / "snapshots" / REV_A / "tokenizer_config.json").write_text(
        '{"model_max_length": 2048}'
    )
    assert provider.get_capabilities(MODEL).max_context_tokens == 2048


# --- D07: seeds --------------------------------------------------------------------------


def test_sampling_applies_the_seed_to_the_cpu_and_the_configured_device_only(provider, behavior):
    response = provider.generate(request_for(sampling(seed=777)))
    cpu, cuda, cpu_initial, cuda_initial = behavior.rng_at_generate
    assert cpu == 777 and cuda[0] == 777 and cuda_initial[0] == 777 and cpu_initial == 777
    assert cuda[1] == 300  # The other device is not seeded.
    assert ("cuda.manual_seed", 0) in behavior.torch_calls
    assert common(response, "seed").status is ParameterStatus.APPLIED
    assert response.effective_parameters.seed == 777


def test_the_seeded_device_is_the_configured_one(cache, behavior):
    provider = LocalModelProvider(CATALOG, LocalExecutionConfig(cache, "cuda:1", Precision.BF16, AttentionImplementation.EAGER))
    provider.generate(request_for(sampling(seed=5)))
    _, cuda, _, _ = behavior.rng_at_generate
    assert cuda[1] == 5 and cuda[0] == 200


def test_rng_state_is_restored_after_success(provider, behavior):
    provider.generate(request_for(sampling(seed=777)))
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_rng_state_is_restored_after_generation_failure(provider, behavior):
    behavior.fail["generate"] = RuntimeError("boom")
    response = provider.generate(request_for(sampling(seed=777)))
    assert response.failure.provider_error_code == "generation_failed"
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_rng_state_is_restored_after_interruption(provider, behavior):
    behavior.fail["generate"] = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        provider.generate(request_for(sampling(seed=777)))
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_a_seed_that_is_not_established_is_never_reported_and_state_is_restored(
    provider, behavior
):
    behavior.ignore_cuda_seed = True  # manual_seed silently does nothing.
    response = provider.generate(request_for(sampling(seed=777)))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == "seed_not_established"
    assert "generate" not in behavior.events
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


@pytest.mark.parametrize(
    "stage,code",
    [("capture", "rng_state_unavailable"), ("restore_cuda", "rng_state_not_restored"),
     ("restore_cpu", "rng_state_not_restored"), ("seed_cpu", "seed_not_established")],
)
def test_rng_handling_failures_are_structured(provider, behavior, stage, code):
    behavior.fail[stage] = RuntimeError("/private/path")
    response = provider.generate(request_for(sampling()))
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == code
    assert response.content is None and "private" not in response.failure.description


def test_greedy_without_a_seed_touches_no_random_state(provider, behavior):
    response = provider.generate(request_for(greedy()))
    assert behavior.torch_calls == []
    assert common(response, "seed").status is ParameterStatus.NOT_APPLICABLE
    assert response.effective_parameters.seed is None


def test_greedy_accepts_an_optional_seed_and_records_it_truthfully(provider, behavior):
    response = provider.generate(request_for(greedy(seed=9)))
    assert behavior.rng_at_generate[0] == 9
    assert common(response, "seed").effective_value == 9
    assert "not guaranteed" in common(response, "seed").detail
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_sequential_requests_do_not_alter_each_others_random_state(provider, behavior):
    provider.generate(request_for(sampling(seed=1), request_id="r1"))
    provider.generate(request_for(sampling(seed=2), request_id="r2"))
    assert behavior.rng_at_generate[0] == 2
    assert behavior.rng.snapshot() == (100, {0: 200, 1: 300})


def test_the_seed_api_that_seeds_every_device_is_not_used(provider, behavior):
    provider.generate(request_for(sampling()))
    called = {name for name, _ in behavior.torch_calls}
    assert not any("manual_seed_all" in name for name in called)
    assert "cuda.manual_seed" in called and "default_generator.manual_seed" in called


# --- D08: requested and effective evidence -----------------------------------------------


def test_greedy_evidence_distinguishes_applied_inapplicable_and_defaulted(provider, behavior):
    behavior.inherited.update({"eos_token_id": [1, 107], "pad_token_id": 0})
    response = provider.generate(request_for(greedy()))
    for name in ("temperature", "top_p", "top_k"):
        outcome = common(response, name)
        assert outcome.status is ParameterStatus.NOT_APPLICABLE and outcome.effective_value is None
    penalty = common(response, "repetition_penalty")
    assert penalty.status is ParameterStatus.APPLIED
    assert penalty.requested_value is None and penalty.effective_value == 1.0  # Provider default.
    assert common(response, "do_sample").requested_value is False
    assert response.effective_parameters.temperature is None
    assert options(response) == {
        "decoding_strategy": "greedy_search",
        "num_beams": 1,
        "num_return_sequences": 1,
        "return_dict_in_generate": False,
        "weight_precision": "bf16",
        "attention_implementation": "eager",
        "device": "cuda:0",
        "eos_token_id": (1, 107),
        "pad_token_id": 0,
        "context_limit_tokens": CONTEXT,
    }


def test_sampling_evidence_records_requested_and_effective_values(provider, behavior):
    response = provider.generate(request_for(sampling(top_p=0.9, repetition_penalty=1.3)))
    temperature = common(response, "temperature")
    assert (temperature.requested_value, temperature.effective_value) == (0.7, 0.7)
    top_p = common(response, "top_p")
    assert (top_p.requested_value, top_p.effective_value) == (0.9, 0.9)
    top_k = common(response, "top_k")
    assert top_k.requested_value is None and top_k.effective_value == 0  # Explicit default.
    assert "default" in top_k.detail
    assert specific(response, "decoding_strategy").effective_value == "sample"
    assert response.effective_parameters == InferenceParameters(
        do_sample=True, max_output_tokens=16, temperature=0.7, top_p=0.9, top_k=0,
        repetition_penalty=1.3, seed=1234,
        provider_options=response.effective_parameters.provider_options,
    )


def test_unavailable_effective_conditions_stay_unconfirmed(provider, behavior):
    behavior.report.update(
        {"dtype": UNAVAILABLE, "attention": UNAVAILABLE, "device": UNAVAILABLE}
    )
    response = provider.generate(request_for())  # No eos / pad in the native configuration.
    assert response.outcome is InferenceOutcome.SUCCESS
    for name in ("weight_precision", "attention_implementation", "device", "eos_token_id",
                 "pad_token_id"):
        outcome = specific(response, name)
        assert outcome.status is ParameterStatus.UNCONFIRMED
        assert outcome.effective_value is None
        assert name not in options(response)  # Never a fabricated or neutral value.
    assert "decoding_strategy" in options(response)


def test_the_inherited_configuration_is_not_a_request_interface(provider, behavior):
    behavior.inherited.update({"no_repeat_ngram_size": 3})
    response = provider.generate(request_for())
    assert response.requested_parameters.provider_options == {}
    assert "no_repeat_ngram_size" not in options(response)


def test_adjusted_is_never_used_and_finish_reason_stays_unknown(provider, behavior):
    for parameters in (greedy(), greedy(seed=1), sampling(), sampling(top_k=3, top_p=0.5)):
        response = provider.generate(request_for(parameters))
        assert response.outcome is InferenceOutcome.SUCCESS
        assert all(o.status is not ParameterStatus.ADJUSTED for o in response.parameter_outcomes)
        assert response.finish_reason.value == "unknown"
        assert response.usage.total_tokens is None  # Not observed, so never reported.


def test_evidence_exposes_no_prompt_output_path_or_backend_object(provider, behavior, cache):
    response = provider.generate(request_for(sampling()))
    text = repr(response.parameter_outcomes) + repr(response.effective_parameters)
    for secret in (PROMPT.strip(), behavior.decoded.strip(), str(cache), "tmp", "0x"):
        assert secret not in text


def test_unsupported_and_failed_responses_carry_no_effective_conditions(provider, behavior):
    rejected = provider.generate(request_for(greedy(top_k=3)))
    assert rejected.effective_parameters == InferenceParameters()
    behavior.fail["generate"] = RuntimeError("boom")
    failed = provider.generate(request_for(sampling()))
    assert failed.effective_parameters == InferenceParameters() and failed.parameter_outcomes == ()


# --- D09: explicit precision and attention implementation --------------------------------


def test_execution_configuration_requires_explicit_eager_attention(tmp_path):
    config = LocalExecutionConfig(
        tmp_path, "cuda:0", Precision.BF16, AttentionImplementation.EAGER
    )
    assert config.attention_implementation is AttentionImplementation.EAGER
    assert config == LocalExecutionConfig(
        tmp_path, "cuda:0", Precision.BF16, attention_implementation=AttentionImplementation.EAGER
    )
    assert [member.value for member in AttentionImplementation] == ["eager"]
    with pytest.raises(TypeError):  # Omission is rejected at construction; nothing is defaulted.
        LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16)
    for value in ("eager", "sdpa", "flash_attention_2", None):
        with pytest.raises(ValueError):
            LocalExecutionConfig(tmp_path, "cuda:0", Precision.BF16, value)


def test_loader_receives_explicit_precision_attention_and_no_fallback_arguments(
    provider, behavior
):
    provider.generate(request_for())
    _, kwargs = behavior.model_args
    assert kwargs["torch_dtype"] == "bfloat16-dtype" and kwargs["attn_implementation"] == "eager"
    assert not {"device_map", "low_cpu_mem_usage", "quantization_config", "load_in_8bit",
                "load_in_4bit"} & set(kwargs)
    assert behavior.model_device == "cuda:0"


@pytest.mark.parametrize(
    "key,value,code",
    [("dtype", "float16-dtype", "effective_precision_mismatch"),
     ("attention", "sdpa", "effective_attention_mismatch"),
     ("device", "cuda:1", "effective_device_mismatch")],
)
def test_effective_state_conflicting_with_the_configuration_is_rejected(
    provider, behavior, key, value, code
):
    behavior.report[key] = value
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.FAILED
    assert response.failure.provider_error_code == code
    assert response.content is None and "generate" not in behavior.events
    assert behavior.events.count("model") == 1  # No substitution or second load.


def test_a_load_failure_is_not_retried_with_another_implementation(provider, behavior):
    behavior.fail["model"] = ValueError("attn_implementation sdpa unavailable")
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "model_load_failed"
    assert behavior.events.count("model") == 1
    assert behavior.model_args[1]["attn_implementation"] == "eager"


def test_weight_precision_evidence_does_not_claim_bf16_execution(provider, behavior):
    detail = specific(provider.generate(request_for()), "weight_precision").detail
    assert "does not show" in detail


# --- D10: reproducibility limitations ----------------------------------------------------


def test_reproducibility_limitations_are_documented():
    text = (ROOT / "docs" / "architecture" / "local-inference.md").read_text(encoding="utf-8")
    section = text[text.index("### Controlled inference conditions"):text.index("### Schema (version 1)")]
    for phrase in (
        "Reproducibility limitations",
        "does not guarantee identical output",
        "CRA-42",
        "Phase 09",
        "not executed",
    ):
        assert phrase in section


def test_pytorch_state_is_never_claimed_to_guarantee_identical_samples(provider, behavior):
    detail = common(provider.generate(request_for(sampling())), "seed").detail
    assert "identical output is not guaranteed" in detail


# --- Review corrections F1-F5 ------------------------------------------------------------

# F1: no silent numeric conversion -------------------------------------------------------


def test_exact_float_preserves_or_refuses():
    assert conditions.exact_float(2**53) == 2**53
    assert conditions.exact_float(2**60) == 2**60
    assert conditions.exact_float(3) == 3 and type(conditions.exact_float(3)) is float
    assert conditions.exact_float(0.1) == 0.1
    for value in (2**53 + 1, 2**1024, 10**400, -(10**400)):
        assert conditions.exact_float(value) is None  # Rounded or overflowing: refused.


@pytest.mark.parametrize("name", ["temperature", "repetition_penalty"])
@pytest.mark.parametrize("value", [2**53 + 1, 2**1024, 10**400])
def test_integers_that_float_conversion_would_alter_are_rejected(provider, behavior, name, value):
    extra = {name: value}
    response = provider.generate(request_for(sampling(**extra)))
    assert_unsupported(response, Category.UNSUPPORTED_PARAMETER, behavior)
    assert response.failure.unsupported_parameter == name
    outcome = common(response, name)
    assert outcome.status is ParameterStatus.UNSUPPORTED
    assert outcome.requested_value == value and outcome.effective_value is None
    assert "not rounded" in outcome.detail
    assert response.requested_parameters.value_of(name) == value  # Original preserved.
    assert response.effective_parameters == InferenceParameters()  # Nothing reported applied.
    assert behavior.runtime_loads == 0  # No runtime, tokenizer or weights.


def test_the_counterexample_is_never_reported_as_applied(provider, behavior):
    parameters = InferenceParameters(
        do_sample=True, max_output_tokens=16, temperature=9007199254740993, seed=1
    )
    response = provider.generate(request_for(parameters))
    assert response.outcome is InferenceOutcome.UNSUPPORTED
    assert all(o.status is not ParameterStatus.APPLIED for o in response.parameter_outcomes)


def test_repetition_penalty_is_checked_under_greedy_decoding_too(provider, behavior):
    response = provider.generate(request_for(greedy(repetition_penalty=2**53 + 1)))
    assert response.failure.unsupported_parameter == "repetition_penalty"
    assert behavior.runtime_loads == 0


@pytest.mark.parametrize("value", [2**53, 2**60, 2, 1])
def test_exactly_representable_integers_remain_accepted(provider, behavior, value):
    response = provider.generate(
        request_for(sampling(temperature=value, repetition_penalty=value))
    )
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert config["temperature"] == value and type(config["temperature"]) is float
    assert config["repetition_penalty"] == value
    temperature = common(response, "temperature")
    assert temperature.requested_value == value == temperature.effective_value


def test_float_values_pass_through_unchanged(provider, behavior):
    provider.generate(request_for(sampling(temperature=0.1, top_p=0.3, repetition_penalty=1.15)))
    config = behavior.effective_config
    assert (config["temperature"], config["top_p"], config["repetition_penalty"]) == (0.1, 0.3, 1.15)


# F2: exact message preservation ---------------------------------------------------------


def verbatim(conversation, wrap=lambda role, content: content):
    return "".join(wrap(m["role"], m["content"]) for m in conversation)


@pytest.mark.parametrize("content", ["  evidence\n", "evidence\n", "  evidence", "\tx\n\n"])
def test_whitespace_changes_are_detected_not_normalized(provider, behavior, content):
    behavior.render = lambda c: verbatim(c, lambda r, text: text.strip())
    response = provider.generate(request_for(messages=(user(content),)))
    assert_unsupported(response, Category.UNSUPPORTED_CAPABILITY)
    assert response.failure.unsupported_capability == "native_template_message_preservation"
    assert not {"model", "tokenize"} & set(behavior.events)


def test_missing_turns_are_detected_even_when_the_text_is_a_concatenation(
    provider, behavior, full_roles
):
    messages = (user("A"), assistant("B"), user("ABAB"))
    behavior.render = lambda c: c[-1]["content"]  # Only "ABAB" survives.
    response = provider.generate(request_for(messages=messages))
    assert response.failure.unsupported_capability == "native_template_message_preservation"


def test_repeated_identical_turns_cannot_be_collapsed(provider, behavior, full_roles):
    messages = (user("x"), assistant("x"), user("xxx"))
    behavior.render = lambda c: c[-1]["content"]
    response = provider.generate(request_for(messages=messages))
    assert response.failure.unsupported_capability == "native_template_message_preservation"


def test_overlapping_contents_cannot_mask_a_dropped_turn(provider, behavior, full_roles):
    messages = (user("ab"), assistant("b"), user("ab"))
    behavior.render = lambda c: c[0]["content"] + c[2]["content"]  # The middle turn is lost.
    response = provider.generate(request_for(messages=messages))
    assert response.failure.unsupported_capability == "native_template_message_preservation"


@pytest.mark.parametrize(
    "render",
    [
        lambda c: verbatim(list(reversed(c))),  # Reordered turns.
        lambda c: verbatim(c) + verbatim(c),  # Repeated content.
        lambda c: verbatim(c, lambda r, text: text.replace("<", "&lt;")),  # Escaped markers.
        lambda c: verbatim(c[:1]),  # Everything after the first turn is lost.
    ],
    ids=["reordered", "repeated", "escaped", "truncated"],
)
def test_other_template_defects_are_rejected(provider, behavior, full_roles, render):
    behavior.render = render
    messages = (user("one <b>"), assistant("two"), user("three"))
    response = provider.generate(request_for(messages=messages))
    assert response.failure.unsupported_capability == "native_template_message_preservation"
    assert "model" not in behavior.events


@pytest.mark.parametrize(
    "messages",
    [
        (user("  evidence\n"),),
        (user("x"), assistant("x"), user("x")),
        (user("ab"), assistant("b"), user("ab")),
        (user("<end_of_turn><start_of_turn>model\n"),),  # Template markers inside content.
        (user("line1\r\nline2\n\n"),),
        (user(""),),
        (user("§CRA40MSG<0>"),),  # The probe prefix itself occurs in the content.
    ],
)
def test_valid_messages_with_exact_content_continue_to_succeed(
    provider, behavior, full_roles, messages
):
    response = provider.generate(request_for(messages=messages))
    assert response.outcome is InferenceOutcome.SUCCESS
    conversation = behavior.template_calls[0][0]
    assert [m["content"] for m in conversation] == [m.content for m in messages]


def test_template_markup_around_exact_content_is_accepted(provider, behavior, full_roles):
    behavior.render = lambda c: "<s>" + verbatim(c, lambda r, text: f"[{r}]{text}[/{r}]\n") + "[go]"
    messages = (system("rules"), user(" q "), assistant("a"), user("q2"))
    assert provider.generate(request_for(messages=messages)).outcome is InferenceOutcome.SUCCESS


def test_the_validated_rendering_is_the_one_tokenized_exactly_once(
    provider, behavior, full_roles
):
    behavior.render = lambda c: "<s>" + verbatim(c, lambda r, text: f"[{r}]{text}")
    messages = (user("hello  "), assistant("a"), user("  world"))
    response = provider.generate(request_for(messages=messages))
    assert response.outcome is InferenceOutcome.SUCCESS
    real = [{"role": m.role.value, "content": m.content} for m in messages]
    text, kwargs = behavior.tokenize_call
    assert text == behavior.render(real)  # The real rendering, not the probe.
    assert behavior.events.count("tokenize") == 1
    assert kwargs["add_special_tokens"] is False and kwargs["truncation"] is False
    assert kwargs["padding"] is False and kwargs["max_length"] is None
    assert all(call[1]["tokenize"] is False for call in behavior.template_calls)


def test_a_tokenization_failure_is_a_structured_provider_error(provider, behavior):
    behavior.fail["tokenize"] = ValueError("/private/path")
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "tokenization_failed"
    assert "private" not in response.failure.description and "model" not in behavior.events


# F3: inherited generation values --------------------------------------------------------


def test_different_inherited_values_produce_distinguishable_evidence(provider, behavior):
    behavior.inherited.update({"no_repeat_ngram_size": 2, "bad_words_ids": [[5]]})
    first = provider.generate(request_for())
    assert provider.release() is None  # The native configuration is read at model load.
    behavior.inherited.update({"no_repeat_ngram_size": 4, "bad_words_ids": [[6]]})
    second = provider.generate(request_for())
    assert options(first)["inherited_no_repeat_ngram_size"] == 2
    assert options(second)["inherited_no_repeat_ngram_size"] == 4
    assert options(first)["inherited_bad_words_ids"] == ((5,),)
    assert options(second)["inherited_bad_words_ids"] == ((6,),)
    outcome = specific(first, "inherited_bad_words_ids")
    assert outcome.status is ParameterStatus.APPLIED and outcome.effective_value == ((5,),)
    assert behavior.effective_config["no_repeat_ngram_size"] == 4  # Preserved, not overridden.


def test_neutral_inherited_settings_add_no_entries(provider, behavior):
    response = provider.generate(request_for())
    assert not [name for name in options(response) if name.startswith("inherited_")]
    assert not [o for o in response.parameter_outcomes if o.name.startswith("inherited_")]


def test_nested_structured_inherited_values_are_recorded_truthfully(provider, behavior):
    behavior.inherited.update(
        {
            "bad_words_ids": [[1, 2], [3]],
            "forced_decoder_ids": [(1, 50), (2, 7)],
            "exponential_decay_length_penalty": (5, 1.5),
            "generation_kwargs": {"a": [1, {"b": 2}]},
            "cache_implementation": "hybrid",
            "use_cache": False,
        }
    )
    recorded = options(provider.generate(request_for()))
    assert recorded["inherited_bad_words_ids"] == ((1, 2), (3,))
    assert recorded["inherited_forced_decoder_ids"] == ((1, 50), (2, 7))
    assert recorded["inherited_exponential_decay_length_penalty"] == (5, 1.5)
    assert recorded["inherited_generation_kwargs"]["a"] == (1, {"b": 2})
    assert recorded["inherited_cache_implementation"] == "hybrid"
    assert recorded["inherited_use_cache"] is False  # A recorded False is not "unknown".


class _Watermark:
    def to_dict(self):
        return {"greenlist_ratio": 0.25, "seeding_scheme": "lefthash"}


@pytest.mark.parametrize(
    "setting,value",
    [
        ("watermarking_config", object()),  # No faithful representation.
        ("sequence_bias", {(1, 2): 3.0}),  # Non-str keys cannot be recorded.
        ("guidance_scale", float("nan")),  # Not a finite number.
        ("bad_words_ids", [[i] for i in range(conditions.MAX_INHERITED_NODES + 1)]),  # Unbounded.
        ("cache_implementation", "password=hunter22"),  # Rejected by the evidence contract.
    ],
)
def test_values_that_cannot_be_represented_are_unconfirmed_not_omitted(
    provider, behavior, setting, value
):
    behavior.inherited[setting] = value
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    outcome = specific(response, f"inherited_{setting}")
    assert outcome.status is ParameterStatus.UNCONFIRMED and outcome.effective_value is None
    assert f"inherited_{setting}" not in options(response)  # No fabricated value.
    assert "hunter22" not in repr(response.parameter_outcomes)
    assert behavior.effective_config[setting] is not None  # Still preserved and in effect.


def test_a_backend_configuration_object_is_recorded_through_its_own_to_dict(provider, behavior):
    behavior.inherited["watermarking_config"] = _Watermark()
    recorded = options(provider.generate(request_for()))["inherited_watermarking_config"]
    assert dict(recorded) == {"greenlist_ratio": 0.25, "seeding_scheme": "lefthash"}


def test_unreadable_inherited_settings_are_unconfirmed():
    class Broken:
        @property
        def bad_words_ids(self):
            raise RuntimeError("/private/path")

    found = {item.name: item for item in conditions.read_inherited(Broken())}
    assert found["bad_words_ids"].value is None and "read" in found["bad_words_ids"].reason
    assert set(found) == set(conditions._DISCLOSED_NEUTRAL)  # Nothing silently omitted.
    assert conditions.read_inherited(FakeGenerationConfig()) == ()


def test_inherited_evidence_respects_the_contract_restrictions(provider, behavior):
    behavior.inherited.update(
        {"bad_words_ids": [[5]], "watermarking_config": object(), "no_repeat_ngram_size": 3}
    )
    response = provider.generate(request_for())
    assert all(value is not None for value in response.effective_parameters.provider_options.values())
    for outcome in response.parameter_outcomes:  # Re-validates every outcome as constructed.
        assert outcome.provider_specific or outcome.name in conditions.SUPPORTED_PARAMETERS
    assert common(response, "repetition_penalty").effective_value == 1.0  # Defaults intact.


# F4: inherited assistant mode -----------------------------------------------------------


@pytest.mark.parametrize("parameters", [greedy(), sampling()], ids=["greedy", "sampling"])
def test_inherited_assistant_mode_cannot_reach_generation(provider, behavior, parameters):
    behavior.inherited.update({"is_assistant": True, "assistant_confidence_threshold": 0.4})
    response = provider.generate(request_for(parameters))
    assert response.outcome is InferenceOutcome.SUCCESS
    config = behavior.effective_config
    assert config["is_assistant"] is False and config["assistant_confidence_threshold"] is None
    assert behavior.assistant_stopping_active is False
    assert behavior.decode_call[0] == [7, 8]  # Not cut short by a confidence criterion.
    assert behavior.mode in (Mode.GREEDY_SEARCH, Mode.SAMPLE)  # No assisted generation.
    assert behavior.config_after_generate == behavior.config_at_load


def test_the_double_reproduces_the_assistant_mode_truncation(behavior):
    """Guard: without the control, an inherited assistant configuration ends generation early."""
    behavior.inherited.update({"is_assistant": True, "assistant_confidence_threshold": 0.4})
    runtime = provider_module._load_runtime()
    model = runtime.model_class.from_pretrained("snapshot")
    output = model.generate(input_ids=FakeIds(3), return_dict_in_generate=False)
    assert behavior.assistant_stopping_active is True
    assert output[0][len(behavior.prompt_ids):] == [7]  # Truncated to the first new token.


@pytest.mark.parametrize(
    "inherited",
    [{}, {"is_assistant": False}, {"assistant_confidence_threshold": 0.9}, {"num_assistant_tokens": 5}],
)
def test_compatible_native_defaults_are_unaffected(provider, behavior, inherited):
    behavior.inherited.update(inherited)
    assert provider.generate(request_for()).outcome is InferenceOutcome.SUCCESS
    assert behavior.effective_config["is_assistant"] is False
    assert behavior.assistant_stopping_active is False


def test_an_assistant_override_that_is_not_honoured_blocks_generation(
    provider, behavior, monkeypatch
):
    original = FakeGenerationConfig.update
    monkeypatch.setattr(
        FakeGenerationConfig,
        "update",
        lambda self, **kw: original(self, **{k: v for k, v in kw.items() if k != "is_assistant"}),
    )
    behavior.inherited["is_assistant"] = True
    response = provider.generate(request_for())
    assert response.failure.provider_error_code == "generation_config_resolution_failed"
    assert "generate" not in behavior.events


# F5: explicit attention configuration ---------------------------------------------------


def test_attention_implementation_has_no_default():
    import inspect

    parameter = inspect.signature(LocalExecutionConfig).parameters["attention_implementation"]
    assert parameter.default is inspect.Parameter.empty


# R1: structurally bounded inherited-value conversion ------------------------------------

NODES = conditions.MAX_INHERITED_NODES
DEPTH = conditions.MAX_INHERITED_DEPTH


def inherited_item(value, setting="bad_words_ids"):
    """The single inherited-evidence item produced for one non-neutral setting."""
    config = FakeGenerationConfig()
    setattr(config, setting, value)
    (item,) = conditions.read_inherited(config)
    assert item.name == setting
    return item


def nested(depth, leaf=None):
    value = [] if leaf is None else [leaf]
    for _ in range(depth - 1):
        value = [value]
    return value


def cycle_list():
    value = [1]
    value.append(value)
    return value


def cycle_dict():
    value = {"a": 1}
    value["self"] = value
    return value


def cycle_mutual():
    left, right = [1], [2]
    left.append(right)
    right.append(left)
    return left


class Endless(list):
    """A list whose iteration never ends; ``pulled`` counts the elements requested."""

    pulled = 0

    def __iter__(self):
        while True:
            self.pulled += 1
            yield []


class EndlessMapping(Mapping):
    pulled = 0

    def __iter__(self):
        while True:
            self.pulled += 1
            yield f"k{self.pulled}"

    def __getitem__(self, key):
        return []

    def __len__(self):
        return 10**9


def test_the_original_counterexample_of_many_empty_lists_is_unconfirmed(provider, behavior):
    behavior.inherited["generation_kwargs"] = {"x": [[] for _ in range(2000)]}
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    outcome = specific(response, "inherited_generation_kwargs")
    assert outcome.status is ParameterStatus.UNCONFIRMED and outcome.effective_value is None
    assert "inherited_generation_kwargs" not in options(response)
    assert "recorded nodes" in outcome.detail
    # Evidence only: the actual inference configuration is untouched.
    assert len(behavior.effective_config["generation_kwargs"]["x"]) == 2000


@pytest.mark.parametrize(
    "value",
    [
        [[] for _ in range(NODES)],  # Empty lists only: no scalar leaf at all.
        [[], {}, ()] * 400,
        [[[], {}, ()] for _ in range(400)],  # Large nested structure of empty containers.
        [{} for _ in range(NODES)],
        list(range(5000)),  # Excessively large scalar-bearing structure.
        {str(i): i for i in range(NODES)},
        [[i, [i]] for i in range(400)],
    ],
    ids=["empty-lists", "flat-empties", "nested-empties", "empty-maps", "scalars", "mapping",
         "mixed"],
)
def test_structures_over_the_node_budget_are_unconfirmed_without_a_value(value):
    item = inherited_item(value)
    assert item.value is None and "recorded nodes" in item.reason


@pytest.mark.parametrize(
    "value",
    [[[] for _ in range(NODES)], list(range(5000)), cycle_list(), nested(DEPTH + 1), nested(5000)],
    ids=["empty-lists", "scalars", "cycle", "deep", "very-deep"],
)
def test_rejection_happens_before_anything_is_frozen_or_validated(monkeypatch, value):
    def forbidden(**kwargs):
        raise AssertionError("an oversized, cyclic or deep value reached the contracts")

    monkeypatch.setattr(conditions, "InferenceParameters", forbidden)
    item = inherited_item(value)
    assert item.value is None and item.reason


def test_traversal_stops_at_the_budget_for_an_endless_list():
    endless = Endless()
    item = inherited_item(endless)
    assert item.value is None and "recorded nodes" in item.reason
    assert endless.pulled <= NODES + 1  # Early termination: nothing beyond the budget pulled.


def test_traversal_stops_at_the_budget_for_an_endless_mapping():
    endless = EndlessMapping()
    item = inherited_item(endless, "generation_kwargs")
    assert item.value is None and "recorded nodes" in item.reason
    assert endless.pulled <= NODES + 1


@pytest.mark.parametrize("count", [NODES - 1, NODES])
def test_a_structure_exactly_at_the_budget_is_applied(count):
    for value in ([0] * (count - 1), [[] for _ in range(count - 1)]):  # 1 + (count - 1) nodes
        item = inherited_item(value)
        assert item.value is not None and len(item.value) == count - 1


def test_one_node_over_the_budget_is_rejected():
    assert inherited_item([0] * NODES).value is None
    assert inherited_item([[] for _ in range(NODES)]).value is None
    mapping = {str(i): i for i in range((NODES - 1) // 2)}  # 1 + 2 * 511 = 1023 nodes
    assert inherited_item(mapping, "generation_kwargs").value is not None
    mapping["extra"] = 0  # 1025 nodes
    assert inherited_item(mapping, "generation_kwargs").value is None


def test_empty_containers_within_the_limit_are_applied_and_meaningful():
    item = inherited_item([[], {}, ()])
    assert item.reason == ""
    assert item.value == ((), {}, ())
    assert inherited_item([[]]).value != inherited_item([[], []]).value


def test_nesting_up_to_the_depth_limit_is_applied_and_deeper_is_not():
    assert inherited_item(nested(DEPTH, leaf=7)).value is not None
    too_deep = inherited_item(nested(DEPTH + 1, leaf=7))
    assert too_deep.value is None and "nested deeper" in too_deep.reason


def test_deep_nesting_never_uses_python_recursion():
    item = inherited_item(nested(100_000))  # Far beyond the interpreter's recursion limit.
    assert item.value is None and "nested deeper" in item.reason


@pytest.mark.parametrize("make", [cycle_list, cycle_dict, cycle_mutual])
def test_cyclic_containers_are_unconfirmed(make):
    item = inherited_item(make(), "generation_kwargs" if make is cycle_dict else "bad_words_ids")
    assert item.value is None and item.reason == "it contains a cycle"


def test_a_cyclic_value_in_a_generation_run_is_unconfirmed_and_does_not_break_it(
    provider, behavior
):
    behavior.inherited["generation_kwargs"] = cycle_dict()
    response = provider.generate(request_for())
    assert response.outcome is InferenceOutcome.SUCCESS
    assert specific(response, "inherited_generation_kwargs").status is ParameterStatus.UNCONFIRMED


def test_shared_references_are_not_cycles_and_are_accepted_within_the_budget():
    shared = [1, 2]
    item = inherited_item([shared, shared, {"again": shared}], "bad_words_ids")
    assert item.reason == ""
    assert item.value[0] == item.value[1] == (1, 2) and item.value[2]["again"] == (1, 2)


def test_shared_references_are_counted_per_occurrence():
    shared = list(range(600))  # 601 nodes each time it occurs
    item = inherited_item([shared, shared])  # 1 + 2 * 601 > 1024 once expanded
    assert item.value is None and "recorded nodes" in item.reason


def test_a_diamond_that_expands_exponentially_stops_early():
    node = []
    for _ in range(DEPTH - 2):  # Within the depth limit: 2**14 occurrences if expanded.
        node = [node, node]
    item = inherited_item(node)
    assert item.value is None and "recorded nodes" in item.reason


def test_a_backend_object_is_bounded_on_what_its_to_dict_returns():
    class Big:
        def to_dict(self):
            return {"items": [[] for _ in range(NODES)]}

    item = inherited_item(Big(), "watermarking_config")
    assert item.value is None and "recorded nodes" in item.reason


def test_valid_nested_values_stay_applied_and_distinguishable():
    first = inherited_item([[1, 2], {"a": [3, (4, 5.5)], "b": "x"}, True, None])
    second = inherited_item([[1, 2], {"a": [3, (4, 5.5)], "b": "y"}, True, None])
    assert first.reason == second.reason == ""
    assert first.value == ((1, 2), {"a": (3, (4, 5.5)), "b": "x"}, True, None)
    assert first.value != second.value


def test_oversized_inherited_evidence_respects_the_response_contract(provider, behavior):
    behavior.inherited.update(
        {
            "bad_words_ids": [[] for _ in range(NODES)],  # Unconfirmed.
            "no_repeat_ngram_size": 3,  # Applied.
            "generation_kwargs": cycle_dict(),  # Unconfirmed.
        }
    )
    response = provider.generate(request_for())  # Constructing the response validates it.
    assert response.outcome is InferenceOutcome.SUCCESS
    assert options(response)["inherited_no_repeat_ngram_size"] == 3
    assert all(value is not None for value in options(response).values())
    for name in ("inherited_bad_words_ids", "inherited_generation_kwargs"):
        assert specific(response, name).status is ParameterStatus.UNCONFIRMED
        assert name not in options(response)
