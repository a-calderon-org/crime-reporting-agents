"""Private resolution and validation of local inference conditions (CRA-40).

Everything here is plain Python over the existing model contracts. This module
imports neither Transformers nor PyTorch and never touches a model: the runtime
stays confined to ``provider.py``. It is an internal responsibility of the single
``LocalModelProvider``, not a framework, registry or second provider.

Policy implemented here (approved decisions D01, D03, D04, D06, D07, D08):

* which common parameters are supported and which combinations are valid,
* explicit provider defaults for omitted sampling parameters,
* message-role compatibility per exact model identity,
* context-limit derivation and enforcement,
* seed validation,
* the request-local ``GenerationConfig`` overrides and their disclosure,
* construction of requested/effective parameter evidence.

Nothing is silently adjusted: every rejection is a structured failure.
"""

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

from ..contracts.models import (
    InferenceFailure,
    InferenceFailureCategory,
    InferenceParameters,
    MessageRole,
    ModelMessage,
    ModelReference,
    ParameterOutcome,
    ParameterStatus,
    RoleSupport,
    SupportStatus,
)

# --- Failure carrier ---------------------------------------------------------------------


class Failure(Exception):
    """Internal control flow carrying a structured failure. Never public."""

    def __init__(
        self, failure: InferenceFailure, outcomes: tuple[ParameterOutcome, ...] = ()
    ) -> None:
        super().__init__(failure.description)
        self.failure = failure
        self.outcomes = outcomes


def unsupported_capability(capability: str, description: str) -> InferenceFailure:
    return InferenceFailure(
        InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
        description,
        unsupported_capability=capability,
    )


# --- D01: supported parameters -----------------------------------------------------------

#: Common parameters the local provider supports (``temperature``, ``top_p`` and
#: ``top_k`` only for sampling).
SUPPORTED_PARAMETERS: tuple[str, ...] = (
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_output_tokens",
    "seed",
)
# Not simulated through another parameter and not forwarded to the backend.
_UNSUPPORTED_PARAMETERS = ("frequency_penalty", "presence_penalty", "stop_sequences")
_SAMPLING_ONLY = ("temperature", "top_p", "top_k")

# --- D03: explicit provider defaults (neutral values, never undocumented inheritance) ---

DEFAULT_TOP_P = 1.0
DEFAULT_TOP_K = 0
DEFAULT_REPETITION_PENALTY = 1.0

# --- D07: seeds --------------------------------------------------------------------------

#: Non-negative subset of the range PyTorch documents for seeding. Negative values are
#: not accepted because PyTorch would remap them, which would modify the requested seed.
MAX_SEED = 2**64 - 1

_IMPLICIT = "implicit_generation_conditions"


@dataclass(frozen=True)
class DecodingPlan:
    """A validated request resolved to explicit decoding conditions.

    ``parameters`` are the caller's original parameters, untouched. The remaining
    fields are the effective values: requested ones, or explicit provider defaults
    for omitted parameters. ``None`` means "does not participate" (greedy only).
    """

    parameters: InferenceParameters
    sampling: bool
    max_new_tokens: int
    temperature: float | int | None
    top_p: float | int | None
    top_k: int | None
    repetition_penalty: float | int
    seed: int | None


# Parameters the backend requires as floats (``TemperatureLogitsWarper``,
# ``TopPLogitsWarper`` and ``RepetitionPenaltyLogitsProcessor`` in Transformers 4.46.3).
_FLOAT_PARAMETERS = ("temperature", "top_p", "repetition_penalty")


def exact_float(value: float | int) -> float | None:
    """``value`` as a ``float`` if that preserves it exactly, else ``None``.

    Python compares an ``int`` and a ``float`` by exact mathematical value, so a rounded
    conversion (for example ``2**53 + 1``) or an overflowing one is detected, never
    accepted. ``float`` values pass through unchanged.
    """
    if type(value) is float:
        return value
    try:
        converted = float(value)
    except OverflowError:
        return None
    return converted if converted == value else None


def _parameter_rejection(name: str, provider_specific: bool, p: InferenceParameters) -> str | None:
    """Reason a *stated* parameter cannot be honoured, or ``None``."""
    if provider_specific or name in _UNSUPPORTED_PARAMETERS:
        return "Not supported by the local generation profile."
    if p.do_sample is False and name in _SAMPLING_ONLY:
        return "Sampling-only parameter; incompatible with do_sample=False."
    if name == "temperature" and p.do_sample is True and p.temperature <= 0:
        return "Sampling requires a positive temperature; it is not converted to greedy decoding."
    if name in _FLOAT_PARAMETERS and exact_float(p.value_of(name)) is None:
        return (
            "The value cannot be represented exactly as the floating-point number the backend "
            "requires; it is not rounded."
        )
    if name == "seed" and not 0 <= p.seed <= MAX_SEED:
        return "The seed is outside the supported range 0 to 2**64-1; it is not remapped."
    return None


def resolve_decoding(parameters: InferenceParameters) -> DecodingPlan:
    """Validate the parameters for the local backend and resolve explicit defaults.

    Raises:
        Failure: ``UNSUPPORTED_PARAMETER`` with ``UNSUPPORTED`` outcomes for stated
            parameters that cannot be honoured; ``UNSUPPORTED_CAPABILITY`` for a
            missing mandatory condition. Nothing is ignored, defaulted or adjusted
            when it was stated.
    """
    rejected = []
    for name, provider_specific in parameters.stated():
        detail = _parameter_rejection(name, provider_specific, parameters)
        if detail is not None:
            rejected.append(
                ParameterOutcome(
                    name,
                    ParameterStatus.UNSUPPORTED,
                    requested_value=parameters.value_of(name, provider_specific=provider_specific),
                    detail=detail,
                    provider_specific=provider_specific,
                )
            )
    if rejected:
        raise Failure(
            InferenceFailure(
                InferenceFailureCategory.UNSUPPORTED_PARAMETER,
                "A requested parameter or parameter combination is not supported by the "
                "local generation profile.",
                unsupported_parameter=rejected[0].name,
            ),
            tuple(rejected),
        )

    sampling = parameters.do_sample
    missing = None
    if sampling is None:
        missing = "an explicit do_sample; no decoding strategy is selected automatically"
    elif parameters.max_output_tokens is None:
        missing = "an explicit max_output_tokens; no output budget is applied automatically"
    elif sampling and parameters.temperature is None:
        missing = "an explicit positive temperature for sampling; none is applied automatically"
    elif sampling and parameters.seed is None:
        missing = "an explicit seed for sampling; none is generated"
    if missing is not None:
        raise Failure(
            unsupported_capability(_IMPLICIT, f"The local generation profile requires {missing}.")
        )

    def explicit(value: Any, default: Any) -> Any:
        return default if value is None else value

    return DecodingPlan(
        parameters=parameters,
        sampling=sampling,
        max_new_tokens=parameters.max_output_tokens,
        temperature=parameters.temperature if sampling else None,
        top_p=explicit(parameters.top_p, DEFAULT_TOP_P) if sampling else None,
        top_k=explicit(parameters.top_k, DEFAULT_TOP_K) if sampling else None,
        repetition_penalty=explicit(parameters.repetition_penalty, DEFAULT_REPETITION_PENALTY),
        seed=parameters.seed,
    )


# --- D02: request-local GenerationConfig controls ----------------------------------------

# Request-local values applied to a deep copy of the model's own generation
# configuration. Transformers 4.46.3 ``GenerationConfig.update`` sets existing
# attributes only, then validates (reviewed against the 4.46.3 source; CRA-42 verifies
# the installed version). Selectors, per ``GenerationConfig.get_generation_mode``:
#   num_beams / do_sample          greedy and sampling require num_beams == 1
#   constraints, force_words_ids   any non-None value selects constrained beam search
#   penalty_alpha                  with top_k > 1 selects contrastive search
#   prompt_lookup_num_tokens       selects assisted generation
#   dola_layers                    selects DoLa decoding
#   is_assistant                   with a positive assistant_confidence_threshold, makes
#                                  _get_stopping_criteria add a ConfidenceCriteria that
#                                  can end ordinary generation early
# Beam-only settings are reset to neutral values because validate() flags them when
# num_beams == 1. Sampling warpers (temperature, top_k, top_p, min_p, typical_p,
# epsilon_cutoff, eta_cutoff) are applied by the backend only when do_sample is true;
# the additional filters are pinned to their neutral values so an inherited one cannot
# alter the declared sampling policy. min_length, min_new_tokens, max_time and
# stop_strings are cleared so that an inherited value cannot contradict or truncate
# the explicit output budget. Special-token, cache and other native settings are
# preserved.
_CONTROLLED_NEUTRAL: dict[str, Any] = {
    "num_beams": 1,
    "num_return_sequences": 1,
    "return_dict_in_generate": False,
    "penalty_alpha": None,
    "constraints": None,
    "force_words_ids": None,
    "prompt_lookup_num_tokens": None,
    "dola_layers": None,
    "is_assistant": False,
    "assistant_confidence_threshold": None,
    "early_stopping": False,
    "num_beam_groups": 1,
    "diversity_penalty": 0.0,
    "length_penalty": 1.0,
    "min_p": None,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "min_length": 0,
    "min_new_tokens": None,
    "max_time": None,
    "stop_strings": None,
}

#: Strategy names reported by ``GenerationConfig.get_generation_mode`` for the two
#: supported conditions.
GREEDY_MODE = "greedy_search"
SAMPLING_MODE = "sample"

# Inherited settings that are preserved (not overridden). Each maps to the values that
# mean "no effect". A setting that differs is recorded with its resolved value in the
# provider-specific evidence (``inherited_<name>``); a neutral one is omitted, so an
# absent entry means "read and neutral". A setting that cannot be read or represented
# faithfully is recorded as unconfirmed, never omitted.
_DISCLOSED_NEUTRAL: dict[str, tuple[Any, ...]] = {
    "no_repeat_ngram_size": (0, None),
    "encoder_no_repeat_ngram_size": (0, None),
    "encoder_repetition_penalty": (1.0, None),
    "bad_words_ids": (None,),
    "sequence_bias": (None,),
    "suppress_tokens": (None,),
    "begin_suppress_tokens": (None,),
    "forced_bos_token_id": (None,),
    "forced_eos_token_id": (None,),
    "forced_decoder_ids": (None,),
    "exponential_decay_length_penalty": (None,),
    "renormalize_logits": (False, None),
    "remove_invalid_values": (False, None),
    "guidance_scale": (None, 1),
    "token_healing": (False, None),
    "watermarking_config": (None,),
    "use_cache": (True, None),
    "cache_implementation": (None,),
    "cache_config": (None,),
    "generation_kwargs": ({}, None),
}
#: Structural budget of one recorded inherited value: every scalar, every container
#: (including empty ones) and every mapping key, counted once per occurrence.
MAX_INHERITED_NODES = 1024
#: Maximum nesting of containers in one recorded inherited value.
MAX_INHERITED_DEPTH = 16
_ABSENT = object()


def generation_overrides(plan: DecodingPlan) -> dict[str, Any]:
    """Request-local ``GenerationConfig`` values for a validated plan.

    Numeric parameters are passed as ``float`` where the backend requires it. Resolution
    has already rejected every value for which that would not be exact, so only the
    representation changes, never the value.
    """

    def real(value: float | int | None) -> float | None:
        if value is None:
            return None
        converted = exact_float(value)
        if converted is None:  # Unreachable after resolve_decoding; never round silently.
            raise ValueError("numeric value is not exactly representable")
        return converted

    return {
        **_CONTROLLED_NEUTRAL,
        "do_sample": plan.sampling,
        "max_new_tokens": plan.max_new_tokens,
        "temperature": real(plan.temperature),
        "top_p": real(plan.top_p),
        "top_k": plan.top_k,
        "repetition_penalty": real(plan.repetition_penalty),
    }


def expected_mode(plan: DecodingPlan) -> str:
    return SAMPLING_MODE if plan.sampling else GREEDY_MODE


def _is_neutral(value: Any, neutral: tuple[Any, ...]) -> bool:
    for candidate in neutral:
        if candidate is None or isinstance(candidate, bool):
            if value is candidate:
                return True
        elif type(value) in (int, float) and type(candidate) in (int, float):
            if value == candidate:
                return True
        elif type(value) is type(candidate) and value == candidate:
            return True
    return False


@dataclass(frozen=True)
class InheritedValue:
    """One preserved inherited setting that remains in effect.

    ``value`` is the resolved, frozen structured value, or ``None`` when it could not
    be established or represented faithfully (``reason`` then says why).
    """

    name: str
    value: Any = None
    reason: str = ""


def _structural_rejection(value: Any) -> str | None:
    """Why ``value`` is outside the structural bounds, or ``None`` if it is within them.

    A single iterative pass over the raw value, run before anything is frozen or copied.
    Children are pulled lazily one at a time, so a huge or endless container is never
    materialized and traversal stops at the first node over ``MAX_INHERITED_NODES``.
    Every scalar, container and mapping key is counted per occurrence (a container
    referenced twice is counted twice, because that is the work serialization would
    do). A container that contains itself is rejected, as is nesting deeper than
    ``MAX_INHERITED_DEPTH``; neither uses Python recursion. A repeated reference that is
    not a cycle is accepted while the budget holds.
    """
    nodes = 0
    active: set[int] = set()  # Containers on the current path, to detect real cycles.
    stack: list[tuple[int | None, Iterator[Any]]] = [(None, iter((value,)))]
    while stack:
        owner, children = stack[-1]
        try:
            node = next(children)
        except StopIteration:
            stack.pop()
            active.discard(owner)
            continue
        except Exception:
            return "it could not be traversed"
        nodes += 1
        if nodes > MAX_INHERITED_NODES:
            return f"it exceeds the bound of {MAX_INHERITED_NODES} recorded nodes"
        if node is None or isinstance(node, (bool, int, float, str)):
            continue
        if not isinstance(node, (list, tuple, Mapping)):
            return "it contains a value of an unsupported type"
        if id(node) in active:
            return "it contains a cycle"
        if len(stack) > MAX_INHERITED_DEPTH:
            return f"it is nested deeper than {MAX_INHERITED_DEPTH} levels"
        active.add(id(node))
        try:
            iterator = chain.from_iterable(node.items()) if isinstance(node, Mapping) else iter(node)
        except Exception:
            return "it could not be traversed"
        stack.append((id(node), iterator))
    return None


def _represent(name: str, value: Any) -> tuple[Any, str]:
    """Frozen structured form of an inherited value, or ``(None, reason)``.

    Containers and primitives are kept as they are (lists become tuples). A backend
    configuration object is represented only through its own ``to_dict()``, whose own
    cost is not bounded here: the structural bounds apply to what it returns. The raw
    value must first pass :func:`_structural_rejection`, so nothing oversized, cyclic
    or too deep is ever frozen, copied or validated, and must then be accepted by the
    existing contracts as a provider-specific value; otherwise it is not represented.
    """
    if not isinstance(value, (bool, int, float, str, list, tuple, Mapping)):
        to_dict = getattr(value, "to_dict", None)
        if not callable(to_dict):
            return None, "its type has no faithful structured representation"
        try:
            value = to_dict()
        except Exception:
            return None, "the backend object could not be converted"
    rejection = _structural_rejection(value)
    if rejection is not None:
        return None, rejection
    key = f"inherited_{name}"
    try:
        frozen = InferenceParameters(provider_options={key: value}).provider_options[key]
        ParameterOutcome(key, ParameterStatus.APPLIED, effective_value=frozen, provider_specific=True)
    except (TypeError, ValueError, RecursionError):
        return None, "it is not a structured value the evidence contract accepts"
    return frozen, ""


def read_inherited(config: Any) -> tuple[InheritedValue, ...]:
    """Preserved inherited settings that differ from neutral, with their resolved values.

    A setting that cannot be read or represented is returned with ``value=None`` so the
    caller reports it as unconfirmed; none is silently omitted.
    """
    found = []
    for name, neutral in _DISCLOSED_NEUTRAL.items():
        try:
            value = getattr(config, name, _ABSENT)
        except Exception:
            value = _ABSENT
        if value is _ABSENT:
            found.append(InheritedValue(name, None, "the setting could not be read"))
        elif not _is_neutral(value, neutral):
            frozen, reason = _represent(name, value)
            found.append(InheritedValue(name, frozen, reason))
    return tuple(found)


def special_token_value(value: Any) -> int | tuple[int, ...] | None:
    """A token identifier or tuple of identifiers, or ``None`` if absent or malformed."""
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, (list, tuple)) and value:
        if all(type(item) is int and item >= 0 for item in value):
            return tuple(value)
    return None


# --- D04: message-role compatibility -----------------------------------------------------


@dataclass(frozen=True)
class RoleProfile:
    """Message-role compatibility of one exact model's native chat template.

    Attributes:
        system: Whether a leading ``SYSTEM`` message is carried faithfully.
        assistant: Whether ``ASSISTANT`` turns are carried faithfully.
        trims_assistant_content: The template strips surrounding whitespace of
            ``ASSISTANT`` content, so such content is rejected instead of altered.
        evidence: Where the declaration comes from.
    """

    system: SupportStatus = SupportStatus.UNKNOWN
    assistant: SupportStatus = SupportStatus.UNKNOWN
    trims_assistant_content: bool = False
    evidence: str = "No evidence; compatibility has not been established."


_UNKNOWN_PROFILE = RoleProfile()
_INACCESSIBLE = (
    "The pinned tokenizer configuration is in a restricted repository and was not "
    "accessible anonymously, so its native chat template was not inspected (CRA-42)."
)

# Keyed by the exact catalog identity (model_id, revision). Anything absent is unknown.
# Mistral: reviewed in the pinned tokenizer_config.json (revision c170c708…). The
# template accepts an optional leading system message but folds it into the final user
# turn ("[INST] <system>\n\n<user>[/INST]"), which relocates and merges it: SYSTEM is
# therefore not supported without conversion. After it, user and assistant turns must
# strictly alternate, and assistant content is trimmed by the template.
ROLE_PROFILES: dict[tuple[str, str], RoleProfile] = {
    ("google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"): RoleProfile(
        evidence=_INACCESSIBLE
    ),
    ("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95"): RoleProfile(
        evidence=_INACCESSIBLE
    ),
    ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"): RoleProfile(
        system=SupportStatus.UNSUPPORTED,
        assistant=SupportStatus.SUPPORTED,
        trims_assistant_content=True,
        evidence=(
            "Pinned tokenizer_config.json chat template reviewed: leading system message "
            "is merged into the last user turn; strict user/assistant alternation; "
            "assistant content is trimmed."
        ),
    ),
}


def role_profile(model: ModelReference) -> RoleProfile:
    return ROLE_PROFILES.get((model.model_id, model.revision), _UNKNOWN_PROFILE)


def role_declarations(profile: RoleProfile) -> tuple[RoleSupport, ...]:
    """Capability declarations; roles without evidence stay undeclared (UNKNOWN)."""
    declared = [RoleSupport(MessageRole.USER, SupportStatus.SUPPORTED)]
    for role, status in (
        (MessageRole.SYSTEM, profile.system),
        (MessageRole.ASSISTANT, profile.assistant),
    ):
        if status is not SupportStatus.UNKNOWN:
            declared.append(RoleSupport(role, status))
    return tuple(declared)


def validate_messages(messages: tuple[ModelMessage, ...], profile: RoleProfile) -> None:
    """Reject message sequences the model's native template cannot carry faithfully.

    The accepted shape is an optional leading ``SYSTEM`` message followed by strictly
    alternating ``USER``/``ASSISTANT`` turns that start and end with ``USER`` (the
    generation prompt follows the last user turn). Nothing is converted, removed,
    reordered, combined or replaced.

    Raises:
        Failure: ``UNSUPPORTED_CAPABILITY`` naming ``message_role``,
            ``message_sequence`` or ``message_content``.
    """
    roles = [message.role for message in messages]
    for role, status in (
        (MessageRole.SYSTEM, profile.system),
        (MessageRole.ASSISTANT, profile.assistant),
    ):
        if role in roles and status is not SupportStatus.SUPPORTED:
            reason = (
                "is not supported without altering the message"
                if status is SupportStatus.UNSUPPORTED
                else "has not been established as supported"
            )
            raise Failure(
                unsupported_capability(
                    "message_role",
                    f"The {role.value.upper()} role {reason} for this model's native "
                    "chat template.",
                )
            )

    turns = messages[1:] if roles[0] is MessageRole.SYSTEM else messages
    alternating = all(
        turn.role is (MessageRole.USER if index % 2 == 0 else MessageRole.ASSISTANT)
        for index, turn in enumerate(turns)
    )
    if not turns or not alternating or turns[-1].role is not MessageRole.USER:
        raise Failure(
            unsupported_capability(
                "message_sequence",
                "Supported messages are an optional leading SYSTEM message followed by "
                "alternating USER and ASSISTANT turns that begin and end with USER.",
            )
        )
    if profile.trims_assistant_content and any(
        message.role is MessageRole.ASSISTANT and message.content != message.content.strip()
        for message in messages
    ):
        raise Failure(
            unsupported_capability(
                "message_content",
                "The native chat template would trim whitespace of ASSISTANT content; "
                "supplied content is never altered.",
            )
        )


def sentinel_conversation(
    messages: tuple[ModelMessage, ...],
) -> tuple[list[dict[str, str]], str]:
    """A probe conversation with the same roles and a unique sentinel as each content.

    The sentinel prefix is extended until no supplied content contains it, so the
    probe's rendering reveals the template's content-independent markup.
    """
    prefix = "\u00a7CRA40MSG"
    while any(prefix in message.content for message in messages):
        prefix += "\u00a7"
    probe = [
        {"role": message.role.value, "content": f"{prefix}<{index}>"}
        for index, message in enumerate(messages)
    ]
    return probe, prefix


def rendering_preserves_messages(
    messages: tuple[ModelMessage, ...], skeleton: str, prefix: str, actual: str
) -> bool:
    """Whether ``actual`` is the template's markup around the exact supplied contents.

    ``skeleton`` is the rendering of :func:`sentinel_conversation`. Every sentinel must
    occur exactly once and in order, and substituting the exact original contents into
    the skeleton must reproduce ``actual`` byte for byte. This rejects a template that
    trims, escapes, drops, repeats, merges or reorders supplied content, without
    normalizing whitespace or searching for substrings. It cannot show that a role was
    not reinterpreted (see ``RoleProfile``) or that the markup itself is appropriate.
    """
    pattern = re.compile(re.escape(prefix) + r"<(\d+)>")
    found = [int(match.group(1)) for match in pattern.finditer(skeleton)]
    if found != list(range(len(messages))):
        return False
    expected = pattern.sub(lambda match: messages[int(match.group(1))].content, skeleton)
    return expected == actual


# --- D06: context limit ------------------------------------------------------------------

#: Transformers uses ``int(1e30)`` (and, elsewhere, ``int(1e20)``) as sentinels for an
#: unknown tokenizer limit. Values at or above this threshold are never real limits.
UNKNOWN_LIMIT_THRESHOLD = 10**20


@dataclass(frozen=True)
class ContextLimit:
    """The effective context limit and the declaration it comes from."""

    tokens: int
    origin: str


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _real_limit(value: Any) -> int | None:
    if type(value) is int and 0 < value < UNKNOWN_LIMIT_THRESHOLD:
        return value
    return None


def read_architectural_limit(snapshot: Path) -> int | None:
    """``max_position_embeddings`` of the authorized snapshot's ``config.json``.

    This is the model's positional capacity. A sliding-window size and
    ``GenerationConfig.max_length`` are different quantities and are never used.
    """
    config = _read_json_object(snapshot / "config.json")
    return None if config is None else _real_limit(config.get("max_position_embeddings"))


def read_tokenizer_file_limit(snapshot: Path) -> Any:
    """Raw ``model_max_length`` of ``tokenizer_config.json`` (may be a sentinel)."""
    config = _read_json_object(snapshot / "tokenizer_config.json")
    return None if config is None else config.get("model_max_length")


def effective_context_limit(architectural: int | None, tokenizer_value: Any) -> ContextLimit | None:
    """The conservative effective limit, or ``None`` when none can be established.

    The architectural limit is required. A real tokenizer limit may only lower it;
    a sentinel or invalid tokenizer value means "unknown" and is ignored, not
    treated as a limit or as unlimited.
    """
    if architectural is None:
        return None
    tokenizer = _real_limit(tokenizer_value)
    if tokenizer is not None and tokenizer < architectural:
        return ContextLimit(tokenizer, "tokenizer model_max_length")
    return ContextLimit(architectural, "model config max_position_embeddings")


def context_unknown_failure() -> Failure:
    return Failure(
        unsupported_capability(
            "context_limit",
            "The context limit of the model could not be established from its authorized "
            "configuration; no limit is assumed.",
        )
    )


def check_context(input_tokens: int, max_output_tokens: int, limit: ContextLimit) -> None:
    """Enforce ``input_tokens + max_output_tokens <= limit``; never truncate or reduce."""
    if input_tokens + max_output_tokens > limit.tokens:
        raise Failure(
            InferenceFailure(
                InferenceFailureCategory.CONTEXT_LIMIT_EXCEEDED,
                "The tokenized input plus the requested output budget exceeds the context "
                "limit of the model. Nothing was truncated or reduced.",
                provider_error_code="context_limit_exceeded",
            )
        )


# --- D08: requested and effective parameter evidence ------------------------------------


@dataclass(frozen=True)
class ExecutionFacts:
    """Backend conditions established (or not) for one execution.

    ``None`` means "could not be established" and is reported as unconfirmed.
    """

    strategy: str
    weight_precision: str | None
    attention_implementation: str | None
    device: str | None
    eos_token_id: int | tuple[int, ...] | None
    pad_token_id: int | None
    inherited: tuple[InheritedValue, ...]
    seed_established: bool
    context_limit: ContextLimit
    num_beams: int
    num_return_sequences: int
    return_dict_in_generate: bool


def build_evidence(
    plan: DecodingPlan, facts: ExecutionFacts
) -> tuple[InferenceParameters, tuple[ParameterOutcome, ...]]:
    """Effective parameters and per-parameter outcomes for a successful execution.

    Requested values are never copied into effective records: effective values come
    from the validated plan (explicit defaults included) or from backend state that
    was read back. Unavailable values stay unconfirmed; none is fabricated.
    """
    requested = plan.parameters
    effective: dict[str, Any] = {}
    outcomes: list[ParameterOutcome] = []

    def applied(name: str, value: Any, detail: str) -> None:
        effective[name] = value
        outcomes.append(
            ParameterOutcome(
                name,
                ParameterStatus.APPLIED,
                requested_value=requested.value_of(name),
                effective_value=value,
                detail=detail,
            )
        )

    def not_applicable(name: str, detail: str) -> None:
        outcomes.append(ParameterOutcome(name, ParameterStatus.NOT_APPLICABLE, detail=detail))

    def default_or_requested(name: str, value: Any, detail: str) -> None:
        applied(name, value, detail if requested.value_of(name) is not None else
                f"Explicit provider default. {detail}")

    applied("do_sample", plan.sampling, "Explicit decoding strategy passed to the backend.")
    applied("max_output_tokens", plan.max_new_tokens, "Passed to the backend as max_new_tokens.")
    if plan.sampling:
        applied("temperature", plan.temperature, "Explicit sampling temperature.")
        default_or_requested("top_p", plan.top_p, "Sampling nucleus threshold.")
        default_or_requested("top_k", plan.top_k, "Sampling top-k filter; 0 disables it.")
    else:
        for name in _SAMPLING_ONLY:
            not_applicable(name, "Sampling-only parameter; unused by greedy decoding.")
    default_or_requested("repetition_penalty", plan.repetition_penalty, "Repetition penalty.")

    if plan.seed is None:
        not_applicable("seed", "No seed requested; no random-number-generator state was set.")
    elif facts.seed_established:
        applied(
            "seed",
            plan.seed,
            "Seed set on the CPU generator and the configured CUDA device and read back; "
            "identical output is not guaranteed.",
        )
    else:  # Defensive: a seed that was not established is never reported as applied.
        outcomes.append(
            ParameterOutcome("seed", ParameterStatus.UNCONFIRMED, requested_value=plan.seed,
                             detail="The seed could not be confirmed as established.")
        )

    options: dict[str, Any] = {}

    def specific(name: str, value: Any, detail: str, unavailable: str = "Not available.") -> None:
        if value is None:
            outcomes.append(
                ParameterOutcome(name, ParameterStatus.UNCONFIRMED, detail=unavailable,
                                 provider_specific=True)
            )
            return
        options[name] = value
        outcomes.append(
            ParameterOutcome(name, ParameterStatus.APPLIED, effective_value=value, detail=detail,
                             provider_specific=True)
        )

    specific("decoding_strategy", facts.strategy,
             "Strategy of the request-local generation configuration (get_generation_mode).")
    specific("num_beams", facts.num_beams, "Beam search is not used.")
    specific("num_return_sequences", facts.num_return_sequences, "One sequence is returned.")
    specific("return_dict_in_generate", facts.return_dict_in_generate,
             "Plain sequence output, from which only the continuation is decoded.")
    specific("weight_precision", facts.weight_precision,
             "Weight dtype reported by the loaded model; this does not show that every "
             "operation runs in BF16.",
             "The loaded model did not report its weight dtype.")
    specific("attention_implementation", facts.attention_implementation,
             "Attention implementation reported by the loaded model configuration.",
             "The loaded model did not report its attention implementation.")
    specific("device", facts.device, "Device reported by the loaded model after placement.",
             "The loaded model did not report its device.")
    specific("eos_token_id", facts.eos_token_id,
             "Native end-of-sequence token(s), preserved.",
             "No usable eos_token_id in the native generation configuration.")
    specific("pad_token_id", facts.pad_token_id, "Native padding token, preserved.",
             "Not set natively; the backend may resolve it from eos_token_id during generation "
             "preparation, which is not observable here.")
    for item in facts.inherited:
        specific(
            f"inherited_{item.name}",
            item.value,
            "Preserved native setting that remains in effect; its resolved value.",
            f"Preserved native setting whose value is not established: {item.reason}.",
        )
    specific("context_limit_tokens", facts.context_limit.tokens,
             f"Enforced limit; origin: {facts.context_limit.origin}.")

    return InferenceParameters(**effective, provider_options=options), tuple(outcomes)
