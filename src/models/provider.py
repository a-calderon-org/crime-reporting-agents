"""Concrete local inference provider (CRA-39).

``LocalModelProvider`` is the single implementation of the existing
``ModelProvider`` protocol. It authorizes a request against the validated model
catalog, resolves the exact local snapshot, loads tokenizer and causal language
model from that snapshot only and runs one basic greedy generation.

Dependency isolation
    Transformers and PyTorch are imported only inside :func:`_load_runtime`
    (plus the narrowly authorized delayed reads of the Hub offline constant in
    :func:`_verify_effective_offline`),
    when a generation is actually executed. Importing this module, constructing
    the provider and looking up capabilities import and load nothing.

Controlled inference conditions (CRA-40)
    Requests are resolved to explicit conditions before any model is loaded
    (``_conditions.py``): ordinary single-sequence greedy or sampling decoding,
    explicit ``max_output_tokens``, mandatory ``temperature`` and ``seed`` for
    sampling, explicit neutral provider defaults for omitted sampling parameters,
    a message profile established per exact model and native template, and the
    context limit ``input_tokens + max_output_tokens <= limit``. Every stated
    condition is honoured or rejected; nothing is ignored, defaulted, adjusted,
    truncated or converted. A request-local deep copy of the model's own
    ``GenerationConfig`` is resolved and verified; the model's configuration is never
    mutated. Seeds are applied to the CPU generator and the configured CUDA device
    and both states are restored afterwards.

Offline prerequisite
    ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1`` must already be set in
    the process environment *before* the runtime is imported (the libraries read
    them at import time). The provider never sets them itself. If they are not
    set, or if the Hub or Transformers modules were already initialized online,
    generation fails closed with a ``PROVIDER_ERROR`` (``offline_not_established``)
    before further runtime initialization. After the runtime is imported, the
    effective state is verified through ``huggingface_hub.constants.HF_HUB_OFFLINE``
    and ``transformers.utils.is_offline_mode()``; both must be ``True`` before any
    tokenizer or model is loaded. An unavailable or indeterminate reading is
    rejected. Nothing is mutated or repaired: recovery is a fresh Python process
    configured offline. This is a state check, not a network sandbox. Model loaders additionally receive ``local_files_only=True`` and
    ``trust_remote_code=False`` and a local filesystem path, never a repository
    identifier.

Failure mapping (all descriptions are fixed, sanitized English text; no backend
exception text, path, prompt or generated content is ever included)

    ========================================  ===================================
    condition                                 representation
    ========================================  ===================================
    other provider, role/message profile,
    missing mandatory condition, unknown
    context limit, no native chat template,
    template discarding messages              UNSUPPORTED_CAPABILITY (UNSUPPORTED)
    unsupported stated parameter, option or
    combination, invalid seed                 UNSUPPORTED_PARAMETER (UNSUPPORTED)
    input plus output budget over the limit   CONTEXT_LIMIT_EXCEEDED (FAILED)
    undeclared/disabled/invalid model,
    missing snapshot or artifacts             MODEL_UNAVAILABLE (FAILED)
    invalid/unsafe/unreadable cache           PROVIDER_ERROR (FAILED)
    offline prerequisite or runtime missing   PROVIDER_ERROR (FAILED)
    load, placement, template, generation,
    decoding failure, effective precision,
    attention or device mismatch, seed not
    established or state not restored         PROVIDER_ERROR (FAILED)
    previous model still referenced after
    its release (``release_failed``)          PROVIDER_ERROR (FAILED)
    out of memory (``OutOfMemoryError``,
    ``MemoryError``)                          RESOURCE_EXHAUSTED (FAILED)
    ========================================  ===================================

    ``generate`` returns these as ``ModelResponse``; ``get_capabilities`` raises
    ``CapabilityLookupError`` carrying the same structured failure.

    ``release`` returns an ``InferenceFailure`` or ``None``.

Model lifecycle (CRA-41)
    At most one model is resident per provider. It is loaded by the first request
    that passes every check preceding weight loading, and reused only while the exact
    model reference and the execution configuration are equal. The states are:

    - *empty*: no model was loaded, or the last one is confirmed unreferenced;
    - *resident*: a fully initialized model is published for reuse;
    - *uncertain*: a model was dropped but is still referenced somewhere. Nothing is
      reused and nothing is loaded until a later check confirms that it is gone.

    A resident is discarded by ``release``, by a request for another model or
    configuration, and by any failure or interruption between the first device
    operation of a request and the end of decoding. Earlier failures do not touch it.
    Nothing is restored, retried or substituted. Dropping references does not prove
    that GPU memory was reclaimed. The provider is sequential and not thread-safe.

Measurements (CRA-41)
    All are ``LOCALLY_OBSERVED`` with scope ``PROVIDER_EXECUTION``; whatever was not
    observed stays ``None``, and what was observed is kept when the request fails.

    - ``input_tokens``: length of the tokenized native-template rendering given to the
      model, including template, special and generation-prompt tokens.
    - ``output_tokens``: token identifiers returned after the prompt, including special
      tokens (such as end of sequence) that the decoded content omits.
    - ``duration``: monotonic wall-clock seconds of the completed ``model.generate``
      call only. It excludes loading, input preparation, seeding and decoding, and is
      not GPU kernel time.
    - ``total_tokens``: never reported; a sum would not be an observation.
"""

import copy
import gc
import os
import re
import sys
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..contracts.configuration import ModelCatalog
from ..contracts.models import (
    CapabilityLookupError,
    DurationMeasurement,
    FinishReason,
    InferenceFailure,
    InferenceFailureCategory,
    InferenceOutcome,
    InferenceUsage,
    MeasurementScope,
    MeasurementSource,
    Modality,
    ModalitySupport,
    ModelCapabilities,
    ModelReference,
    ModelRequest,
    ModelResponse,
    ParameterOutcome,
    ParameterSupport,
    SupportStatus,
    TokenMeasurement,
)
from ..contracts.models import COMMON_PARAMETER_NAMES
from ._conditions import (
    SUPPORTED_PARAMETERS,
    DecodingPlan,
    ExecutionFacts,
    build_evidence,
    check_context,
    context_unknown_failure,
    effective_context_limit,
    expected_mode,
    generation_overrides,
    read_architectural_limit,
    read_inherited,
    read_tokenizer_file_limit,
    resolve_decoding,
    role_declarations,
    role_profile,
    special_token_value,
    rendering_preserves_messages,
    sentinel_conversation,
    unsupported_capability,
    validate_messages,
)
from ._conditions import Failure as _Failure
from .configuration import OPERATIONAL_PROVIDER_ID, ModelCatalogError, UnsupportedProviderError
from .resolution import (
    CacheAccessError,
    DisabledModelError,
    InvalidCacheLayoutError,
    ModelResolutionError,
    SnapshotNotFoundError,
    UndeclaredModelError,
    resolve_local_snapshot,
)

_DEVICE = re.compile(r"cuda:\d+")
_OFFLINE_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


class Precision(StrEnum):
    """Numerical precision of model weights. Only BF16 is a candidate (CRA-39)."""

    BF16 = "bf16"


class AttentionImplementation(StrEnum):
    """Attention implementation passed explicitly at model load. Only eager (CRA-40).

    There is no automatic selection, and no SDPA or FlashAttention fallback.
    """

    EAGER = "eager"


@dataclass(frozen=True)
class LocalExecutionConfig:
    """Explicit, immutable local execution conditions.

    Nothing is defaulted, detected or selected automatically: the caller states every
    field, including the attention implementation. The values are candidate
    conditions, not verified runtime capabilities.

    Attributes:
        cache_root: Existing local Hugging Face cache root.
        device: Explicit CUDA device such as ``"cuda:0"``. No CPU or automatic
            selection exists.
        precision: Explicit numerical precision of the model weights.
        attention_implementation: Explicit attention implementation (initially eager).
    """

    cache_root: Path
    device: str
    precision: Precision
    attention_implementation: AttentionImplementation

    def __post_init__(self) -> None:
        if not isinstance(self.cache_root, Path):
            raise TypeError(f"cache_root must be a Path, got {type(self.cache_root).__name__}")
        if type(self.device) is not str:
            raise TypeError(f"device must be a str, got {type(self.device).__name__}")
        if not _DEVICE.fullmatch(self.device):
            raise ValueError("device must be an explicit CUDA device such as 'cuda:0'")
        if not isinstance(self.precision, Precision):
            raise ValueError("precision must be a supported Precision (only BF16)")
        if not isinstance(self.attention_implementation, AttentionImplementation):
            raise ValueError(
                "attention_implementation must be a supported AttentionImplementation (only eager)"
            )


@dataclass(frozen=True)
class _Runtime:
    torch: Any
    tokenizer_class: Any
    model_class: Any


@dataclass(frozen=True)
class _ResidencyKey:
    """What a loaded model must match to be reused.

    The reference carries provider, model and exact revision; the configuration carries
    every caller-stated loading condition. The remaining loader arguments are constant.
    Generation parameters are request-local and deliberately absent.
    """

    model: ModelReference
    config: LocalExecutionConfig


@dataclass(eq=False, repr=False)
class _Resident:
    """The published model with its tokenizer and the state read back at load time.

    ``trusted`` is ``False`` while a request operates on the device. A resident left
    untrusted by a failure or an interruption is discarded, never reused.
    """

    key: _ResidencyKey
    tokenizer: Any
    model: Any
    precision: str | None
    attention: str | None
    device: str | None
    trusted: bool = True


@dataclass
class _Observed:
    """Measurements observed so far by one request; ``None`` means not observed."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    generation_seconds: float | None = None

    def usage(self) -> InferenceUsage:
        source, scope = MeasurementSource.LOCALLY_OBSERVED, MeasurementScope.PROVIDER_EXECUTION

        def tokens(count: int | None) -> TokenMeasurement | None:
            return None if count is None else TokenMeasurement(count, source, scope)

        seconds = self.generation_seconds
        return InferenceUsage(
            input_tokens=tokens(self.input_tokens),
            output_tokens=tokens(self.output_tokens),
            duration=None if seconds is None else DurationMeasurement(seconds, source, scope),
        )


def _offline_failure() -> "_Failure":
    return _Failure(
        InferenceFailure(
            InferenceFailureCategory.PROVIDER_ERROR,
            "Offline execution is not established. Start a fresh Python process with "
            "HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 set before the inference runtime "
            "is initialized.",
            provider_error_code="offline_not_established",
        )
    )


def _require_offline() -> None:
    """Fail closed before runtime initialization unless offline is configured.

    Requires both environment variables to be ``"1"``. Where the Hugging Face
    Hub or Transformers modules were already initialized in this process, their
    effective state must already be offline; an already initialized online
    runtime is rejected before anything else is imported. Nothing is repaired.
    """
    if any(os.environ.get(name) != "1" for name in _OFFLINE_VARIABLES):
        raise _offline_failure()
    hub = sys.modules.get("huggingface_hub.constants")
    utils = sys.modules.get("transformers.utils")
    try:
        online = (hub is not None and getattr(hub, "HF_HUB_OFFLINE", None) is not True) or (
            utils is not None and getattr(utils, "is_offline_mode")() is not True
        )
    except Exception:
        online = True  # Indeterminate is treated as not offline.
    if online:
        raise _offline_failure()


def _verify_effective_offline() -> None:
    """Verify the effective offline state of the initialized runtime.

    Reads ``huggingface_hub.constants.HF_HUB_OFFLINE`` and
    ``transformers.utils.is_offline_mode()``. Both must be exactly ``True``;
    unavailable, failing or non-boolean readings are indeterminate and rejected.
    This is a state check of the imported libraries, not a network sandbox, and
    it does not mutate or repair any library state.
    """
    try:
        from huggingface_hub import constants
        from transformers.utils import is_offline_mode

        offline = constants.HF_HUB_OFFLINE is True and is_offline_mode() is True
    except Exception:
        offline = False
    if not offline:
        raise _offline_failure()


def _load_runtime() -> _Runtime:
    """Import the inference runtime. The only place Transformers and PyTorch are imported."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return _Runtime(torch, AutoTokenizer, AutoModelForCausalLM)


def _is_resource_exhaustion(error: BaseException) -> bool:
    return isinstance(error, MemoryError) or any(
        cls.__name__ == "OutOfMemoryError" for cls in type(error).__mro__
    )


def _guarded(
    call: Callable[[], Any],
    code: str,
    description: str,
    *,
    missing_is_unavailable: bool = False,
    template_rejection: bool = False,
) -> Any:
    """Run one backend stage; map any ordinary exception to a sanitized failure.

    Process-interruption exceptions (``BaseException``) are not caught. The
    failure is raised outside the ``except`` block so no backend exception is
    retained as context.
    """
    try:
        return call()
    except Exception as error:
        exhausted = _is_resource_exhaustion(error)
        unavailable = missing_is_unavailable and isinstance(error, OSError)
        # A template raising ``raise_exception`` yields a Jinja ``TemplateError``.
        rejected = template_rejection and any(
            cls.__name__ == "TemplateError" for cls in type(error).__mro__
        )
    if rejected:
        raise _Failure(
            _unsupported_capability(
                "native_template_message_profile",
                "The native chat template rejected the supplied message sequence.",
            )
        ) from None
    if exhausted:
        failure = InferenceFailure(
            InferenceFailureCategory.RESOURCE_EXHAUSTED,
            "The backend ran out of memory during local inference.",
            provider_error_code=code,
        )
    elif unavailable:
        failure = InferenceFailure(
            InferenceFailureCategory.MODEL_UNAVAILABLE,
            "Required local model artifacts are missing or unreadable in the authorized snapshot.",
            provider_error_code=code,
        )
    else:
        failure = InferenceFailure(
            InferenceFailureCategory.PROVIDER_ERROR, description, provider_error_code=code
        )
    raise _Failure(failure) from None


def _resolution_failure(error: Exception) -> InferenceFailure:
    """Sanitized failure for a catalog authorization or snapshot resolution error."""
    category = InferenceFailureCategory.MODEL_UNAVAILABLE
    if isinstance(error, UnsupportedProviderError):
        return InferenceFailure(
            InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
            "The provider is not supported by the local model provider.",
            unsupported_capability="provider",
        )
    if isinstance(error, UndeclaredModelError):
        description, code = "The requested model is not declared in the catalog.", "undeclared"
    elif isinstance(error, DisabledModelError):
        description, code = "The requested model is disabled in the catalog.", "disabled"
    elif isinstance(error, SnapshotNotFoundError):
        description, code = "The local snapshot of the requested model is not available.", "snapshot_not_found"
    elif isinstance(error, InvalidCacheLayoutError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The local model cache has an unsupported or unsafe layout.", "invalid_cache_layout"
    elif isinstance(error, CacheAccessError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The local model cache could not be accessed.", "cache_access_error"
    elif isinstance(error, ModelResolutionError):
        category = InferenceFailureCategory.PROVIDER_ERROR
        description, code = "The requested model could not be resolved locally.", "resolution_error"
    else:  # Identity policy violations (invalid identifier or missing exact revision).
        description, code = "The requested model identity is invalid for local execution.", "invalid_identity"
    return InferenceFailure(category, description, provider_error_code=code)


_unsupported_capability = unsupported_capability


class LocalModelProvider:
    """Exclusively local ``ModelProvider`` over Transformers and PyTorch.

    Example (requires a future authorized runtime environment; not executed)::

        provider = LocalModelProvider(
            catalog=catalog,
            execution_config=LocalExecutionConfig(
                cache_root=Path("/path/to/hf/cache"),
                device="cuda:0",
                precision=Precision.BF16,
                attention_implementation=AttentionImplementation.EAGER,
            ),
        )
        greedy = InferenceParameters(max_output_tokens=64, do_sample=False)
        sampling = InferenceParameters(
            max_output_tokens=64, do_sample=True, temperature=0.7, top_p=0.9, seed=1234
        )
        response = provider.generate(
            ModelRequest(
                "req-1",
                ModelReference("huggingface", "org/model", "<40-char revision>"),
                (ModelMessage(MessageRole.USER, "Hello"),),
                greedy,
            )
        )
    """

    def __init__(self, catalog: ModelCatalog, execution_config: LocalExecutionConfig) -> None:
        if not isinstance(catalog, ModelCatalog):
            raise TypeError(f"catalog must be a ModelCatalog, got {type(catalog).__name__}")
        if not isinstance(execution_config, LocalExecutionConfig):
            raise TypeError(
                "execution_config must be a LocalExecutionConfig, "
                f"got {type(execution_config).__name__}"
            )
        self._catalog = catalog
        self._config = execution_config
        self._resident: _Resident | None = None
        # The last loaded model, published or not, until it is confirmed unreferenced.
        self._loaded: weakref.ref[Any] | None = None

    # --- Lifecycle -------------------------------------------------------------------------

    def release(self) -> InferenceFailure | None:
        """Release the resident model, if any. Safe to call repeatedly.

        Returns ``None`` when no model loaded by this provider is referenced any more. If
        one still is, its release is uncertain: a ``release_failed`` failure is returned,
        the model is no longer reusable, and no model is loaded until a later call or
        request confirms that it is gone. ``None`` does not mean that the backend returned
        GPU memory to the device.
        """
        self._resident = None
        if self._loaded is None:
            return None
        if self._loaded() is not None:
            gc.collect()  # Only reference cycles can keep a dropped model alive here.
            if self._loaded() is not None:
                return InferenceFailure(
                    InferenceFailureCategory.PROVIDER_ERROR,
                    "The previously loaded model is still referenced after its release; "
                    "no other model is loaded while its state is uncertain.",
                    provider_error_code="release_failed",
                )
        self._loaded = None
        return None

    # --- Capabilities ----------------------------------------------------------------------

    def get_capabilities(self, model: ModelReference) -> ModelCapabilities:
        """Declare what this provider supports for an authorized model.

        Requires catalog authorization and a resolvable local snapshot; loads no
        weights and imports no runtime. Role support is declared only where evidence
        exists for the model's exact native template; everything else stays unknown.
        The context limit is the conservative value derived from the snapshot's
        ``config.json`` and ``tokenizer_config.json`` (unknown when it cannot be
        established). Token usage is reported by ``generate``; the output limit remains
        unknown.
        """
        if not isinstance(model, ModelReference):
            raise TypeError(f"model must be a ModelReference, got {type(model).__name__}")
        path, failure = self._authorize(model)
        if failure is not None:
            raise CapabilityLookupError(failure) from None
        assert path is not None

        supported, unsupported = SupportStatus.SUPPORTED, SupportStatus.UNSUPPORTED
        limit = effective_context_limit(
            read_architectural_limit(path), read_tokenizer_file_limit(path)
        )
        return ModelCapabilities(
            input_modalities=(ModalitySupport(Modality.TEXT, supported),),
            output_modalities=(ModalitySupport(Modality.TEXT, supported),),
            message_roles=role_declarations(role_profile(model)),
            parameters=tuple(
                ParameterSupport(name, supported if name in SUPPORTED_PARAMETERS else unsupported)
                for name in COMMON_PARAMETER_NAMES
            ),
            max_context_tokens=None if limit is None else limit.tokens,
            token_usage_reporting=supported,
        )

    def _authorize(self, model: ModelReference) -> tuple[Path | None, InferenceFailure | None]:
        try:
            path = resolve_local_snapshot(self._catalog, model, self._config.cache_root)
        except ModelCatalogError as error:
            failure = _resolution_failure(error)
        else:
            return path, None
        return None, failure

    # --- Generation ------------------------------------------------------------------------

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Run one controlled generation; failures are returned, not raised."""
        if not isinstance(request, ModelRequest):
            raise TypeError(f"request must be a ModelRequest, got {type(request).__name__}")
        observed = _Observed()
        try:
            try:
                return self._generate(request, observed)
            except _Failure as signal:
                failure, outcomes = signal.failure, signal.outcomes
        finally:
            # Runs after the failure, and the frames it retained, are gone. The request
            # keeps its own failure; an uncertain release is reported by the next check.
            if self._resident is None or not self._resident.trusted:
                self.release()
        return self._failure_response(request, failure, outcomes, observed.usage())

    def _generate(self, request: ModelRequest, observed: _Observed) -> ModelResponse:
        plan = self._check_profile(request)  # Raises before any model is touched.
        path, failure = self._authorize(request.model)
        if failure is not None:
            raise _Failure(failure)
        assert path is not None
        architectural_limit = read_architectural_limit(path)
        if architectural_limit is None:
            raise context_unknown_failure()  # No limit is assumed; not an overflow.
        _require_offline()
        runtime = _guarded(
            _load_runtime,
            "runtime_unavailable",
            "The inference runtime is unavailable or incompatible.",
        )
        _verify_effective_offline()  # Before any tokenizer or model artifact is loaded.
        return self._run(request, plan, runtime, path, architectural_limit, observed)

    def _check_profile(self, request: ModelRequest) -> DecodingPlan:
        if request.model.provider_id != OPERATIONAL_PROVIDER_ID:
            raise _Failure(
                _unsupported_capability(
                    "provider", "The provider is not supported by the local model provider."
                )
            )
        validate_messages(request.messages, role_profile(request.model))
        return resolve_decoding(request.parameters)

    def _run(
        self,
        request: ModelRequest,
        plan: DecodingPlan,
        runtime: _Runtime,
        snapshot: Path,
        architectural_limit: int,
        observed: _Observed,
    ) -> ModelResponse:
        """Validate, obtain the resident model, generate and decode.

        Only the resident outlives this frame; every other runtime object is local to it.
        """
        resident = tokenizer = model = encoded = inputs = output = resolved = generated = None
        location = str(snapshot)
        key = _ResidencyKey(request.model, self._config)
        try:
            if self._resident is not None and self._resident.key == key:
                resident = self._resident
                tokenizer = resident.tokenizer
            else:  # The current resident is kept until this request proves valid.
                tokenizer = _guarded(
                    lambda: runtime.tokenizer_class.from_pretrained(
                        location, local_files_only=True, trust_remote_code=False
                    ),
                    "tokenizer_load_failed",
                    "The local tokenizer could not be loaded.",
                    missing_is_unavailable=True,
                )
            if not getattr(tokenizer, "chat_template", None):
                raise _Failure(
                    _unsupported_capability(
                        "native_chat_template",
                        "The model tokenizer provides no native chat template.",
                    )
                )

            # Template and context validation precede any weight loading.
            conversation = [
                {"role": message.role.value, "content": message.content}
                for message in request.messages
            ]

            def render(chat: Any) -> Any:
                return _guarded(
                    lambda: tokenizer.apply_chat_template(
                        chat, add_generation_prompt=True, tokenize=False
                    ),
                    "template_preparation_failed",
                    "The conversation could not be prepared with the native chat template.",
                    template_rejection=True,
                )

            # The rendering that is validated is the one that is tokenized, exactly once.
            rendered = render(conversation)
            probe, prefix = sentinel_conversation(request.messages)
            skeleton = render(probe)
            if (
                type(rendered) is not str
                or type(skeleton) is not str
                or not rendering_preserves_messages(request.messages, skeleton, prefix, rendered)
            ):
                raise _Failure(
                    _unsupported_capability(
                        "native_template_message_preservation",
                        "The native chat template does not carry every supplied message "
                        "exactly, in order, without altering its content.",
                    )
                )
            encoded = _guarded(
                lambda: tokenizer(
                    rendered,
                    padding=False,
                    truncation=False,
                    max_length=None,
                    add_special_tokens=False,
                    return_tensors="pt",
                ),
                "tokenization_failed",
                "The rendered conversation could not be tokenized.",
            )
            input_tokens = _guarded(
                lambda: _token_count(encoded),
                "template_preparation_failed",
                "The tokenized input could not be measured.",
            )
            observed.input_tokens = input_tokens
            limit = effective_context_limit(
                architectural_limit, getattr(tokenizer, "model_max_length", None)
            )
            assert limit is not None  # The architectural limit was established.
            check_context(input_tokens, plan.max_new_tokens, limit)

            if resident is None:
                failure = self.release()  # Never two models: release before loading.
                if failure is not None:
                    raise _Failure(failure)
                resident = self._load_resident(key, tokenizer, runtime, location)
                self._resident = resident  # Published only once fully initialized.
            model = resident.model

            # From here until decoding ends, a failure leaves the backend state unproven.
            resident.trusted = False
            inputs = _guarded(
                lambda: {key: value.to(self._config.device) for key, value in encoded.items()},
                "device_placement_failed",
                "The model inputs could not be placed on the configured device.",
            )
            resolved = _guarded(
                lambda: _resolve_generation_config(model, plan),
                "generation_config_resolution_failed",
                "The request-local generation configuration could not be resolved as required.",
            )

            def run_generation() -> Any:
                with runtime.torch.inference_mode():
                    started = time.perf_counter()
                    result = model.generate(**inputs, generation_config=resolved)
                    observed.generation_seconds = time.perf_counter() - started
                return result

            def generate() -> Any:
                return _guarded(run_generation, "generation_failed", "Text generation failed.")

            if plan.seed is None:
                output = generate()
            else:
                output = self._seeded(runtime, plan.seed, generate)

            def decode() -> str:
                prompt_length = inputs["input_ids"].shape[-1]
                continuation = output[0][prompt_length:]
                observed.output_tokens = len(continuation)
                text = tokenizer.decode(
                    continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                if type(text) is not str:
                    raise TypeError("decoded output is not text")
                return text

            generated = _guarded(decode, "decoding_failed", "Generated tokens could not be decoded.")
            resident.trusted = True
            facts = ExecutionFacts(
                strategy=expected_mode(plan),
                weight_precision=resident.precision,
                attention_implementation=resident.attention,
                device=resident.device,
                eos_token_id=special_token_value(getattr(resolved, "eos_token_id", None)),
                pad_token_id=special_token_value(getattr(resolved, "pad_token_id", None)),
                inherited=read_inherited(resolved),
                seed_established=plan.seed is not None,
                context_limit=limit,
                num_beams=resolved.num_beams,
                num_return_sequences=resolved.num_return_sequences,
                return_dict_in_generate=resolved.return_dict_in_generate,
            )
            return self._success_response(request, plan, facts, generated, observed.usage())
        finally:
            # Drop every reference held by this request, on success and on failure.
            resident = tokenizer = model = encoded = inputs = output = None  # noqa: F841
            resolved = generated = None  # noqa: F841

    def _load_resident(
        self, key: _ResidencyKey, tokenizer: Any, runtime: _Runtime, location: str
    ) -> _Resident:
        """Load, place and verify one model. Nothing is published here."""
        model = None
        try:
            model = _guarded(
                lambda: runtime.model_class.from_pretrained(
                    location,
                    local_files_only=True,
                    trust_remote_code=False,
                    torch_dtype=getattr(runtime.torch, "bfloat16"),
                    attn_implementation=key.config.attention_implementation.value,
                ),
                "model_load_failed",
                "The local model could not be loaded.",
                missing_is_unavailable=True,
            )
            self._loaded = weakref.ref(model)  # Tracked even if initialization fails.
            model = _guarded(
                lambda: model.to(key.config.device),
                "device_placement_failed",
                "The model could not be placed on the configured device.",
            )
            _guarded(model.eval, "model_eval_failed", "The model could not enter evaluation mode.")
            precision, attention, device = self._effective_state(model, runtime)
            return _Resident(key, tokenizer, model, precision, attention, device)
        finally:
            model = None  # noqa: F841

    def _effective_state(
        self, model: Any, runtime: _Runtime
    ) -> tuple[str | None, str | None, str | None]:
        """Read back precision, attention implementation and device of the loaded model.

        A value the model does not report is returned as ``None`` (unconfirmed). A value
        that conflicts with the explicit configuration is a failure: nothing is
        accepted silently, substituted or repaired.
        """

        def read(call: Callable[[], Any]) -> Any:
            try:
                return call()
            except Exception:
                return None

        config = self._config
        dtype = read(lambda: model.dtype)
        attention = read(lambda: model.config._attn_implementation)
        device = read(lambda: str(model.device))
        checks = (
            ("precision", dtype, getattr(runtime.torch, "bfloat16")),
            ("attention", attention, config.attention_implementation.value),
            ("device", device, config.device),
        )
        for label, actual, expected in checks:
            if actual is not None and actual != expected:
                raise _Failure(
                    InferenceFailure(
                        InferenceFailureCategory.PROVIDER_ERROR,
                        f"The effective {label} of the loaded model differs from the explicit "
                        "configuration; no substitution is made.",
                        provider_error_code=f"effective_{label}_mismatch",
                    )
                )
        return (
            config.precision.value if dtype is not None else None,
            attention if type(attention) is str else None,
            device if type(device) is str else None,
        )

    def _seeded(self, runtime: _Runtime, seed: int, call: Callable[[], Any]) -> Any:
        """Run ``call`` with ``seed`` established and the touched RNG state restored.

        ``torch.manual_seed`` would seed every CUDA device, so the seed is set only on
        the CPU generator and the configured device, which are exactly the two states
        that are captured and restored (on success, failure and interruption).
        """
        torch, device = runtime.torch, self._config.device
        states = _guarded(
            lambda: (torch.get_rng_state(), torch.cuda.get_rng_state(device)),
            "rng_state_unavailable",
            "The random-number-generator state could not be captured.",
        )

        def apply() -> None:
            torch.default_generator.manual_seed(seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
                cuda_seed = torch.cuda.initial_seed()
            if torch.initial_seed() != seed or cuda_seed != seed:
                raise RuntimeError("seed was not established")

        result, pending = None, None
        try:
            _guarded(apply, "seed_not_established", "The requested seed could not be established.")
            result = call()
        except _Failure as signal:
            pending = signal
        finally:
            restored = _restore_rng(torch, device, states)
        if not restored:
            raise _Failure(
                InferenceFailure(
                    InferenceFailureCategory.PROVIDER_ERROR,
                    "The random-number-generator state could not be restored after generation.",
                    provider_error_code="rng_state_not_restored",
                )
            )
        if pending is not None:
            raise pending
        return result

    @staticmethod
    def _success_response(
        request: ModelRequest,
        plan: DecodingPlan,
        facts: ExecutionFacts,
        content: str,
        usage: InferenceUsage,
    ) -> ModelResponse:
        effective_parameters, outcomes = build_evidence(plan, facts)
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.SUCCESS,
            requested_parameters=request.parameters,
            effective_model=request.model,  # Loaded from this snapshot; not hash-verified.
            content=content,
            finish_reason=FinishReason.UNKNOWN,  # The actual stop reason is not established.
            effective_parameters=effective_parameters,
            parameter_outcomes=outcomes,
            usage=usage,
        )

    @staticmethod
    def _failure_response(
        request: ModelRequest,
        failure: InferenceFailure,
        outcomes: tuple[ParameterOutcome, ...],
        usage: InferenceUsage,
    ) -> ModelResponse:
        unsupported = failure.category in (
            InferenceFailureCategory.UNSUPPORTED_CAPABILITY,
            InferenceFailureCategory.UNSUPPORTED_PARAMETER,
        )
        return ModelResponse(
            request_id=request.request_id,
            requested_model=request.model,
            outcome=InferenceOutcome.UNSUPPORTED if unsupported else InferenceOutcome.FAILED,
            requested_parameters=request.parameters,
            parameter_outcomes=outcomes,
            usage=usage,
            failure=failure,
        )


def _token_count(encoded: Any) -> int:
    count = encoded["input_ids"].shape[-1]
    if type(count) is not int or count <= 0:
        raise TypeError("input token count is unavailable")
    return count


def _same(left: Any, right: Any) -> bool:
    return left is right or (type(left) is type(right) and left == right)


def _resolve_generation_config(model: Any, plan: DecodingPlan) -> Any:
    """Resolve a request-local ``GenerationConfig`` and verify it.

    A deep copy of the model's own configuration is updated with the explicit
    overrides, so the original is never mutated and native settings (special tokens,
    cache) are preserved. In Transformers 4.46.3 an explicit ``generation_config``
    also bypasses the legacy path that can reassign ``model.generation_config``.
    The result is verified: every override must read back, and the resulting strategy
    must be the requested one, otherwise generation is not run.
    """
    resolved = copy.deepcopy(model.generation_config)
    overrides = generation_overrides(plan)
    if resolved.update(**overrides):  # Non-empty: an override is unknown to this backend.
        raise RuntimeError("unknown generation override")
    for name, value in overrides.items():
        if not _same(getattr(resolved, name), value):
            raise RuntimeError("generation override not applied")
    mode = resolved.get_generation_mode()
    if getattr(mode, "value", mode) != expected_mode(plan):
        raise RuntimeError("unexpected generation mode")
    return resolved


def _restore_rng(torch: Any, device: str, states: tuple[Any, Any]) -> bool:
    restored = True
    for restore in (
        lambda: torch.set_rng_state(states[0]),
        lambda: torch.cuda.set_rng_state(states[1], device),
    ):
        try:
            restore()
        except Exception:
            restored = False
    return restored


__all__ = ["AttentionImplementation", "LocalExecutionConfig", "LocalModelProvider", "Precision"]
