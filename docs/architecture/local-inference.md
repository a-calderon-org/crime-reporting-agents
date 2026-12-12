# Local Inference Foundation

This document records the approved Phase 03 design for local model inference and the preparation made in CRA-37. It distinguishes what exists from what is approved and not yet built.

**Current state:** the [local model catalog](#local-model-catalog) (CRA-38) and the [`LocalModelProvider`](#localmodelprovider) with its restricted basic generation profile (CRA-39) exist. Comprehensive inference conditions, model lifecycle, and measurements (CRA-40, CRA-41) do not. The provider is verified only through test doubles: Transformers and PyTorch are not installed in the development environment, and no model has been downloaded, loaded, or run. Functional compatibility is unverified until CRA-42.

## Scope and Principle

The research evaluates language models and generation architectures, not inference engines. Phase 03 therefore uses one engine so that engine variability does not enter the comparison.

| Approved decision | Meaning |
|---|---|
| Hugging Face Transformers is the only inference engine; PyTorch is the computational framework | No other engine is integrated, and vLLM is not used by the project |
| Exclusively local inference | Inference runs on local model artifacts, with no automatic network access or download |
| One concrete provider, `LocalModelProvider` | A single implementation of the existing `ModelProvider` protocol |
| `ModelProvider` stays the consumer-facing boundary | Consumers never depend on the provider or on the engine |
| Explicit local configuration and pinned model and tokenizer revisions | No implicit latest version |
| Sequential inference, one model resident at a time | No concurrent models or batching across models |
| BF16 as the initial precision candidate, no quantization | Subject to runtime verification |
| Python 3.11 baseline | Initial compatibility baseline |

Model acquisition is a separate preparation operation requiring authorization. It is never part of inference.

### Not Part of Phase 03

Provider-routing gateways, provider registries, multiple-adapter infrastructure, remote inference providers and SDKs, vLLM integration, automatic provider selection, model substitution, fallback, retries, silent input truncation, silent parameter adjustment, inference servers, REST APIs, and distributed application infrastructure.

### Future Extensibility

The `ModelProvider` protocol and the model contracts are provider-independent and stay so. Another implementation, such as a remote one, remains architecturally possible. It is not a planned Phase 03 deliverable, and it would need its own authorization and design.

## Dependency Direction

```mermaid
flowchart LR
    C["Future consumers<br/>(agents, orchestrator)"] --> PB["ModelProvider boundary<br/>(contract)"]
    LP["LocalModelProvider<br/>(implemented, CRA-39)"]
    LP -.->|"implements"| PB
    LP --> TP["Transformers and PyTorch"]
```

`LocalModelProvider` may contain small internal modules for configuration, parameter handling, model lifecycle, measurements, and structured failure handling. These are internal responsibilities, not provider-routing layers. The contracts-first direction, independent evaluation, one-way trace architecture, explicit configuration, research profile isolation, and single-process programmatic architecture are unchanged.

## Environments

| | Personal development computer | Shared experimental workstation |
|---|---|---|
| Use | Source, configuration validation, unit, contract, and synthetic integration tests, documentation, Git and Jira workflows | Authorized, controlled functional inference only |
| Needs | Python 3.11 and `requirements-dev.txt` | The provisional `requirements.txt` and a compatible GPU stack |
| Does not need | CUDA, GPU, model weights, Transformers, PyTorch, external services, network access during tests | |
| Hardware and OS | Not assumed to match the workstation | Verified when used |

A successful installation or test run on the development computer shows nothing about runtime compatibility on the workstation. Real inference on the workstation is not part of automated testing.

### Shared GPU Procedure

The workstation is shared and hosts an unrelated GPU workload that must be preserved. A functional inference session follows this policy:

1. Obtain coordinated authorization.
2. Where authorized, temporarily suspend the unrelated GPU workload.
3. Verify that GPU resources are available.
4. Run controlled local inference.
5. Release every resource held by the project.
6. Restore the original workload.
7. Verify that the restoration succeeded.

These are administrative operations outside the application architecture. Application code contains no service-management scripts or privileged commands.

## Dependency Status

Dependencies are in two declarations, both using Python, `venv`, and `pip` with no other dependency-management framework:

| File | Purpose | Installed by |
|---|---|---|
| `requirements-dev.txt` | Development, configuration validation, and GPU-independent tests: Pytest, pytest-asyncio, PyYAML | Developers |
| `requirements.txt` | Provisional local inference runtime: Transformers, PyTorch, PyYAML | Authorized functional inference runs on the experimental workstation |

PyYAML appears in both because configuration is read by both environments. The Contract Tests CI job installs PyYAML 6.0.4 by hash because the model catalog loader needs it.

The runtime versions are classified as follows:

| Level | Content | Status |
|---|---|---|
| Documented compatibility requirements | The Gemma 2 architecture needs Transformers 4.42.0 or later, so the previously declared `transformers==4.41.2` could not load it. The `meta-llama/Llama-3.2-3B-Instruct` model card documents conversational inference with Transformers 4.43.0 or later ([source](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct#use-with-transformers)); this is documented model support, not proof of compatibility with the complete experimental runtime, and the provisional project candidate is 4.46.3. Mistral 7B Instruct v0.3 has no stricter requirement. | To be confirmed against model cards and release notes during CRA-42 |
| Candidate combination | `transformers==4.46.3`, `torch>=2.6.0`, `pyyaml>=6.0` | Declared, provisional |
| Verified on the development computer | Only `requirements-dev.txt`: Python 3.11 with Pytest, pytest-asyncio, and PyYAML. The runtime packages are not installed. | Verified |
| Awaiting workstation verification | PyTorch build and CUDA compatibility, BF16 execution, Transformers with each candidate model, host and GPU memory use | Pending, CRA-42 |

PyTorch 2.6.0 with CUDA 12.4 was observed in an existing workstation environment. That observation does not make it a permanent choice. Accelerate is no longer declared: `LocalModelProvider` places the model with direct PyTorch `model.to(device)` and uses neither `device_map` nor `low_cpu_mem_usage`. The legacy `src/model_runner.py`, which stays unchanged and unauthorized for new executions, may rely on Accelerate; removing the declaration can therefore break that legacy path, which is not restored. No quantization, audio, or multimodal dependency is declared.

Neither file is a fully locked environment: only direct dependencies are pinned or bounded, and transitive versions are resolved at installation. Do not call an environment reproducible until its resolution is captured.

## Approved Requirements for Later Work Items

These are requirements for later implementation, not current behavior.

- **Explicit parameters.** Record the effective generation parameters actually used. Where the backend supplies a default, state it explicitly rather than leaving it implicit.
- **Chat templates.** Use each model's own chat template.
- **Message-role compatibility (CRA-40).** Never silently convert an unsupported `SYSTEM` message into a `USER` message. Validate the roles the model supports, preserve the input information, reject an incompatible request explicitly, and use the appropriate chat template. Distinguish semantic input equivalence from tokenization equivalence. Gemma 2 role support must be checked against the actual cached tokenizer template.
- **Context limits.** Enforce the model's context limit. Never truncate input silently.
- **Revisions.** Pin the model and tokenizer revisions.
- **Seeds and reproducibility.** Record seeds and the limits of reproducibility.
- **Precision and attention.** Record numerical precision and, where relevant, the attention implementation.
- **Measurement.** Record provenance and scope, and separate model-loading time from inference time.
- **Functional success.** Functional success of inference is distinct from report quality.
- **Functional success requirement.** Recording the outcome of testing all three candidate models is not itself successful integration. Phase 03 closes only with functional inference through `LocalModelProvider` for each of the three candidate models, or with an explicitly approved project-owner exception backed by documented technical evidence. A failure that is correctly represented is still a failure. Verification belongs to CRA-42.

The three existing candidates are `google/gemma-2-2b-it`, `meta-llama/Llama-3.2-3B-Instruct`, and `mistralai/Mistral-7B-Instruct-v0.3`. They are integration candidates, not the final benchmark selection. Their pinned revisions and the catalog schema are in the [local model catalog](#local-model-catalog).

## Local Model Catalog

Implemented in CRA-38 by `src/models/` (`configuration.py`, `resolution.py`). It depends only on `src/contracts/`, the standard library, and PyYAML (loading only); the contracts do not import it. It needs no model cache, weights, Transformers, PyTorch, GPU, or network, and it does not itself implement `LocalModelProvider`, which consumes it.

## LocalModelProvider

Implemented in CRA-39 by `src/models/provider.py` and exported from `src/models`. One concrete class structurally conforming to the existing `ModelProvider` protocol (`get_capabilities`, `generate`); no protocol, contract, factory, registry, gateway, or second provider was added. Consumers see only `ModelRequest` and `ModelResponse`.

### Construction and execution configuration

```python
# Requires a future authorized runtime environment (CRA-42); not executed here.
provider = LocalModelProvider(
    catalog=catalog,  # validated ModelCatalog
    execution_config=LocalExecutionConfig(
        cache_root=Path("/path/to/hf/cache"),  # explicit, never defaulted
        device="cuda:0",                       # explicit CUDA device
        precision=Precision.BF16,              # explicit
    ),
)
response = provider.generate(
    ModelRequest(
        "req-1",
        ModelReference("huggingface", "org/model", "<40-character revision>"),
        (ModelMessage(MessageRole.USER, "Hello"),),
        InferenceParameters(max_output_tokens=64, do_sample=False),
    )
)
```

`LocalExecutionConfig` is immutable. Device and precision are never selected implicitly: no automatic detection, CPU fallback, precision conversion, FP16, quantization, offloading, or distributed execution. `cuda:0` and BF16 are candidate conditions, not verified capabilities. Unsupported values raise `ValueError` at construction. Constructing or importing the provider loads nothing.

### Local-only loading and runtime isolation

Every load uses the path returned by `resolve_local_snapshot(catalog, model, cache_root)`, so catalog membership, enabled state, and the exact revision are enforced. Tokenizer and model are loaded from that same path with `local_files_only=True` and `trust_remote_code=False`; the model also receives `torch_dtype` (BF16). There is no download, mutable revision, other cache, substitution, or remote code. A snapshot that resolves is not proof that the artifacts are complete or compatible; missing artifacts surface as a structured failure.

Offline prerequisite: `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` must be set in the environment before the runtime is initialized, because the libraries read them at import and keep that state. The provider never sets them, mutates library constants, reloads modules, or repairs a runtime initialized online. Enforcement is fail-closed with `PROVIDER_ERROR` / `offline_not_established` and a fixed description:

1. Before the runtime is initialized, both environment variables must equal `"1"`. If the Hugging Face Hub or Transformers modules are already initialized in the process, their effective state (`huggingface_hub.constants.HF_HUB_OFFLINE`, `transformers.utils.is_offline_mode()`) must already be offline.
2. After the runtime is imported, both effective states are verified and must be exactly `True`, before any tokenizer or model is loaded. An unavailable, failing, or non-boolean reading is indeterminate and rejected.

Recovery is to start a fresh Python process with the offline configuration established before runtime initialization. A correctly initialized offline runtime is accepted for sequential requests. This check complements `local_files_only=True` and the local snapshot path; it is a state check of the imported libraries, not an operating-system network sandbox, and it does not protect against third-party code that alters global runtime state. Reading the Hub flag uses `huggingface_hub`, an existing transitive dependency of Transformers; it is not declared as a direct dependency, and the resolved versions are verified in CRA-42.

Transformers and PyTorch are imported only inside `_load_runtime()` in `provider.py`, when a generation executes. Importing `src.models`, constructing the provider, resolving snapshots, and looking up capabilities import neither. Only `provider.py` may import Transformers, PyTorch, or (lazily, to read the offline flag) `huggingface_hub`.

### Basic generation profile

Supported: one `USER` message, explicit `do_sample=False`, explicit positive `max_output_tokens`. The content is passed unchanged to the tokenizer's native chat template (`apply_chat_template` with the generation prompt, no truncation). The model is placed on the configured device with `model.to(device)`, set to evaluation mode, and run under `torch.inference_mode()` with `max_new_tokens`, `do_sample=False`, `num_beams=1`, and `num_return_sequences=1`; inert sampling settings inherited from the model's generation config are cleared. Only the generated continuation is decoded, with `skip_special_tokens=True` and `clean_up_tokenization_spaces=False`, and no other postprocessing.

Unsupported conditions are rejected before any model is loaded and are never ignored: other roles, several messages, other providers, a missing native chat template, `do_sample=True`, any other common parameter, and any provider-specific option. A missing mandatory condition (`do_sample` or `max_output_tokens`) is reported as `UNSUPPORTED_CAPABILITY`, not as an unsupported parameter the caller requested.

### Capability declaration

`get_capabilities` requires catalog authorization and a resolvable snapshot, loads no weights, and declares only what this restricted provider path implements: text input and output, `USER` role supported, `SYSTEM` and `ASSISTANT` unsupported by this provider, `max_output_tokens` and `do_sample` supported, other common parameters unsupported. Context limit, output limit, token-usage reporting, and model-specific role support are left unknown. Failures raise `CapabilityLookupError` (`from None`).

### Requested and effective evidence

Success returns the requested model and parameters, the effective model (the exact authorized identity, set only after loading from that snapshot; artifacts are not hash-verified), `FinishReason.UNKNOWN` (the stop reason is not established), `APPLIED` outcomes for the two supported parameters (they were passed to the backend), and no usage measurements. Failures carry no content, effective model, or effective parameters.

### Failure mapping

| Condition | Representation |
|---|---|
| Other provider, role or message profile, missing mandatory condition, no native chat template | `UNSUPPORTED` outcome, `UNSUPPORTED_CAPABILITY` |
| Unsupported stated parameter or option | `UNSUPPORTED` outcome, `UNSUPPORTED_PARAMETER` with an `UNSUPPORTED` parameter outcome |
| Undeclared, disabled, or invalid model; missing snapshot or artifacts | `FAILED`, `MODEL_UNAVAILABLE` |
| Invalid, unsafe, or unreadable cache | `FAILED`, `PROVIDER_ERROR` |
| Offline prerequisite or runtime unavailable | `FAILED`, `PROVIDER_ERROR` |
| Tokenizer or model loading, device placement, template, generation, or decoding failure | `FAILED`, `PROVIDER_ERROR` |
| Out of memory (`OutOfMemoryError`, `MemoryError`) | `FAILED`, `RESOURCE_EXHAUSTED` |

Descriptions are fixed English text with a stable `provider_error_code`; backend exception text, paths, prompts, and generated content are never included. Process-interruption exceptions are not caught. Comprehensive resource-failure classification belongs to CRA-41.

### Temporary resource ownership

Each request loads only the requested tokenizer and model, and releases its references when it ends, including on failure. Nothing is cached, pooled, reused, or retained in global state; execution is synchronous and sequential. Dropping references does not prove GPU memory reclamation. Explicit release, reuse, switching, and lifecycle management belong to CRA-41.

### Verification and deferred responsibilities

Behavior is verified only with synthetic catalogs and caches and runtime test doubles (`tests/models/test_local_provider.py`); no GPU, weights, runtime library, or network is used. This does not establish Transformers, PyTorch, CUDA, BF16, or model compatibility (CRA-42). Deferred: comprehensive generation conditions, `GenerationConfig` management, role compatibility, context limits, seeds, precision and attention records (CRA-40); lifecycle and measurements (CRA-41).

### Schema (version 1)

```yaml
schema_version: 1
catalog_id: local_model_catalog
version: "1.0.0"

models:
  - name: gemma_2b
    provider: huggingface
    model_id: google/gemma-2-2b-it
    revision: "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
    enabled: true
```

| Field | Meaning |
|---|---|
| `schema_version` | Serialization format version. Only the integer `1` is accepted |
| `catalog_id` | Stable identity of the catalog |
| `version` | Version of the declared contents. Any change to the contents requires an explicitly updated value; nothing generates or manages versions |
| `name` | Unique alias, referred to by experiment declarations (`ModelCatalogEntry.alias`) |
| `provider` | Exactly `huggingface` in the operational catalog. It names the existing model identity; it does not authorize Hugging Face API inference, network access, or downloads |
| `model_id` | `namespace/repository` |
| `revision` | Mandatory full 40-character lowercase hexadecimal commit identifier |
| `enabled` | Boolean authorization for assignment |

Each record becomes a `ModelCatalogEntry` with a `ModelReference(provider, model_id, revision)`, and the file becomes a `ModelCatalog`. Existing contract behavior (immutability, unique aliases, unique exact references, `entry`, `entry_for`) is reused unchanged. The generic contracts still allow unknown revisions; only the operational catalog does not.

The three revisions were observed in the experimental workstation cache. Their presence in the catalog does not establish cryptographic integrity, artifact completeness, or functional compatibility.

### Validation

The loader uses PyYAML safe parsing and rejects, without normalizing or skipping anything: malformed YAML; empty or multi-document files; a non-mapping top level; unknown or missing fields; duplicate mapping keys; unsupported or Boolean schema versions; wrong scalar types; empty catalogs; explicit YAML tags; anchors, aliases, and merge keys; ambiguous Boolean spellings (`yes`, `no`, `on`, `off`); providers other than `huggingface`; missing, null, mutable (`main`, tags, `latest`), abbreviated, uppercase, or malformed revisions; and duplicate aliases or model references.

Supported model identifier subset: exactly `namespace/repository`, where each component has at most 96 ASCII letters, digits, `.`, `_`, or `-`, starts and ends with a letter or digit, and contains neither `--` (the cache directory separator) nor `..`. URLs, absolute paths, backslashes, traversal, and extra separators are therefore rejected. Hugging Face names outside this subset are intentionally unsupported.

### Configured, enabled, resolved, verified

| State | Meaning | CRA-38 |
|---|---|---|
| Configured | Structurally declared in a valid catalog | Yes |
| Enabled | `enabled: true`; authorized for assignment | Yes |
| Locally resolved | The exact snapshot location was found in a supplied cache | Yes |
| Functionally verified | Loading and inference actually succeeded | No (CRA-42) |

A valid catalog loads without a cache. An enabled model whose snapshot is missing is not an invalid catalog: the condition is reported when that model is requested for resolution. A disabled model stays declared but cannot be resolved, and a catalog with only disabled models is valid. No availability field exists in the YAML, and nothing selects another model when one is disabled or unavailable.

### Local snapshot resolution

`resolve_local_snapshot(catalog, model, cache_root)` is the execution-facing interface. It verifies that `model` (exact provider, model identifier, and revision) is declared in `catalog` through `ModelCatalog.entry_for` and enabled, and only then looks at the filesystem. A lower-level lookup exists but is private. The cache root is supplied by the caller; no path is stored in configuration and no environment variable or default location is consulted.

Supported layout (Hugging Face cache):

```text
<cache_root>/models--<namespace>--<repository>/
    blobs/
    refs/
    snapshots/<exact_revision>/
```

The exact declared revision is looked up directly. Mutable `refs` are not consulted, and no other revision, repository, or cache root is searched. Resolution is read-only: it creates, repairs, and modifies nothing, and uses no Hugging Face client, Transformers, PyTorch, or network.

Safeguards: the cache root must be an existing directory (a symbolic link to one is accepted and its target becomes the authorized location); the repository, `snapshots`, and snapshot directories must exist and resolve to exactly their expected location inside it; and the snapshot must contain a readable regular `config.json`. That file may be a symbolic link, as in real Hugging Face caches, if it resolves to a regular file inside the same repository's `blobs/` directory. Broken, looping, or escaping links are rejected.

A successful result means only that the exact snapshot directory exists and has a readable regular `config.json`. It does not show that weights or the tokenizer are present or compatible, or that content is intact.

### Errors

All failures derive from `ModelCatalogError`: `CatalogConfigurationError` (with `UnsupportedProviderError` and `InvalidModelIdentityError`) for the catalog, and `ModelResolutionError` for resolution (`UndeclaredModelError`, `DisabledModelError`, `SnapshotNotFoundError`, `InvalidCacheLayoutError`, `CacheAccessError`). Messages are concise and omit filesystem paths. They are not mapped to `ModelResponse` or inference failures; that belongs to CRA-39.

### Usage

```python
from pathlib import Path

from src.models import load_model_catalog, resolve_local_snapshot

catalog = load_model_catalog(Path("config/models.yaml"))
entry = catalog.entry("gemma_2b")  # explicit selection; None if undeclared
snapshot = resolve_local_snapshot(catalog, entry.model, Path("/path/to/hf-cache"))
```

The cache path above is a placeholder for a location the caller authorizes. The example runs no inference and does not imply that the snapshot is complete or functionally verified.

### Legacy runner restriction

`src/model_runner.py` and `src/utils.py` are unchanged and are not authorized for new experimental executions. Their direct model loading does not establish local-only execution, and `src/utils.py` does not enforce the catalog policy. They are not wrapped or reused as the future provider and remain pending verified replacement and controlled retirement in CRA-43. This does not technically prevent every source path from accessing the network.

## Legacy Replacement Strategy

`src/model_runner.py` and `src/utils.py` are preserved unchanged during CRA-37. They are not wrapped as the new provider, and no parallel permanent inference path is introduced.

Known incompatibilities with the approved architecture:

| Legacy behavior | Conflict |
|---|---|
| Hard-coded per-model generation defaults | Parameters must be explicit and recorded |
| Silent input truncation | Context limits must be enforced explicitly |
| FP16 execution on GPU | BF16 is the initial candidate |
| Implicit CPU fallback | No automatic fallback |
| Model cache keyed without revision or execution configuration | Revision and execution identity must be explicit |
| Domain-specific output cleanup | Outside the inference boundary |
| Unstructured execution results | The model contracts require structured responses and failures |
| Limited inference evidence | Measurements and provenance are required |
| `src/utils.py` reads model YAML without catalog validation | A validated catalog is required |

Replacement sequence:

1. CRA-37: preserve the legacy files and document this strategy.
2. CRA-38: introduce the validated local model catalog (implemented locally; the legacy files stay unchanged).
3. CRA-39: introduce the concrete local provider.
4. CRA-40: complete controlled inference conditions.
5. CRA-41: complete lifecycle, measurement, and failure handling.
6. CRA-42: verify functional replacement.
7. CRA-43: retire obsolete legacy components where replacement has been established.

Retirement requires an established replacement for each responsibility, verified in CRA-42. It is not decided here.

## Test Organization

Suites are `tests/domain/`, `tests/contracts/`, `tests/integration/`, and `tests/models/`. `tests/models/` tests the operational model catalog (loader, snapshot resolution, the versioned `config/models.yaml`, and dependency boundaries) with synthetic catalogs and temporary synthetic Hugging Face cache directories, and blocks network access.

The **Contract Tests** job runs, as separate unfiltered steps, `python -m pytest tests/domain tests/contracts`, `python -m pytest tests/integration`, and `python -m pytest tests/models`. It installs Pytest and PyYAML 6.0.4 by hash and no inference runtime package.

The required check names stay **Static Validation** and **Contract Tests**. No new required job is introduced, and the repository ruleset is unchanged. Tests remain GPU-independent, download no models, use no external inference service, and use controlled test doubles instead of runtime inference packages where those suffice.
